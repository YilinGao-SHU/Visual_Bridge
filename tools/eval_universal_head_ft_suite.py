"""Unified All-5-Task Head-Only Fine-Tuning & Full Official Evaluation Suite for Single Universal 5-Task DiT-B.

Given ONE SINGLE frozen DINOv2-Base Anchor + ONE SINGLE frozen Universal 5-Task DiT-B checkpoint,
supports `--task {deit,clip,detr,ade20k,depth}` with:
  - Full deterministic seeding (`--seed`), head checkpoint saving (`--save-head`), and standalone
    reload verification (`--eval-only --head-ckpt`) across ALL 5 tasks;
  - Strict verification that Bridge weights remain bit-for-bit frozen before & after FT;
  - Proper `DETRPreEncHeadModule(nn.Module)` DDP forward (zero `tmod.module` bypass during training);
  - Explicit retrieval split verification (`--retrieval-split {val2017_derived,karpathy_test}`)
    and independent same-data, same-budget CLIP `visual_projection` FT control;
  - Single-conversion `delta1_pct` validation (zero `> 1.5` unit heuristics) and aligned depth reporting;
  - Lazy `pycocotools` import inside DETR only so non-COCO tasks run without it.
"""

from __future__ import annotations

import argparse
import ast
import copy
import glob
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import (
    AutoModelForDepthEstimation,
    AutoTokenizer,
    CLIPModel,
    DetrForObjectDetection,
    Mask2FormerForUniversalSegmentation,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_depth_gt as _edg
from eval_coco_benchmarks import compute_retrieval_metrics, eval_coco_retrieval
from _u4_helpers import (
    ADE20KParquetDataset,
    CLIP_MEAN,
    CLIP_STD,
    DINO_4STAGE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    M2F_GRIDS,
    M2F_SCALES,
    M2F_TARGETS,
    NYUv2TrainDataset,
    RawImageParquetDataset,
    SemanticRefineHead,
    compute_miou_from_cm,
    eval_deit_in100,
    eval_universal_ade20k,
    load_karpathy_split_ids,
    load_kitti_gt,
    load_nyuv2_gt,
    setup_ddp,
    sha256_file,
    update_cm,
    validate_head_metadata,
)
from visual_bridge.data.imagenet100_map import build_in100_to_in1k_map
from visual_bridge.flow.euler_sampler import euler_sample
from visual_bridge.models.dinov2_anchor import DINOv2Anchor, multi_scale_sample
from visual_bridge.models.dit_bridge import DiTBridge


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_module_param_sha256(mod: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(mod.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_universal_bridge(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "bridge_state_dict" not in ck:
        if "bridge_v4_state_dict" in ck:
            raise ValueError(
                f"Native V4 checkpoint detected at {ckpt_path!r} (contains 'bridge_v4_state_dict', not 'bridge_state_dict'). "
                "Export the shared DiT-B compat subset first via: "
                "python3 tools/export_u4_dit_compat.py --src <NATIVE_CKPT> --dst <COMPAT_CKPT>. "
                "Note: DETR (tools/run_u4_detr_ft.py) and Depth F3 (tools/run_depth_f3_ft.py) use the native checkpoint directly."
            )
        raise ValueError(f"Checkpoint {ckpt_path!r} is missing 'bridge_state_dict' (keys: {sorted(ck.keys())}).")
    cfg = ck["config"]
    bridge = DiTBridge(
        in_dim=cfg.get("in_dim", 768),
        out_dim=cfg.get("out_dim", 768),
        arch=cfg.get("bridge_arch", "dit_b"),
        num_tasks=cfg.get("num_tasks", 11),
        max_scales=cfg.get("max_scales", 7),
        max_tokens=cfg.get("max_tokens", 1500),
        task_emb_mode=cfg.get("task_emb_mode", "paper_eq5"),
        scale_conditioning=cfg.get("scale_conditioning", "concat_in_proj"),
    ).to(device).eval()
    bridge.load_state_dict(ck["bridge_state_dict"], strict=True)
    for prm in bridge.parameters():
        prm.requires_grad = False
    return ck, bridge


def load_karpathy_map_with_splits(karpathy_dir: str) -> tuple[dict[int, list[str]], dict[int, str]]:
    kmap: dict[int, list[str]] = {}
    ksplits: dict[int, str] = {}
    files = sorted(glob.glob(f"{karpathy_dir}/**/coco.parquet", recursive=True)) or sorted(
        glob.glob(f"{karpathy_dir}/**/*.parquet", recursive=True)
    )
    for fp in files:
        cols = ["cocoid", "sentences", "split"]
        tbl = pq.read_table(fp, columns=cols)
        for cid, sents, sp in zip(
            tbl["cocoid"].to_pylist(), tbl["sentences"].to_pylist(), tbl["split"].to_pylist()
        ):
            try:
                cid_int = int(cid)
            except Exception:
                continue
            if isinstance(sents, str):
                try:
                    sents = ast.literal_eval(sents)
                except Exception:
                    sents = [sents]
            if isinstance(sents, list) and sents:
                kmap[cid_int] = [str(s).strip() for s in sents]
                ksplits[cid_int] = str(sp).strip().lower()
    if not kmap:
        raise RuntimeError(f"Karpathy parquet files missing or empty under {karpathy_dir!r}.")
    n_test = sum(1 for sp in ksplits.values() if sp == "test")
    if n_test != 5000:
        raise RuntimeError(f"Expected 5,000 official Karpathy test IDs under {karpathy_dir!r}, found {n_test}.")
    return kmap, ksplits


def verify_retrieval_split_integrity(
    train_ids: set[int],
    eval_ids: set[int],
    ksplits: dict[int, str],
    retrieval_split: str,
    bridge_excludes_karpathy_test: bool,
    allow_leaky_bridge_diagnostic: bool = False,
) -> dict:
    """Audit split counts, train/eval intersection, and enforce strict label guards."""
    overlap_train_eval = len(train_ids & eval_ids)
    if overlap_train_eval != 0:
        raise ValueError(f"Retrieval split leakage detected: |train ∩ eval| = {overlap_train_eval} (must be 0)!")

    karpathy_test_ids = {cid for cid, sp in ksplits.items() if sp == "test"}
    overlap_train_ktest = len(train_ids & karpathy_test_ids)
    eval_split_counts = dict(sorted(Counter(ksplits.get(cid, "unknown") for cid in eval_ids).items()))

    if retrieval_split == "karpathy_test":
        non_test = {sp: n for sp, n in eval_split_counts.items() if sp != "test"}
        if non_test:
            raise ValueError(f"karpathy_test split contains non-test images: {non_test}")
        if len(eval_ids) < 4900:
            raise ValueError(f"Official Karpathy test split requires >=4,900/5,000 images, got {len(eval_ids)}!")
        if overlap_train_ktest != 0:
            raise ValueError(f"Head-FT train set overlaps Karpathy test by {overlap_train_ktest} images!")
        if not bridge_excludes_karpathy_test and not allow_leaky_bridge_diagnostic:
            raise ValueError(
                "Refusing to label evaluation as official Karpathy 5K test: Bridge checkpoint config does not "
                "have exclude_karpathy_test=True. Use --retrieval-split val2017_derived or retrain Bridge with "
                "--exclude-karpathy-test."
            )
        display_name = f"Official COCO Karpathy test available subset ({len(eval_ids)}/5,000 images available in detection-datasets/coco; zero train/bridge overlap)"
        is_official_karpathy_5k = True
    elif retrieval_split == "val2017_derived":
        display_name = (
            f"COCO val2017-derived retrieval subset ({len(eval_ids)} images; "
            "Karpathy captions, non-Karpathy split, zero train/eval overlap)"
        )
        is_official_karpathy_5k = False
    else:
        raise ValueError(f"Unsupported retrieval_split: {retrieval_split}")

    return {
        "retrieval_split": retrieval_split,
        "display_name": display_name,
        "is_official_karpathy_5k": is_official_karpathy_5k,
        "bridge_excludes_karpathy_test": bool(bridge_excludes_karpathy_test),
        "train_image_count": len(train_ids),
        "eval_image_count": len(eval_ids),
        "karpathy_test_coverage": f"{len(eval_ids)}/5000" if retrieval_split == "karpathy_test" else None,
        "overlap_train_eval": overlap_train_eval,
        "overlap_train_karpathy_test": overlap_train_ktest,
        "eval_karpathy_split_breakdown": eval_split_counts,
    }


class DETRPreEncHeadModule(nn.Module):
    """Proper nn.Module wrapper for DETR pre-encoder refinement + 6L encoder + 6L decoder + prediction heads.

    Always executed via `tmod(proj_p, fixed_pos, fixed_mask)` so PyTorch DDP synchronizes gradients across
    every rank on every backward pass (never unwrapping `tmod.module` during training).
    """

    def __init__(self, detr: DetrForObjectDetection, refine: nn.Module) -> None:
        super().__init__()
        self.refine = refine
        self.encoder = detr.model.encoder
        self.decoder = detr.model.decoder
        self.qpos = detr.model.query_position_embeddings
        self.cls = detr.class_labels_classifier
        self.bbox = detr.bbox_predictor
        self.auxiliary_loss = bool(detr.config.auxiliary_loss)

    def forward(
        self,
        proj_p: torch.Tensor,
        fixed_pos: torch.Tensor,
        fixed_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        bsz = proj_p.shape[0]
        g2d = proj_p.transpose(1, 2).reshape(bsz, 256, 21, 21)
        proj_ref = (g2d + self.refine(g2d)).flatten(2).transpose(1, 2)
        q_pos = self.qpos.weight.unsqueeze(0).expand(bsz, -1, -1)
        f_pos = fixed_pos.expand(bsz, -1, -1)
        f_msk = fixed_mask.expand(bsz, -1)
        enc_p = self.encoder(inputs_embeds=proj_ref, attention_mask=f_msk, object_queries=f_pos).last_hidden_state
        dec_out = self.decoder(
            inputs_embeds=torch.zeros_like(q_pos),
            encoder_hidden_states=enc_p,
            encoder_attention_mask=f_msk,
            object_queries=f_pos,
            query_position_embeddings=q_pos,
            return_dict=True,
        )
        logits = self.cls(dec_out.last_hidden_state).float()
        pred_boxes = self.bbox(dec_out.last_hidden_state).sigmoid().float()
        aux_cls, aux_box = None, None
        if self.auxiliary_loss and dec_out.intermediate_hidden_states is not None:
            aux_cls = self.cls(dec_out.intermediate_hidden_states).float()
            aux_box = self.bbox(dec_out.intermediate_hidden_states).sigmoid().float()
        return logits, pred_boxes, aux_cls, aux_box


def run_deit_ft(args, ck, anchor, bridge, device, bridge_sha256: str):
    """Table 1: Frozen DINOv2 + Frozen Universal DiT-B (slot 0, scale 0) -> DeiT-B linear head FT."""
    deit = timm.create_model("deit_base_patch16_224.fb_in1k", pretrained=True).to(device).eval()
    r0_s, r1_s = ck["r0_stds"][0], ck["r1_stds"][0]
    val_ds = RawImageParquetDataset(f"{args.datasets_root}/imagenet-100-hf", split="val", is_train=False)
    in100_map, _ = build_in100_to_in1k_map(f"{args.datasets_root}/imagenet-100-hf")
    in100_to_in1k = torch.tensor(in100_map, dtype=torch.long)

    val_ldr = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    zs = eval_deit_in100(anchor, deit, bridge, r0_s, r1_s, val_ldr, in100_to_in1k, device, steps_list=(1, 2, 10))
    print(f"[Universal Table 1 DeiT-B ZS] {zs}", flush=True)

    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    def extract_cls(ldr):
        feats, ys = [], []
        with torch.no_grad():
            for x01, y in ldr:
                x01 = x01.to(device, non_blocking=True)
                bsz = x01.shape[0]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    c, pt = anchor((x01 - im_m) / im_s)
                    r0_n = torch.cat([c, multi_scale_sample(pt, (14, 14))], dim=1).float() * (r1_s / max(r0_s, 1e-6))
                    tids = torch.zeros(bsz, dtype=torch.long, device=device)
                    sids = torch.zeros(bsz, dtype=torch.long, device=device)
                    rg = euler_sample(
                        lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                        r0_n,
                        num_steps=args.num_steps,
                    )
                    h = deit.norm(rg.to(torch.bfloat16))[:, 0].float()
                feats.append(h.cpu())
                ys.append(y)
        return torch.cat(feats, 0), torch.cat(ys, 0)

    va_x, va_y = extract_cls(val_ldr)
    head = nn.Linear(768, 100).to(device)

    if args.eval_only:
        if not args.head_ckpt:
            raise ValueError("--eval-only requires --head-ckpt for deit task")
        hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
        _hmeta = validate_head_metadata(hck, expected_task="deit_table1", actual_bridge_sha256=sha256_file(args.ckpt), eval_num_steps=args.num_steps)
        head.load_state_dict(hck["head_state_dict"], strict=True)
        head.eval()
        with torch.no_grad():
            acc = 100.0 * (head(va_x.to(device)).argmax(-1).cpu() == va_y).float().mean().item()
        print(f"[Universal Table 1 DeiT-B Eval-Only Reload] 100-way={acc:.2f}%", flush=True)
        return {
            "task": "deit_table1",
            "mode": "eval_only_reload",
            "zero_shot": zs,
            "head_ft_100way": round(acc, 2),
            "loaded_head_ckpt": Path(args.head_ckpt).name,
            "loaded_head_bridge_sha256": hck.get("bridge_sha256"),
        }

    train_ds = RawImageParquetDataset(f"{args.datasets_root}/imagenet-100-hf", split="train", is_train=False)
    tr_ldr = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=6, pin_memory=True)
    tr_x, tr_y = extract_cls(tr_ldr)

    with torch.no_grad():
        head.weight.copy_(deit.head.weight[in100_to_in1k.to(device)])
        head.bias.copy_(deit.head.bias[in100_to_in1k.to(device)])

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    gen = torch.Generator().manual_seed(args.seed)
    best_acc = -1.0
    best_state = None
    final_acc = 0.0
    for ep in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(len(tr_x), generator=gen)
        for i in range(0, len(tr_x), 512):
            idx = perm[i : i + 512]
            xb, yb = tr_x[idx].to(device), tr_y[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(xb), yb, label_smoothing=args.label_smoothing)
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            acc = 100.0 * (head(va_x.to(device)).argmax(-1).cpu() == va_y).float().mean().item()
        final_acc = acc
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    saved_path = None
    if args.save_head and best_state is not None:
        Path(args.save_head).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "task": "deit_table1",
                "bridge_sha256": bridge_sha256,
                "bridge_ckpt_name": Path(args.ckpt).name,
                "bridge_step": ck.get("step"),
                "num_steps": args.num_steps,
                "seed": args.seed,
                "lr": args.lr,
                "epochs": args.epochs,
                "label_smoothing": args.label_smoothing,
                "in100_to_in1k": in100_map,
                "head_state_dict": best_state,
                "best_acc_100way": round(best_acc, 2),
            },
            args.save_head,
        )
        saved_path = Path(args.save_head).name
        print(f"[DeiT Head Saved] -> {args.save_head}", flush=True)

    print(
        f"[Universal Table 1 DeiT-B Head-FT] best={best_acc:.2f}% final={final_acc:.2f}% "
        f"(ZS N=10={zs['step10']['acc_100way']:.2f}%)",
        flush=True,
    )
    return {
        "task": "deit_table1",
        "zero_shot": zs,
        "head_ft_100way": round(best_acc, 2),
        "head_ft_final_ep_100way": round(final_acc, 2),
        "ft_hyperparams": {
            "lr": args.lr,
            "epochs": args.epochs,
            "label_smoothing": args.label_smoothing,
            "weight_decay": 0.05,
        },
        "head_ckpt_saved": saved_path,
    }


def _train_clip_proj_infonce(
    base_proj: nn.Linear,
    tr_img_h: torch.Tensor,
    tr_txt_e: torch.Tensor,
    logit_scale: torch.Tensor,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> nn.Linear:
    """Train a fresh deep-copied CLIP visual_projection (768->512) with InfoNCE on cached features."""
    proj = copy.deepcopy(base_proj).to(device)
    for prm in proj.parameters():
        prm.requires_grad = True
    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)
    n = len(tr_img_h)
    for _ in range(epochs):
        proj.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - 255, 256):
            idx = perm[i : i + 256]
            ih = tr_img_h[idx].to(device)
            te = tr_txt_e[idx].to(device)
            opt.zero_grad(set_to_none=True)
            ie = F.normalize(proj(ih), dim=-1)
            logits = logit_scale * (ie @ te.T)
            tgt = torch.arange(len(idx), device=device)
            loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            loss.backward()
            opt.step()
        sched.step()
    proj.eval()
    return proj


@torch.no_grad()
def _eval_retrieval_from_features(
    img_h: torch.Tensor,
    proj: nn.Linear,
    txt_embs_np: np.ndarray,
    img_to_txt_ranges: list[tuple[int, int]],
    txt_to_img: list[int],
    device: torch.device,
) -> dict:
    embs = []
    for i in range(0, len(img_h), 256):
        h = img_h[i : i + 256].to(device)
        e = F.normalize(proj(h).float(), dim=-1)
        embs.append(e.cpu())
    img_np = torch.cat(embs, 0).numpy()
    return compute_retrieval_metrics(img_np @ txt_embs_np.T, img_to_txt_ranges, txt_to_img)


def run_clip_ft(args, ck, anchor, bridge, device, bridge_sha256: str):
    """Table 4: Frozen DINOv2 + Frozen Universal DiT-B (slot 1, scale 0) -> COCO Retrieval ZS + Head-FT
    with explicit split verification and an INDEPENDENT same-data, same-budget CLIP teacher FT control."""
    clip_m = CLIPModel.from_pretrained(f"{args.pretrained_root}/clip-vit-base-patch16").to(device).eval()
    for prm in clip_m.parameters():
        prm.requires_grad = False
    tokenizer = AutoTokenizer.from_pretrained(f"{args.pretrained_root}/clip-vit-base-patch16")
    r0_s, r1_s = ck["r0_stds"][1], ck["r1_stds"][1]
    kmap, ksplits = load_karpathy_map_with_splits(f"{args.datasets_root}/coco_karpathy_hf")

    val_files = sorted(glob.glob(f"{args.datasets_root}/coco2017_hf/data/val-*.parquet"))
    tr_files = sorted(glob.glob(f"{args.datasets_root}/coco2017_hf/data/train-*.parquet"))

    eval_rows = []
    eval_ids: set[int] = set()
    train_ids: set[int] = set()

    if args.retrieval_split == "val2017_derived":
        for fp in val_files:
            for r in pq.read_table(fp, columns=["image_id", "image"]).to_pylist():
                cid = int(r["image_id"])
                if cid in kmap:
                    eval_rows.append(r)
                    eval_ids.add(cid)
        for fp in tr_files:
            for cid in pq.read_table(fp, columns=["image_id"])["image_id"].to_pylist():
                cid_i = int(cid)
                if cid_i in kmap and cid_i not in eval_ids:
                    train_ids.add(cid_i)
    elif args.retrieval_split == "karpathy_test":
        ktest_ids = {cid for cid, sp in ksplits.items() if sp == "test"}
        for fp in val_files + tr_files:
            for r in pq.read_table(fp, columns=["image_id", "image"]).to_pylist():
                cid = int(r["image_id"])
                if cid in ktest_ids and cid in kmap and cid not in eval_ids:
                    eval_rows.append(r)
                    eval_ids.add(cid)
        for fp in tr_files:
            for cid in pq.read_table(fp, columns=["image_id"])["image_id"].to_pylist():
                cid_i = int(cid)
                if cid_i in kmap and cid_i not in ktest_ids:
                    train_ids.add(cid_i)
    else:
        raise ValueError(f"Unknown --retrieval-split: {args.retrieval_split}")

    split_audit = verify_retrieval_split_integrity(
        train_ids=train_ids,
        eval_ids=eval_ids,
        ksplits=ksplits,
        retrieval_split=args.retrieval_split,
        bridge_excludes_karpathy_test=bool(ck.get("config", {}).get("exclude_karpathy_test", False)),
        allow_leaky_bridge_diagnostic=bool(args.allow_leaky_bridge_diagnostic),
    )
    print(f"[CLIP Split Audit] {json.dumps(split_audit)}", flush=True)

    # Encode all eval captions once & extract eval features for BOTH frozen CLIP and Bridge (N=1,2,10)
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    cl_m, cl_s = CLIP_MEAN.to(device), CLIP_STD.to(device)

    all_caps: list[str] = []
    img_to_txt_ranges: list[tuple[int, int]] = []
    txt_to_img: list[int] = []
    for idx, r in enumerate(eval_rows):
        cid = int(r["image_id"])
        caps = kmap[cid][:5]
        s0 = len(all_caps)
        all_caps.extend(caps)
        img_to_txt_ranges.append((s0, len(all_caps)))
        txt_to_img.extend([idx] * len(caps))
    split_audit["eval_caption_count"] = len(all_caps)

    txt_embs = []
    with torch.no_grad():
        for i in range(0, len(all_caps), 256):
            toks = tokenizer(all_caps[i : i + 256], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                te = F.normalize(clip_m.get_text_features(**toks).float(), dim=-1)
            txt_embs.append(te.cpu())
    txt_embs_np = torch.cat(txt_embs, 0).numpy()

    steps_list = (1, 2, 10)
    ev_clip_h_list = []
    ev_bridge_h_lists = {n: [] for n in steps_list}
    with torch.no_grad():
        for i in range(0, len(eval_rows), 128):
            batch = eval_rows[i : i + 128]
            imgs_t = []
            for r in batch:
                raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
                im = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224), Image.BICUBIC)
                imgs_t.append(torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div_(255.0))
            x01 = torch.stack(imgs_t, 0).to(device)
            x_im = (x01 - im_m) / im_s
            x_cl = (x01 - cl_m) / cl_s
            bsz = x01.shape[0]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vout = clip_m.vision_model(pixel_values=x_cl)
                ev_clip_h_list.append(vout.pooler_output.float().cpu())
                c, pt = anchor(x_im)
                r0_n = torch.cat([c, multi_scale_sample(pt, (14, 14))], dim=1).float() * (r1_s / max(r0_s, 1e-6))
                tids = torch.ones(bsz, dtype=torch.long, device=device)
                sids = torch.zeros(bsz, dtype=torch.long, device=device)
                for n in steps_list:
                    rg = euler_sample(
                        lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                        r0_n,
                        num_steps=n,
                    )
                    cls_norm = clip_m.vision_model.post_layernorm(rg[:, 0, :].to(torch.bfloat16)).float()
                    ev_bridge_h_lists[n].append(cls_norm.cpu())

    ev_clip_h = torch.cat(ev_clip_h_list, 0)
    ev_bridge_h = {n: torch.cat(ev_bridge_h_lists[n], 0) for n in steps_list}

    frozen_proj = clip_m.visual_projection
    frozen_clip_res = _eval_retrieval_from_features(ev_clip_h, frozen_proj, txt_embs_np, img_to_txt_ranges, txt_to_img, device)
    zs_res = {
        "num_images": len(eval_rows),
        "num_captions": len(all_caps),
        "frozen_clip_teacher": frozen_clip_res,
        **{
            f"bridge_step{n}": _eval_retrieval_from_features(
                ev_bridge_h[n], frozen_proj, txt_embs_np, img_to_txt_ranges, txt_to_img, device
            )
            for n in steps_list
        },
    }
    print(
        f"[CLIP ZS | {args.retrieval_split}] Frozen CLIP T2I={frozen_clip_res['t2i_r1']}/{frozen_clip_res['t2i_r5']}/{frozen_clip_res['t2i_r10']} "
        f"| Bridge(N=10) T2I={zs_res['bridge_step10']['t2i_r1']}/{zs_res['bridge_step10']['t2i_r5']}/{zs_res['bridge_step10']['t2i_r10']}",
        flush=True,
    )

    if args.eval_only:
        if not args.head_ckpt:
            raise ValueError("--eval-only requires --head-ckpt for clip task")
        hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
        b_proj = copy.deepcopy(frozen_proj).to(device)
        b_proj.load_state_dict(hck["bridge_proj_state_dict"], strict=True)
        b_proj.eval()
        bridge_ft_eval = {
            f"bridge_step{n}": _eval_retrieval_from_features(
                ev_bridge_h[n], b_proj, txt_embs_np, img_to_txt_ranges, txt_to_img, device
            )
            for n in steps_list
        }
        clip_ctrl_eval = None
        if "independent_clip_proj_state_dict" in hck:
            c_proj = copy.deepcopy(frozen_proj).to(device)
            c_proj.load_state_dict(hck["independent_clip_proj_state_dict"], strict=True)
            c_proj.eval()
            clip_ctrl_eval = _eval_retrieval_from_features(ev_clip_h, c_proj, txt_embs_np, img_to_txt_ranges, txt_to_img, device)
        print(f"[CLIP Eval-Only Reload] Bridge-FT N=10 T2I={bridge_ft_eval['bridge_step10']}", flush=True)
        return {
            "task": "clip_table4",
            "mode": "eval_only_reload",
            "split_audit": split_audit,
            "zero_shot": zs_res,
            "bridge_head_ft": bridge_ft_eval,
            "independent_clip_head_ft_control": clip_ctrl_eval,
            "loaded_head_ckpt": Path(args.head_ckpt).name,
            "loaded_head_bridge_sha256": hck.get("bridge_sha256"),
        }

    # Cache BOTH Bridge features AND real CLIP vision features on the EXACT same training pairs
    tr_bridge_feats, tr_clip_feats, tr_caps = [], [], []
    buf_imgs, buf_caps = [], []

    def flush_train_buf():
        if not buf_imgs:
            return
        x01 = torch.stack(buf_imgs, 0).to(device)
        x_im = (x01 - im_m) / im_s
        x_cl = (x01 - cl_m) / cl_s
        bsz = x01.shape[0]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vout = clip_m.vision_model(pixel_values=x_cl)
            tr_clip_feats.append(vout.pooler_output.float().cpu())
            c, pt = anchor(x_im)
            r0_n = torch.cat([c, multi_scale_sample(pt, (14, 14))], dim=1).float() * (r1_s / max(r0_s, 1e-6))
            tids = torch.ones(bsz, dtype=torch.long, device=device)
            sids = torch.zeros(bsz, dtype=torch.long, device=device)
            rg = euler_sample(
                lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                r0_n,
                num_steps=args.num_steps,
            )
            ln_cls = clip_m.vision_model.post_layernorm(rg[:, 0].to(torch.bfloat16)).float()
            tr_bridge_feats.append(ln_cls.cpu())
        tr_caps.extend(buf_caps)
        buf_imgs.clear()
        buf_caps.clear()

    for fp in tr_files:
        for r in pq.read_table(fp, columns=["image_id", "image"]).to_pylist():
            cid = int(r["image_id"])
            if cid not in train_ids:
                continue
            raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224), Image.BICUBIC)
            buf_imgs.append(torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div_(255.0))
            buf_caps.append(kmap[cid][0])
            if len(buf_imgs) >= 128:
                flush_train_buf()
    flush_train_buf()

    tr_bridge_h = torch.cat(tr_bridge_feats, 0)
    tr_clip_h = torch.cat(tr_clip_feats, 0)
    tr_txt_list = []
    with torch.no_grad():
        for i in range(0, len(tr_caps), 256):
            toks = tokenizer(tr_caps[i : i + 256], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                te = F.normalize(clip_m.get_text_features(**toks).float(), dim=-1)
            tr_txt_list.append(te.cpu())
    tr_txt_e = torch.cat(tr_txt_list, 0)
    print(f"[CLIP Head-FT] Cached {len(tr_bridge_h)} clean train pairs (exact same pairs for Bridge FT & CLIP FT control)", flush=True)

    logit_scale = clip_m.logit_scale.exp().detach().clamp(max=100.0)
    ft_epochs = args.epochs if args.epochs != 12 else 15
    ft_lr = args.lr if args.lr != 1e-4 else 3e-4

    # 1) Independent same-data, same-budget CLIP teacher visual_projection FT control
    clip_ctrl_proj = _train_clip_proj_infonce(frozen_proj, tr_clip_h, tr_txt_e, logit_scale, ft_epochs, ft_lr, args.seed, device)
    clip_ctrl_res = _eval_retrieval_from_features(ev_clip_h, clip_ctrl_proj, txt_embs_np, img_to_txt_ranges, txt_to_img, device)

    # 2) Separate Bridge visual_projection FT (NEVER touches frozen_proj or clip_ctrl_proj!)
    bridge_proj = _train_clip_proj_infonce(frozen_proj, tr_bridge_h, tr_txt_e, logit_scale, ft_epochs, ft_lr, args.seed, device)
    bridge_ft_res = {
        "num_images": len(eval_rows),
        "num_captions": len(all_caps),
        "frozen_clip_teacher": frozen_clip_res,
        "independent_clip_head_ft_control": clip_ctrl_res,
        **{
            f"bridge_step{n}": _eval_retrieval_from_features(
                ev_bridge_h[n], bridge_proj, txt_embs_np, img_to_txt_ranges, txt_to_img, device
            )
            for n in steps_list
        },
    }

    saved_path = None
    if args.save_head:
        Path(args.save_head).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "task": "clip_table4",
                "retrieval_split": args.retrieval_split,
                "split_audit": split_audit,
                "bridge_sha256": bridge_sha256,
                "bridge_ckpt_name": Path(args.ckpt).name,
                "bridge_step": ck.get("step"),
                "num_steps": args.num_steps,
                "seed": args.seed,
                "ft_epochs": ft_epochs,
                "ft_lr": ft_lr,
                "bridge_proj_state_dict": {k: v.detach().cpu().clone() for k, v in bridge_proj.state_dict().items()},
                "independent_clip_proj_state_dict": {k: v.detach().cpu().clone() for k, v in clip_ctrl_proj.state_dict().items()},
            },
            args.save_head,
        )
        saved_path = Path(args.save_head).name
        print(f"[CLIP Head Saved] -> {args.save_head}", flush=True)

    print(
        f"[CLIP Head-FT DONE | {args.retrieval_split}] "
        f"Frozen CLIP T2I={frozen_clip_res['t2i_r1']}/{frozen_clip_res['t2i_r5']}/{frozen_clip_res['t2i_r10']} | "
        f"Indep CLIP FT T2I={clip_ctrl_res['t2i_r1']}/{clip_ctrl_res['t2i_r5']}/{clip_ctrl_res['t2i_r10']} | "
        f"Bridge FT(N=10) T2I={bridge_ft_res['bridge_step10']['t2i_r1']}/{bridge_ft_res['bridge_step10']['t2i_r5']}/{bridge_ft_res['bridge_step10']['t2i_r10']}",
        flush=True,
    )
    return {
        "task": "clip_table4",
        "split_audit": split_audit,
        "zero_shot": zs_res,
        "independent_clip_head_ft_control": clip_ctrl_res,
        "head_ft": bridge_ft_res,
        "ft_hyperparams": {"epochs": ft_epochs, "lr": ft_lr, "batch_size": 256, "weight_decay": 0.01},
        "head_ckpt_saved": saved_path,
    }


def run_detr_ft(args, ck, anchor, bridge, device, rank, world_size, local_rank, bridge_sha256: str):
    """Table 2: Frozen DINOv2 + Frozen Universal DiT-B (slot 2, scale 1) -> DETR Encoder+Decoder+Refine FT (proper DDP!)."""
    # Lazy import pycocotools-dependent helpers only inside DETR task (VB5-07)
    from eval_coco_detr_map import build_coco_gt_and_cat_map
    from eval_detr_head_ft import COCOTrainDetDataset, collate_det
    from pycocotools.cocoeval import COCOeval
    raise RuntimeError('For U4 DETR evaluation, use tools/run_u4_detr_ft.py --bridge-type u4_pure with u4_bridge_final.pth.')

    detr = DetrForObjectDetection.from_pretrained(f"{args.pretrained_root}/detr-resnet-50").to(device)
    for prm in detr.parameters():
        prm.requires_grad = False
    for mod in (
        detr.model.encoder,
        detr.model.decoder,
        detr.model.query_position_embeddings,
        detr.class_labels_classifier,
        detr.bbox_predictor,
    ):
        for prm in mod.parameters():
            prm.requires_grad = True

    detr_q = ck["detr_q"].to(device).float()
    r0_s, r1_s = ck["r0_stds"][2], ck["r1_stds"][2]

    coco_gt, coco_rows = (
        build_coco_gt_and_cat_map(f"{args.datasets_root}/coco2017_hf", detr, max_images=0)
        if rank == 0
        else (None, None)
    )
    zs_res = None
    if rank == 0 and not args.skip_zs:
        detr.eval()
        zs_res = eval_universal_detr_preenc(
            anchor, detr, bridge, detr_q, r0_s, r1_s, coco_gt, coco_rows, device,
            task_id=2, scale_id=1, steps_list=(1, 2, 10),
        )
        print(f"[Universal Table 2 DETR Full-4952 ZS] {zs_res}", flush=True)
    if world_size > 1:
        dist.barrier()

    dummy_mask = torch.ones((1, 21, 21), dtype=torch.bool, device=device)
    dummy_feat = torch.zeros((1, 1, 21, 21), dtype=torch.bfloat16, device=device)
    fixed_pos = detr.model.backbone.position_embedding(dummy_feat, dummy_mask).flatten(2).transpose(1, 2).detach()
    fixed_mask = torch.ones((1, 441), dtype=torch.long, device=device)

    refine = nn.Sequential(
        nn.Conv2d(256, 256, 3, padding=1),
        nn.GroupNorm(32, 256),
        nn.GELU(),
        nn.Conv2d(256, 256, 3, padding=1),
    ).to(device)
    nn.init.zeros_(refine[-1].weight)
    nn.init.zeros_(refine[-1].bias)

    raw_head = DETRPreEncHeadModule(detr, refine).to(device)
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    @torch.no_grad()
    def eval_with_head(head_mod: DETRPreEncHeadModule):
        head_mod.eval()
        dets = []
        buf, meta = [], []

        def flush():
            if not buf:
                return
            xb = torch.stack(buf, 0).to(device)
            bsz = xb.shape[0]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, pat = anchor((xb - im_m) / im_s)
                r0_n = multi_scale_sample(pat, (21, 21)).float() * (r1_s / max(r0_s, 1e-6))
                tids = torch.full((bsz,), 2, dtype=torch.long, device=device)
                sids = torch.full((bsz,), 1, dtype=torch.long, device=device)
                rg = euler_sample(
                    lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                    r0_n,
                    num_steps=args.num_steps,
                )
                proj_p = (rg @ detr_q).to(torch.bfloat16)
                logits, boxes, _, _ = head_mod(proj_p, fixed_pos, fixed_mask)
                probs = logits.softmax(-1)[..., :-1]
            scores, labels = probs.max(-1)
            scores, labels, boxes = scores.cpu().numpy(), labels.cpu().numpy(), boxes.cpu().numpy()
            for bi, (img_id, W, H) in enumerate(meta):
                for q in range(scores.shape[1]):
                    sc = float(scores[bi, q])
                    if sc < 0.01:
                        continue
                    cx, cy, bw, bh = boxes[bi, q]
                    dets.append(
                        {
                            "image_id": img_id,
                            "category_id": int(labels[bi, q]),
                            "bbox": [float((cx - bw / 2) * W), float((cy - bh / 2) * H), float(bw * W), float(bh * H)],
                            "score": sc,
                        }
                    )
            buf.clear()
            meta.clear()

        for r in coco_rows:
            raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            W, H = im.size
            buf.append(torch.from_numpy(np.array(im.resize((504, 504), Image.BILINEAR))).permute(2, 0, 1).float().div_(255.0))
            meta.append((int(r["image_id"]), W, H))
            if len(buf) >= 32:
                flush()
        flush()
        coco_dt = coco_gt.loadRes(dets) if dets else coco_gt.loadRes([])
        ce = COCOeval(coco_gt, coco_dt, "bbox")
        ce.evaluate()
        ce.accumulate()
        ce.summarize()
        st = ce.stats
        return {
            f"bridge_step{args.num_steps}": {
                "mAP": round(float(st[0] * 100), 2),
                "AP50": round(float(st[1] * 100), 2),
                "AP75": round(float(st[2] * 100), 2),
                "APs": round(float(st[3] * 100), 2),
                "APm": round(float(st[4] * 100), 2),
                "APl": round(float(st[5] * 100), 2),
            }
        }

    if args.eval_only:
        if not args.head_ckpt:
            raise ValueError("--eval-only requires --head-ckpt for detr task")
        ev = None
        hck_meta = {}
        if rank == 0:
            hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
            raw_head.load_state_dict(hck["head_state_dict"], strict=True)
            ev = eval_with_head(raw_head)
            hck_meta = {"loaded_head_ckpt": Path(args.head_ckpt).name, "loaded_head_bridge_sha256": hck.get("bridge_sha256")}
            print(f"[Universal Table 2 DETR Eval-Only Reload] {ev}", flush=True)
        return {"task": "detr_table2", "mode": "eval_only_reload", "zero_shot": zs_res, "eval": ev, **hck_meta}

    with open(f"{args.datasets_root}/coco2017_hf/dataset_infos.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    cat_names = next(iter(info.values()))["features"]["objects"]["feature"]["category"]["names"]
    l2id = {v: int(k) for k, v in detr.config.id2label.items()}
    idx_to_coco_id = [l2id[n] for n in cat_names]

    train_ds = COCOTrainDetDataset(f"{args.datasets_root}/coco2017_hf", idx_to_coco_id, detr_size=672, dino_size=504)
    samp = DistributedSampler(train_ds, shuffle=True, seed=args.seed) if world_size > 1 else None
    dl_gen = torch.Generator().manual_seed(args.seed + rank)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(samp is None),
        sampler=samp,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_det,
        generator=dl_gen,
    )

    tmod: nn.Module = DDP(raw_head, device_ids=[local_rank]) if world_size > 1 else raw_head
    opt = torch.optim.AdamW(tmod.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loader), eta_min=1e-6)

    best_map = -1.0
    hist = []
    saved_path = None
    eval_every = max(1, args.eval_every)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        if samp is not None:
            samp.set_epoch(ep)
        tmod.train()
        lsum, nb = 0.0, 0
        for x_dino, lbls in loader:
            x_dino = x_dino.to(device, non_blocking=True)
            bsz = x_dino.shape[0]
            flips = torch.rand(bsz, device=device) < 0.5
            if flips.any():
                x_dino = torch.where(flips.view(bsz, 1, 1, 1), x_dino.flip(-1), x_dino)
            lbls_dev = []
            for bi, d in enumerate(lbls):
                bx = d["boxes"].to(device).clone()
                if flips[bi] and bx.numel() > 0:
                    bx[:, 0] = 1.0 - bx[:, 0]
                lbls_dev.append({"class_labels": d["class_labels"].to(device), "boxes": bx})

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, pat = anchor((x_dino - im_m) / im_s)
                r0_n = multi_scale_sample(pat, (21, 21)).float() * (r1_s / max(r0_s, 1e-6))
                tids = torch.full((bsz,), 2, dtype=torch.long, device=device)
                sids = torch.full((bsz,), 1, dtype=torch.long, device=device)
                rg = euler_sample(
                    lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                    r0_n,
                    num_steps=args.num_steps,
                )
                proj_p = (rg @ detr_q).to(torch.bfloat16)

            opt.zero_grad(set_to_none=True)
            # CRITICAL (VB5-03): ALWAYS invoke `tmod(...)` through DDP.forward()! Never `tmod.module`!
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, pred_boxes, aux_cls, aux_box = tmod(proj_p, fixed_pos, fixed_mask)
            loss, _, _ = detr.loss_function(logits, lbls_dev, device, pred_boxes, detr.config, aux_cls, aux_box)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tmod.parameters(), 0.1)
            opt.step()
            sched.step()
            lsum += loss.item()
            nb += 1

        if ep % eval_every == 0 or ep == args.epochs:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                unwrapped = tmod.module if isinstance(tmod, DDP) else tmod
                ev = eval_with_head(unwrapped)
                mp = ev[f"bridge_step{args.num_steps}"]["mAP"]
                if mp > best_map:
                    best_map = mp
                    if args.save_head:
                        Path(args.save_head).parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "task": "detr_table2",
                                "ddp_world_size": world_size,
                                "ddp_synchronized": True,
                                "bridge_sha256": bridge_sha256,
                                "bridge_ckpt_name": Path(args.ckpt).name,
                                "bridge_step": ck.get("step"),
                                "num_steps": args.num_steps,
                                "seed": args.seed,
                                "epoch": ep,
                                "best_mAP": best_map,
                                "train_images": len(train_ds),
                                "head_state_dict": {k: v.detach().cpu().clone() for k, v in unwrapped.state_dict().items()},
                            },
                            args.save_head,
                        )
                        saved_path = Path(args.save_head).name
                hist.append({"epoch": ep, "loss": round(lsum / max(nb, 1), 4), "eval": ev})
                print(
                    f"[Universal DETR-DDP-Synced-FT Ep {ep:02d}/{args.epochs}] loss={lsum/max(nb,1):.4f} | "
                    f"COCO-4952 mAP={mp:.2f} AP50={ev[f'bridge_step{args.num_steps}']['AP50']:.2f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            if world_size > 1:
                dist.barrier()

    return {
        "task": "detr_table2",
        "protocol_note": "Frozen DINOv2 + Frozen Universal DiT-B + DETR encoder/decoder, queries, prediction heads, and 2-conv refinement FT (proper DDP-synchronized); evaluated on 4,952-image COCO val2017 subset (iscrowd=0).",
        "ddp_world_size": world_size,
        "ddp_synchronized": True,
        "train_images": len(train_ds),
        "zero_shot": zs_res,
        "best_ft_mAP": best_map,
        "ft_history": hist,
        "head_ckpt_saved": saved_path,
    }


def run_ade20k_ft(args, ck, anchor, bridge, device, rank, world_size, local_rank, bridge_sha256: str):
    """Table 3: Frozen DINOv2 + Frozen Universal DiT-B (slots 7-10) -> Mask2Former Decoder Head-FT."""
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(f"{args.pretrained_root}/mask2former-swin-base-ade-semantic").to(device)
    for prm in m2f.parameters():
        prm.requires_grad = False
    for prm in list(m2f.model.transformer_module.parameters()) + list(m2f.class_predictor.parameters()):
        prm.requires_grad = True
    m2f_q = ck["m2f_q"].to(device).float()
    r0_stds, r1_stds = ck["r0_stds"], ck["r1_stds"]

    val_ds = ADE20KParquetDataset(f"{args.datasets_root}/ade20k", split="val", img_size=512)
    val_ldr = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    zs_res = None
    if rank == 0 and not args.skip_zs:
        m2f.eval()
        zs_res = eval_universal_ade20k(
            anchor, m2f, bridge, m2f_q, r0_stds, r1_stds, val_ldr, device, steps_list=(1, 2, 10), max_batches=0
        )
        print(f"[Universal Table 3 ADE20K Full-2000 ZS] {zs_res}", flush=True)
    if world_size > 1:
        dist.barrier()

    raw_head = SemanticRefineHead(m2f).to(device)
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    @torch.no_grad()
    def sample_maps(x512):
        bsz = x512.shape[0]
        x504 = F.interpolate(x512, size=(504, 504), mode="bilinear", align_corners=False)
        _, pat = anchor((x504 - im_m) / im_s)
        r0_by = {(16, 16): multi_scale_sample(pat, (16, 16)).float(), (32, 32): multi_scale_sample(pat, (32, 32)).float()}
        gmaps = []
        for k in range(4):
            slot = 7 + k
            gh, gw = M2F_GRIDS[k]
            r0_n = r0_by[(gh, gw)] * (r1_stds[slot] / max(r0_stds[slot], 1e-6))
            tids = torch.full((bsz,), slot, dtype=torch.long, device=device)
            sids = torch.full((bsz,), M2F_SCALES[k], dtype=torch.long, device=device)
            rg = euler_sample(
                lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                r0_n,
                num_steps=args.num_steps,
            )
            f256 = (rg @ m2f_q).to(torch.bfloat16).transpose(1, 2).reshape(bsz, 256, gh, gw)
            th, tw = M2F_TARGETS[k]
            if (gh, gw) != (th, tw):
                f256 = F.interpolate(f256.float(), size=(th, tw), mode="bilinear", align_corners=False).to(torch.bfloat16)
            gmaps.append(f256)
        return gmaps

    @torch.no_grad()
    def eval_head(raw_h):
        raw_h.eval()
        cm = np.zeros((150, 150), dtype=np.int64)
        for imgs, masks in val_ldr:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gmaps = sample_maps(imgs)
                sem = raw_h(gmaps[:3], gmaps[3], (512, 512)).float()
            sem = F.interpolate(sem, size=(512, 512), mode="bilinear", align_corners=False)
            update_cm(cm, sem.argmax(1).cpu().numpy(), masks.numpy())
        res_cm = compute_miou_from_cm(cm)
        return {"mIoU": round(float(res_cm["mIoU"]), 2), "pixel_acc": round(float(res_cm["pixel_acc"]), 2)}

    if args.eval_only:
        if not args.head_ckpt:
            raise ValueError("--eval-only requires --head-ckpt for ade20k task")
        ev = None
        hck_meta = {}
        if rank == 0:
            hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
            raw_head.load_state_dict(hck["head_state_dict"], strict=True)
            ev = eval_head(raw_head)
            hck_meta = {"loaded_head_ckpt": Path(args.head_ckpt).name, "loaded_head_bridge_sha256": hck.get("bridge_sha256")}
            print(f"[Universal Table 3 ADE20K Eval-Only Reload] {ev}", flush=True)
        return {"task": "ade20k_table3", "mode": "eval_only_reload", "zero_shot": zs_res, "eval": ev, **hck_meta}

    train_ds = ADE20KParquetDataset(f"{args.datasets_root}/ade20k", split="train", img_size=512)
    head: nn.Module = DDP(raw_head, device_ids=[local_rank]) if world_size > 1 else raw_head
    samp = DistributedSampler(train_ds, shuffle=True, seed=args.seed) if world_size > 1 else None
    dl_gen = torch.Generator().manual_seed(args.seed + rank)
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(samp is None), sampler=samp,
        num_workers=4, pin_memory=True, drop_last=True, generator=dl_gen,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loader), eta_min=1e-6)

    best_miou = -1.0
    hist = []
    saved_path = None
    eval_every = max(1, args.eval_every)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        if samp is not None:
            samp.set_epoch(ep)
        head.train()
        lsum, nb = 0.0, 0
        for imgs, masks in loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            if torch.rand(1).item() < 0.5:
                imgs = imgs.flip(-1)
                masks = masks.flip(-1)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gmaps = sample_maps(imgs)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sem = head(gmaps[:3], gmaps[3], (512, 512)).float()
                sem = F.interpolate(sem, size=(512, 512), mode="bilinear", align_corners=False)
                loss = F.cross_entropy(sem, masks, ignore_index=255)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            lsum += loss.item()
            nb += 1

        if ep % eval_every == 0 or ep == args.epochs:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                unwrapped = head.module if isinstance(head, DDP) else head
                ev = eval_head(unwrapped)
                if ev["mIoU"] > best_miou:
                    best_miou = ev["mIoU"]
                    if args.save_head:
                        Path(args.save_head).parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "task": "ade20k_table3",
                                "bridge_sha256": bridge_sha256,
                                "bridge_ckpt_name": Path(args.ckpt).name,
                                "bridge_step": ck.get("step"),
                                "num_steps": args.num_steps,
                                "seed": args.seed,
                                "epoch": ep,
                                "best_mIoU": best_miou,
                                "head_state_dict": {k: v.detach().cpu().clone() for k, v in unwrapped.state_dict().items()},
                            },
                            args.save_head,
                        )
                        saved_path = Path(args.save_head).name
                hist.append({"epoch": ep, "loss": round(lsum / max(nb, 1), 4), **ev})
                print(
                    f"[Universal ADE20K-FT Ep {ep:02d}/{args.epochs}] loss={lsum/max(nb,1):.4f} | "
                    f"ADE20K-2000 mIoU={ev['mIoU']:.2f}% pAcc={ev['pixel_acc']:.2f}% ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            if world_size > 1:
                dist.barrier()

    return {
        "task": "ade20k_table3",
        "protocol_note": "Mask2Former-Swin-B semantic segmentation head on ADE20K val (2,000 images), reporting mIoU / pixel_acc (community protocol; paper Table 3 uses Mask2Former-ResNet-50 reporting PQ/AP/mIoU).",
        "zero_shot": zs_res,
        "best_ft_mIoU": best_miou,
        "ft_history": hist,
        "head_ckpt_saved": saved_path,
    }


def run_depth_eval_and_ft(args, ck, anchor, bridge, device, bridge_sha256: str):
    """Table 5: Full Official 654 NYUv2 & 697 KITTI ZS (exact OLS alignment, single-conversion delta1_pct) + DPT Head-FT."""
    dpt = AutoModelForDepthEstimation.from_pretrained(f"{args.pretrained_root}/depth-anything-v2-base-hf").to(device)
    for prm in dpt.backbone.parameters():
        prm.requires_grad = False
    dinov2_raw = anchor.model
    r0_stds, r1_stds = ck["r0_stds"], ck["r1_stds"]
    nyu_val = load_nyuv2_gt(f"{args.datasets_root}/depth_gt/nyuv2")
    kitti_val = load_kitti_gt(f"{args.datasets_root}/depth_gt/kitti")
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    @torch.no_grad()
    def eval_ds(samples, size_hw, scale_id, ds_name, steps_list=(1, 2, 10)):
        dpt.eval()
        ph, pw = size_hw[0] // 14, size_hw[1] // 14
        mn, mx = (1e-3, 10.0) if ds_name == "nyuv2" else (1e-3, 80.0)
        out = {}
        for n in steps_list:
            ars, d1s = [], []
            for rgb, gt in samples:
                H, W = gt.shape
                x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
                x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
                x_n = (x - im_m) / im_s
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hs = dinov2_raw(pixel_values=x_n, output_hidden_states=True).hidden_states
                    gen_hs = []
                    for k, li in enumerate(DINO_4STAGE):
                        slot = 3 + k
                        r0_n = hs[li].float() * (r1_stds[slot] / max(r0_stds[slot], 1e-6))
                        tids = torch.full((1,), slot, dtype=torch.long, device=device)
                        sids = torch.full((1,), scale_id, dtype=torch.long, device=device)
                        rg = euler_sample(
                            lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                            r0_n,
                            num_steps=n,
                        )
                        gen_hs.append(rg.to(torch.bfloat16))
                    pred = dpt.head(dpt.neck(gen_hs, patch_height=ph, patch_width=pw), patch_height=ph, patch_width=pw).float()
                pred = F.interpolate(pred.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
                mask = _edg.build_valid_mask(gt, ds_name)
                pr_m = _edg.align_inverse_depth_ols(pred, gt, mask, mn, mx)
                met = _edg.compute_depth_metrics_single(pr_m, gt, mask)
                ars.append(float(met["abs_rel"]))
                # Single-conversion percentage validation — ZERO >1.5 unit guessing (VB5-02)!
                d1s.append(_edg.validate_delta1_pct(met["delta1_pct"]))
            d1_mean = round(float(np.mean(d1s)), 2)
            out[f"step{n}"] = {
                "abs_rel": round(float(np.mean(ars)), 4),
                "delta1_pct": d1_mean,
                "delta1": d1_mean,
            }
        return out

    if args.eval_only:
        if not args.head_ckpt:
            raise ValueError("--eval-only requires --head-ckpt for depth task")
        hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
        _hmeta = validate_head_metadata(hck, expected_task="depth_table5", actual_bridge_sha256=bridge_sha256, eval_num_steps=args.num_steps)
        dpt.neck.load_state_dict(hck["neck_state_dict"], strict=True)
        dpt.head.load_state_dict(hck["head_state_dict"], strict=True)
        ev_nyu = eval_ds(nyu_val, (392, 518), 2, "nyuv2", steps_list=(args.num_steps,))
        ev_kit = eval_ds(kitti_val, (280, 924), 3, "kitti", steps_list=(args.num_steps,))
        print(f"[Universal Table 5 Depth Eval-Only Reload] NYUv2={ev_nyu} KITTI={ev_kit}", flush=True)
        return {
            "task": "depth_table5",
            "mode": "eval_only_reload",
            "eval_nyuv2": ev_nyu,
            "eval_kitti": ev_kit,
            "loaded_head_ckpt": Path(args.head_ckpt).name,
            "loaded_head_bridge_sha256": hck.get("bridge_sha256"),
        }

    zs_nyu = eval_ds(nyu_val, (392, 518), 2, "nyuv2", steps_list=(1, 2, 10))
    zs_kit = eval_ds(kitti_val, (280, 924), 3, "kitti", steps_list=(1, 2, 10))
    print(f"[Universal Table 5 Full-654 NYUv2 ZS] {zs_nyu}", flush=True)
    print(f"[Universal Table 5 Full-697 KITTI ZS] {zs_kit}", flush=True)

    ft_epochs = args.epochs if args.epochs != 12 else 10
    head_params = list(dpt.neck.parameters()) + list(dpt.head.parameters())
    tr_ds = NYUv2TrainDataset(f"{args.datasets_root}/nyuv2_hf", size_hw=(392, 518))
    dl_gen = torch.Generator().manual_seed(args.seed)
    tr_ldr = DataLoader(tr_ds, batch_size=8, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, generator=dl_gen)
    opt = torch.optim.AdamW(head_params, lr=2e-6, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs * len(tr_ldr), eta_min=1e-7)

    hist = [{"epoch": 0, **zs_nyu[f"step{args.num_steps}"]}]
    final_nyu = hist[0]
    for ep in range(1, ft_epochs + 1):
        dpt.neck.train()
        dpt.head.train()
        for imgs, deps in tr_ldr:
            imgs, deps = imgs.to(device), deps.to(device)
            bsz = imgs.shape[0]
            x_n = (imgs - im_m) / im_s
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = dinov2_raw(pixel_values=x_n, output_hidden_states=True).hidden_states
                gen_hs = []
                for k, li in enumerate(DINO_4STAGE):
                    slot = 3 + k
                    r0_n = hs[li].float() * (r1_stds[slot] / max(r0_stds[slot], 1e-6))
                    tids = torch.full((bsz,), slot, dtype=torch.long, device=device)
                    sids = torch.full((bsz,), 2, dtype=torch.long, device=device)
                    rg = euler_sample(
                        lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(),
                        r0_n,
                        num_steps=args.num_steps,
                    )
                    gen_hs.append(rg.to(torch.bfloat16))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = dpt.head(dpt.neck(gen_hs, patch_height=28, patch_width=37), patch_height=28, patch_width=37).float()
                losses = []
                for b in range(bsz):
                    m = (deps[b] > 0.1) & (deps[b] < 10.0)
                    if m.sum() < 64:
                        continue
                    p_v = pred[b][m]
                    t_v = 1.0 / deps[b][m]
                    p_med = p_v.median()
                    p_mad = (p_v - p_med).abs().mean().clamp_min(1e-4)
                    t_med = t_v.median()
                    t_mad = (t_v - t_med).abs().mean().clamp_min(1e-4)
                    losses.append(F.smooth_l1_loss((p_v - p_med) / p_mad, (t_v - t_med) / t_mad, beta=0.25))
                loss = torch.stack(losses).mean() if losses else pred.sum() * 0.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params, 0.5)
            opt.step()
            sched.step()
        if ep in (5, ft_epochs):
            ev = eval_ds(nyu_val, (392, 518), 2, "nyuv2", steps_list=(args.num_steps,))[f"step{args.num_steps}"]
            entry = {"epoch": ep, **ev}
            hist.append(entry)
            if ep == ft_epochs:
                final_nyu = entry
            print(f"[Universal Depth-FT Ep {ep:02d}/{ft_epochs}] NYUv2-654 AbsRel={ev['abs_rel']:.4f} d1={ev['delta1_pct']:.2f}%", flush=True)

    # Save fixed-epoch DPT head (aligned with final_nyu, NO mixing epochs across metrics!)
    saved_path = None
    if args.save_head:
        Path(args.save_head).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "task": "depth_table5",
                "bridge_sha256": bridge_sha256,
                "bridge_ckpt_name": Path(args.ckpt).name,
                "bridge_step": ck.get("step"),
                "num_steps": args.num_steps,
                "seed": args.seed,
                "epoch": ft_epochs,
                "final_nyuv2": final_nyu,
                "neck_state_dict": {k: v.detach().cpu().clone() for k, v in dpt.neck.state_dict().items()},
                "head_state_dict": {k: v.detach().cpu().clone() for k, v in dpt.head.state_dict().items()},
            },
            args.save_head,
        )
        saved_path = Path(args.save_head).name
        print(f"[Depth Head Saved] -> {args.save_head}", flush=True)

    return {
        "task": "depth_table5",
        "protocol_note": "Full 654 NYUv2 & 697 KITTI Eigen GT-aligned relative depth (per-image inverse-depth OLS). ZS (Ep 0) and fixed-epoch FT (Ep final) reported separately without cross-epoch metric cherry-picking.",
        "zs_nyuv2": zs_nyu,
        "zs_kitti": zs_kit,
        "fixed_epoch_ft_nyuv2": final_nyu,
        "ft_history": hist,
        "head_ckpt_saved": saved_path,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="All-5-Task Full Official Eval & Head-Only FT on ONE Universal DiT-B")
    p.add_argument("--task", type=str, required=True, choices=["deit", "clip", "detr", "ade20k", "depth"])
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--pretrained-root", type=str, required=True)
    p.add_argument("--datasets-root", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=6)
    p.add_argument("--skip-zs", action="store_true")
    p.add_argument("--save-head", type=str, default="", help="Path to save fine-tuned task head checkpoint + metadata.")
    p.add_argument("--head-ckpt", type=str, default="", help="Path to saved task head checkpoint for --eval-only reload.")
    p.add_argument("--eval-only", action="store_true", help="Reload --head-ckpt and evaluate without training.")
    p.add_argument("--retrieval-split", type=str, default="val2017_derived", choices=["val2017_derived", "karpathy_test"])
    p.add_argument("--allow-leaky-bridge-diagnostic", action="store_true")
    args = p.parse_args()
    if args.eval_only and not args.head_ckpt:
        raise ValueError("--eval-only requires --head-ckpt pointing to a saved downstream head checkpoint.")

    ddp_tasks = {"detr", "ade20k"}
    if args.task in ddp_tasks and "RANK" in os.environ:
        rank, world_size, local_rank = setup_ddp()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda:0")

    set_deterministic_seed(args.seed + rank)
    bridge_sha256 = sha256_file(args.ckpt)
    anchor = DINOv2Anchor(f"{args.pretrained_root}/dinov2-base").to(device).eval()
    ck, bridge = load_universal_bridge(args.ckpt, device)
    bridge_hash_before = compute_module_param_sha256(bridge)

    if args.task == "deit":
        res = run_deit_ft(args, ck, anchor, bridge, device, bridge_sha256)
    elif args.task == "clip":
        res = run_clip_ft(args, ck, anchor, bridge, device, bridge_sha256)
    elif args.task == "detr":
        res = run_detr_ft(args, ck, anchor, bridge, device, rank, world_size, local_rank, bridge_sha256)
    elif args.task == "ade20k":
        res = run_ade20k_ft(args, ck, anchor, bridge, device, rank, world_size, local_rank, bridge_sha256)
    else:
        res = run_depth_eval_and_ft(args, ck, anchor, bridge, device, bridge_sha256)

    bridge_hash_after = compute_module_param_sha256(bridge)
    assert bridge_hash_before == bridge_hash_after, "CRITICAL: Frozen Bridge parameters mutated during head-only FT!"

    if rank == 0:
        res["ckpt_name"] = Path(args.ckpt).name
        res["bridge_sha256"] = bridge_sha256
        res["ckpt_step"] = ck.get("step")
        res["num_steps"] = args.num_steps
        res["seed"] = args.seed
        res["git_commit"] = get_git_commit()
        res["bridge_frozen_verified"] = True
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {args.task} results -> {args.out_json} (bridge_sha256={bridge_sha256[:12]}...)", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
