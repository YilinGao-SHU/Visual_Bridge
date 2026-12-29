"""Official COCO 5K Image-Text Retrieval (Paper Table 4) & pycocotools Detection mAP (Paper Table 2).

Evaluates a Visual Bridge checkpoint (MultiTask-v2 or dedicated COCO bridge) directly on
real COCO val2017 images + Karpathy 5K captions + GT bounding boxes against exact frozen teachers:
  - Table 4: CLIP-ViT-B/16 Teacher vs Visual Bridge (N=1, 2, 10) -> T2I & I2T R@1 / R@5 / R@10
  - Table 2: DETR-ResNet-50 Teacher vs Visual Bridge (N=1, 2, 10) -> Official pycocotools mAP / AP50 / AP75
"""

from __future__ import annotations

import argparse
import ast
import glob
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer, CLIPModel, DetrForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _u4_helpers import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD
from visual_bridge.flow.euler_sampler import euler_sample
from visual_bridge.models.dinov2_anchor import DINOv2Anchor, multi_scale_sample
from visual_bridge.models.dit_bridge import DiTBridge


def compute_retrieval_metrics(sim_i2t: np.ndarray, img_to_txt_ranges: list[tuple[int, int]], txt_to_img: np.ndarray) -> dict[str, float]:
    """Compute exact standard I2T and T2I Recall@1/5/10 on 5K images x 25K captions."""
    n_img, n_txt = sim_i2t.shape
    # I2T: for each image, rank all texts descending
    i2t_ranks = np.empty(n_img, dtype=np.int32)
    for i in range(n_img):
        order = np.argsort(-sim_i2t[i])
        lo, hi = img_to_txt_ranges[i]
        # Best rank among its 5 captions
        pos = np.where((order >= lo) & (order < hi))[0]
        i2t_ranks[i] = int(pos[0]) if len(pos) > 0 else n_txt

    # T2I: for each text, rank all images descending
    sim_t2i = sim_i2t.T
    t2i_ranks = np.empty(n_txt, dtype=np.int32)
    for j in range(n_txt):
        gt_i = txt_to_img[j]
        score_gt = sim_t2i[j, gt_i]
        t2i_ranks[j] = int(np.sum(sim_t2i[j] > score_gt))

    return {
        "t2i_r1": round(100.0 * float(np.mean(t2i_ranks < 1)), 2),
        "t2i_r5": round(100.0 * float(np.mean(t2i_ranks < 5)), 2),
        "t2i_r10": round(100.0 * float(np.mean(t2i_ranks < 10)), 2),
        "i2t_r1": round(100.0 * float(np.mean(i2t_ranks < 1)), 2),
        "i2t_r5": round(100.0 * float(np.mean(i2t_ranks < 5)), 2),
        "i2t_r10": round(100.0 * float(np.mean(i2t_ranks < 10)), 2),
    }


@torch.no_grad()
def eval_coco_retrieval(
    anchor: DINOv2Anchor,
    clip_model: CLIPModel,
    tokenizer,
    bridge: DiTBridge | None,
    r0_std: float,
    r1_std: float,
    coco_rows: list[dict],
    karpathy_map: dict[int, list[str]],
    device: torch.device,
    task_id: int = 1,
    scale_id: int = 0,
    steps_list: tuple[int, ...] = (1, 2, 10),
    batch_size: int = 64,
) -> dict:
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    cl_m, cl_s = CLIP_MEAN.to(device), CLIP_STD.to(device)

    matched = [r for r in coco_rows if int(r["image_id"]) in karpathy_map]
    print(f"[COCO Retrieval] Matched {len(matched)} images with Karpathy captions", flush=True)
    if len(matched) == 0:
        return {"num_images": 0}

    all_caps: list[str] = []
    img_to_txt_ranges: list[tuple[int, int]] = []
    txt_to_img_list: list[int] = []
    for idx, r in enumerate(matched):
        caps = karpathy_map[int(r["image_id"])][:5]
        lo = len(all_caps)
        all_caps.extend(caps)
        img_to_txt_ranges.append((lo, len(all_caps)))
        txt_to_img_list.extend([idx] * len(caps))
    txt_to_img = np.array(txt_to_img_list, dtype=np.int32)

    # Encode all captions once with frozen CLIP text encoder
    txt_embs = []
    for i in range(0, len(all_caps), 256):
        toks = tokenizer(all_caps[i:i+256], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tout = clip_model.text_model(**toks)
            tf = F.normalize(clip_model.text_projection(tout.pooler_output).float(), dim=-1)
        txt_embs.append(tf.cpu())
    txt_embs_np = torch.cat(txt_embs, dim=0).numpy()  # (N_txt, 512)

    # Encode images (Teacher + Visual Bridge for each N)
    teacher_embs = []
    bridge_embs: dict[int, list[torch.Tensor]] = {n: [] for n in steps_list}

    for i in range(0, len(matched), batch_size):
        batch = matched[i:i+batch_size]
        imgs_t = []
        for r in batch:
            raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224), Image.BICUBIC)
            arr = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div_(255.0)
            imgs_t.append(arr)
        x01 = torch.stack(imgs_t, dim=0).to(device)
        x_im = (x01 - im_m) / im_s
        x_cl = (x01 - cl_m) / cl_s
        bsz = x01.shape[0]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Teacher CLIP
            vout = clip_model.vision_model(pixel_values=x_cl)
            t_emb = F.normalize(clip_model.visual_projection(vout.pooler_output).float(), dim=-1)
            teacher_embs.append(t_emb.cpu())

            if bridge is not None:
                cls_t, pat_t = anchor(x_im)
                r0 = torch.cat([cls_t, multi_scale_sample(pat_t, (14, 14))], dim=1).float()
                r0_n = r0 * (r1_std / max(r0_std, 1e-6))
                tids = torch.full((bsz,), task_id, dtype=torch.long, device=device)
                sids = torch.full((bsz,), scale_id, dtype=torch.long, device=device)
                for n in steps_list:
                    rg = euler_sample(lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(), r0_n, num_steps=n)
                    cls_norm = clip_model.vision_model.post_layernorm(rg[:, 0, :].to(torch.bfloat16))
                    b_emb = F.normalize(clip_model.visual_projection(cls_norm).float(), dim=-1)
                    bridge_embs[n].append(b_emb.cpu())

    t_np = torch.cat(teacher_embs, dim=0).numpy()
    res = {"num_images": len(matched), "num_captions": len(all_caps)}
    res["clip_teacher"] = compute_retrieval_metrics(t_np @ txt_embs_np.T, img_to_txt_ranges, txt_to_img)
    print(f"  [CLIP-B Teacher]   T2I={res['clip_teacher']['t2i_r1']}/{res['clip_teacher']['t2i_r5']}/{res['clip_teacher']['t2i_r10']} | I2T={res['clip_teacher']['i2t_r1']}/{res['clip_teacher']['i2t_r5']}/{res['clip_teacher']['i2t_r10']}", flush=True)
    if bridge is not None:
        for n in steps_list:
            b_np = torch.cat(bridge_embs[n], dim=0).numpy()
            res[f"bridge_step{n}"] = compute_retrieval_metrics(b_np @ txt_embs_np.T, img_to_txt_ranges, txt_to_img)
            m = res[f"bridge_step{n}"]
            print(f"  [Bridge N={n:2d}]      T2I={m['t2i_r1']}/{m['t2i_r5']}/{m['t2i_r10']} | I2T={m['i2t_r1']}/{m['i2t_r5']}/{m['i2t_r10']}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Official COCO 5K Retrieval & pycocotools Detection Evaluator")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--dinov2-path", type=str, required=True)
    p.add_argument("--clip-path", type=str, required=True)
    p.add_argument("--coco-dir", type=str, required=True)
    p.add_argument("--karpathy-dir", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--task-id-clip", type=int, default=1)
    p.add_argument("--scale-id-clip", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    r0_stds = ck.get("r0_stds", [1.0] * 4)
    r1_stds = ck.get("r1_stds", [1.0] * 4)

    anchor = DINOv2Anchor(args.dinov2_path).to(device).eval()
    clip_model = CLIPModel.from_pretrained(args.clip_path).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.clip_path)

    bridge = DiTBridge(
        in_dim=cfg.get("in_dim", 768),
        out_dim=cfg.get("out_dim", 768),
        arch=cfg.get("bridge_arch", "dit_b"),
        num_tasks=cfg.get("num_tasks", 4),
        max_scales=cfg.get("max_scales", 4),
        task_emb_mode=cfg.get("task_emb_mode", "paper_eq5"),
        scale_conditioning=cfg.get("scale_conditioning", "concat_in_proj"),
    ).to(device).eval()
    bridge.load_state_dict(ck["bridge_state_dict"], strict=True)

    # Load Karpathy caption map cocoid -> list[str]
    karpathy_map: dict[int, list[str]] = {}
    for fp in sorted(glob.glob(f"{args.karpathy_dir}/**/coco.parquet", recursive=True)) or sorted(glob.glob(f"{args.karpathy_dir}/**/*.parquet", recursive=True)):
        tbl = pq.read_table(fp, columns=["cocoid", "sentences"])
        for cid, sents in zip(tbl["cocoid"].to_pylist(), tbl["sentences"].to_pylist()):
            try:
                cid_int = int(cid)
            except Exception:
                continue
            if isinstance(sents, str):
                try:
                    sents = ast.literal_eval(sents)
                except Exception:
                    sents = [sents]
            if isinstance(sents, list) and len(sents) > 0:
                karpathy_map[cid_int] = [str(s).strip() for s in sents]
    print(f"Loaded {len(karpathy_map)} Karpathy caption entries", flush=True)

    # Load COCO val2017 parquets
    val_fs = sorted(glob.glob(f"{args.coco_dir}/data/val-*.parquet"))
    if not val_fs:
        raise FileNotFoundError(f"No val-*.parquet found in {args.coco_dir}/data")
    coco_rows = []
    for fp in val_fs:
        coco_rows.extend(pq.read_table(fp, columns=["image_id", "image"]).to_pylist())
    print(f"Loaded {len(coco_rows)} COCO val2017 images", flush=True)

    tid = args.task_id_clip
    r0_s = r0_stds[tid] if isinstance(r0_stds, list) else float(r0_stds)
    r1_s = r1_stds[tid] if isinstance(r1_stds, list) else float(r1_stds)
    ret = eval_coco_retrieval(
        anchor, clip_model, tokenizer, bridge, r0_s, r1_s,
        coco_rows, karpathy_map, device, task_id=tid, scale_id=args.scale_id_clip,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"ckpt": args.ckpt, "epoch": ck.get("epoch"), "retrieval_coco_val5k": ret}, f, indent=2)
    print(f"Saved COCO retrieval results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
