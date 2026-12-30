#!/usr/bin/env python3
"""Full 4,952 COCO val2017 Zero-Shot + DDP enc3 Head-FT + strict --eval-only reload for UniversalBridgeV4 (U4)."""
from __future__ import annotations

import argparse
import copy
import glob
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel, DetrForObjectDetection
from transformers.loss.loss_for_object_detection import ForObjectDetectionLoss

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from _u4_helpers import (
    AugmentedCOCODetFTDS,
    COCODetFTDS,
    DETRFTHeadModule,
    IMAGENET_MEAN,
    IMAGENET_STD,
    collate_det,
    eval_coco_subset,
    get_datasets_root,
    get_out_root,
    get_pretrained_root,
    load_karpathy_split_ids,
    setup_ddp,
    sha256_file,
    update_ema,
    validate_head_metadata,
)
from eval_coco_detr_map import build_coco_gt_and_cat_map, decode_detr_outputs_to_coco
from hf_geom_losses import measure_hf_diagnostics
import train_universal_5task_v4_pure as V4P
from visual_bridge.flow.euler_sampler import euler_sample


def load_coco_val_rows(coco_dir: str) -> list[dict]:
    rows = []
    for fp in sorted(glob.glob(f"{coco_dir}/data/val-*.parquet")):
        rows.extend(pq.read_table(fp, columns=["image_id", "image", "width", "height"]).to_pylist())
    if not rows:
        raise FileNotFoundError(f"No COCO val-*.parquet files found under {coco_dir}/data")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="UniversalBridgeV4 (U4) COCO DETR enc3 Evaluation & Head-FT")
    p.add_argument("--exp-name", default="u4_detr")
    p.add_argument("--ckpt", required=True, help="Path to native U4 checkpoint (u4_bridge_final.pth)")
    p.add_argument("--bridge-type", choices=["u4_pure"], default="u4_pure")
    p.add_argument("--pretrained-root", type=str, default="")
    p.add_argument("--datasets-root", type=str, default="")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--out-json", type=str, default="", help="Optional explicit path for output metrics JSON.")
    p.add_argument("--ft-epochs", type=int, default=16)
    p.add_argument("--ft-batch-size", type=int, default=6)
    p.add_argument("--ft-n-steps", type=int, default=10)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--max-shards", type=int, default=40)
    p.add_argument("--augment", action="store_true", help="Enable scale-crop + flip + color-jitter FT augmentation")
    p.add_argument("--use-ema", action="store_true", help="Maintain EMA head weights during FT and evaluate/save EMA head")
    p.add_argument("--grad-clip", type=float, default=0.5)
    p.add_argument("--detr-size", type=int, default=0, help="Override DETR eval/FT size (0 = read from bridge ckpt config)")
    p.add_argument("--dino-size", type=int, default=0, help="Override DINOv2 size (0 = read from bridge ckpt config)")
    p.add_argument("--eval-teacher", action="store_true", help="Also evaluate native DETR-ResNet50 teacher at exact same resolution")
    p.add_argument("--skip-zs", action="store_true", help="Skip pre-FT full zero-shot eval")
    p.add_argument("--save-head", type=str, default="")
    p.add_argument("--head-ckpt", type=str, default="")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    if args.eval_only and not args.head_ckpt:
        raise ValueError(
            "--eval-only requires --head-ckpt pointing to a fine-tuned DETR head checkpoint. "
            "Refusing to silently evaluate an unfine-tuned head as FT."
        )

    pre_root = get_pretrained_root(args.pretrained_root)
    ds_root = get_datasets_root(args.datasets_root)
    dinov2_path = f"{pre_root}/dinov2-base"
    detr_path = f"{pre_root}/detr-resnet-50"
    coco_dir = f"{ds_root}/coco2017_hf"
    karpathy_dir = f"{ds_root}/coco_karpathy_hf"

    rank, world_size, local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(42 + rank)
    out_dir = Path(args.out_dir) if args.out_dir else (get_out_root() / args.exp_name)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    bridge_sha = sha256_file(args.ckpt)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "bridge_v4_state_dict" not in ck:
        raise ValueError(
            f"Native V4 checkpoint required (expected 'bridge_v4_state_dict'), got keys: {sorted(ck.keys())}."
        )
    cfg = ck.get("config", {})
    detr_sz = int(args.detr_size) if args.detr_size > 0 else int(cfg.get("detr_img_size", 800))
    dino_sz = int(args.dino_size) if args.dino_size > 0 else int(cfg.get("detr_dino_size", 700))
    use_ms = bool(cfg.get("use_multiscale_unshuffle", False))
    H = W = detr_sz // 32
    dino_hw = dino_sz // 14

    bridge = V4P.UniversalBridgeV4(detr_dino_hw=dino_hw, detr_hw=H, use_multiscale_unshuffle=use_ms).to(device)
    bridge.load_state_dict(ck["bridge_v4_state_dict"], strict=True)
    bridge.eval()
    for prm in bridge.parameters():
        prm.requires_grad = False
    detr_q = ck["detr_q"].to(device)
    r0_s, r1_s = float(ck["r0_stds"][2]), float(ck["r1_stds"][2])

    dinov2 = AutoModel.from_pretrained(dinov2_path).to(device).eval()
    detr = DetrForObjectDetection.from_pretrained(detr_path, use_pretrained_backbone=False).to(device).eval()
    for m in (dinov2, detr):
        for prm in m.parameters():
            prm.requires_grad = False
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    with torch.no_grad():
        dummy_mask = torch.ones((1, H, W), dtype=torch.bool, device=device)
        dummy_feat = torch.zeros((1, 1, H, W), dtype=torch.float32, device=device)
        fixed_pos = detr.model.backbone.position_embedding(dummy_feat, dummy_mask).flatten(2).transpose(1, 2).contiguous()
        fixed_mask = torch.ones((1, H * W), dtype=torch.long, device=device)

    @torch.no_grad()
    def sample_enc3(x_d: torch.Tensor, n_steps: int) -> torch.Tensor:
        B = x_d.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = dinov2(pixel_values=x_d, output_hidden_states=True).hidden_states
            hs4 = tuple(hs[li] for li in (3, 6, 9, 12))
            r0_tok = (
                0.25 * F.layer_norm(hs4[1][:, 1:, :], (768,))
                + 0.35 * F.layer_norm(hs4[2][:, 1:, :], (768,))
                + 0.40 * F.layer_norm(hs4[3][:, 1:, :], (768,))
            )
            r0_grid = F.interpolate(
                r0_tok.float().transpose(1, 2).reshape(B, 768, dino_hw, dino_hw),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            ).flatten(2).transpose(1, 2)
            r0_n = r0_grid * (r1_s / max(r0_s, 1e-6))
            c_hf = bridge.compute_ms2x_cond(hs4)
            tids = torch.full((B,), 2, dtype=torch.long, device=device)
            sids = torch.full((B,), 1, dtype=torch.long, device=device)
            rg = euler_sample(
                lambda rk, t: bridge.forward_vel(rk, t, tids, sids, grid_hw=(H, W), cond=c_hf).float(),
                r0_n,
                num_steps=n_steps,
            )
            return torch.matmul(rg.float(), detr_q.float())

    @torch.no_grad()
    def eval_teacher(val_rows, coco_gt):
        sub_ids = [int(r["image_id"]) for r in val_rows]
        preds = []
        for i in range(0, len(val_rows), 16):
            batch = val_rows[i : i + 16]
            img_ids = [int(r["image_id"]) for r in batch]
            orig_whs = [(int(r["width"]), int(r["height"])) for r in batch]
            xt_l = []
            for r in batch:
                raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                xt_l.append(torch.from_numpy(np.array(im.resize((detr_sz, detr_sz), Image.BILINEAR))).permute(2, 0, 1).float().div_(255.0))
            x_t = (torch.stack(xt_l).to(device) - im_m) / im_s
            bsz = x_t.shape[0]
            f_pos = fixed_pos.expand(bsz, -1, -1).to(torch.bfloat16)
            f_msk = fixed_mask.expand(bsz, -1)
            q_pos = detr.model.query_position_embeddings.weight.unsqueeze(0).expand(bsz, -1, -1).to(torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feats, _ = detr.model.backbone(x_t, torch.ones((bsz, detr_sz, detr_sz), dtype=torch.long, device=device))
                h = detr.model.input_projection(feats[-1][0]).flatten(2).transpose(1, 2)
                for li in range(6):
                    h = detr.model.encoder.layers[li](h, attention_mask=None, object_queries=f_pos)[0]
                dec = detr.model.decoder(
                    inputs_embeds=torch.zeros_like(q_pos),
                    encoder_hidden_states=h,
                    encoder_attention_mask=f_msk,
                    object_queries=f_pos,
                    query_position_embeddings=q_pos,
                ).last_hidden_state
                logits = detr.class_labels_classifier(dec).float()
                boxes = detr.bbox_predictor(dec).sigmoid().float()
            preds.extend(decode_detr_outputs_to_coco(logits, boxes, img_ids, orig_whs))
        return eval_coco_subset(coco_gt, sub_ids, preds)

    @torch.no_grad()
    def eval_coco(val_rows, coco_gt, head_mod, steps_list, compute_hf=False):
        sub_ids = [int(r["image_id"]) for r in val_rows]
        preds = {n: [] for n in steps_list}
        hf_list = []
        for i in range(0, len(val_rows), 16):
            batch = val_rows[i : i + 16]
            img_ids = [int(r["image_id"]) for r in batch]
            orig_whs = [(int(r["width"]), int(r["height"])) for r in batch]
            xd_l, xt_l = [], []
            need_hf = compute_hf and (i < 160)
            for r in batch:
                raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                xd_l.append(torch.from_numpy(np.array(im.resize((dino_sz, dino_sz), Image.BILINEAR))).permute(2, 0, 1).float().div_(255.0))
                if need_hf:
                    xt_l.append(torch.from_numpy(np.array(im.resize((detr_sz, detr_sz), Image.BILINEAR))).permute(2, 0, 1).float().div_(255.0))
            x_d = (torch.stack(xd_l).to(device) - im_m) / im_s
            bsz = x_d.shape[0]
            f_pos = fixed_pos.expand(bsz, -1, -1)
            f_msk = fixed_mask.expand(bsz, -1)
            q_pos = detr.model.query_position_embeddings.weight.unsqueeze(0).expand(bsz, -1, -1)
            gt_enc3 = None
            if need_hf:
                x_t = (torch.stack(xt_l).to(device) - im_m) / im_s
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    feats, _ = detr.model.backbone(x_t, torch.ones((bsz, detr_sz, detr_sz), dtype=torch.long, device=device))
                    h = detr.model.input_projection(feats[-1][0]).flatten(2).transpose(1, 2)
                    for li in range(3):
                        h = detr.model.encoder.layers[li](h, attention_mask=None, object_queries=f_pos)[0]
                    gt_enc3 = h.float()
            for ns in steps_list:
                feat_256 = sample_enc3(x_d, ns)
                if need_hf and ns == max(steps_list):
                    hf_list.append(measure_hf_diagnostics(feat_256.float(), gt_enc3, H, W))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if head_mod is not None:
                        cls_all, box_all = head_mod(feat_256, f_pos, f_msk)
                        logits, boxes = cls_all[-1], box_all[-1]
                    else:
                        h = feat_256
                        for li in range(3, 6):
                            h = detr.model.encoder.layers[li](h, attention_mask=None, object_queries=f_pos)[0]
                        dec = detr.model.decoder(
                            inputs_embeds=torch.zeros_like(q_pos),
                            encoder_hidden_states=h,
                            encoder_attention_mask=f_msk,
                            object_queries=f_pos,
                            query_position_embeddings=q_pos,
                        )
                        logits = detr.class_labels_classifier(dec.last_hidden_state)
                        boxes = detr.bbox_predictor(dec.last_hidden_state).sigmoid()
                preds[ns].extend(decode_detr_outputs_to_coco(logits.float(), boxes.float(), img_ids, orig_whs))
        res = {f"step{ns}": eval_coco_subset(coco_gt, sub_ids, preds[ns]) for ns in steps_list}
        hf = {k: round(float(np.mean([d[k] for d in hf_list])), 4) for k in hf_list[0]} if hf_list else {}
        return res, hf

    val_rows = load_coco_val_rows(coco_dir) if rank == 0 else []
    coco_gt, _ = build_coco_gt_and_cat_map(coco_dir, detr) if rank == 0 else (None, None)

    teacher_res = None
    if args.eval_teacher and rank == 0:
        teacher_res = eval_teacher(val_rows, coco_gt)
        print(f"[{args.exp_name} TEACHER {detr_sz}px ({len(val_rows)}-val)] {teacher_res}", flush=True)

    head = DETRFTHeadModule(detr, start_layer=3, grid_hw=(H, W), use_conv_stem=True).to(device)
    head_meta = {}
    if args.head_ckpt:
        hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
        head_meta = validate_head_metadata(
            hck,
            expected_task="detr_table2",
            expected_bridge_type=args.bridge_type,
            actual_bridge_sha256=bridge_sha,
            eval_num_steps=args.ft_n_steps,
        )
        head.load_state_dict(hck["head_state_dict"], strict=True)

    if args.eval_only:
        if rank == 0:
            head.eval()
            m_ft, _ = eval_coco(val_rows, coco_gt, head, (args.ft_n_steps,), compute_hf=False)
            payload = {
                "task": "detr_table2",
                "mode": "eval_only_reload",
                "bridge_type": args.bridge_type,
                "bridge_ckpt_name": os.path.basename(args.ckpt),
                "bridge_sha256": bridge_sha,
                "head_ckpt_name": os.path.basename(args.head_ckpt),
                "head_sha256": sha256_file(args.head_ckpt),
                "detr_size": detr_sz,
                "dino_size": dino_sz,
                "use_multiscale_unshuffle": use_ms,
                "eval_image_count": len(val_rows),
                "num_steps": args.ft_n_steps,
                "head_metadata_audit": head_meta,
                "teacher_full4952": teacher_res,
                "ft_eval_only": m_ft[f"step{args.ft_n_steps}"],
            }
            out_jf = Path(args.out_json) if args.out_json else (out_dir / "eval_only_metrics.json")
            out_jf.parent.mkdir(parents=True, exist_ok=True)
            out_jf.write_text(json.dumps(payload, indent=2))
            print(f"[{args.exp_name} EVAL-ONLY] {m_ft}", flush=True)
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    with open(f"{coco_dir}/dataset_infos.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    cat_names = next(iter(info.values()))["features"]["objects"]["feature"]["category"]["names"]
    l2id = {v: int(k) for k, v in detr.config.id2label.items()}
    idx_to_coco_id = [l2id[n] for n in cat_names]

    zs_res, hf_res = {}, {}
    if not args.skip_zs and rank == 0:
        zs_res, hf_res = eval_coco(val_rows, coco_gt, None, (1, 2, 10), compute_hf=True)
        print(
            f"[{args.exp_name} FULL {len(val_rows)} ZS ({detr_sz}px)] N=1/2/10={zs_res['step1']['mAP']}/{zs_res['step2']['mAP']}/{zs_res['step10']['mAP']} | step2={zs_res['step2']} | hf={hf_res}",
            flush=True,
        )
    if world_size > 1:
        dist.barrier()

    if args.ft_epochs <= 0:
        if rank == 0:
            res = {
                "task": "detr_table2",
                "exp_name": args.exp_name,
                "detr_size": detr_sz,
                "dino_size": dino_sz,
                "teacher_full4952": teacher_res,
                "zs_full4952": zs_res,
                "hf_diag": hf_res,
            }
            out_jf = Path(args.out_json) if args.out_json else (out_dir / "metrics.json")
            out_jf.parent.mkdir(parents=True, exist_ok=True)
            out_jf.write_text(json.dumps(res, indent=2))
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    exclude_ids = load_karpathy_split_ids(karpathy_dir, "test", expected_count=5000)
    ds_cls = AugmentedCOCODetFTDS if args.augment else COCODetFTDS
    ft_ds = ds_cls(coco_dir, idx_to_coco_id, exclude_ids, max_shards=args.max_shards, dino_size=dino_sz)
    ft_samp = DistributedSampler(ft_ds, shuffle=True, seed=77) if world_size > 1 else None
    ft_ldr = DataLoader(ft_ds, batch_size=args.ft_batch_size, shuffle=(ft_samp is None), sampler=ft_samp, num_workers=4, pin_memory=True, drop_last=True, collate_fn=collate_det)

    ema_head = copy.deepcopy(head).eval() if args.use_ema else None
    if ema_head is not None:
        for prm in ema_head.parameters():
            prm.requires_grad = False

    ddp_h = DDP(head, device_ids=[local_rank], find_unused_parameters=True) if world_size > 1 else head
    opt = torch.optim.AdamW(ddp_h.parameters(), lr=args.ft_lr, weight_decay=1e-4)
    total_ft_steps = args.ft_epochs * len(ft_ldr)
    warm_ft = min(400, max(1, total_ft_steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm_ft
        if s < warm_ft
        else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm_ft) / max(1, total_ft_steps - warm_ft))),
    )
    t0 = time.time()
    ft_step = 0
    for ep in range(1, args.ft_epochs + 1):
        if ft_samp is not None:
            ft_samp.set_epoch(ep)
        ddp_h.train()
        tot, n_b = 0.0, 0
        for x_d, labels in ft_ldr:
            x_d = (x_d.to(device, non_blocking=True) - im_m) / im_s
            lbls = [{k: v.to(device, non_blocking=True) for k, v in d.items()} for d in labels]
            bsz = x_d.shape[0]
            feat_256 = sample_enc3(x_d, args.ft_n_steps).to(torch.bfloat16)
            f_pos = fixed_pos.expand(bsz, -1, -1).to(torch.bfloat16)
            f_msk = fixed_mask.expand(bsz, -1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                la, ba = ddp_h(feat_256, f_pos, f_msk)
                loss, _, _ = ForObjectDetectionLoss(
                    logits=la[-1].float(),
                    labels=lbls,
                    device=device,
                    pred_boxes=ba[-1].float(),
                    config=detr.config,
                    outputs_class=la.float(),
                    outputs_coord=ba.float(),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_h.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            ft_step += 1
            if ema_head is not None:
                raw_m = ddp_h.module if isinstance(ddp_h, DDP) else ddp_h
                update_ema(ema_head, raw_m, min(0.999, (1.0 + ft_step) / (10.0 + ft_step)))
            tot += float(loss.item())
            n_b += 1
        if rank == 0 and (ep % 4 == 0 or ep == args.ft_epochs):
            print(f"[{args.exp_name} FT Ep {ep:02d}/{args.ft_epochs}] loss={tot/max(n_b,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        head.eval()
        m_raw, _ = eval_coco(val_rows, coco_gt, head, (args.ft_n_steps,), compute_hf=False)
        ft_raw = m_raw[f"step{args.ft_n_steps}"]
        ft_ema = None
        save_mod = head
        ft_one = ft_raw
        if ema_head is not None:
            ema_head.eval()
            m_ema, _ = eval_coco(val_rows, coco_gt, ema_head, (args.ft_n_steps,), compute_hf=False)
            ft_ema = m_ema[f"step{args.ft_n_steps}"]
            save_mod = ema_head
            ft_one = ft_ema
        if args.save_head:
            Path(args.save_head).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "task": "detr_table2",
                    "bridge_type": args.bridge_type,
                    "bridge_ckpt_name": os.path.basename(args.ckpt),
                    "bridge_sha256": bridge_sha,
                    "detr_size": detr_sz,
                    "dino_size": dino_sz,
                    "num_steps": args.ft_n_steps,
                    "ft_n_steps": args.ft_n_steps,
                    "use_ema": bool(args.use_ema),
                    "train_args": {
                        "ft_epochs": args.ft_epochs, "ft_batch_size": args.ft_batch_size,
                        "ft_lr": args.ft_lr, "max_shards": args.max_shards,
                        "augment": bool(args.augment), "use_ema": bool(args.use_ema),
                    },
                    "head_state_dict": save_mod.state_dict(),
                },
                args.save_head,
            )
        res = {
            "task": "detr_table2",
            "exp_name": args.exp_name,
            "bridge_ckpt_name": os.path.basename(args.ckpt),
            "bridge_sha256": bridge_sha,
            "bridge_type": args.bridge_type,
            "detr_size": detr_sz,
            "dino_size": dino_sz,
            "use_multiscale_unshuffle": use_ms,
            "ft_n_steps": args.ft_n_steps,
            "augment": bool(args.augment),
            "use_ema": bool(args.use_ema),
            "train_image_count": len(ft_ds),
            "eval_image_count": len(val_rows),
            "teacher_full4952": teacher_res,
            "zs_full4952": zs_res,
            "hf_diag": hf_res,
            "ft_full4952": ft_one,
            "ft_full4952_raw": ft_raw,
            "ft_full4952_ema": ft_ema,
        }
        out_jf = Path(args.out_json) if args.out_json else (out_dir / "metrics.json")
        out_jf.parent.mkdir(parents=True, exist_ok=True)
        out_jf.write_text(json.dumps(res, indent=2))
        print(f"[{args.exp_name} FINAL FT {len(val_rows)}-val ({detr_sz}px)] primary={ft_one} | raw={ft_raw} | ema={ft_ema}", flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
