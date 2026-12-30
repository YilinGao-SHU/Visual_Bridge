#!/usr/bin/env python3
"""Dual-aspect F3 Depth Head-FT and strict --eval-only reload for UniversalBridgeV4 (U4).

Note: All NYUv2 (654) and KITTI Eigen (697) evaluations report GT-aligned relative inverse-depth
metrics (per-image OLS alignment in inverse-depth space; not uncalibrated metric depth).
Zero KITTI training images are used during training or F3 head fine-tuning.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel, AutoModelForDepthEstimation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

import eval_depth_gt as _edg
import hf_geom_losses as HGL
import train_universal_5task_v4_pure as V4P
from _u4_helpers import (
    DINO_4STAGE,
    DPTFullWrap,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NYUv2TrainDataset,
    UnlabeledDepthMixDS,
    get_datasets_root,
    get_out_root,
    get_pretrained_root,
    load_karpathy_split_ids,
    load_kitti_gt,
    load_nyuv2_gt,
    setup_ddp,
    sha256_file,
    validate_head_metadata,
)
from visual_bridge.flow.euler_sampler import euler_sample


def main() -> None:
    p = argparse.ArgumentParser(description="UniversalBridgeV4 (U4) F3 Depth Head-FT & Eval-Only Reload")
    p.add_argument("--exp-name", type=str, default="u4_depth_f3")
    p.add_argument("--bridge-type", type=str, default="u4_pure", choices=["u4_pure"])
    p.add_argument("--ckpt", type=str, required=True, help="Path to native U4 checkpoint (u4_bridge_final.pth)")
    p.add_argument("--pretrained-root", type=str, default="")
    p.add_argument("--datasets-root", type=str, default="")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--out-json", type=str, default="", help="Optional explicit path for output metrics JSON.")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--w-pseudo", type=float, default=0.5)
    p.add_argument("--dual-aspect-pseudo", action="store_true", help="Regularize both 392x518 and 280x840 aspects with unlabeled COCO/NYU teacher pseudo-depth")
    p.add_argument("--n-steps", type=int, default=10)
    p.add_argument("--save-head", type=str, default="")
    p.add_argument("--head-ckpt", type=str, default="")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    if args.eval_only and not args.head_ckpt:
        raise ValueError(
            "--eval-only requires --head-ckpt pointing to a fine-tuned DPT F3 head checkpoint. "
            "Refusing to silently evaluate an unfine-tuned head as FT."
        )

    pre_root = get_pretrained_root(args.pretrained_root)
    ds_root = get_datasets_root(args.datasets_root)
    dinov2_path = f"{pre_root}/dinov2-base"
    dpt_path = f"{pre_root}/depth-anything-v2-base-hf"
    coco_dir = f"{ds_root}/coco2017_hf"
    karpathy_dir = f"{ds_root}/coco_karpathy_hf"
    nyu_hf = f"{ds_root}/nyuv2_hf"
    nyu_gt = f"{ds_root}/depth_gt/nyuv2"
    kitti_gt = f"{ds_root}/depth_gt/kitti"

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
    bridge = V4P.UniversalBridgeV4(detr_dino_hw=50, detr_hw=25, use_multiscale_unshuffle=bool(ck.get('config', {}).get('use_multiscale_unshuffle', False))).to(device)
    bridge.load_state_dict(ck["bridge_v4_state_dict"], strict=True)
    bridge.eval()
    for prm in bridge.parameters():
        prm.requires_grad = False
    r0_stds, r1_stds = ck["r0_stds"][3:7], ck["r1_stds"][3:7]
    nyu_sid, kit_sid = 2, 3

    dinov2 = AutoModel.from_pretrained(dinov2_path).to(device).eval()
    dpt = AutoModelForDepthEstimation.from_pretrained(dpt_path).to(device).eval()
    for prm in dinov2.parameters():
        prm.requires_grad = False
    for prm in dpt.parameters():
        prm.requires_grad = False
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    @torch.no_grad()
    def gen_4stage(x_n: torch.Tensor, scale_id: int, ph: int, pw: int, n_steps: int) -> list[torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = dinov2(pixel_values=x_n, output_hidden_states=True).hidden_states
            hs4 = [hs[li] for li in DINO_4STAGE]
            out = []
            for k in range(4):
                r0_n = hs4[k].float() * (r1_stds[k] / max(r0_stds[k], 1e-6))
                tids = torch.full((x_n.shape[0],), 3 + k, dtype=torch.long, device=device)
                sids = torch.full((x_n.shape[0],), scale_id, dtype=torch.long, device=device)
                rg = euler_sample(
                    lambda rk, t: bridge.forward_vel(rk, t, tids, sids, grid_hw=(ph, pw), cond=None).float(),
                    r0_n,
                    num_steps=n_steps,
                )
                out.append(rg.to(torch.bfloat16))
            return out

    def eval_one(dm, samples, sz, sid, dname, n_steps):
        mn, mx = (1e-3, 10.0) if dname == "nyuv2" else (1e-3, 80.0)
        ph, pw = sz[0] // 14, sz[1] // 14
        ars, d1s = [], []
        with torch.no_grad():
            for rgb, gt in samples:
                x = F.interpolate(
                    torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device),
                    size=sz,
                    mode="bilinear",
                    align_corners=False,
                )
                x_n = (x - im_m) / im_s
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pr = dm(gen_4stage(x_n, sid, ph, pw, n_steps), ph, pw).float()
                pr = F.interpolate(pr.unsqueeze(1), size=gt.shape, mode="bilinear", align_corners=False).squeeze().cpu().numpy()
                m = _edg.build_valid_mask(gt, dname)
                met = _edg.compute_depth_metrics_single(_edg.align_inverse_depth_ols(pr, gt, m, mn, mx), gt, m)
                ars.append(float(met["abs_rel"]))
                d1s.append(_edg.validate_delta1_pct(met["delta1_pct"]))
        return {"abs_rel": round(float(np.mean(ars)), 4), "delta1": round(float(np.mean(d1s)), 2), "num_samples": len(ars)}

    dec = DPTFullWrap(dpt).to(device)
    head_meta = {}
    if args.head_ckpt:
        hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
        head_meta = validate_head_metadata(
            hck,
            expected_task="depth_f3_table5",
            expected_bridge_type=args.bridge_type,
            actual_bridge_sha256=bridge_sha,
            eval_num_steps=args.n_steps,
        )
        sd_h = hck.get("head_state_dict", hck.get("dpt_dec", hck)) if isinstance(hck, dict) else hck
        sd_h = {(k[7:] if k.startswith("module.") else k): v for k, v in sd_h.items()}
        dec.load_state_dict(sd_h, strict=True)

    nyu_val = load_nyuv2_gt(nyu_gt) if rank == 0 else None
    kitti_val = load_kitti_gt(kitti_gt) if rank == 0 else None

    # Early --eval-only branch BEFORE loading any training shards (COCO / NYUv2 train)!
    if args.eval_only:
        if rank == 0:
            dm = dec.eval()
            res = {
                "task": "depth_f3_table5",
                "mode": "eval_only_reload",
                "protocol_note": "Per-image GT inverse-depth OLS affine alignment (relative depth, not uncalibrated metric meters); Eigen crop NYUv2, Garg crop KITTI.",
                "bridge_type": args.bridge_type,
                "bridge_ckpt_name": os.path.basename(args.ckpt),
                "bridge_sha256": bridge_sha,
                "head_ckpt_name": os.path.basename(args.head_ckpt),
                "head_sha256": sha256_file(args.head_ckpt),
                "head_metadata_audit": head_meta,
                "nyuv2_654_n1": eval_one(dm, nyu_val, (392, 518), nyu_sid, "nyuv2", 1),
                "nyuv2_654_n10": eval_one(dm, nyu_val, (392, 518), nyu_sid, "nyuv2", args.n_steps),
                "kitti_697_zs_n10": eval_one(dm, kitti_val, (280, 840), kit_sid, "kitti", args.n_steps),
            }
            out_jf = Path(args.out_json) if args.out_json else (out_dir / "eval_only_metrics.json"); out_jf.parent.mkdir(parents=True, exist_ok=True); out_jf.write_text(json.dumps(res, indent=2))
            print(
                f"[{args.exp_name} EVAL-ONLY] NYUv2(N=1)={res['nyuv2_654_n1']} NYUv2(N={args.n_steps})={res['nyuv2_654_n10']} | KITTI-697-ZS={res['kitti_697_zs_n10']}",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    # Training branch (requires NYUv2 train + Karpathy-excluded COCO shards)
    exclude_ids = load_karpathy_split_ids(karpathy_dir, "test", expected_count=5000)
    nyu_ds = NYUv2TrainDataset(nyu_hf, size_hw=(392, 518))
    nyu_samp = DistributedSampler(nyu_ds, shuffle=True, seed=42) if world_size > 1 else None
    nyu_ldr = DataLoader(nyu_ds, batch_size=4, shuffle=(nyu_samp is None), sampler=nyu_samp, num_workers=2, pin_memory=True, drop_last=True)

    coco_ds = UnlabeledDepthMixDS(coco_dir, nyu_hf, exclude_ids, max_coco_shards=10, size_hw=(392, 518))
    coco_samp = DistributedSampler(coco_ds, shuffle=True, seed=99) if world_size > 1 else None
    coco_ldr = DataLoader(coco_ds, batch_size=4, shuffle=(coco_samp is None), sampler=coco_samp, num_workers=2, pin_memory=True, drop_last=True)

    coco_kit_ldr = None
    if args.dual_aspect_pseudo:
        ck_ds = UnlabeledDepthMixDS(coco_dir, nyu_hf, exclude_ids, max_coco_shards=10, size_hw=(280, 840))
        ck_samp = DistributedSampler(ck_ds, shuffle=True, seed=131) if world_size > 1 else None
        coco_kit_ldr = DataLoader(ck_ds, batch_size=4, shuffle=(ck_samp is None), sampler=ck_samp, num_workers=2, pin_memory=True, drop_last=True)

    ddp_dec = DDP(dec, device_ids=[local_rank], find_unused_parameters=True) if world_size > 1 else dec
    opt = torch.optim.AdamW(ddp_dec.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(nyu_ldr), eta_min=1e-7)
    coco_it = iter(coco_ldr)
    ck_it = iter(coco_kit_ldr) if coco_kit_ldr is not None else None

    t0 = time.time()
    step_i = 0
    for ep in range(1, args.epochs + 1):
        if nyu_samp is not None:
            nyu_samp.set_epoch(ep)
        ddp_dec.train()
        for x01, gt_d in nyu_ldr:
            step_i += 1
            x_n = (x01.to(device, non_blocking=True) - im_m) / im_s
            gt_d = gt_d.to(device, non_blocking=True)
            gen_hs = gen_4stage(x_n, nyu_sid, 28, 37, args.n_steps)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = ddp_dec(gen_hs, 28, 37).float()
            pred_up = F.interpolate(pred.unsqueeze(1), size=gt_d.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
            mask = (gt_d > 0.1) & (gt_d < 10.0) & torch.isfinite(gt_d)
            gt_inv = 1.0 / gt_d.clamp(0.1, 10.0)
            loss_gt = HGL.multiscale_depth_distill_loss(pred_up, gt_inv, mask=mask)

            loss_pseudo = pred.new_tensor(0.0)
            if args.w_pseudo > 0:
                use_kit = (ck_it is not None) and (step_i % 2 == 0)
                if use_kit:
                    try:
                        xc = next(ck_it)
                    except StopIteration:
                        ck_it = iter(coco_kit_ldr)
                        xc = next(ck_it)
                    sid_p, ph_p, pw_p = kit_sid, 20, 60
                else:
                    try:
                        xc = next(coco_it)
                    except StopIteration:
                        coco_it = iter(coco_ldr)
                        xc = next(coco_it)
                    sid_p, ph_p, pw_p = nyu_sid, 28, 37
                xc_n = (xc.to(device, non_blocking=True) - im_m) / im_s
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_d = dpt(pixel_values=xc_n).predicted_depth.float()
                gen_p = gen_4stage(xc_n, sid_p, ph_p, pw_p, args.n_steps)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred_p = ddp_dec(gen_p, ph_p, pw_p).float()
                if pred_p.shape[-2:] != t_d.shape[-2:]:
                    pred_p = F.interpolate(pred_p.unsqueeze(1), size=t_d.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
                loss_pseudo = HGL.multiscale_depth_distill_loss(pred_p, t_d)

            loss = loss_gt + args.w_pseudo * loss_pseudo
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_dec.parameters(), 1.0)
            opt.step()
            sched.step()
        if rank == 0 and (ep % 4 == 0 or ep == args.epochs):
            print(f"[{args.exp_name} FT Ep {ep:02d}/{args.epochs}] ({time.time()-t0:.0f}s)", flush=True)

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        dm = (ddp_dec.module if isinstance(ddp_dec, DDP) else ddp_dec).eval()
        save_path = Path(args.save_head) if args.save_head else (out_dir / "dpt_ft_f3.pth")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "task": "depth_f3_table5",
                "bridge_type": args.bridge_type,
                "bridge_ckpt_name": os.path.basename(args.ckpt),
                "bridge_sha256": bridge_sha,
                "num_steps": args.n_steps,
                "train_args": {
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "w_pseudo": args.w_pseudo,
                    "dual_aspect_pseudo": bool(args.dual_aspect_pseudo),
                    "n_steps": args.n_steps,
                },
                "dpt_dec": dm.state_dict(),
                "head_state_dict": dm.state_dict(),
            },
            save_path,
        )
        res = {
            "task": "depth_f3_table5",
            "bridge_type": args.bridge_type,
            "bridge_ckpt_name": os.path.basename(args.ckpt),
            "bridge_sha256": bridge_sha,
            "head_ckpt_saved": os.path.basename(str(save_path)),
            "head_sha256": sha256_file(save_path),
            "train_args": {"epochs": args.epochs, "lr": args.lr, "w_pseudo": args.w_pseudo, "dual_aspect_pseudo": bool(args.dual_aspect_pseudo), "n_steps": args.n_steps},
            "nyuv2_654_n1": eval_one(dm, nyu_val, (392, 518), nyu_sid, "nyuv2", 1),
            "nyuv2_654_n10": eval_one(dm, nyu_val, (392, 518), nyu_sid, "nyuv2", args.n_steps),
            "kitti_697_zs_n10": eval_one(dm, kitti_val, (280, 840), kit_sid, "kitti", args.n_steps),
        }
        out_jf = Path(args.out_json) if args.out_json else (out_dir / "summary.json"); out_jf.parent.mkdir(parents=True, exist_ok=True); out_jf.write_text(json.dumps(res, indent=2))
        print(
            f"[{args.exp_name} FINAL F3-FT] NYUv2(N=1)={res['nyuv2_654_n1']} NYUv2(N={args.n_steps})={res['nyuv2_654_n10']} | KITTI-697-ZS={res['kitti_697_zs_n10']}",
            flush=True,
        )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
