#!/usr/bin/env python3
"""Standalone teacher-backbone-free single-image depth inference for UniversalBridgeV4 (U4).

Uses ONLY:
  1. Frozen DINOv2-Base Anchor (`dinov2-base`)
  2. Native UniversalBridgeV4 (`u4_bridge_final.pth`)
  3. Fine-tuned DPT F3 Decoder (`u4_head_depth_f3.pth`: neck + head only; teacher backbone is deleted)

Output is affine-invariant relative inverse depth (higher value = closer; NOT metric meters).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoModelForDepthEstimation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

import train_universal_5task_v4_pure as V4P
from _u4_helpers import (
    DINO_4STAGE,
    DPTFullWrap,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_pretrained_root,
    sha256_file,
    validate_head_metadata,
)
from visual_bridge.flow.euler_sampler import euler_sample


def save_depth_png(depth_2d: np.ndarray, out_path: Path) -> None:
    d = depth_2d.astype(np.float64)
    lo, hi = np.percentile(d, 2.0), np.percentile(d, 98.0)
    norm = np.clip((d - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    img_u8 = (norm * 255.0).round().astype(np.uint8)
    Image.fromarray(img_u8, mode="L").save(out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Single-image relative inverse-depth inference with native U4 + F3 DPT head")
    p.add_argument("--ckpt", "--bridge-ckpt", dest="ckpt", required=True, help="Path to native U4 checkpoint (u4_bridge_final.pth)")
    p.add_argument("--head-ckpt", required=True, help="Path to U4 F3 DPT head checkpoint (u4_head_depth_f3.pth)")
    p.add_argument("--pretrained-root", type=str, default="", help="Parent dir containing dinov2-base/ and depth-anything-v2-base-hf/")
    p.add_argument("--image", required=True, help="Path to input RGB image")
    p.add_argument("--out-dir", required=True, help="Directory to write depth_step{N}.pt, depth_step{N}.png, and summary.json")
    p.add_argument("--steps", type=str, nargs="+", default=["1", "10"], help="Euler ODE steps to evaluate")
    p.add_argument("--aspect", choices=["indoor", "driving"], default="indoor", help="indoor=392x518 (scale_id=2), driving=280x840 (scale_id=3)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.steps = [int(tok) for item in args.steps for tok in item.split(",") if tok.strip()]

    device = torch.device(args.device)
    pre_root = get_pretrained_root(args.pretrained_root)
    size_hw, scale_id = ((392, 518), 2) if args.aspect == "indoor" else ((280, 840), 3)
    ph, pw = size_hw[0] // 14, size_hw[1] // 14

    bridge_sha = sha256_file(args.ckpt)
    head_sha = sha256_file(args.head_ckpt)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "bridge_v4_state_dict" not in ck:
        raise ValueError(f"Expected native U4 checkpoint with 'bridge_v4_state_dict', got keys: {sorted(ck.keys())}")
    bridge = V4P.UniversalBridgeV4(detr_dino_hw=50, detr_hw=25, use_multiscale_unshuffle=bool(ck.get('config', {}).get('use_multiscale_unshuffle', False))).to(device)
    bridge.load_state_dict(ck["bridge_v4_state_dict"], strict=True)
    bridge.eval()
    r0_stds, r1_stds = ck["r0_stds"][3:7], ck["r1_stds"][3:7]

    # Instantiate DPT neck+head only and immediately discard teacher backbone (zero teacher backbone at inference)
    dpt_tmp = AutoModelForDepthEstimation.from_pretrained(f"{pre_root}/depth-anything-v2-base-hf")
    dec = DPTFullWrap(dpt_tmp).to(device).eval()
    del dpt_tmp

    hck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
    validate_head_metadata(
        hck,
        expected_task="depth_f3_table5",
        expected_bridge_type="u4_pure",
        actual_bridge_sha256=bridge_sha,
    )
    sd_h = hck.get("head_state_dict", hck.get("dpt_dec", hck)) if isinstance(hck, dict) else hck
    sd_h = {(k[7:] if k.startswith("module.") else k): v for k, v in sd_h.items()}
    dec.load_state_dict(sd_h, strict=True)

    dinov2 = AutoModel.from_pretrained(f"{pre_root}/dinov2-base").to(device).eval()
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    img = Image.open(args.image).convert("RGB")
    orig_w, orig_h = img.size
    rgb = np.asarray(img, dtype=np.uint8)
    x = F.interpolate(
        torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device),
        size=size_hw,
        mode="bilinear",
        align_corners=False,
    )
    x_n = (x - im_m) / im_s

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()

    outputs = {}
    with torch.no_grad():
        with amp_ctx:
            hs = dinov2(pixel_values=x_n, output_hidden_states=True).hidden_states
            hs4 = [hs[li] for li in DINO_4STAGE]
        for n in args.steps:
            with amp_ctx:
                gen_hs = []
                for k in range(4):
                    r0_n = hs4[k].float() * (r1_stds[k] / max(r0_stds[k], 1e-6))
                    tids = torch.full((1,), 3 + k, dtype=torch.long, device=device)
                    sids = torch.full((1,), scale_id, dtype=torch.long, device=device)
                    rg = euler_sample(
                        lambda rk, t: bridge.forward_vel(rk, t, tids, sids, grid_hw=(ph, pw), cond=None).float(),
                        r0_n,
                        num_steps=n,
                    )
                    gen_hs.append(rg.to(torch.bfloat16 if device.type == "cuda" else torch.float32))
                pred = dec(gen_hs, ph, pw).float()
            pred_orig = F.interpolate(pred.unsqueeze(1), size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0].cpu()
            assert torch.isfinite(pred_orig).all(), f"Non-finite depth values at N={n}"
            pt_path = out_dir / f"depth_step{n}.pt"
            png_path = out_dir / f"depth_step{n}.png"
            torch.save(pred_orig.unsqueeze(0), pt_path)
            save_depth_png(pred_orig.numpy(), png_path)
            outputs[f"step{n}"] = {
                "tensor_file": pt_path.name,
                "png_file": png_path.name,
                "shape": [1, orig_h, orig_w],
                "min": round(float(pred_orig.min()), 4),
                "max": round(float(pred_orig.max()), 4),
                "all_finite": True,
            }

    summary = {
        "model": "UniversalBridgeV4_Pure (U4)",
        "bridge_ckpt_name": os.path.basename(args.ckpt),
        "bridge_sha256": bridge_sha,
        "head_ckpt_name": os.path.basename(args.head_ckpt),
        "head_sha256": head_sha,
        "teacher_backbone_used": False,
        "depth_meaning": "Affine-invariant relative inverse depth (higher = closer; not uncalibrated metric meters). PNG is 2-98% normalized for visualization only.",
        "aspect": args.aspect,
        "working_size_hw": list(size_hw),
        "input_size_hw": [orig_h, orig_w],
        "outputs": outputs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[infer_depth_v4 DONE] Wrote {list(outputs.keys())} -> {out_dir}")


if __name__ == "__main__":
    main()
