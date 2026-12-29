#!/usr/bin/env python3
"""Export the shared DiT-B subset (`bridge_state_dict`) from a native UniversalBridgeV4 checkpoint.

The exported compat file is the exact DiT-B subset of the SAME bridge checkpoint (not a separately
trained model), used by `tools/eval_universal_head_ft_suite.py` for DeiT, CLIP, and ADE20K.
DETR (`tools/run_u4_detr_ft.py`) and Depth F3 (`tools/run_depth_f3_ft.py`) use the native checkpoint directly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _u4_helpers import sha256_file


def export_compat(src_path: str | Path, dst_path: str | Path) -> dict:
    src_p = Path(src_path)
    dst_p = Path(dst_path)
    ck = torch.load(src_p, map_location="cpu", weights_only=False)
    if "bridge_v4_state_dict" not in ck:
        raise ValueError(
            f"Expected native V4 checkpoint with 'bridge_v4_state_dict' at {src_p}, "
            f"got keys: {sorted(ck.keys())}"
        )
    dit_sd = {k[4:]: v for k, v in ck["bridge_v4_state_dict"].items() if k.startswith("dit.")}
    if not dit_sd:
        raise ValueError(f"No 'dit.*' tensors found inside 'bridge_v4_state_dict' of {src_p}.")
    cfg = dict(ck.get("config", {}))
    cfg.update({
        "in_dim": 768,
        "out_dim": 768,
        "bridge_arch": "dit_b",
        "num_tasks": 11,
        "max_scales": 7,
        "max_tokens": 1500,
        "task_emb_mode": "paper_eq5",
        "scale_conditioning": "concat_in_proj",
        "source_bridge_sha256": sha256_file(src_p),
    })
    out = {
        "step": ck.get("step", 0),
        "git_commit": ck.get("git_commit", "unknown"),
        "source_bridge_sha256": cfg["source_bridge_sha256"],
        "r0_stds": ck["r0_stds"],
        "r1_stds": ck["r1_stds"],
        "detr_q": ck.get("detr_q"),
        "m2f_q": ck.get("m2f_q"),
        "config": cfg,
        "bridge_state_dict": dit_sd,
    }
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst_p)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Export DiT-compat checkpoint from native UniversalBridgeV4 checkpoint")
    p.add_argument("--src", required=True, help="Path to native U4 checkpoint (u4_bridge_final.pth)")
    p.add_argument("--dst", required=True, help="Output path for DiT-compat checkpoint (u4_dit_compat.pth)")
    a = p.parse_args()
    out = export_compat(a.src, a.dst)
    print(
        f"Exported DiT-compat ckpt -> {a.dst} "
        f"({len(out['bridge_state_dict'])} tensors, source_sha256={out['source_bridge_sha256'][:12]}..., "
        f"exclude_karpathy_test={out['config'].get('exclude_karpathy_test')})"
    )


if __name__ == "__main__":
    main()
