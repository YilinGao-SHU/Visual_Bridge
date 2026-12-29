"""VB4-1: Real Ground-Truth Monocular Depth Evaluation on NYUv2 (654) and KITTI Eigen (697).

Protocol: GT-aligned relative depth evaluation (community protocol, NOT uncalibrated metric depth):
- Depth-Anything-Base (`depth-anything-base-hf`) and Weight A (`standalone_depth_4stage_dit_b`)
  predict affine-invariant relative inverse depth (higher = closer) at 224x224.
- Every image is resized directly (full frame, NO center crop) to 224x224 for all 4 methods so
  there is zero FOV mismatch against GT; raw float32 inverse-depth predictions (never 8-bit PNGs)
  are bilinearly upsampled back to the exact native GT resolution.
- For every image independently, we fit least-squares affine alignment in inverse-depth space:
      a * pred_inv + b  ~=  1 / d_gt   (on valid pixels within standard crop & depth range)
  clamp aligned inverse depth >= 1e-6, invert to metric depth d_hat = 1 / pred_inv_aligned,
  and clamp d_hat to [min_depth, max_depth] identically across ALL 4 methods:
    1. teacher_depth_anything_base     : Original Depth-Anything-Base teacher (reference)
    2. direct_dinov2_no_bridge         : Frozen DINOv2-Base stages [9,10,11,12] -> StandaloneDPTDecoder (no Bridge)
    3. weight_a_standalone_bridge_step1: Weight A (`standalone_depth_4stage_dit_b/best.pth`), N=1
    4. weight_a_standalone_bridge_step10: Weight A (`standalone_depth_4stage_dit_b/best.pth`), N=10
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def align_inverse_depth_ols(
    pred_inv: np.ndarray,
    gt_depth: np.ndarray,
    valid_mask: np.ndarray,
    min_depth: float,
    max_depth: float,
) -> np.ndarray:
    """Per-image least-squares affine alignment in inverse-depth space (a * pred_inv + b ~= 1/gt)."""
    p = pred_inv[valid_mask].astype(np.float64)
    g_inv = 1.0 / gt_depth[valid_mask].astype(np.float64)

    # Solve min_{a, b} ||a * p + b - g_inv||_2^2 in closed form
    p_mean = p.mean()
    g_mean = g_inv.mean()
    dp = p - p_mean
    denom = float(np.dot(dp, dp))
    if denom > 1e-12:
        a = float(np.dot(dp, g_inv - g_mean) / denom)
        b = float(g_mean - a * p_mean)
    else:
        a, b = 0.0, float(g_mean)

    # Guard against sign flip on degenerate baselines (keep scale non-negative)
    if a < 0.0:
        a = 0.0
        b = float(g_mean)

    aligned_inv = a * pred_inv.astype(np.float64) + b
    aligned_inv = np.maximum(aligned_inv, 1.0 / max_depth)
    pred_depth = 1.0 / aligned_inv
    return np.clip(pred_depth, min_depth, max_depth)



def validate_delta1_pct(val: float) -> float:
    """Validate an already-percentage delta1 value in [0.0, 100.0] without any >1.5 unit guessing."""
    v = float(val)
    if not (0.0 <= v <= 100.0):
        raise ValueError(f"delta1_pct out of valid percentage range [0, 100]: {v}")
    return v

def compute_depth_metrics_single(
    pred_depth: np.ndarray, gt_depth: np.ndarray, valid_mask: np.ndarray
) -> dict[str, float]:
    """Compute standard AbsRel, RMSE, delta1, delta2, delta3 on valid pixels of one image."""
    p = pred_depth[valid_mask].astype(np.float64)
    g = gt_depth[valid_mask].astype(np.float64)
    abs_rel = float(np.mean(np.abs(p - g) / g))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    ratio = np.maximum(p / g, g / p)
    d1_pct = validate_delta1_pct(float(np.mean(ratio < 1.25)) * 100.0)
    d2 = float(np.mean(ratio < 1.25 ** 2)) * 100.0
    d3 = float(np.mean(ratio < 1.25 ** 3)) * 100.0
    return {"abs_rel": abs_rel, "rmse": rmse, "delta1_pct": d1_pct, "delta1": d1_pct, "delta2": d2, "delta3": d3}


def build_valid_mask(gt_depth: np.ndarray, dataset: str) -> np.ndarray:
    """Build standard benchmark valid mask + evaluation crop (Eigen crop for NYUv2, Garg crop for KITTI)."""
    h, w = gt_depth.shape
    if dataset == "nyuv2":
        valid = (gt_depth > 1e-3) & (gt_depth < 10.0) & np.isfinite(gt_depth)
        crop = np.zeros_like(valid, dtype=bool)
        crop[45:471, 41:601] = True
        return valid & crop
    elif dataset == "kitti":
        valid = (gt_depth > 1e-3) & (gt_depth < 80.0) & np.isfinite(gt_depth)
        crop = np.zeros_like(valid, dtype=bool)
        crop[int(0.40810811 * h):int(0.99189189 * h), int(0.03594771 * w):int(0.96405229 * w)] = True
        return valid & crop
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def iter_nyuv2_samples(dataset_dir: str):
    import h5py

    files = sorted(glob.glob(f"{dataset_dir}/extracted/**/*.h5", recursive=True))
    if not files:
        raise FileNotFoundError(f"No NYUv2 .h5 files found under {dataset_dir}/extracted")
    for fp in files:
        with h5py.File(fp, "r") as f:
            rgb_chw = f["rgb"][:]  # (3, 480, 640) uint8
            depth = f["depth"][:].astype(np.float32)  # (480, 640) meters
        rgb_hwc = np.transpose(rgb_chw, (1, 2, 0))
        yield os.path.basename(fp), Image.fromarray(rgb_hwc), depth


def iter_kitti_samples(dataset_dir: str):
    gt_all = np.load(f"{dataset_dir}/gt_depths.npy", allow_pickle=True)
    split_file = f"{dataset_dir}/eigen_test_files.txt"
    with open(split_file, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if len(lines) != len(gt_all):
        raise ValueError(f"Split length {len(lines)} != gt_depths length {len(gt_all)}")
    kroot = f"{dataset_dir}/extracted"
    for i, ln in enumerate(lines):
        folder, frame_idx, side = ln.split()[:3]
        cam = "image_02" if side == "l" else "image_03"
        fp = os.path.join(kroot, folder, cam, "data", f"{int(frame_idx):010d}.png")
        img = Image.open(fp).convert("RGB")
        gt = gt_all[i].astype(np.float32)
        if (img.size[1], img.size[0]) != gt.shape:
            raise ValueError(f"Sample {i} shape mismatch: img={img.size} vs gt={gt.shape}")
        yield f"{folder}/{cam}/{int(frame_idx):010d}.png", img, gt


def preprocess_full_frame_224(img: Image.Image, device: torch.device) -> torch.Tensor:
    """Full-frame bilinear resize to 224x224 + ImageNet normalization (NO center crop)."""
    resized = img.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (t - mean) / std


def upsample_to_gt(pred_224: torch.Tensor, target_hw: tuple[int, int]) -> np.ndarray:
    """Bilinearly upsample raw float32 [1, 224, 224] inverse depth to native GT (H, W)."""
    up = F.interpolate(
        pred_224.float().unsqueeze(1),
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    )
    return up[0, 0].cpu().numpy()


def summarize_per_image(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out = {}
    for k in ("abs_rel", "rmse", "delta1", "delta2", "delta3"):
        vals = np.array([r[k] for r in records], dtype=np.float64)
        prec = 4 if k in ("abs_rel", "rmse") else 2
        out[k] = {
            "mean": round(float(vals.mean()), prec),
            "std": round(float(vals.std(ddof=0)), prec),
            "median": round(float(np.median(vals)), prec),
        }
    return out


def paired_delta_summary(
    target_recs: list[dict[str, float]], ref_recs: list[dict[str, float]]
) -> dict[str, float]:
    out = {}
    for k in ("abs_rel", "rmse", "delta1", "delta2", "delta3"):
        diffs = np.array([t[k] - r[k] for t, r in zip(target_recs, ref_recs)], dtype=np.float64)
        prec = 4 if k in ("abs_rel", "rmse") else 2
        out[k] = round(float(diffs.mean()), prec)
    return out


@torch.no_grad()
def evaluate_dataset(
    dataset: str,
    dataset_dir: str,
    ckpt_path: str,
    dinov2_path: str,
    depth_path: str,
    out_json: str,
    device: torch.device,
) -> None:
    min_depth = 1e-3
    max_depth = 10.0 if dataset == "nyuv2" else 80.0

    bridge, stage_indices, cfg = load_standalone_depth_bridge_strict(ckpt_path, device=device)
    anchor = DINOv2Anchor(dinov2_path).to(device).eval()

    full_depth_teacher = AutoModelForDepthEstimation.from_pretrained(depth_path).to(device).eval()
    for p in full_depth_teacher.parameters():
        p.requires_grad = False
    standalone_decoder = StandaloneDPTDecoder(
        full_depth_teacher.neck, full_depth_teacher.head
    ).to(device).eval()

    methods = [
        "teacher_depth_anything_base",
        "direct_dinov2_no_bridge",
        "weight_a_standalone_bridge_step1",
        "weight_a_standalone_bridge_step10",
    ]
    per_img: dict[str, list[dict[str, float]]] = {m: [] for m in methods}

    iterator = iter_nyuv2_samples(dataset_dir) if dataset == "nyuv2" else iter_kitti_samples(dataset_dir)
    sids = torch.zeros((1,), dtype=torch.long, device=device)
    n_eval = 0

    for sample_id, pil_img, gt_depth in iterator:
        valid = build_valid_mask(gt_depth, dataset)
        if int(valid.sum()) < 10:
            continue
        x_im = preprocess_full_frame_224(pil_img, device)
        target_hw = gt_depth.shape

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Original Depth-Anything-Base teacher
            t_pred = full_depth_teacher(pixel_values=x_im).predicted_depth

            # 2. Direct frozen DINOv2-Base stages [9,10,11,12] -> StandaloneDPTDecoder (no Bridge)
            r0_stages = anchor.forward_multistage(x_im, tuple(stage_indices))
            d_direct = standalone_decoder([s.float() for s in r0_stages])

            # 3 & 4. Weight A Standalone 4-stage Bridge (N=1 and N=10)
            preds_bridge = {}
            for n_steps in (1, 10):
                bridged = []
                for st_idx in range(len(stage_indices)):
                    tids = torch.full((1,), st_idx, dtype=torch.long, device=device)
                    rg = euler_sample(
                        lambda rk, t, ti=tids: bridge(rk, t, ti, sids),
                        r0_stages[st_idx],
                        num_steps=n_steps,
                    )
                    bridged.append(rg.float())
                preds_bridge[n_steps] = standalone_decoder(bridged)

        raw_map = {
            "teacher_depth_anything_base": t_pred,
            "direct_dinov2_no_bridge": d_direct,
            "weight_a_standalone_bridge_step1": preds_bridge[1],
            "weight_a_standalone_bridge_step10": preds_bridge[10],
        }
        for mname, raw_t in raw_map.items():
            pred_inv = upsample_to_gt(raw_t, target_hw)
            pred_depth = align_inverse_depth_ols(pred_inv, gt_depth, valid, min_depth, max_depth)
            per_img[mname].append(compute_depth_metrics_single(pred_depth, gt_depth, valid))

        n_eval += 1
        if n_eval % 100 == 0:
            print(f"[VB4-1 {dataset.upper()}] Processed {n_eval} images...", flush=True)

    summaries = {m: summarize_per_image(per_img[m]) for m in methods}
    deltas = {}
    for m in ("weight_a_standalone_bridge_step1", "weight_a_standalone_bridge_step10"):
        deltas[m] = {
            "delta_vs_teacher": paired_delta_summary(per_img[m], per_img["teacher_depth_anything_base"]),
            "delta_vs_direct_dinov2": paired_delta_summary(per_img[m], per_img["direct_dinov2_no_bridge"]),
        }

    payload = {
        "experiment": f"VB4-1_real_gt_depth_{dataset}",
        "code_commit": get_git_commit(),
        "ckpt": "standalone_depth_4stage_dit_b/best.pth",
        "ckpt_sha256": sha256_file(ckpt_path),
        "stage_indices": list(stage_indices),
        "dataset_info": {
            "name": "NYUv2 Official Test (sayakpaul/nyu_depth_v2 val)" if dataset == "nyuv2" else "KITTI Eigen Test (exander/kitti-depth-gt + monodepth2 eigen/test_files.txt)",
            "split": "official_test_654" if dataset == "nyuv2" else "eigen_test_697",
            "n_images_evaluated": n_eval,
            "valid_depth_range_m": [min_depth, max_depth],
            "eval_crop": "Eigen crop [45:471, 41:601]" if dataset == "nyuv2" else "Garg crop [0.4081H:0.9919H, 0.0359W:0.9641W]",
        },
        "protocol": {
            "label": "GT-aligned relative depth evaluation (per-image least-squares affine alignment in inverse-depth space; community protocol, NOT uncalibrated metric depth)",
            "input_transform": "Full-frame bilinear resize to 224x224 (NO center crop) + ImageNet norm; raw float32 predictions bilinearly upsampled to native GT resolution",
            "alignment": "Per-image OLS a*pred_inv + b ~= 1/d_gt on valid pixels (a >= 0), inverted and clamped to [min_depth, max_depth], identical across all 4 methods",
            "aggregation": "Mean / std / median over per-image metrics (uniform weight per image)",
            "direct_dinov2_layernorm_note": "Uses DINOv2Anchor.forward_multistage(x_im, (9,10,11,12)): HF Dinov2Model.hidden_states[12] includes final LayerNorm while [9,10,11] are pre-final-LN, matching train_standalone_depth.py exactly.",
            "teacher_backbone_free_bridge_inference": True,
        },
        "results": summaries,
        "paired_deltas": deltas,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[VB4-1 {dataset.upper()} DONE] n={n_eval} -> {out_p}", flush=True)
    for m in methods:
        s = summaries[m]
        ar, rm, d1 = s["abs_rel"]["mean"], s["rmse"]["mean"], s["delta1"]["mean"]
        print(f"  {m:36s} | AbsRel={ar:.4f} | RMSE={rm:.4f} | d1={d1:.2f}%", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="VB4-1 Real GT Depth Evaluation (NYUv2 & KITTI)")
    p.add_argument("--dataset", type=str, required=True, choices=["nyuv2", "kitti"])
    p.add_argument("--dataset-dir", type=str, required=True)
    p.add_argument("--ckpt", type=str, default="outputs_v2/standalone_depth_4stage_dit_b/best.pth")
    p.add_argument("--dinov2-path", type=str, required=True)
    p.add_argument("--depth-path", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate_dataset(
        dataset=args.dataset,
        dataset_dir=args.dataset_dir,
        ckpt_path=args.ckpt,
        dinov2_path=args.dinov2_path,
        depth_path=args.depth_path,
        out_json=args.out_json,
        device=device,
    )


if __name__ == "__main__":
    main()
