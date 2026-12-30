"""Ground-truth monocular depth dataset loaders and evaluation metrics (NYUv2 & KITTI)."""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
from PIL import Image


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
