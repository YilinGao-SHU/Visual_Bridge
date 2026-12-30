#!/usr/bin/env bash
set -euo pipefail

# Exact --eval-only evaluation of all 5 U4 task heads (Stage 4 clean OT-CFM champion).
: "${VB_PRETRAINED_ROOT:?Set VB_PRETRAINED_ROOT to local pretrained weights directory}"
: "${VB_DATASETS_ROOT:?Set VB_DATASETS_ROOT to local datasets directory}"
CKPT_DIR="${CKPT_DIR:-checkpoints}"
OUT_DIR="${VB_OUT_ROOT:-outputs/u4_eval_only}"
mkdir -p "${OUT_DIR}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

echo "[1/5] DeiT-Base / ImageNet-100 (N=1)"
python3 tools/eval_universal_head_ft_suite.py \
  --task deit \
  --ckpt "${CKPT_DIR}/u4_dit_compat.pth" \
  --head-ckpt "${CKPT_DIR}/u4_head_deit.pth" \
  --eval-only \
  --num-steps 1 \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --out-json "${OUT_DIR}/u4_deit_eval_only.json"

echo "[2/5] CLIP-Base / COCO Karpathy Test Subset (4,952/5,000, N=1)"
python3 tools/eval_universal_head_ft_suite.py \
  --task clip \
  --ckpt "${CKPT_DIR}/u4_dit_compat.pth" \
  --head-ckpt "${CKPT_DIR}/u4_head_clip.pth" \
  --eval-only \
  --retrieval-split karpathy_test \
  --num-steps 1 \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --out-json "${OUT_DIR}/u4_clip_eval_only.json"

echo "[3/5] Mask2Former-Swin-B / ADE20K Val (N=10)"
python3 tools/eval_universal_head_ft_suite.py \
  --task ade20k \
  --ckpt "${CKPT_DIR}/u4_dit_compat.pth" \
  --head-ckpt "${CKPT_DIR}/u4_head_ade20k.pth" \
  --eval-only \
  --num-steps 10 \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --out-json "${OUT_DIR}/u4_ade20k_eval_only.json"

echo "[4/5] DETR-ResNet50 / COCO Val 4,952 (N=1)"
python3 tools/run_u4_detr_ft.py \
  --bridge-type u4_pure \
  --ckpt "${CKPT_DIR}/u4_bridge_final.pth" \
  --head-ckpt "${CKPT_DIR}/u4_head_detr.pth" \
  --eval-only \
  --ft-n-steps 1 \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --out-json "${OUT_DIR}/u4_detr_eval_only.json"

echo "[5/5] Depth Anything V2 / NYUv2-654 & KITTI-697 (N=1)"
python3 tools/run_depth_f3_ft.py \
  --bridge-type u4_pure \
  --ckpt "${CKPT_DIR}/u4_bridge_final.pth" \
  --head-ckpt "${CKPT_DIR}/u4_head_depth_f3.pth" \
  --eval-only \
  --n-steps 1 \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --out-json "${OUT_DIR}/u4_depth_f3_eval_only.json"

echo "All 5 U4 --eval-only evaluations completed -> ${OUT_DIR}"
