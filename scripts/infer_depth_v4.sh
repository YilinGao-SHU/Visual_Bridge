#!/usr/bin/env bash
set -euo pipefail

# Native U4 single-image relative inverse-depth inference (zero teacher backbone at inference).
: "${VB_PRETRAINED_ROOT:?Set VB_PRETRAINED_ROOT to local pretrained weights directory}"
IMAGE_PATH="${1:?Usage: bash scripts/infer_depth_v4.sh <IMAGE_PATH> [OUT_DIR]}"
OUT_DIR="${2:-outputs/infer_depth_v4}"
CKPT_DIR="${CKPT_DIR:-checkpoints}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
python3 tools/infer_depth_v4.py \
  --image "${IMAGE_PATH}" \
  --bridge-ckpt "${CKPT_DIR}/u4_bridge_final.pth" \
  --head-ckpt "${CKPT_DIR}/u4_head_depth_f3.pth" \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --steps 1,10 \
  --out-dir "${OUT_DIR}"
