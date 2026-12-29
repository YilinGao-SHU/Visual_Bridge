#!/usr/bin/env bash
set -euo pipefail

# U4 Two-Stage Training — Stage 1 (32,000 steps, lr=3e-4, seed=42)
: "${VB_PRETRAINED_ROOT:?Set VB_PRETRAINED_ROOT to local pretrained weights directory}"
: "${VB_DATASETS_ROOT:?Set VB_DATASETS_ROOT to local datasets directory}"
VB_OUT_ROOT="${VB_OUT_ROOT:-outputs/u4_stage1}"
NPROC="${NPROC:-8}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --out-dir "${VB_OUT_ROOT}" \
  --total-steps 32000 \
  --lr 3e-4 \
  --seed 42 \
  --exclude-karpathy-test \
  --val-selection-only
