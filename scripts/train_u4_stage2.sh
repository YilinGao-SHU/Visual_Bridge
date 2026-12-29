#!/usr/bin/env bash
set -euo pipefail

# U4 Two-Stage Training — Stage 2 Continuation (32,000 steps, lr=1.5e-4, seed=2026, total=64k)
: "${VB_PRETRAINED_ROOT:?Set VB_PRETRAINED_ROOT to local pretrained weights directory}"
: "${VB_DATASETS_ROOT:?Set VB_DATASETS_ROOT to local datasets directory}"
STAGE1_CKPT="${STAGE1_CKPT:-outputs/u4_stage1/final.pth}"
VB_OUT_ROOT="${VB_OUT_ROOT:-outputs/u4_stage2}"
NPROC="${NPROC:-8}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --resume-ckpt "${STAGE1_CKPT}" \
  --out-dir "${VB_OUT_ROOT}" \
  --total-steps 32000 \
  --lr 1.5e-4 \
  --seed 2026 \
  --hf-cycle \
  --exclude-karpathy-test \
  --val-selection-only
