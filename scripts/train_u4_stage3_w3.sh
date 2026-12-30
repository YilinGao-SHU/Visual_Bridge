#!/usr/bin/env bash
set -euo pipefail

# U4 Stage 3 Unified Continuation (32,000 steps, lr=1e-4, seed=2027, total=96k)
# Absorbs high-resolution DETR (1024px / DINO 896px), Clean OT-CFM, frozen DETR
# decoder KD (zero extra inference params), and shared MultiScaleDownsample2x.
#
# Notes:
# - For the zero-extra-parameter pure U4 variant (133.8M params, 37.94 mAP DETR),
#   set USE_MULTISCALE_UNSHUFFLE=0.
# - For the faster 896px variant (38.13 mAP DETR, 45.93% ADE20K),
#   set DETR_SIZE=896 DETR_DINO_SIZE=784.
: "${VB_PRETRAINED_ROOT:?Set VB_PRETRAINED_ROOT to local pretrained weights directory}"
: "${VB_DATASETS_ROOT:?Set VB_DATASETS_ROOT to local datasets directory}"
STAGE2_CKPT="${STAGE2_CKPT:-outputs/u4_stage2/final.pth}"
VB_OUT_ROOT="${VB_OUT_ROOT:-outputs/u4_stage3_w3}"
NPROC="${NPROC:-8}"
DETR_SIZE="${DETR_SIZE:-1024}"
DETR_DINO_SIZE="${DETR_DINO_SIZE:-896}"
USE_MULTISCALE_UNSHUFFLE="${USE_MULTISCALE_UNSHUFFLE:-1}"

MS_FLAG=()
if [ "${USE_MULTISCALE_UNSHUFFLE}" = "1" ]; then
  MS_FLAG+=(--use-multiscale-unshuffle)
fi

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --resume-ckpt "${STAGE2_CKPT}" \
  --out-dir "${VB_OUT_ROOT}" \
  --total-steps 32000 \
  --lr 1e-4 \
  --seed 2027 \
  --detr-size "${DETR_SIZE}" \
  --detr-dino-size "${DETR_DINO_SIZE}" \
  "${MS_FLAG[@]}" \
  --detr-clean-ot-cfm \
  --w-detr-vel 0.5 \
  --w-detr-decoder-kd 0.25 \
  --hf-cycle \
  --exclude-karpathy-test \
  --val-selection-only
