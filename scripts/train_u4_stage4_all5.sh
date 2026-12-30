#!/usr/bin/env bash
set -euo pipefail

# U4 Stage 4 All-5 Unified Continuation (32,000 steps, lr=6e-5, seed=2028, total=128k)
# Zero extra inference parameters:
# - Clean straight-line OT-CFM across all 5 tasks (--all-clean-ot-cfm)
# - Balanced 5-task cycle (--balanced-all5-cycle: 10% DeiT / 20% CLIP / 20% DETR / 20% Depth / 30% ADE20K)
# - Karpathy train+restval cross-modal CLIP KL + 8-GPU AllGather symmetric InfoNCE (--clip-karpathy-kd)
# - Shared-t 4-scale Frozen Mask2Former Transformer-Decoder KD (--w-m2f-decoder-kd)
# - Strict zero-leakage hygiene (--exclude-karpathy-test --val-selection-only)
#
# Notes:
# - Pure teacher-only Mask2Former distillation (zero ADE20K GT CE): set W_M2F_GT_CE=0.0 W_M2F_KD=0.6
# - Zero-extra-parameter pure U4 (133.8M params): resume from Pure-1024 Stage 3 and set USE_MULTISCALE_UNSHUFFLE=0
: "${VB_PRETRAINED_ROOT:?Set VB_PRETRAINED_ROOT to local pretrained weights directory}"
: "${VB_DATASETS_ROOT:?Set VB_DATASETS_ROOT to local datasets directory}"
STAGE3_CKPT="${STAGE3_CKPT:-outputs/u4_stage3_w3/final.pth}"
VB_OUT_ROOT="${VB_OUT_ROOT:-outputs/u4_stage4_all5}"
NPROC="${NPROC:-8}"
DETR_SIZE="${DETR_SIZE:-1024}"
DETR_DINO_SIZE="${DETR_DINO_SIZE:-896}"
USE_MULTISCALE_UNSHUFFLE="${USE_MULTISCALE_UNSHUFFLE:-1}"
W_CLIP_KD="${W_CLIP_KD:-1.0}"
W_CLIP_INFONCE="${W_CLIP_INFONCE:-0.35}"
W_M2F_KD="${W_M2F_KD:-0.4}"
W_M2F_GT_CE="${W_M2F_GT_CE:-0.15}"
W_DPT="${W_DPT:-1.0}"

MS_FLAG=()
if [ "${USE_MULTISCALE_UNSHUFFLE}" = "1" ]; then
  MS_FLAG+=(--use-multiscale-unshuffle)
fi

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
  --pretrained-root "${VB_PRETRAINED_ROOT}" \
  --datasets-root "${VB_DATASETS_ROOT}" \
  --resume-ckpt "${STAGE3_CKPT}" \
  --out-dir "${VB_OUT_ROOT}" \
  --total-steps 32000 \
  --lr 6e-5 \
  --seed 2028 \
  --detr-size "${DETR_SIZE}" \
  --detr-dino-size "${DETR_DINO_SIZE}" \
  "${MS_FLAG[@]}" \
  --detr-clean-ot-cfm \
  --all-clean-ot-cfm \
  --balanced-all5-cycle \
  --clip-karpathy-kd \
  --w-clip-kd "${W_CLIP_KD}" \
  --w-clip-infonce "${W_CLIP_INFONCE}" \
  --w-m2f-decoder-kd "${W_M2F_KD}" \
  --w-m2f-gt-ce "${W_M2F_GT_CE}" \
  --w-dpt "${W_DPT}" \
  --w-detr-vel 0.5 \
  --w-detr-decoder-kd 0.25 \
  --exclude-karpathy-test \
  --val-selection-only
