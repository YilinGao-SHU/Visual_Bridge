#!/usr/bin/env bash
set -euo pipefail

# Unified 5-Task Visual Bridge Training (4-Stage Curriculum, 8 GPUs, 128k Total Steps)
#
# Usage:
#   bash scripts/train.sh                  # Run all 4 stages sequentially (default)
#   STAGE=1 bash scripts/train.sh          # Run Stage 1 only (32k steps, lr=3e-4)
#   STAGE=2 bash scripts/train.sh          # Run Stage 2 only (32k steps, lr=1.5e-4)
#   STAGE=3 bash scripts/train.sh          # Run Stage 3 only (32k steps, lr=1e-4, 1024px DETR)
#   STAGE=4 bash scripts/train.sh          # Run Stage 4 only (32k steps, lr=6e-5, all-5 OT-CFM + KD)
: "${VB_PRETRAINED_ROOT:?Set VB_PRETRAINED_ROOT to local pretrained weights directory}"
: "${VB_DATASETS_ROOT:?Set VB_DATASETS_ROOT to local datasets directory}"
VB_OUT_ROOT="${VB_OUT_ROOT:-outputs}"
STAGE="${STAGE:-all}"
NPROC="${NPROC:-8}"
DETR_SIZE="${DETR_SIZE:-1024}"
DETR_DINO_SIZE="${DETR_DINO_SIZE:-896}"
USE_MULTISCALE_UNSHUFFLE="${USE_MULTISCALE_UNSHUFFLE:-1}"

MS_FLAG=()
if [ "${USE_MULTISCALE_UNSHUFFLE}" = "1" ]; then
  MS_FLAG+=(--use-multiscale-unshuffle)
fi

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

run_stage1() {
  echo "[Stage 1/4] Base 5-task flow-matching training (32k steps, lr=3e-4)"
  torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
    --pretrained-root "${VB_PRETRAINED_ROOT}" \
    --datasets-root "${VB_DATASETS_ROOT}" \
    --out-dir "${VB_OUT_ROOT}/u4_stage1" \
    --total-steps 32000 \
    --lr 3e-4 \
    --seed 42 \
    --exclude-karpathy-test \
    --val-selection-only
}

run_stage2() {
  local resume="${STAGE1_CKPT:-${VB_OUT_ROOT}/u4_stage1/final.pth}"
  echo "[Stage 2/4] High-frequency cycle continuation (32k steps, lr=1.5e-4) <- ${resume}"
  torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
    --pretrained-root "${VB_PRETRAINED_ROOT}" \
    --datasets-root "${VB_DATASETS_ROOT}" \
    --resume-ckpt "${resume}" \
    --out-dir "${VB_OUT_ROOT}/u4_stage2" \
    --total-steps 32000 \
    --lr 1.5e-4 \
    --seed 2026 \
    --hf-cycle \
    --exclude-karpathy-test \
    --val-selection-only
}

run_stage3() {
  local resume="${STAGE2_CKPT:-${VB_OUT_ROOT}/u4_stage2/final.pth}"
  echo "[Stage 3/4] High-res DETR (${DETR_SIZE}px) + Clean OT-CFM + Decoder KD (32k steps, lr=1e-4) <- ${resume}"
  torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
    --pretrained-root "${VB_PRETRAINED_ROOT}" \
    --datasets-root "${VB_DATASETS_ROOT}" \
    --resume-ckpt "${resume}" \
    --out-dir "${VB_OUT_ROOT}/u4_stage3" \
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
}

run_stage4() {
  local resume="${STAGE3_CKPT:-${VB_OUT_ROOT}/u4_stage3/final.pth}"
  echo "[Stage 4/4] All-5 Clean OT-CFM + Karpathy CLIP KD + M2F Decoder KD (32k steps, lr=6e-5) <- ${resume}"
  torchrun --standalone --nproc_per_node="${NPROC}" tools/train_universal_5task_v4_pure.py \
    --pretrained-root "${VB_PRETRAINED_ROOT}" \
    --datasets-root "${VB_DATASETS_ROOT}" \
    --resume-ckpt "${resume}" \
    --out-dir "${VB_OUT_ROOT}/u4_stage4" \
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
    --w-clip-kd "${W_CLIP_KD:-1.0}" \
    --w-clip-infonce "${W_CLIP_INFONCE:-0.35}" \
    --w-m2f-decoder-kd "${W_M2F_KD:-0.4}" \
    --w-m2f-gt-ce "${W_M2F_GT_CE:-0.15}" \
    --w-dpt "${W_DPT:-1.0}" \
    --w-detr-vel 0.5 \
    --w-detr-decoder-kd 0.25 \
    --exclude-karpathy-test \
    --val-selection-only
}

case "${STAGE}" in
  1) run_stage1 ;;
  2) run_stage2 ;;
  3) run_stage3 ;;
  4) run_stage4 ;;
  all)
    run_stage1
    run_stage2
    run_stage3
    run_stage4
    ;;
  *)
    echo "Unknown STAGE=${STAGE} (expected: all, 1, 2, 3, or 4)" >&2
    exit 1
    ;;
esac
