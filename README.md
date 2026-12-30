# Visual Bridge: Universal Visual Perception Representations Generating

Official PyTorch implementation of **[Visual Bridge: Universal Visual Perception Representations Generating](https://arxiv.org/abs/2511.07877)** (AAAI 2026).

**Authors:** Yilin Gao<sup>1</sup>, Shuguang Dou<sup>2</sup>, Junzhou Li<sup>3</sup>, Zhiheng Yu<sup>2</sup>, Yin Li<sup>1</sup>, Dongsheng Jiang<sup>2,*</sup>, Shugong Xu<sup>4,*</sup>  
<sup>1</sup>Shanghai University &nbsp; <sup>2</sup>Huawei Technologies Co., Ltd. &nbsp; <sup>3</sup>University of Science and Technology of China &nbsp; <sup>4</sup>Xi'an Jiaotong-Liverpool University  
<sub><sup>*</sup>Corresponding authors.</sub>

## Overview

**Visual Bridge** formulates universal visual perception as a conditional flow-matching problem from image patch tokens to heterogeneous task representations. Using a single frozen self-supervised foundation model (**DINOv2-Base**) as the flow anchor and a unified DiT-based velocity field (`UniversalBridgeV4`) conditioned on circular task embeddings and learnable scale embeddings, a single model generates task-specific representations across five core vision tasks:

- **Image Classification** (`DeiT-Base`)
- **Image-Text Retrieval** (`CLIP-Base`)
- **Semantic Segmentation** (`Mask2Former-Swin-B`)
- **Object Detection** (`DETR-ResNet50`)
- **Monocular Depth Estimation** (`Depth Anything V2`)

## Unified 5-Task Benchmark Results

All five tasks below are evaluated from a **single frozen unified bridge checkpoint** (`checkpoints/u4_bridge_final.pth`, with its bit-exact shared DiT-B export `checkpoints/u4_dit_compat.pth`) trained under strict zero-leakage splits (`--exclude-karpathy-test --val-selection-only`) and verified with independent `--eval-only --head-ckpt` reload (`0.00%` drift across all five tasks):

| Task & Benchmark | Metric | Local Native Teacher | Unified `U4` Stage-4 (Zero-Shot) | Unified `U4` Stage-4 (Head-FT, Default `137.3M`) |
|---|---|---:|---:|---:|
| **Classification** (ImageNet-100, 5,000 val) | Top-1 Acc (N=1) | `93.80%` | **`95.88%`** (`+2.08%`) | **`96.02%`** (`+2.22%`) |
| **Object Detection** (COCO `val2017`, 4,952 val) | mAP (N=1) | `37.65` (800px) / `38.89` (1024px) | **`34.95`** (`-2.70` vs 800px) | **`39.34`** EMA / **`39.41`** raw (`AP50=60.06`, `APs=14.78`, `APl=64.08`) |
| **Semantic Segmentation** (ADE20K, 2,000 val) | mIoU (N=10) | `46.29%` (`79.72%` pAcc) | **`47.55%`** (`+1.26%`) | **`49.08%`** (`81.93%` pAcc, `+2.79%`) |
| **Image-Text Retrieval** (COCO Karpathy `test`, 4,952) | T2I / I2T R@1 (N=1) | `33.22 / 52.04` (Frozen CLIP) | **`41.53 / 56.72`** (`+8.31 / +4.68`) | **`43.04 / 58.82`** (`R@5=71.83/84.35`, `R@10=81.90/91.56`) |
| **Monocular Depth** (NYUv2, 654 test) | AbsRel ↓ / δ₁ ↑ (N=1) | `0.0610 / 95.68%` | `0.0696 / 95.01%` | **`0.0646 / 95.58%`** |
| **Zero-Shot Depth** (KITTI, 697 test) | AbsRel ↓ / δ₁ ↑ (N=1) | `0.1465 / 89.20%` | `0.1122 / 87.96%` | **`0.1104 / 88.45%`** (`-0.0361` AbsRel) |

> **Additional verified Stage-4 unified variants:**
> - **Pure teacher-only Mask2Former distillation** (`W_M2F_GT_CE=0.0`, zero ADE20K GT labels during bridge training, `137.3M`): DeiT `95.82% ZS / 96.04% FT`, DETR `35.17 ZS / 39.08 FT (N=1)`, ADE20K `46.27% ZS / 48.22% FT`, CLIP `38.86/53.59 ZS / 40.06/54.60 FT`, Depth NYUv2 `0.0649 / 95.51%`, KITTI `0.1096 / 88.66%`.
> - **Zero-extra-parameter pure `U4`** (`USE_MULTISCALE_UNSHUFFLE=0`, `133.8M`): DeiT `95.98% ZS / 96.08% FT`, DETR `34.82 ZS / 38.17 FT`, ADE20K `47.72% ZS / 49.04% FT`, CLIP `41.46/56.40 ZS`, Depth NYUv2 `0.0648 / 95.50%`, KITTI `0.1087 / 88.34%`.

## Installation

```bash
git clone https://github.com/YilinGao-SHU/Visual_Bridge.git Visual-Bridge
cd Visual-Bridge
pip install -e ".[dev,benchmark]"
```

## Environment & Data Preparation

Set the local directories for pretrained backbones/teachers, datasets, and outputs:

```bash
export VB_PRETRAINED_ROOT=/path/to/pretrained_models
export VB_DATASETS_ROOT=/path/to/datasets
export VB_OUT_ROOT=./outputs
```

- `${VB_PRETRAINED_ROOT}`: `dinov2-base`, `deit-base-patch16-224`, `clip-vit-base-patch16`, `mask2former-swin-base-ade`, `detr-resnet-50`, `depth-anything-v2-base`
- `${VB_DATASETS_ROOT}`: `imagenet-100-hf`, `coco2017_hf`, `coco_karpathy_hf`, `ade20k`, `depth_gt/{nyuv2,kitti}`, and `nyuv2_hf` (training only)

## Quick Start

### 1. Training

**Bridge Training (Four-Stage, 8 GPUs, 128k Total Steps)**

```bash
# Stage 1 (32k steps, lr=3e-4)
bash scripts/train_u4_stage1.sh

# Stage 2 continuation (32k steps, lr=1.5e-4, --hf-cycle)
STAGE1_CKPT=outputs/u4_stage1/final.pth bash scripts/train_u4_stage2.sh

# Stage 3 unified continuation (32k steps, lr=1e-4, 1024px DETR + Clean OT-CFM + DETR Decoder KD)
STAGE2_CKPT=outputs/u4_stage2/final.pth bash scripts/train_u4_stage3_w3.sh

# Stage 4 all-5 unified continuation (32k steps, lr=6e-5, All-Clean OT-CFM + Karpathy CLIP KD/InfoNCE + M2F Decoder KD)
STAGE3_CKPT=outputs/u4_stage3_w3/final.pth bash scripts/train_u4_stage4_all5.sh
```

Copy or link the trained Stage 4 bridge checkpoint to `checkpoints/u4_bridge_final.pth`, and export the shared DiT-B subset (`checkpoints/u4_dit_compat.pth`) used by DeiT, CLIP, and ADE20K:

```bash
mkdir -p checkpoints
cp outputs/u4_stage4_all5/final.pth checkpoints/u4_bridge_final.pth

python3 tools/export_u4_dit_compat.py \
  --src checkpoints/u4_bridge_final.pth \
  --dst checkpoints/u4_dit_compat.pth
```

**Downstream Head Fine-Tuning (Frozen Bridge)**

```bash
# Classification head FT (DeiT-Base, N=1)
python3 tools/eval_universal_head_ft_suite.py \
  --task deit --ckpt checkpoints/u4_dit_compat.pth --num-steps 1 \
  --save-head checkpoints/u4_head_deit.pth \
  --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Retrieval projection head FT (CLIP-Base, Karpathy test split, N=1)
python3 tools/eval_universal_head_ft_suite.py \
  --task clip --ckpt checkpoints/u4_dit_compat.pth \
  --retrieval-split karpathy_test --num-steps 1 --epochs 5 --lr 3e-5 \
  --save-head checkpoints/u4_head_clip.pth \
  --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Semantic segmentation head FT (Mask2Former-Swin-B, N=10)
torchrun --standalone --nproc_per_node=8 tools/eval_universal_head_ft_suite.py \
  --task ade20k --ckpt checkpoints/u4_dit_compat.pth --num-steps 10 \
  --save-head checkpoints/u4_head_ade20k.pth \
  --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Object detection adapter head FT (DETR-ResNet50, 1024px auto-read from bridge config, N=1)
torchrun --standalone --nproc_per_node=8 tools/run_u4_detr_ft.py \
  --bridge-type u4_pure --ckpt checkpoints/u4_bridge_final.pth \
  --ft-epochs 32 --ft-n-steps 1 --ft-batch-size 6 --ft-lr 1e-4 --max-shards 40 \
  --augment --use-ema \
  --save-head checkpoints/u4_head_detr.pth \
  --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Monocular depth DPT head FT (Depth Anything V2, N=1)
torchrun --standalone --nproc_per_node=8 tools/run_depth_f3_ft.py \
  --bridge-type u4_pure --ckpt checkpoints/u4_bridge_final.pth \
  --epochs 40 --lr 5e-5 --n-steps 1 --w-pseudo 1.0 --dual-aspect-pseudo \
  --save-head checkpoints/u4_head_depth_f3.pth \
  --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"
```

### 2. Evaluation

Once your trained bridge and head checkpoints are placed in `checkpoints/` (or a custom `CKPT_DIR`), evaluate all five tasks with `--eval-only`:

```bash
bash scripts/eval_u4_all5.sh
```

Or run an individual task directly:

```bash
# Classification (DeiT-Base)
python3 tools/eval_universal_head_ft_suite.py \
  --task deit --ckpt checkpoints/u4_dit_compat.pth --head-ckpt checkpoints/u4_head_deit.pth \
  --eval-only --num-steps 1 --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Retrieval (CLIP-Base, Karpathy test split)
python3 tools/eval_universal_head_ft_suite.py \
  --task clip --ckpt checkpoints/u4_dit_compat.pth --head-ckpt checkpoints/u4_head_clip.pth \
  --eval-only --retrieval-split karpathy_test --num-steps 1 \
  --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Semantic Segmentation (Mask2Former-Swin-B)
python3 tools/eval_universal_head_ft_suite.py \
  --task ade20k --ckpt checkpoints/u4_dit_compat.pth --head-ckpt checkpoints/u4_head_ade20k.pth \
  --eval-only --num-steps 10 --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Object Detection (DETR-ResNet50)
python3 tools/run_u4_detr_ft.py \
  --bridge-type u4_pure --ckpt checkpoints/u4_bridge_final.pth --head-ckpt checkpoints/u4_head_detr.pth \
  --eval-only --ft-n-steps 1 --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"

# Monocular Depth (Depth Anything V2)
python3 tools/run_depth_f3_ft.py \
  --bridge-type u4_pure --ckpt checkpoints/u4_bridge_final.pth --head-ckpt checkpoints/u4_head_depth_f3.pth \
  --eval-only --n-steps 1 --pretrained-root "${VB_PRETRAINED_ROOT}" --datasets-root "${VB_DATASETS_ROOT}"
```

### 3. Single-Image Depth Inference

Run standalone relative depth prediction on an RGB image using your trained bridge and depth head (zero teacher vision encoder at inference):

```bash
bash scripts/infer_depth_v4.sh /path/to/image.jpg "${VB_OUT_ROOT}/infer_depth"
```

### 4. Tests

```bash
PYTHONPATH=src python3 -m pytest -q tests
```

## Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@inproceedings{gao2026visualbridge,
  title     = {Visual Bridge: Universal Visual Perception Representations Generating},
  author    = {Gao, Yilin and Dou, Shuguang and Li, Junzhou and Yu, Zhiheng and Li, Yin and Jiang, Dongsheng and Xu, Shugong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2026},
  eprint    = {2511.07877},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

This project is released under the [MIT License](LICENSE).
