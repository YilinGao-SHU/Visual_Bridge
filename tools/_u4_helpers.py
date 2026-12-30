"""Shared clean data, evaluation, and head-validation helpers for UniversalBridgeV4 (U4) release."""

from __future__ import annotations

import contextlib
import copy
import datetime
import glob
import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from transformers import DetrForObjectDetection, Mask2FormerForUniversalSegmentation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import eval_depth_gt as _edg
from visual_bridge.flow.euler_sampler import euler_sample
from visual_bridge.models.dinov2_anchor import DINOv2Anchor, multi_scale_sample
from visual_bridge.models.dit_bridge import DiTBridge

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

DINO_4STAGE = (3, 6, 9, 12)
M2F_GRIDS = [(16, 16), (32, 32), (32, 32), (32, 32)]
M2F_TARGETS = [(16, 16), (32, 32), (64, 64), (128, 128)]
M2F_SCALES = [5, 6, 6, 6]


def get_pretrained_root(cli_val: str = "") -> str:
    return cli_val or os.environ.get("VB_PRETRAINED_ROOT", "pretrained")


def get_datasets_root(cli_val: str = "") -> str:
    return cli_val or os.environ.get("VB_DATASETS_ROOT", "datasets")


def get_out_root(cli_val: str = "") -> Path:
    return Path(cli_val or os.environ.get("VB_OUT_ROOT", str(REPO_ROOT / "outputs")))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def setup_ddp() -> tuple[int, int, int]:
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=60))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def load_karpathy_split_ids(
    karpathy_dir: str,
    target_split: str = "test",
    expected_count: int = 5000,
) -> set[int]:
    """Strictly load exact COCO image_ids for an official Karpathy split.

    Raises RuntimeError if annotation parquet files are missing or if the
    official split count does not match `expected_count` (default 5,000 for 'test').
    """
    if not karpathy_dir or not os.path.isdir(karpathy_dir):
        raise RuntimeError(
            f"Karpathy annotation directory does not exist: {karpathy_dir!r}. "
            "Cannot enforce --exclude-karpathy-test without official Karpathy annotations."
        )
    files = sorted(glob.glob(f"{karpathy_dir}/**/coco.parquet", recursive=True)) or sorted(
        glob.glob(f"{karpathy_dir}/**/*.parquet", recursive=True)
    )
    if not files:
        raise RuntimeError(
            f"No Karpathy parquet files found under {karpathy_dir!r}. "
            "Cannot enforce --exclude-karpathy-test."
        )
    ids: set[int] = set()
    for fp in files:
        tbl = pq.read_table(fp, columns=["cocoid", "split"])
        for cid, sp in zip(tbl["cocoid"].to_pylist(), tbl["split"].to_pylist()):
            if str(sp).strip().lower() == target_split:
                ids.add(int(cid))
    if expected_count > 0 and len(ids) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} official Karpathy '{target_split}' IDs under {karpathy_dir!r}, "
            f"but loaded {len(ids)}. Refusing to proceed with incomplete exclusion set."
        )
    return ids


def validate_head_metadata(
    hck: dict,
    *,
    expected_task: str,
    expected_bridge_type: str | None = None,
    actual_bridge_sha256: str | None = None,
    expected_retrieval_split: str | None = None,
    eval_num_steps: int | None = None,
) -> dict:
    """Validate optional/present metadata on a saved downstream head checkpoint.

    Raises ValueError on any task, architecture (`bridge_type`), SHA-256, or retrieval split mismatch.
    Records `num_steps_override` explicitly whenever `eval_num_steps` differs from the head's trained steps.
    """
    if not isinstance(hck, dict):
        raise ValueError("Head checkpoint must be a dict containing weights and metadata.")

    saved_task = hck.get("task")
    if saved_task is not None and saved_task != expected_task:
        raise ValueError(f"Head checkpoint task mismatch: expected {expected_task!r}, got {saved_task!r}.")

    saved_bt = hck.get("bridge_type")
    if saved_bt is None and isinstance(hck.get("args"), dict):
        saved_bt = hck["args"].get("bridge_type")
    if expected_bridge_type is not None and saved_bt is not None and saved_bt != expected_bridge_type:
        raise ValueError(
            f"Head checkpoint bridge_type mismatch: expected {expected_bridge_type!r}, got {saved_bt!r}."
        )

    saved_sha = hck.get("bridge_sha256")
    if actual_bridge_sha256 is not None and saved_sha is not None and saved_sha != actual_bridge_sha256:
        raise ValueError(
            f"Head checkpoint bridge_sha256 mismatch: head expects {saved_sha}, "
            f"but loaded bridge checkpoint has SHA-256 {actual_bridge_sha256}."
        )

    saved_split = hck.get("retrieval_split")
    if expected_retrieval_split is not None and saved_split is not None and saved_split != expected_retrieval_split:
        raise ValueError(
            f"Head checkpoint retrieval_split mismatch: expected {expected_retrieval_split!r}, got {saved_split!r}."
        )

    trained_steps = hck.get("num_steps", hck.get("ft_n_steps"))
    if trained_steps is None and isinstance(hck.get("args"), dict):
        trained_steps = hck["args"].get("n_steps", hck["args"].get("ft_n_steps"))

    info = {
        "saved_task": saved_task or expected_task,
        "saved_bridge_type": saved_bt,
        "saved_bridge_sha256": saved_sha,
        "head_trained_num_steps": int(trained_steps) if trained_steps is not None else None,
        "eval_num_steps": int(eval_num_steps) if eval_num_steps is not None else None,
        "num_steps_override": (
            trained_steps is not None
            and eval_num_steps is not None
            and int(trained_steps) != int(eval_num_steps)
        ),
    }
    return info


def load_parquet_image_bytes(
    directory: str,
    pattern: str,
    max_items: int = 0,
    exclude_image_ids: set[int] | None = None,
) -> list[bytes]:
    out: list[bytes] = []
    for fp in sorted(glob.glob(f"{directory}/data/{pattern}")):
        if exclude_image_ids:
            t = pq.read_table(fp, columns=["image_id", "image"])
            for cid, item in zip(t["image_id"].to_pylist(), t["image"].to_pylist()):
                if int(cid) in exclude_image_ids:
                    continue
                out.append(item["bytes"] if isinstance(item, dict) else item)
                if max_items > 0 and len(out) >= max_items:
                    return out
        else:
            t = pq.read_table(fp, columns=["image"])
            for item in t["image"].to_pylist():
                out.append(item["bytes"] if isinstance(item, dict) else item)
                if max_items > 0 and len(out) >= max_items:
                    return out
    return out


class ByteImageDataset(Dataset):
    def __init__(self, img_bytes: list[bytes], out_size: int, rrc_scale: tuple[float, float] = (0.65, 1.0)) -> None:
        self.img_bytes = img_bytes
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(out_size, scale=rrc_scale, ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.img_bytes)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tf(Image.open(io.BytesIO(self.img_bytes[idx])).convert("RGB"))


class RawImageParquetDataset(Dataset):
    def __init__(self, data_dir: str, split: str = "train", is_train: bool = True) -> None:
        files = sorted(glob.glob(f"{data_dir}/data/{split}-*.parquet"))
        if not files and split == "val":
            files = sorted(glob.glob(f"{data_dir}/data/validation-*.parquet"))
        self.img_bytes, self.labels = [], []
        for fp in files:
            t = pq.read_table(fp, columns=["image", "label"])
            for item, lbl in zip(t["image"].to_pylist(), t["label"].to_pylist()):
                self.img_bytes.append(item["bytes"] if isinstance(item, dict) else item)
                self.labels.append(int(lbl))
        if is_train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.tf(Image.open(io.BytesIO(self.img_bytes[idx])).convert("RGB")), self.labels[idx]


class MixedDepthImageDataset(Dataset):
    def __init__(self, img_bytes: list[bytes], nyu_hf_dir: str, nyu_repeat: int = 12) -> None:
        self.img_bytes = img_bytes
        self.nyu_imgs: list[np.ndarray] = []
        if nyu_hf_dir and os.path.isdir(nyu_hf_dir):
            for fp in sorted(glob.glob(f"{nyu_hf_dir}/data/train-*.parquet")):
                t = pq.read_table(fp, columns=["image"])
                for arr in t["image"].to_pylist():
                    self.nyu_imgs.append(np.asarray(arr, dtype=np.float32))
        self.nyu_repeat = nyu_repeat if self.nyu_imgs else 0
        self.n_bytes = len(self.img_bytes)
        self.n_nyu_total = len(self.nyu_imgs) * self.nyu_repeat

    def __len__(self) -> int:
        return self.n_bytes + self.n_nyu_total

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < self.n_bytes:
            im = Image.open(io.BytesIO(self.img_bytes[idx])).convert("RGB")
            if torch.rand(1).item() < 0.5:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            im = im.resize((518, 392), Image.BILINEAR)
            return torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div_(255.0)
        j = (idx - self.n_bytes) % len(self.nyu_imgs)
        x = torch.from_numpy(self.nyu_imgs[j])
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
        return F.interpolate(x.unsqueeze(0), size=(392, 518), mode="bilinear", align_corners=False).squeeze(0)


class ADE20KParquetDataset(Dataset):
    def __init__(self, ade_dir: str, split: str = "train", img_size: int = 512) -> None:
        self.split = split
        self.img_size = img_size
        pat = "train-*.parquet" if split == "train" else "validation-*.parquet"
        self.imgs: list[bytes] = []
        self.anns: list[bytes] = []
        for fp in sorted(glob.glob(f"{ade_dir}/data/{pat}")):
            t = pq.read_table(fp, columns=["image", "annotation"])
            for im, an in zip(t["image"].to_pylist(), t["annotation"].to_pylist()):
                self.imgs.append(im["bytes"] if isinstance(im, dict) else im)
                self.anns.append(an["bytes"] if isinstance(an, dict) else an)

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int):
        im = Image.open(io.BytesIO(self.imgs[idx])).convert("RGB")
        an = Image.open(io.BytesIO(self.anns[idx]))
        if self.split == "train":
            if torch.rand(1).item() < 0.5:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
                an = an.transpose(Image.FLIP_LEFT_RIGHT)
            w, h = im.size
            sc = 0.65 + 0.35 * torch.rand(1).item()
            cw, ch = max(32, int(w * sc)), max(32, int(h * sc))
            x0 = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
            y0 = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
            an = an.crop((x0, y0, x0 + cw, y0 + ch))
        im_r = im.resize((self.img_size, self.img_size), Image.BILINEAR)
        an_r = an.resize((self.img_size, self.img_size), Image.NEAREST)
        x = torch.from_numpy(np.array(im_r)).permute(2, 0, 1).float().div_(255.0)
        arr = np.array(an_r, dtype=np.int64)
        lbl = np.where(arr == 0, 255, arr - 1)
        return x, torch.from_numpy(lbl)


class NYUv2TrainDataset(Dataset):
    def __init__(self, nyu_hf_dir: str, size_hw: tuple[int, int] = (392, 518)) -> None:
        self.size_hw = size_hw
        self.imgs: list[np.ndarray] = []
        self.depths: list[np.ndarray] = []
        for fp in sorted(glob.glob(f"{nyu_hf_dir}/data/train-*.parquet")):
            t = pq.read_table(fp, columns=["image", "depth"])
            for im, dp in zip(t["image"].to_pylist(), t["depth"].to_pylist()):
                self.imgs.append(np.asarray(im, dtype=np.float32))
                self.depths.append(np.asarray(dp, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = torch.from_numpy(self.imgs[idx])
        dep = torch.from_numpy(self.depths[idx])
        if torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[2])
            dep = torch.flip(dep, dims=[2])
        if torch.rand(1).item() < 0.5:
            scale = 0.85 + 0.3 * torch.rand(1).item()
            img = (img * scale).clamp(0.0, 1.0)
        img = F.interpolate(img.unsqueeze(0), size=self.size_hw, mode="bilinear", align_corners=False).squeeze(0)
        dep = F.interpolate(dep.unsqueeze(0), size=self.size_hw, mode="bilinear", align_corners=False).squeeze(0)
        return img, dep.squeeze(0)


class UnlabeledDepthMixDS(Dataset):
    def __init__(self, coco_dir: str, nyu_hf: str, exclude_ids: set[int], max_coco_shards: int = 10, size_hw=(392, 518)):
        self.size_hw = size_hw
        self.coco_bytes = []
        for fp in sorted(glob.glob(f"{coco_dir}/data/train-*.parquet"))[:max_coco_shards]:
            t = pq.read_table(fp, columns=["image_id", "image"])
            for cid, item in zip(t["image_id"].to_pylist(), t["image"].to_pylist()):
                if int(cid) in exclude_ids:
                    continue
                self.coco_bytes.append(item["bytes"] if isinstance(item, dict) else item)
        self.nyu_imgs = []
        for fp in sorted(glob.glob(f"{nyu_hf}/data/train-*.parquet")):
            t = pq.read_table(fp, columns=["image"])
            for arr in t["image"].to_pylist():
                self.nyu_imgs.append(np.asarray(arr, dtype=np.float32))
        self.nyu_rep = 12

    def __len__(self):
        return len(self.coco_bytes) + len(self.nyu_imgs) * self.nyu_rep

    def __getitem__(self, idx):
        H, W = self.size_hw
        if idx < len(self.coco_bytes):
            im = Image.open(io.BytesIO(self.coco_bytes[idx])).convert("RGB")
            if torch.rand(1).item() < 0.5:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            im = im.resize((W, H), Image.BILINEAR)
            return torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div_(255.0)
        j = (idx - len(self.coco_bytes)) % len(self.nyu_imgs)
        x = torch.from_numpy(self.nyu_imgs[j].copy())
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
        return F.interpolate(x.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)


class AugmentedCOCODetFTDS(Dataset):
    """COCO detection FT dataset with random scale-crop (preserving >=40% box area), flip, and color jitter."""

    def __init__(self, coco_dir: str, idx_to_coco_id: list[int], exclude_ids: set[int], max_shards: int = 40, dino_size: int = 784):
        import random as _random
        from torchvision import transforms as _T
        self._random = _random
        self.idx_to_coco_id = idx_to_coco_id
        self.dino_size = dino_size
        self.jitter = _T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
        self.rows = []
        for fp in sorted(glob.glob(f"{coco_dir}/data/train-*.parquet"))[:max_shards]:
            t = pq.read_table(fp, columns=["image_id", "image", "width", "height", "objects"])
            for r in t.to_pylist():
                if int(r["image_id"]) in exclude_ids:
                    continue
                self.rows.append(r)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        rng = self._random
        r = self.rows[idx]
        raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        W0, H0 = float(im.width), float(im.height)
        objs = r["objects"]
        boxes_xyxy, cats = [], []
        for ci, bx in zip(objs["category"], objs["bbox"]):
            x1, y1, x2, y2 = [float(v) for v in bx]
            if (x2 - x1) > 1.0 and (y2 - y1) > 1.0:
                boxes_xyxy.append([x1, y1, x2, y2])
                cats.append(self.idx_to_coco_id[int(ci)])

        if rng.random() < 0.70 and W0 > 64 and H0 > 64:
            scale = rng.uniform(0.60, 1.00)
            cw = max(32.0, W0 * scale)
            ch = max(32.0, H0 * scale)
            ox = rng.uniform(0.0, max(0.0, W0 - cw))
            oy = rng.uniform(0.0, max(0.0, H0 - ch))
            new_boxes, new_cats = [], []
            for (x1, y1, x2, y2), c in zip(boxes_xyxy, cats):
                orig_area = max(1.0, (x2 - x1) * (y2 - y1))
                nx1 = max(0.0, min(cw, x1 - ox))
                ny1 = max(0.0, min(ch, y1 - oy))
                nx2 = max(0.0, min(cw, x2 - ox))
                ny2 = max(0.0, min(ch, y2 - oy))
                nw, nh = nx2 - nx1, ny2 - ny1
                if nw > 2.0 and nh > 2.0 and (nw * nh) / orig_area >= 0.40:
                    new_boxes.append([nx1, ny1, nx2, ny2])
                    new_cats.append(c)
            if len(new_boxes) > 0 or len(boxes_xyxy) == 0:
                im = im.crop((int(ox), int(oy), int(ox + cw), int(oy + ch)))
                W0, H0 = float(im.width), float(im.height)
                boxes_xyxy, cats = new_boxes, new_cats

        if rng.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
            boxes_xyxy = [[W0 - x2, y1, W0 - x1, y2] for (x1, y1, x2, y2) in boxes_xyxy]

        if rng.random() < 0.5:
            im = self.jitter(im)

        x_dino = torch.from_numpy(np.array(im.resize((self.dino_size, self.dino_size), Image.BILINEAR))).permute(2, 0, 1).float().div_(255.0)
        box_l = []
        for x1, y1, x2, y2 in boxes_xyxy:
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            cx = max(0.0, min(1.0, (x1 + 0.5 * bw) / max(W0, 1.0)))
            cy = max(0.0, min(1.0, (y1 + 0.5 * bh) / max(H0, 1.0)))
            box_l.append([cx, cy, max(1e-4, min(1.0, bw / max(W0, 1.0))), max(1e-4, min(1.0, bh / max(H0, 1.0)))])

        return x_dino, {
            "class_labels": torch.tensor(cats, dtype=torch.long),
            "boxes": torch.tensor(box_l, dtype=torch.float32).reshape(-1, 4),
        }


class COCODetFTDS(Dataset):
    def __init__(self, coco_dir: str, idx_to_coco_id: list[int], exclude_ids: set[int], max_shards: int = 40, dino_size: int = 700):
        self.idx_to_coco_id = idx_to_coco_id
        self.dino_size = dino_size
        self.rows = []
        for fp in sorted(glob.glob(f"{coco_dir}/data/train-*.parquet"))[:max_shards]:
            t = pq.read_table(fp, columns=["image_id", "image", "width", "height", "objects"])
            for r in t.to_pylist():
                if int(r["image_id"]) in exclude_ids:
                    continue
                self.rows.append(r)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = float(r["width"]), float(r["height"])
        flip = torch.rand(1).item() < 0.5
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        x_dino = torch.from_numpy(np.array(im.resize((self.dino_size, self.dino_size), Image.BILINEAR))).permute(2, 0, 1).float().div_(255.0)
        objs = r["objects"]
        cls_l, box_l = [], []
        for ci, bx in zip(objs["category"], objs["bbox"]):
            x1, y1, x2, y2 = [float(v) for v in bx]
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue
            cx = (x1 + 0.5 * bw) / max(w, 1.0)
            cy = (y1 + 0.5 * bh) / max(h, 1.0)
            if flip:
                cx = 1.0 - cx
            cls_l.append(self.idx_to_coco_id[int(ci)])
            box_l.append([max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)), max(1e-4, min(1.0, bw / max(w, 1.0))), max(1e-4, min(1.0, bh / max(h, 1.0)))])
        return x_dino, {
            "class_labels": torch.tensor(cls_l, dtype=torch.long),
            "boxes": torch.tensor(box_l, dtype=torch.float32).reshape(-1, 4),
        }


def collate_det(batch):
    return torch.stack([b[0] for b in batch], 0), [b[1] for b in batch]


class CyclicLoader:
    def __init__(self, loader: DataLoader, sampler: DistributedSampler | None) -> None:
        self.loader = loader
        self.sampler = sampler
        self.epoch = 0
        self._it = None

    def next_batch(self):
        if self._it is None:
            if self.sampler is not None:
                self.sampler.set_epoch(self.epoch)
            self._it = iter(self.loader)
        try:
            return next(self._it)
        except StopIteration:
            self.epoch += 1
            if self.sampler is not None:
                self.sampler.set_epoch(self.epoch)
            self._it = iter(self.loader)
            return next(self._it)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    msd = model.state_dict()
    for k, v in ema_model.state_dict().items():
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(msd[k].detach().to(v.dtype), alpha=1.0 - decay)
        else:
            v.copy_(msd[k])


class SemanticRefineHead(nn.Module):
    def __init__(self, m2f: Mask2FormerForUniversalSegmentation) -> None:
        super().__init__()
        self.tm = m2f.model.transformer_module
        self.cls = m2f.class_predictor
        self.refine = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.GroupNorm(32, 256),
            nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, ms_feats: list[torch.Tensor], mask_feat: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        mf = mask_feat + self.refine(mask_feat)
        tm_out = self.tm(multi_scale_features=ms_feats, mask_features=mf)
        cls_logits = self.cls(tm_out.last_hidden_state)
        cls_probs = cls_logits.softmax(-1)[..., :-1]
        msk_probs = tm_out.masks_queries_logits[-1].sigmoid()
        sem_score = torch.einsum("bqc,bqhw->bchw", cls_probs.float(), msk_probs.float())
        sem_prob = sem_score / sem_score.sum(dim=1, keepdim=True).clamp(min=1e-6)
        sem_logp = torch.log(sem_prob.clamp(min=1e-6))
        sem_logp = F.interpolate(sem_logp, size=out_hw, mode="bilinear", align_corners=False)
        return F.log_softmax(sem_logp, dim=1)


class DETRFTHeadModule(nn.Module):
    def __init__(self, detr: DetrForObjectDetection, start_layer: int, grid_hw: tuple[int, int], use_conv_stem: bool = True):
        super().__init__()
        self.grid_hw = grid_hw
        self.conv_stem = None
        if use_conv_stem:
            self.conv_stem = nn.Sequential(
                nn.Conv2d(256, 256, 3, padding=1, groups=8),
                nn.GroupNorm(16, 256),
                nn.GELU(),
                nn.Conv2d(256, 256, 3, padding=1, groups=8),
                nn.GroupNorm(16, 256),
                nn.GELU(),
                nn.Conv2d(256, 256, 1),
            )
            nn.init.zeros_(self.conv_stem[-1].weight)
            nn.init.zeros_(self.conv_stem[-1].bias)
        self.enc_tail = nn.ModuleList([copy.deepcopy(detr.model.encoder.layers[li]) for li in range(start_layer, 6)])
        self.decoder = copy.deepcopy(detr.model.decoder)
        self.query_pos = copy.deepcopy(detr.model.query_position_embeddings)
        self.cls_head = copy.deepcopy(detr.class_labels_classifier)
        self.box_head = copy.deepcopy(detr.bbox_predictor)
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, feat: torch.Tensor, f_pos: torch.Tensor, f_msk: torch.Tensor):
        h = feat
        if self.conv_stem is not None:
            B, T, D = h.shape
            H, W = self.grid_hw
            hm = h.transpose(1, 2).reshape(B, D, H, W)
            h = h + self.conv_stem(hm).reshape(B, D, T).transpose(1, 2)
        for layer in self.enc_tail:
            h = layer(h, attention_mask=None, object_queries=f_pos)[0]
        bsz = h.shape[0]
        q_pos = self.query_pos.weight.unsqueeze(0).expand(bsz, -1, -1)
        dec = self.decoder(
            inputs_embeds=torch.zeros_like(q_pos),
            encoder_hidden_states=h,
            encoder_attention_mask=f_msk,
            object_queries=f_pos,
            query_position_embeddings=q_pos,
            output_hidden_states=True,
        )
        hs = torch.stack(dec.hidden_states[1:], dim=0)
        return self.cls_head(hs), self.box_head(hs).sigmoid()


class DPTFullWrap(nn.Module):
    def __init__(self, dpt):
        super().__init__()
        self.neck = copy.deepcopy(dpt.neck)
        self.head = copy.deepcopy(dpt.head)
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, hs_list, ph, pw):
        return self.head(self.neck(hs_list, patch_height=ph, patch_width=pw), patch_height=ph, patch_width=pw)


def compute_miou_from_cm(cm: np.ndarray) -> dict[str, float]:
    diag = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=1) + cm.sum(axis=0) - diag
    valid = union > 0
    iou = np.where(valid, diag / np.maximum(union, 1.0), 0.0)
    miou = float(iou[valid].mean()) * 100.0 if valid.any() else 0.0
    pacc = float(diag.sum() / max(cm.sum(), 1.0)) * 100.0
    return {"mIoU": round(miou, 2), "pixel_acc": round(pacc, 2)}


def update_cm(cm: np.ndarray, pred: np.ndarray, gt: np.ndarray, num_classes: int = 150) -> None:
    mask = (gt >= 0) & (gt < num_classes)
    if not mask.any():
        return
    idx = gt[mask].astype(np.int64) * num_classes + pred[mask].astype(np.int64)
    cm += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


@torch.no_grad()
def decode_m2f_semantic(m2f, ms_feats: list[torch.Tensor], mask_feat: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    tm = m2f.model.transformer_module(multi_scale_features=ms_feats, mask_features=mask_feat)
    cls_probs = m2f.class_predictor(tm.last_hidden_state).softmax(-1)[..., :-1]
    msk_probs = tm.masks_queries_logits[-1].sigmoid()
    sem = torch.einsum("bqc,bqhw->bchw", cls_probs.float(), msk_probs.float())
    sem = F.interpolate(sem, size=out_hw, mode="bilinear", align_corners=False)
    return sem.argmax(dim=1)


def eval_coco_subset(coco_gt, sub_ids, preds):
    from pycocotools.cocoeval import COCOeval
    if not preds:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0}
    dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, dt, "bbox")
    ev.params.imgIds = sub_ids
    ev.evaluate()
    ev.accumulate()
    with contextlib.redirect_stdout(io.StringIO()):
        ev.summarize()
    s = ev.stats
    return {
        "mAP": round(s[0] * 100, 2),
        "AP50": round(s[1] * 100, 2),
        "AP75": round(s[2] * 100, 2),
        "APs": round(s[3] * 100, 2),
        "APm": round(s[4] * 100, 2),
        "APl": round(s[5] * 100, 2),
    }


def _unwrap_depth_sample(s):
    rgb, gt = (s[1], s[2]) if len(s) == 3 else (s[0], s[1])
    if not isinstance(rgb, np.ndarray):
        rgb = np.asarray(rgb, dtype=np.uint8)
    if not isinstance(gt, np.ndarray):
        gt = np.asarray(gt, dtype=np.float32)
    return rgb, gt.astype(np.float32)


def load_nyuv2_gt(d: str):
    return [_unwrap_depth_sample(s) for s in _edg.iter_nyuv2_samples(d)]


def load_kitti_gt(d: str):
    return [_unwrap_depth_sample(s) for s in _edg.iter_kitti_samples(d)]


@torch.no_grad()
def eval_deit_in100(anchor, deit, bridge, r0_std, r1_std, val_loader, in100_to_in1k, device, steps_list=(1, 2, 10)):
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    in1k_sub = in100_to_in1k.to(device)
    res = {}
    o100, total = 0, 0
    c100 = {n: 0 for n in steps_list}
    c1k = {n: 0 for n in steps_list}
    cos_s = {n: 0.0 for n in steps_list}

    for x01, lbl in val_loader:
        x01 = x01.to(device, non_blocking=True)
        lbl = lbl.to(device, non_blocking=True)
        gt1k = in1k_sub[lbl]
        bsz = x01.shape[0]
        x_n = (x01 - im_m) / im_s
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            c, pt = anchor(x_n)
            r0 = torch.cat([c, multi_scale_sample(pt, (14, 14))], dim=1).float()
            r1 = deit.forward_features(x_n).float()
            o_log = deit.forward_head(r1.to(torch.bfloat16)).float()
            o100 += (o_log[:, in1k_sub].argmax(-1) == lbl).sum().item()
            r0_n = r0 * (r1_std / max(r0_std, 1e-6))
            tids = torch.zeros(bsz, dtype=torch.long, device=device)
            sids = torch.zeros(bsz, dtype=torch.long, device=device)
            for n in steps_list:
                rg = euler_sample(lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(), r0_n, num_steps=n)
                plog = deit.forward_head(rg.to(torch.bfloat16)).float()
                c100[n] += (plog[:, in1k_sub].argmax(-1) == lbl).sum().item()
                c1k[n] += (plog.argmax(-1) == gt1k).sum().item()
                cos_s[n] += F.cosine_similarity(rg, r1, dim=-1).mean().item() * bsz
        total += bsz

    res["oracle_100way"] = round(100.0 * o100 / max(total, 1), 2)
    for n in steps_list:
        res[f"step{n}"] = {
            "acc_100way": round(100.0 * c100[n] / max(total, 1), 2),
            "acc_1000way": round(100.0 * c1k[n] / max(total, 1), 2),
            "cos": round(cos_s[n] / max(total, 1), 4),
        }
    return res


@torch.no_grad()
def eval_universal_ade20k(anchor, m2f, bridge, m2f_q, r0_stds, r1_stds, val_loader, device, steps_list=(1, 2, 10), max_batches=0):
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    cm_b = {n: np.zeros((150, 150), dtype=np.int64) for n in steps_list}
    for bi, (x512, gt) in enumerate(val_loader):
        if max_batches > 0 and bi >= max_batches:
            break
        x512 = x512.to(device, non_blocking=True)
        bsz = x512.shape[0]
        x504 = F.interpolate(x512, size=(504, 504), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, pat = anchor((x504 - im_m) / im_s)
            r0_by = {(16, 16): multi_scale_sample(pat, (16, 16)).float(), (32, 32): multi_scale_sample(pat, (32, 32)).float()}
            for n in steps_list:
                gen_maps = []
                for k in range(4):
                    slot = 7 + k
                    gh, gw = M2F_GRIDS[k]
                    r0_n = r0_by[(gh, gw)] * (r1_stds[slot] / max(r0_stds[slot], 1e-6))
                    tids = torch.full((bsz,), slot, dtype=torch.long, device=device)
                    sids = torch.full((bsz,), M2F_SCALES[k], dtype=torch.long, device=device)
                    rg = euler_sample(lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(), r0_n, num_steps=n)
                    f256 = (rg @ m2f_q).transpose(1, 2).reshape(bsz, 256, gh, gw).to(torch.bfloat16)
                    th, tw = M2F_TARGETS[k]
                    if (gh, gw) != (th, tw):
                        f256 = F.interpolate(f256, size=(th, tw), mode="bilinear", align_corners=False)
                    gen_maps.append(f256)
                pred = decode_m2f_semantic(m2f, gen_maps[:3], gen_maps[3], (512, 512))
                update_cm(cm_b[n], pred.cpu().numpy(), gt.numpy())
    return {f"step{n}": compute_miou_from_cm(cm_b[n]) for n in steps_list}

# Re-exports for training/eval convenience

from visual_bridge.data.imagenet100_map import build_in100_to_in1k_map  # noqa: F401


def load_parquet_image_bytes_with_ids(
    directory: str,
    pattern: str,
    max_items: int = 0,
    exclude_image_ids: set[int] | None = None,
) -> tuple[list[bytes], list[int]]:
    """Load (image_bytes, image_id) pairs from COCO-format parquet shards with optional ID exclusion."""
    out_bytes: list[bytes] = []
    out_ids: list[int] = []
    for fp in sorted(glob.glob(f"{directory}/data/{pattern}")):
        t = pq.read_table(fp, columns=["image_id", "image"])
        for cid, item in zip(t["image_id"].to_pylist(), t["image"].to_pylist()):
            iid = int(cid)
            if exclude_image_ids and iid in exclude_image_ids:
                continue
            out_bytes.append(item["bytes"] if isinstance(item, dict) else item)
            out_ids.append(iid)
            if max_items > 0 and len(out_bytes) >= max_items:
                return out_bytes, out_ids
    return out_bytes, out_ids


def load_karpathy_train_captions(
    karpathy_dir: str,
    allowed_splits: tuple[str, ...] = ("train", "restval"),
    exclude_ids: set[int] | None = None,
) -> dict[int, list[str]]:
    """Strictly load COCO Karpathy training captions, refusing any overlap with excluded test IDs."""
    if not karpathy_dir or not os.path.isdir(karpathy_dir):
        raise RuntimeError(f"Karpathy annotation directory does not exist: {karpathy_dir!r}")
    files = sorted(glob.glob(f"{karpathy_dir}/**/coco.parquet", recursive=True)) or sorted(
        glob.glob(f"{karpathy_dir}/**/*.parquet", recursive=True)
    )
    if not files:
        raise RuntimeError(f"No Karpathy parquet files found under {karpathy_dir!r}")
    allowed = {s.strip().lower() for s in allowed_splits}
    cap_map: dict[int, list[str]] = {}
    for fp in files:
        tbl = pq.read_table(fp, columns=["cocoid", "split", "sentences"])
        for cid, sp, sents in zip(
            tbl["cocoid"].to_pylist(), tbl["split"].to_pylist(), tbl["sentences"].to_pylist()
        ):
            if str(sp).strip().lower() not in allowed:
                continue
            iid = int(cid)
            if exclude_ids and iid in exclude_ids:
                raise RuntimeError(
                    f"Karpathy hygiene violation: image_id={iid} is in both allowed_splits={allowed_splits} and exclude_ids!"
                )
            clean_sents = [str(s).strip() for s in (sents or []) if str(s).strip()]
            if clean_sents:
                cap_map[iid] = clean_sents
    if not cap_map:
        raise RuntimeError(f"Loaded 0 captions for allowed_splits={allowed_splits} under {karpathy_dir!r}")
    return cap_map


class KarpathyCaptionByteDataset(Dataset):
    """Strictly leak-free COCO image-caption dataset for CLIP cross-modal distillation."""

    def __init__(
        self,
        img_bytes: list[bytes],
        img_ids: list[int],
        cap_map: dict[int, list[str]],
        out_size: int = 224,
        rrc_scale: tuple[float, float] = (0.82, 1.0),
    ) -> None:
        import random as _random
        self._random = _random
        self.items: list[tuple[bytes, list[str]]] = []
        for b, iid in zip(img_bytes, img_ids):
            caps = cap_map.get(int(iid))
            if caps:
                self.items.append((b, caps))
        if not self.items:
            raise RuntimeError("KarpathyCaptionByteDataset matched 0 images against cap_map!")
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(out_size, scale=rrc_scale, ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        raw, caps = self.items[idx]
        im = self.tf(Image.open(io.BytesIO(raw)).convert("RGB"))
        cap = caps[self._random.randrange(len(caps))]
        return im, cap
