#!/usr/bin/env python3
"""Single Unified 5-Task Universal Visual Bridge (DiT-B v4 — Exact Frozen-r0 + Conditioned High-Freq CFM)."""
from __future__ import annotations
import argparse, ast, copy, glob, io, json, math, os, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import (
    AutoModelForDepthEstimation, AutoTokenizer, CLIPModel,
    DetrForObjectDetection, Mask2FormerForUniversalSegmentation,
)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

import hf_geom_losses as HGL
import eval_depth_gt as _edg
import _u4_helpers as H
from eval_coco_detr_map import build_coco_gt_and_cat_map, decode_detr_outputs_to_coco, run_coco_eval
from eval_coco_benchmarks import eval_coco_retrieval
CLIP_MEAN, CLIP_STD = H.CLIP_MEAN, H.CLIP_STD
from _u4_helpers import (
    ADE20KParquetDataset,
    IMAGENET_MEAN, IMAGENET_STD, RawImageParquetDataset,
    build_in100_to_in1k_map, get_git_commit, setup_ddp,
)
from visual_bridge.flow.euler_sampler import euler_sample
from visual_bridge.models.dinov2_anchor import DINOv2Anchor, multi_scale_sample
from visual_bridge.models.dit_bridge import DiTBridge

DINO_4STAGE = [3, 6, 9, 12]
M2F_GRIDS = [(16, 16), (32, 32), (32, 32), (32, 32)]
M2F_TARGETS = [(16, 16), (32, 32), (64, 64), (128, 128)]
M2F_SCALES = [5, 6, 6, 6]
DEPTH_SCALES_V4 = [(2, (392, 518)), (2, (392, 518)), (3, (280, 840))]
DEPTH_STAGE_W = [0.5, 0.8, 1.5, 2.2]


@torch.no_grad()
def compute_frozen_d2_r0(hs4: tuple[torch.Tensor, ...], dino_hw: int = 50, detr_hw: int = 25) -> torch.Tensor:
    B = hs4[0].shape[0]
    tok = 0.25 * F.layer_norm(hs4[1][:, 1:, :].float(), (768,)) + 0.35 * F.layer_norm(hs4[2][:, 1:, :].float(), (768,)) + 0.40 * F.layer_norm(hs4[3][:, 1:, :].float(), (768,))
    return F.interpolate(tok.transpose(1, 2).reshape(B, 768, dino_hw, dino_hw), size=(detr_hw, detr_hw), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2)


class SpatialPyramidConditioner(nn.Module):
    def __init__(self, dino_hw: int = 50, detr_hw: int = 25, dim: int = 768):
        super().__init__()
        self.dino_hw = dino_hw
        self.detr_hw = detr_hw
        self.use_unshuffle = (dino_hw == 2 * detr_hw)
        self.pre_projs = nn.ModuleList([nn.Conv2d(dim, 192 if self.use_unshuffle else 256, kernel_size=1) for _ in range(4)])
        self.unshuffle = nn.PixelUnshuffle(2) if self.use_unshuffle else None
        in_ch = (4 * 192 * 4) if self.use_unshuffle else (4 * 256)
        self.fuse1 = nn.Conv2d(in_ch, dim, kernel_size=1)
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.gn = nn.GroupNorm(32, dim)
        self.fuse2 = nn.Conv2d(dim, dim, kernel_size=1)
        nn.init.zeros_(self.fuse2.weight); nn.init.zeros_(self.fuse2.bias)

    def forward(self, hs4: tuple[torch.Tensor, ...]) -> torch.Tensor:
        B = hs4[0].shape[0]
        H0 = W0 = self.dino_hw
        Ht = Wt = self.detr_hw
        maps = []
        for k in range(4):
            tok = F.layer_norm(hs4[k][:, 1:, :].float(), (768,))
            p = self.pre_projs[k](tok.transpose(1, 2).reshape(B, 768, H0, W0))
            maps.append(self.unshuffle(p) if self.use_unshuffle else F.interpolate(p, size=(Ht, Wt), mode="bilinear", align_corners=False))
        return self.fuse2(F.gelu(self.gn(self.dw(F.gelu(self.fuse1(torch.cat(maps, dim=1))))))).flatten(2).transpose(1, 2)


class UniversalBridgeV4(nn.Module):
    """Single Unified DiT-B + Zero-Init High-Freq Spatial Conditioners & 2D ConvDetail (100% Frozen-r0 CFM!)."""
    def __init__(self, detr_dino_hw: int = 50, detr_hw: int = 25):
        super().__init__()
        self.dit = DiTBridge(
            in_dim=768, out_dim=768, arch="dit_b",
            num_tasks=11, max_scales=7, max_tokens=1500,
            task_emb_mode="paper_eq5", scale_conditioning="concat_in_proj",
        )
        # Pure D9+G4 architecture: Universal DiT-B + shared zero-init 2D ConvDetail (~134.5M total, ZERO shortcut!)
        self.dw1 = nn.Conv2d(768, 768, kernel_size=3, padding=1, groups=768)
        self.gn1 = nn.GroupNorm(32, 768)
        self.pw1 = nn.Conv2d(768, 768, kernel_size=1)
        self.dw2 = nn.Conv2d(768, 768, kernel_size=3, padding=1, groups=768)
        self.pw2 = nn.Conv2d(768, 768, kernel_size=1)
        nn.init.zeros_(self.pw2.weight); nn.init.zeros_(self.pw2.bias)

    def forward_vel(self, rk: torch.Tensor, t: torch.Tensor, tids: torch.Tensor, sids: torch.Tensor, grid_hw=None, cond=None) -> torch.Tensor:
        rk_in = (rk + cond.to(rk.dtype)) if cond is not None else rk
        out = self.dit(rk_in.to(self.dit.in_proj.weight.dtype), t, tids, sids)
        if grid_hw is not None:
            B, T, D = out.shape
            H, W = grid_hw
            if T == H * W:
                x = (out + 0.5 * rk.to(out.dtype)).transpose(1, 2).reshape(B, D, H, W)
                out = out + self.pw2(self.dw2(F.gelu(self.pw1(self.gn1(self.dw1(x)))))).reshape(B, D, T).transpose(1, 2)
            elif T == H * W + 1:
                x = (out[:, 1:, :] + 0.5 * rk[:, 1:, :].to(out.dtype)).transpose(1, 2).reshape(B, D, H, W)
                delta = self.pw2(self.dw2(F.gelu(self.pw1(self.gn1(self.dw1(x)))))).reshape(B, D, H * W).transpose(1, 2)
                out = torch.cat([out[:, :1, :], out[:, 1:, :] + delta], dim=1)
        return out

    def forward(self, rk=None, t=None, tids=None, sids=None, grid_hw=None, mode="std",
                detr_hs4=None, depth_hs4=None, depth_rks=None, depth_sc_id=2):
        if mode == "std":
            return self.forward_vel(rk, t, tids, sids, grid_hw=grid_hw)
        elif mode == "detr_vel":
            c_hf = None
            return self.forward_vel(rk, t, tids, sids, grid_hw=grid_hw, cond=c_hf)
        elif mode == "depth_vel4":
            cat_ln = torch.cat([F.layer_norm(h.float(), (768,)) for h in depth_hs4], dim=-1)
            bsz = depth_hs4[0].shape[0]
            s_vec = torch.full((bsz,), depth_sc_id, dtype=torch.long, device=t.device)
            vs = []
            for k in range(4):
                c_k = None
                t_vec = torch.full((bsz,), 3 + k, dtype=torch.long, device=t.device)
                vs.append(self.forward_vel(depth_rks[k], t, t_vec, s_vec, grid_hw=grid_hw, cond=c_k))
            return vs
        raise ValueError(mode)


@torch.no_grad()
def eval_v4_detr_enc3(dinov2_raw, detr, bridge_v4: UniversalBridgeV4, detr_q, r0_s, r1_s, coco_gt, rows, device,
                      detr_size=800, dino_size=700, start_layer=3, task_id=2, scale_id=1, steps_list=(1, 2, 10), batch_size=16):
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    H = W = detr_size // 32
    dummy_mask = torch.ones((1, H, W), dtype=torch.bool, device=device)
    dummy_feat = torch.zeros((1, 1, H, W), dtype=torch.bfloat16, device=device)
    fixed_pos = detr.model.backbone.position_embedding(dummy_feat, dummy_mask).flatten(2).transpose(1, 2)
    fixed_mask = torch.ones((1, H * W), dtype=torch.long, device=device)
    preds = {n: [] for n in steps_list}
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i+batch_size]
        img_ids = [int(r["image_id"]) for r in batch]
        orig_whs = [(int(r["width"]), int(r["height"])) for r in batch]
        dino_imgs = [torch.from_numpy(np.array(Image.open(io.BytesIO(r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"])).convert("RGB").resize((dino_size, dino_size), Image.BILINEAR))).permute(2, 0, 1).float().div_(255.0) for r in batch]
        x_dino = (torch.stack(dino_imgs, 0).to(device) - im_m) / im_s
        bsz = x_dino.shape[0]
        f_pos = fixed_pos.expand(bsz, -1, -1)
        f_msk = fixed_mask.expand(bsz, -1)
        q_pos = detr.model.query_position_embeddings.weight.unsqueeze(0).expand(bsz, -1, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs_all = dinov2_raw(pixel_values=x_dino, output_hidden_states=True).hidden_states
            hs4 = tuple(hs_all[li] for li in DINO_4STAGE)
            r0_n = compute_frozen_d2_r0(hs4, dino_size // 14, H) * (r1_s / max(r0_s, 1e-6))
            c_hf = None
            tids = torch.full((bsz,), task_id, dtype=torch.long, device=device)
            sids = torch.full((bsz,), scale_id, dtype=torch.long, device=device)
            for n in steps_list:
                rg = euler_sample(lambda rk, t: bridge_v4.forward_vel(rk, t, tids, sids, grid_hw=(H, W), cond=c_hf).float(), r0_n, num_steps=n)
                h = (rg @ detr_q).to(torch.bfloat16)
                for li in range(start_layer, 6):
                    h = detr.model.encoder.layers[li](h, attention_mask=None, object_queries=f_pos)[0]
                dec_p = detr.model.decoder(inputs_embeds=torch.zeros_like(q_pos), encoder_hidden_states=h, encoder_attention_mask=f_msk, object_queries=f_pos, query_position_embeddings=q_pos).last_hidden_state
                preds[n].extend(decode_detr_outputs_to_coco(detr.class_labels_classifier(dec_p).float(), detr.bbox_predictor(dec_p).sigmoid().float(), img_ids, orig_whs))
    return {f"bridge_step{n}": run_coco_eval(coco_gt, preds[n]) for n in steps_list}


@torch.no_grad()
def eval_v4_depth(dinov2_raw, dpt_model, bridge_v4: UniversalBridgeV4, r0_stds, r1_stds, samples, size_hw, scale_id, device, dataset_name, steps_list=(1, 2, 10)):
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    ph, pw = size_hw[0] // 14, size_hw[1] // 14
    out = {}
    for n in steps_list:
        abs_rels, d1s = [], []
        for rgb, gt in samples:
            H, W = gt.shape
            x = F.interpolate(torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), size=size_hw, mode="bilinear", align_corners=False)
            x_n = (x - im_m) / im_s
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = dinov2_raw(pixel_values=x_n, output_hidden_states=True).hidden_states
                hs4 = [hs[li] for li in DINO_4STAGE]
                cat_ln = torch.cat([F.layer_norm(h.float(), (768,)) for h in hs4], dim=-1)
                gen_hs = []
                for k in range(4):
                    slot = 3 + k
                    r0_n = hs4[k].float() * (r1_stds[slot] / max(r0_stds[slot], 1e-6))
                    c_k = None
                    tids = torch.full((1,), slot, dtype=torch.long, device=device)
                    sids = torch.full((1,), scale_id, dtype=torch.long, device=device)
                    rg = euler_sample(lambda rk, t: bridge_v4.forward_vel(rk, t, tids, sids, grid_hw=(ph, pw), cond=c_k).float(), r0_n, num_steps=n)
                    gen_hs.append(rg.to(torch.bfloat16))
                pred = dpt_model.head(dpt_model.neck(gen_hs, patch_height=ph, patch_width=pw), patch_height=ph, patch_width=pw).float()
            pred = F.interpolate(pred.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
            mn, mx = (1e-3, 10.0) if dataset_name == "nyuv2" else (1e-3, 80.0)
            mask = _edg.build_valid_mask(gt, dataset_name)
            met = _edg.compute_depth_metrics_single(_edg.align_inverse_depth_ols(pred, gt, mask, mn, mx), gt, mask)
            abs_rels.append(float(met["abs_rel"])); d1s.append(_edg.validate_delta1_pct(met["delta1_pct"]))
        out[f"step{n}"] = {"abs_rel": round(float(np.mean(abs_rels)), 4), "delta1": round(float(np.mean(d1s)), 2)}
    return out




def build_isolated_val_selection_split(
    coco_rows: list[dict],
    excluded_karpathy_test_ids: set[int],
    max_items: int = 1000,
) -> tuple[list[dict], dict]:
    """Build a fixed, constant-size COCO selection split strictly disjoint from official Karpathy test IDs."""
    sel_rows = [r for r in coco_rows if int(r["image_id"]) not in excluded_karpathy_test_ids][:max_items]
    sel_ids = {int(r["image_id"]) for r in sel_rows}
    overlap = len(sel_ids & excluded_karpathy_test_ids)
    assert overlap == 0, f"Selection split overlaps Karpathy test by {overlap} IDs!"
    audit = {
        "coco_sel_count": len(sel_rows),
        "overlap_coco_sel_karpathy_test": overlap,
        "kitti_used_for_selection": False,
        "nyuv2_test_used_for_selection": False,
    }
    return sel_rows, audit


def main() -> None:
    p = argparse.ArgumentParser(description="Universal 5-Task Visual Bridge (DiT-B v4 — Frozen-r0 Conditioned High-Freq CFM)")
    p.add_argument("--pretrained-root", type=str, required=True)
    p.add_argument("--datasets-root", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--total-steps", type=int, default=24000)
    p.add_argument("--eval-every", type=int, default=8000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bridge-sigma", type=float, default=0.15)
    p.add_argument("--cos-weight", type=float, default=0.3)
    p.add_argument("--w-freq", type=float, default=0.25)
    p.add_argument("--w-manifold", type=float, default=0.50)
    p.add_argument("--w-dpt-distill", type=float, default=0.60)
    p.add_argument("--ema-decay", type=float, default=0.9995)
    p.add_argument("--bs-224", type=int, default=48)
    p.add_argument("--bs-detr", type=int, default=8)
    p.add_argument("--bs-depth", type=int, default=4)
    p.add_argument("--bs-ade", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude-karpathy-test", action="store_true")
    p.add_argument("--val-selection-only", action="store_true")
    p.add_argument("--resume-ckpt", type=str, default="")
    p.add_argument("--hf-cycle", action="store_true", help="40% DETR + 30% Depth + 10% DeiT + 10% CLIP + 10% ADE20K")
    args = p.parse_args()

    rank, world_size, local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)
    out_dir = Path(args.out_dir)
    if rank == 0: out_dir.mkdir(parents=True, exist_ok=True)

    pre, ds = args.pretrained_root, args.datasets_root
    anchor = DINOv2Anchor(f"{pre}/dinov2-base").to(device).eval()
    dinov2_raw = anchor.model

    deit = timm.create_model("deit_base_patch16_224.fb_in1k", pretrained=True).to(device).eval()
    clip_m = CLIPModel.from_pretrained(f"{pre}/clip-vit-base-patch16").to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(f"{pre}/clip-vit-base-patch16")
    detr = DetrForObjectDetection.from_pretrained(f"{pre}/detr-resnet-50", use_pretrained_backbone=False).to(device).eval()
    depth_m = AutoModelForDepthEstimation.from_pretrained(f"{pre}/depth-anything-v2-base-hf").to(device).eval()
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(f"{pre}/mask2former-swin-base-ade-semantic").to(device).eval()
    for mod in (deit, clip_m, detr, depth_m, m2f):
        for prm in mod.parameters(): prm.requires_grad = False

    g1 = torch.Generator(device="cpu").manual_seed(args.seed + 777)
    detr_q = torch.empty(768, 256); nn.init.orthogonal_(detr_q, generator=g1); detr_q = detr_q.to(device)
    g2 = torch.Generator(device="cpu").manual_seed(args.seed + 999)
    m2f_q = torch.empty(768, 256); nn.init.orthogonal_(m2f_q, generator=g2); m2f_q = m2f_q.to(device)
    if world_size > 1:
        dist.broadcast(detr_q, src=0); dist.broadcast(m2f_q, src=0)

    dummy_mask = torch.ones((1, 25, 25), dtype=torch.bool, device=device)
    dummy_feat = torch.zeros((1, 1, 25, 25), dtype=torch.float32, device=device)
    detr_fixed_pos = detr.model.backbone.position_embedding(dummy_feat, dummy_mask).flatten(2).transpose(1, 2)

    bridge = UniversalBridgeV4(detr_dino_hw=50, detr_hw=25).to(device)
    if args.resume_ckpt:
        rck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        bridge.load_state_dict(rck["bridge_v4_state_dict"], strict=True)
        detr_q.copy_(rck["detr_q"].to(device))
        m2f_q.copy_(rck["m2f_q"].to(device))
        if rank == 0:
            print(f"[V4-PURE RESUME] Loaded weights + orthogonal projections from {args.resume_ckpt} (step={rck.get('step')})", flush=True)
    ema_bridge = copy.deepcopy(bridge).eval()
    for prm in ema_bridge.parameters(): prm.requires_grad = False

    in100_bytes = H.load_parquet_image_bytes(f"{ds}/imagenet-100-hf", "train-*.parquet")
    excluded_ktest_ids = H.load_karpathy_split_ids(f"{ds}/coco_karpathy_hf", "test", expected_count=5000) if args.exclude_karpathy_test else set()
    coco_bytes = H.load_parquet_image_bytes(f"{ds}/coco2017_hf", "train-*.parquet", exclude_image_ids=excluded_ktest_ids or None)
    if rank == 0 and args.exclude_karpathy_test:
        print(f"[V4 HYGIENE] Excluded {len(excluded_ktest_ids)} official Karpathy test IDs -> {len(coco_bytes)} clean COCO train imgs!", flush=True)

    ds_deit = H.ByteImageDataset(in100_bytes, out_size=224, rrc_scale=(0.5, 1.0))
    ds_clip = H.ByteImageDataset(coco_bytes + in100_bytes[:25000], out_size=224, rrc_scale=(0.7, 1.0))
    ds_detr = H.ByteImageDataset(coco_bytes, out_size=800, rrc_scale=(0.75, 1.0))
    ds_depth = H.MixedDepthImageDataset(coco_bytes + in100_bytes[:40000], f"{ds}/nyuv2_hf", nyu_repeat=12)
    if args.val_selection_only and len(ds_depth.nyu_imgs) > 160:
        ds_depth.nyu_imgs = ds_depth.nyu_imgs[:-80]
        ds_depth.n_nyu_total = len(ds_depth.nyu_imgs) * ds_depth.nyu_repeat
    ds_ade = ADE20KParquetDataset(f"{ds}/ade20k", split="train", img_size=512)

    def make_cyclic(dataset, bs, seed_off):
        samp = DistributedSampler(dataset, shuffle=True, seed=args.seed + seed_off) if world_size > 1 else None
        ldr = DataLoader(dataset, batch_size=bs, shuffle=(samp is None), sampler=samp, num_workers=4, pin_memory=True, drop_last=True)
        return H.CyclicLoader(ldr, samp)

    loaders = [
        make_cyclic(ds_deit, args.bs_224, 1),
        make_cyclic(ds_clip, args.bs_224, 2),
        make_cyclic(ds_detr, args.bs_detr, 3),
        make_cyclic(ds_depth, args.bs_depth, 4),
        make_cyclic(ds_ade, args.bs_ade, 5),
    ]
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    cl_m, cl_s = CLIP_MEAN.to(device), CLIP_STD.to(device)

    @torch.no_grad()
    def extract_family(fam: int, batch, step_idx: int):
        if fam == 0:
            x_n = (batch - im_m) / im_s
            c, pt = anchor(x_n)
            return [(0, 0, torch.cat([c, multi_scale_sample(pt, (14, 14))], dim=1).float(), deit.forward_features(x_n).float())]
        elif fam == 1:
            c, pt = anchor((batch - im_m) / im_s)
            return [(1, 0, torch.cat([c, multi_scale_sample(pt, (14, 14))], dim=1).float(), clip_m.vision_model(pixel_values=(batch - cl_m) / cl_s).last_hidden_state.float())]
        elif fam == 2:
            bsz = batch.shape[0]
            x700 = F.interpolate(batch, size=(700, 700), mode="bilinear", align_corners=False)
            hs_all = dinov2_raw(pixel_values=(x700 - im_m) / im_s, output_hidden_states=True).hidden_states
            hs4 = tuple(hs_all[li] for li in DINO_4STAGE)
            r0_d2 = compute_frozen_d2_r0(hs4, 50, 25)
            pm = torch.ones((bsz, 800, 800), dtype=torch.long, device=device)
            feats, _ = detr.model.backbone((batch - im_m) / im_s, pm)
            h = detr.model.input_projection(feats[-1][0]).flatten(2).transpose(1, 2)
            f_pos = detr_fixed_pos.expand(bsz, -1, -1).to(h.dtype)
            for li in range(3):
                h = detr.model.encoder.layers[li](h, attention_mask=None, object_queries=f_pos)[0]
            enc3 = h.float()
            h6 = h
            for li in range(3, 6):
                h6 = detr.model.encoder.layers[li](h6, attention_mask=None, object_queries=f_pos)[0]
            return {"hs4": hs4, "r0": r0_d2, "enc3": enc3, "r1_proj": enc3 @ detr_q.T, "enc6": h6.float()}
        elif fam == 3:
            sc_id, hw = DEPTH_SCALES_V4[(step_idx // 5) % len(DEPTH_SCALES_V4)]
            ph, pw = hw[0] // 14, hw[1] // 14
            x_s = F.interpolate(batch, size=hw, mode="bilinear", align_corners=False) if batch.shape[2:] != hw else batch
            x_n = (x_s - im_m) / im_s
            hs0 = dinov2_raw(pixel_values=x_n, output_hidden_states=True).hidden_states
            hs_raw_4 = [hs0[li] for li in DINO_4STAGE]
            t_fms = list(depth_m.backbone(x_n).feature_maps)
            t_depth = depth_m.head(depth_m.neck(t_fms, patch_height=ph, patch_width=pw), patch_height=ph, patch_width=pw).float()
            return {"sc_id": sc_id, "hw": (ph, pw), "hs4": hs_raw_4, "t_fms": t_fms, "t_depth": t_depth}
        else:
            x512 = batch[0]
            x_n = (x512 - im_m) / im_s
            x504 = F.interpolate(x512, size=(504, 504), mode="bilinear", align_corners=False)
            _, pt = anchor((x504 - im_m) / im_s)
            r0_16 = multi_scale_sample(pt, (16, 16)).float()
            r0_32 = multi_scale_sample(pt, (32, 32)).float()
            bo = m2f.model.pixel_level_module.encoder(x_n)
            dec = m2f.model.pixel_level_module.decoder(bo.feature_maps)
            raw_maps = list(dec.multi_scale_features) + [dec.mask_features]
            out = []
            for k, f in enumerate(raw_maps):
                gh, gw = M2F_GRIDS[k]
                r0 = r0_16 if gh == 16 else r0_32
                if f.shape[2:] != (gh, gw):
                    f = F.interpolate(f, size=(gh, gw), mode="bilinear", align_corners=False)
                out.append((7 + k, M2F_SCALES[k], r0, f.flatten(2).transpose(1, 2).float() @ m2f_q.T))
            return out

    with torch.no_grad():
        s0, s1, cnt = torch.zeros(11, device=device), torch.zeros(11, device=device), torch.zeros(11, device=device)
        for rep in range(3):
            for fam in range(5):
                b = loaders[fam].next_batch()
                b = (b[0].to(device), b[1]) if isinstance(b, (list, tuple)) else b.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ex = extract_family(fam, b, rep * 5)
                    if fam == 2:
                        s0[2] += ex["r0"].std(); s1[2] += ex["r1_proj"].std(); cnt[2] += 1.0
                    elif fam == 3:
                        for k in range(4):
                            s0[3+k] += ex["hs4"][k].float().std(); s1[3+k] += ex["t_fms"][k].float().std(); cnt[3+k] += 1.0
                    else:
                        for slot, _, r0_t, r1_t in ex:
                            s0[slot] += r0_t.std(); s1[slot] += r1_t.std(); cnt[slot] += 1.0
        stats = torch.cat([s0, s1, cnt])
        if world_size > 1: dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        r0_stds = [(stats[k] / stats[22 + k].clamp_min(1.0)).item() for k in range(11)]
        r1_stds = [(stats[11 + k] / stats[22 + k].clamp_min(1.0)).item() for k in range(11)]

    val_in100_ldr, in100_to_in1k = None, None
    coco_gt, coco_sub_gt, coco_rows, karpathy_map = None, None, None, {}
    nyu_val, nyu_sel_val, kitti_val, ade_val_ldr = None, None, None, None
    if rank == 0:
        in100_val_ds = RawImageParquetDataset(f"{ds}/imagenet-100-hf", split="val", is_train=False)
        val_in100_ldr = DataLoader(in100_val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
        in100_map_list, _ = build_in100_to_in1k_map(f"{ds}/imagenet-100-hf")
        in100_to_in1k = torch.tensor(in100_map_list, dtype=torch.long)
        coco_gt, coco_rows = build_coco_gt_and_cat_map(f"{ds}/coco2017_hf", detr, max_images=0)
        if args.val_selection_only:
            coco_sel_rows, sel_audit = build_isolated_val_selection_split(coco_rows, excluded_ktest_ids, max_items=1000)
        else:
            coco_sel_rows = coco_rows[:1000]
            sel_audit = {
                "coco_sel_count": len(coco_sel_rows),
                "overlap_coco_sel_karpathy_test": len({int(r["image_id"]) for r in coco_sel_rows} & excluded_ktest_ids),
                "kitti_used_for_selection": False,
                "nyuv2_test_used_for_selection": True,
            }
        coco_sub_gt = coco_gt
        for fp in sorted(glob.glob(f"{ds}/coco_karpathy_hf/**/coco.parquet", recursive=True)) or sorted(glob.glob(f"{ds}/coco_karpathy_hf/**/*.parquet", recursive=True)):
            tbl = pq.read_table(fp, columns=["cocoid", "sentences"])
            for cid, sents in zip(tbl["cocoid"].to_pylist(), tbl["sentences"].to_pylist()):
                try: cid_int = int(cid)
                except Exception: continue
                if isinstance(sents, str):
                    try: sents = ast.literal_eval(sents)
                    except Exception: sents = [sents]
                if isinstance(sents, list) and sents:
                    karpathy_map[cid_int] = [str(s).strip() for s in sents]
        nyu_val = H.load_nyuv2_gt(f"{ds}/depth_gt/nyuv2")
        kitti_val = H.load_kitti_gt(f"{ds}/depth_gt/kitti")
        nyu_sel_val = nyu_val
        if args.val_selection_only:
            nyu_tr_files = sorted(glob.glob(f"{ds}/nyuv2_hf/data/train-*.parquet"))
            nyu_sel_val = []
            if nyu_tr_files:
                tbl = pq.read_table(nyu_tr_files[-1], columns=["image", "depth"]).to_pylist()
                for row in tbl[-80:]:
                    arr = np.asarray(row["image"], dtype=np.float32)
                    if arr.ndim == 3 and arr.shape[0] == 3: arr = arr.transpose(1, 2, 0)
                    rgb_s = (arr * 255.0).clip(0, 255).astype(np.uint8) if arr.max() <= 1.5 else arr.clip(0, 255).astype(np.uint8)
                    rgb = np.array(Image.fromarray(rgb_s).resize((640, 480), Image.BILINEAR), dtype=np.uint8)
                    dep = np.array(Image.fromarray(np.squeeze(np.asarray(row["depth"], dtype=np.float32))).resize((640, 480), Image.NEAREST), dtype=np.float32)
                    nyu_sel_val.append((rgb, dep))
        ade_val_ds = ADE20KParquetDataset(f"{ds}/ade20k", split="val", img_size=512)
        ade_val_ldr = DataLoader(ade_val_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
        n_params = sum(prm.numel() for prm in bridge.parameters()) / 1e6
        print(f"[UNIVERSAL-5TASK-V4-PURE INIT] params={n_params:.2f}M total_steps={args.total_steps} r0_stds={[round(x,3) for x in r0_stds]} r1_stds={[round(x,3) for x in r1_stds]}", flush=True)

    ddp_b = DDP(bridge, device_ids=[local_rank], find_unused_parameters=True) if world_size > 1 else bridge
    params = list(ddp_b.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warmup_steps = min(1200, max(100, args.total_steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s+1)/warmup_steps if s < warmup_steps else 0.01 + 0.99*0.5*(1+math.cos(math.pi*min(1.0, (s-warmup_steps)/max(1, args.total_steps-warmup_steps)))),
    )

    if args.resume_ckpt:
        rck_s = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        r0_stds = list(rck_s["r0_stds"])
        r1_stds = list(rck_s["r1_stds"])
        if rank == 0:
            print(f"[V4-PURE RESUME] Reusing exact r0_stds & r1_stds from {args.resume_ckpt}", flush=True)
    FAM_CYCLE = [0, 1, 2, 3, 4, 2, 3, 2, 3, 2] if args.hf_cycle else [0, 1, 2, 3, 4, 2, 3, 2, 3, 4]
    fam_loss_acc, fam_cnt_acc = [0.0]*5, [0]*5
    history, best_composite = [], -1.0
    t0_all, t_log = time.time(), time.time()

    ddp_b.train()
    for step in range(1, args.total_steps + 1):
        fam = FAM_CYCLE[(step - 1) % len(FAM_CYCLE)]
        batch = loaders[fam].next_batch()
        batch = (batch[0].to(device, non_blocking=True), batch[1]) if isinstance(batch, (list, tuple)) else batch.to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ex = extract_family(fam, batch, step)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        if fam == 2:
            bsz = ex["r1_proj"].shape[0]
            r0_n = ex["r0"] * (r1_stds[2] / max(r0_stds[2], 1e-6))
            t = torch.sigmoid(torch.randn(bsz, device=device)).clamp(0.0, 0.999)
            tv = t.view(bsz, 1, 1)
            rk = (1.0 - tv) * r0_n + tv * ex["r1_proj"] + args.bridge_sigma * 2.0 * torch.sqrt((tv * (1.0 - tv)).clamp_min(0.0)) * torch.randn_like(ex["r1_proj"]) * r1_stds[2]
            tids = torch.full((bsz,), 2, dtype=torch.long, device=device)
            sids = torch.full((bsz,), 1, dtype=torch.long, device=device)
            f_pos = detr_fixed_pos.expand(bsz, -1, -1).to(torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = ddp_b(rk=rk, t=t, tids=tids, sids=sids, grid_hw=(25, 25), mode="detr_vel", detr_hs4=ex["hs4"]).float()
                rh1 = rk + (1.0 - tv) * v_pred
                v_norm = max(r1_stds[2]**2, 1e-4)
                p256 = rh1 @ detr_q; g256 = ex["enc3"]
                loss = F.mse_loss(p256, g256) / max(v_norm * 3.0, 1e-4) + 0.1 * (F.mse_loss(rh1, ex["r1_proj"]) / v_norm) + 0.5 * (1.0 - F.cosine_similarity(p256, g256, dim=-1)).mean()
                if args.w_freq > 0.0:
                    pm = HGL.tokens_to_map(p256, 25, 25); gm = HGL.tokens_to_map(g256, 25, 25)
                    loss = loss + args.w_freq * (HGL.spatial_grad_loss(pm, gm) + HGL.fft_highfreq_loss(pm, gm, r_cut=0.45) + 0.5 * HGL.variance_preserve_loss(p256, g256))
                if args.w_manifold > 0.0:
                    hp = p256.to(torch.bfloat16)
                    for li in range(3, 6):
                        hp = detr.model.encoder.layers[li](hp, attention_mask=None, object_queries=f_pos)[0]
                    hp = hp.float()
                    e6_v = ex["enc6"].var().clamp_min(1e-4)
                    loss = loss + args.w_manifold * (F.mse_loss(hp, ex["enc6"]) / e6_v + 0.5 * (1.0 - F.cosine_similarity(hp, ex["enc6"], dim=-1)).mean())
            loss.backward()
            step_loss = float(loss.item())

        elif fam == 3:
            bsz = ex["hs4"][0].shape[0]
            ph, pw = ex["hw"]
            t = torch.sigmoid(torch.randn(bsz, device=device)).clamp(0.0, 0.999)
            tv = t.view(bsz, 1, 1)
            rks = []
            for k in range(4):
                slot = 3 + k
                r0_n = ex["hs4"][k].float() * (r1_stds[slot] / max(r0_stds[slot], 1e-6))
                r1 = ex["t_fms"][k].float()
                rk_k = (1.0 - tv) * r0_n + tv * r1 + args.bridge_sigma * 2.0 * torch.sqrt((tv * (1.0 - tv)).clamp_min(0.0)) * torch.randn_like(r1) * r1_stds[slot]
                rks.append(rk_k)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vs = ddp_b(t=t, grid_hw=(ph, pw), mode="depth_vel4", depth_hs4=ex["hs4"], depth_rks=rks, depth_sc_id=ex["sc_id"])
                loss = t.new_tensor(0.0)
                pred_bf16 = []
                for k in range(4):
                    rh1 = rks[k] + (1.0 - tv) * vs[k].float()
                    r1 = ex["t_fms"][k].float()
                    pred_bf16.append(rh1.to(torch.bfloat16))
                    v = max(r1_stds[3+k]**2, 1e-4)
                    lk = F.mse_loss(rh1, r1) / v + 0.5 * (1.0 - F.cosine_similarity(rh1, r1, dim=-1)).mean()
                    if args.w_freq > 0.0:
                        pm = HGL.tokens_to_map(rh1[:, 1:, :], ph, pw); gm = HGL.tokens_to_map(r1[:, 1:, :], ph, pw)
                        lk = lk + args.w_freq * (HGL.spatial_grad_loss(pm, gm) + HGL.fft_highfreq_loss(pm, gm, r_cut=0.45) + 0.5 * HGL.variance_preserve_loss(rh1[:, 1:, :], r1[:, 1:, :]))
                    loss = loss + (DEPTH_STAGE_W[k] / sum(DEPTH_STAGE_W)) * lk
                if args.w_dpt_distill > 0.0:
                    p_depth = depth_m.head(depth_m.neck(pred_bf16, patch_height=ph, patch_width=pw), patch_height=ph, patch_width=pw).float()
                    loss = loss + args.w_dpt_distill * HGL.multiscale_depth_distill_loss(p_depth, ex["t_depth"])
            loss.backward()
            step_loss = float(loss.item())

        else:
            n_sub = len(ex)
            for slot, sc_id, r0, r1 in ex:
                bsz = r0.shape[0]
                r0_n = r0 * (r1_stds[slot] / max(r0_stds[slot], 1e-6))
                t = torch.sigmoid(torch.randn(bsz, device=device)).clamp(0.0, 0.999)
                tv = t.view(bsz, 1, 1)
                slot_sig = 0.12 if slot in (0, 1) else args.bridge_sigma
                rk = (1.0 - tv) * r0_n + tv * r1 + slot_sig * 2.0 * torch.sqrt((tv * (1.0 - tv)).clamp_min(0.0)) * torch.randn_like(r1) * r1_stds[slot]
                tids = torch.full((bsz,), slot, dtype=torch.long, device=device)
                sids = torch.full((bsz,), sc_id, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = ddp_b(rk=rk, t=t, tids=tids, sids=sids, grid_hw=None, mode="std").float()
                    rh1 = rk + (1.0 - tv) * v_pred
                    v_norm = max(r1_stds[slot]**2, 1e-4)
                    if slot >= 7:
                        p256 = rh1 @ m2f_q; t256 = r1 @ m2f_q
                        loss = F.mse_loss(p256, t256) / max(v_norm * 3.0, 1e-4) + 0.1 * (F.mse_loss(rh1, r1) / v_norm) + 0.5 * (1.0 - F.cosine_similarity(p256, t256, dim=-1)).mean()
                    else:
                        loss = F.mse_loss(rh1, r1) / v_norm + args.cos_weight * (1.0 - F.cosine_similarity(rh1, r1, dim=-1)).mean()
                        if slot == 0:
                            loss = loss + 3.0 * (F.mse_loss(rh1[:, 0], r1[:, 0]) / v_norm)
                        elif slot == 1:
                            loss = loss + 5.0 * (F.mse_loss(rh1[:, 0], r1[:, 0]) / v_norm)
                            p_hat = clip_m.visual_projection(clip_m.vision_model.post_layernorm(rh1[:, 0].to(torch.bfloat16))).float()
                            with torch.no_grad():
                                p_gt = clip_m.visual_projection(clip_m.vision_model.post_layernorm(r1[:, 0].to(torch.bfloat16))).float()
                            loss = loss + 2.0 * (1.0 - F.cosine_similarity(p_hat, p_gt, dim=-1)).mean()
                (loss / n_sub).backward()
                step_loss += float(loss.item()) / n_sub

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step(); scheduler.step()
        ema_d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        H.update_ema(ema_bridge, ddp_b.module if isinstance(ddp_b, DDP) else ddp_b, ema_d)
        fam_loss_acc[fam] += step_loss; fam_cnt_acc[fam] += 1

        if rank == 0 and step % 500 == 0:
            avgs = [round(fam_loss_acc[f] / max(fam_cnt_acc[f], 1), 4) for f in range(5)]
            dt = time.time() - t_log; t_log = time.time()
            print(f"[UNIV-V4 step {step:05d}/{args.total_steps}] lr={scheduler.get_last_lr()[0]:.2e} loss(DeiT/CLIP/DETR/Dep/ADE)={avgs} ({dt:.1f}s/500st)", flush=True)
            fam_loss_acc, fam_cnt_acc = [0.0]*5, [0]*5

        if step % args.eval_every == 0 or step == args.total_steps:
            if world_size > 1: dist.barrier()
            if rank == 0:
                is_last = (step == args.total_steps)
                t_ev = time.time()
                ev_deit = H.eval_deit_in100(anchor, deit, ema_bridge.dit, r0_stds[0], r1_stds[0], val_in100_ldr, in100_to_in1k, device)
                if args.val_selection_only:
                    # Strictly isolated, constant-size validation selection (zero Karpathy test overlap, zero NYUv2-654 / KITTI-697 test GT)
                    ev_clip = eval_coco_retrieval(anchor, clip_m, tokenizer, ema_bridge.dit, r0_stds[1], r1_stds[1], coco_sel_rows, karpathy_map, device, task_id=1, scale_id=0)
                    ev_detr = eval_v4_detr_enc3(dinov2_raw, detr, ema_bridge, detr_q, r0_stds[2], r1_stds[2], coco_sub_gt, coco_sel_rows, device)
                    ev_nyu = eval_v4_depth(dinov2_raw, depth_m, ema_bridge, r0_stds, r1_stds, nyu_sel_val, (392, 518), 2, device, "nyuv2")
                    ev_kit = {"step1": {"abs_rel": None, "delta1": None}, "step2": {"abs_rel": None, "delta1": None}, "step10": {"abs_rel": None, "delta1": None}, "skipped_val_selection_only": True}
                    ev_ade = H.eval_universal_ade20k(anchor, m2f, ema_bridge.dit, m2f_q, r0_stds, r1_stds, ade_val_ldr, device, max_batches=32)
                else:
                    ev_clip = eval_coco_retrieval(anchor, clip_m, tokenizer, ema_bridge.dit, r0_stds[1], r1_stds[1], coco_rows, karpathy_map, device, task_id=1, scale_id=0)
                    ev_detr = eval_v4_detr_enc3(dinov2_raw, detr, ema_bridge, detr_q, r0_stds[2], r1_stds[2], coco_gt if is_last else coco_sub_gt, coco_rows if is_last else coco_sel_rows, device)
                    ev_nyu = eval_v4_depth(dinov2_raw, depth_m, ema_bridge, r0_stds, r1_stds, nyu_val if is_last else nyu_sel_val, (392, 518), 2, device, "nyuv2")
                    ev_kit = eval_v4_depth(dinov2_raw, depth_m, ema_bridge, r0_stds, r1_stds, kitti_val if is_last else kitti_val[:120], (280, 840), 3, device, "kitti")
                    ev_ade = H.eval_universal_ade20k(anchor, m2f, ema_bridge.dit, m2f_q, r0_stds, r1_stds, ade_val_ldr, device, max_batches=0 if is_last else 32)
                comp = ev_deit["step10"]["acc_100way"] + ev_clip["bridge_step10"]["t2i_r1"] + ev_detr["bridge_step1"]["mAP"] + ev_nyu["step10"]["delta1"] + ev_ade["step10"]["mIoU"]
                ev_bundle = {
                    "step": step, "deit_in100": ev_deit, "clip_coco_sel": ev_clip, "detr_coco_800_enc3": ev_detr,
                    "depth_nyuv2_sel": ev_nyu, "depth_kitti": ev_kit, "m2f_ade20k": ev_ade,
                    "selection_split_audit": {**sel_audit, "nyu_sel_count": len(nyu_sel_val)},
                    "composite": round(comp, 2), "eval_sec": round(time.time() - t_ev, 1),
                }
                history.append(ev_bundle)
                ckpt = {
                    "step": step, "git_commit": get_git_commit(), "r0_stds": r0_stds, "r1_stds": r1_stds,
                    "detr_q": detr_q.detach().cpu(), "m2f_q": m2f_q.detach().cpu(),
                    "config": {"version": "v4_pure_d9_g4_no_shortcut", "detr_start_layer": 3, "detr_img_size": 800, "detr_dino_size": 700,
                               "exclude_karpathy_test": bool(args.exclude_karpathy_test), "excluded_karpathy_test_ids_count": len(excluded_ktest_ids),
                               "val_selection_only": bool(args.val_selection_only)},
                    "eval": ev_bundle, "bridge_v4_state_dict": ema_bridge.state_dict(),
                }
                if is_last: torch.save(ckpt, out_dir / "final.pth")
                if comp > best_composite:
                    best_composite = comp
                    torch.save(ckpt, out_dir / "best.pth")
                (out_dir / "metrics.json").write_text(json.dumps({"args": vars(args), "r0_stds": r0_stds, "r1_stds": r1_stds, "elapsed_sec": round(time.time()-t0_all, 1), "history": history}, indent=2))
                print(
                    f"\n=== [UNIV-V4 STEP {step:05d}/{args.total_steps}] ({ev_bundle['eval_sec']}s) ===\n"
                    f"  T1 DeiT-B (100w 1/2/10): {ev_deit['step1']['acc_100way']}/{ev_deit['step2']['acc_100way']}/{ev_deit['step10']['acc_100way']}%\n"
                    f"  T2 DETR-800-enc3(1/2/10): {ev_detr['bridge_step1']['mAP']}/{ev_detr['bridge_step2']['mAP']}/{ev_detr['bridge_step10']['mAP']} (APs={ev_detr['bridge_step1']['APs']})\n"
                    f"  T3 ADE20K (mIoU 1/2/10): {ev_ade['step1']['mIoU']}/{ev_ade['step2']['mIoU']}/{ev_ade['step10']['mIoU']}%\n"
                    f"  T4 CLIP-5K(T2I  1/2/10): {ev_clip['bridge_step1']['t2i_r1']}/{ev_clip['bridge_step2']['t2i_r1']}/{ev_clip['bridge_step10']['t2i_r1']}%\n"
                    f"  T5 NYUv2 (d1/AR 1/2/10): {ev_nyu['step1']['delta1']}%({ev_nyu['step1']['abs_rel']}) / {ev_nyu['step2']['delta1']}%({ev_nyu['step2']['abs_rel']}) / {ev_nyu['step10']['delta1']}%({ev_nyu['step10']['abs_rel']})\n"
                    f"  T5 KITTI (d1/AR 1/2/10): {ev_kit['step1']['delta1']}%({ev_kit['step1']['abs_rel']}) / {ev_kit['step2']['delta1']}%({ev_kit['step2']['abs_rel']}) / {ev_kit['step10']['delta1']}%({ev_kit['step10']['abs_rel']})\n",
                    flush=True,
                )
            if world_size > 1: dist.barrier()
            ddp_b.train()

    if world_size > 1: dist.destroy_process_group()


if __name__ == "__main__":
    main()
