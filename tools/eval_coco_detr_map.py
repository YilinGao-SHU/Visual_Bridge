"""Official pycocotools COCO val2017 Object Detection mAP Evaluator (Paper Table 2).

Evaluates:
  1. Frozen DETR-ResNet-50 Teacher (reference) at given input size (e.g. 512x512 or 224x224)
  2. Visual Bridge (N=1, 2, 10) bridging DINOv2-Base -> DETR encoder tokens -> frozen DETR decoder + heads
Reports exact pycocotools COCO AP (mAP@0.50:0.95), AP50, AP75, APs, APm, APl.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import DetrForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _u4_helpers import IMAGENET_MEAN, IMAGENET_STD
from visual_bridge.flow.euler_sampler import euler_sample
from visual_bridge.models.dinov2_anchor import DINOv2Anchor, multi_scale_sample
from visual_bridge.models.dit_bridge import DiTBridge


def build_coco_gt_and_cat_map(coco_dir: str, detr: DetrForObjectDetection, max_images: int = 0):
    with open(f"{coco_dir}/dataset_infos.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    ds_meta = next(iter(info.values()))
    cat_names = ds_meta["features"]["objects"]["feature"]["category"]["names"]
    l2id = {v: int(k) for k, v in detr.config.id2label.items()}
    idx_to_coco_id = [l2id[n] for n in cat_names]

    val_fs = sorted(glob.glob(f"{coco_dir}/data/val-*.parquet"))
    rows = []
    for fp in val_fs:
        rows.extend(pq.read_table(fp).to_pylist())
    if max_images > 0:
        rows = rows[:max_images]

    images, annotations = [], []
    ann_id = 1
    for r in rows:
        img_id = int(r["image_id"])
        w, h = int(r["width"]), int(r["height"])
        images.append({"id": img_id, "width": w, "height": h})
        objs = r["objects"]
        for cat_idx, box, area in zip(objs["category"], objs["bbox"], objs["area"]):
            x1, y1, x2, y2 = [float(v) for v in box]
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if bw <= 0 or bh <= 0:
                continue
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": idx_to_coco_id[int(cat_idx)],
                "bbox": [x1, y1, bw, bh],
                "area": float(area) if area > 0 else bw * bh,
                "iscrowd": 0,
            })
            ann_id += 1

    categories = [{"id": cid, "name": name} for cid, name in zip(idx_to_coco_id, cat_names)]
    from pycocotools.coco import COCO
    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "annotations": annotations, "categories": categories}
    coco_gt.createIndex()
    return coco_gt, rows


def run_coco_eval(coco_gt: COCO, preds: list[dict]) -> dict[str, float]:
    if not preds:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0}
    coco_dt = coco_gt.loadRes(preds)
    from pycocotools.cocoeval import COCOeval
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {
        "mAP": round(100.0 * float(s[0]), 2),
        "AP50": round(100.0 * float(s[1]), 2),
        "AP75": round(100.0 * float(s[2]), 2),
        "APs": round(100.0 * float(s[3]), 2),
        "APm": round(100.0 * float(s[4]), 2),
        "APl": round(100.0 * float(s[5]), 2),
    }


def decode_detr_outputs_to_coco(logits: torch.Tensor, boxes: torch.Tensor, img_ids: list[int], orig_whs: list[tuple[int, int]], score_thresh: float = 0.01) -> list[dict]:
    """Convert DETR logits (B, 100, 92) and cxcywh boxes (B, 100, 4) to COCO detection dicts."""
    probs = logits.softmax(-1)[..., :-1]  # drop no-object class
    scores, labels = probs.max(-1)
    preds = []
    for b in range(len(img_ids)):
        w, h = orig_whs[b]
        sc = scores[b].cpu().numpy()
        lb = labels[b].cpu().numpy()
        bx = boxes[b].cpu().numpy()
        for s, c, (cx, cy, bw, bh) in zip(sc, lb, bx):
            if s < score_thresh:
                continue
            x = (cx - 0.5 * bw) * w
            y = (cy - 0.5 * bh) * h
            preds.append({
                "image_id": img_ids[b],
                "category_id": int(c),
                "bbox": [float(x), float(y), float(bw * w), float(bh * h)],
                "score": float(s),
            })
    return preds


@torch.no_grad()
def evaluate_detr_coco(
    anchor: DINOv2Anchor,
    detr: DetrForObjectDetection,
    bridge: DiTBridge | None,
    detr_q: torch.Tensor | None,
    r0_std: float,
    r1_std: float,
    coco_gt: COCO,
    rows: list[dict],
    device: torch.device,
    detr_img_size: int = 512,
    dino_img_size: int = 504,
    task_id: int = 1,
    scale_id: int = 1,
    steps_list: tuple[int, ...] = (1, 2, 10),
    batch_size: int = 16,
) -> dict:
    im_m, im_s = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    grid_hw = (detr_img_size // 32, detr_img_size // 32)
    teacher_preds: list[dict] = []
    bridge_preds: dict[int, list[dict]] = {n: [] for n in steps_list}

    for i in range(0, len(rows), batch_size):
        batch = rows[i:i+batch_size]
        img_ids = [int(r["image_id"]) for r in batch]
        orig_whs = [(int(r["width"]), int(r["height"])) for r in batch]
        detr_imgs, dino_imgs = [], []
        for r in batch:
            raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im_d = im.resize((detr_img_size, detr_img_size), Image.BILINEAR)
            detr_imgs.append(torch.from_numpy(np.array(im_d)).permute(2, 0, 1).float().div_(255.0))
            if bridge is not None:
                im_a = im.resize((dino_img_size, dino_img_size), Image.BILINEAR)
                dino_imgs.append(torch.from_numpy(np.array(im_a)).permute(2, 0, 1).float().div_(255.0))

        x_detr = (torch.stack(detr_imgs, 0).to(device) - im_m) / im_s
        bsz = x_detr.shape[0]
        pm = torch.ones((bsz, detr_img_size, detr_img_size), dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Teacher DETR forward
            feats, pos = detr.model.backbone(x_detr, pm)
            src, mask = feats[-1]
            proj = detr.model.input_projection(src)
            flat_src = proj.flatten(2).transpose(1, 2)
            flat_pos = pos[-1].flatten(2).transpose(1, 2)
            flat_mask = mask.flatten(1)
            q_pos = detr.model.query_position_embeddings.weight.unsqueeze(0).expand(bsz, -1, -1)

            enc_t = detr.model.encoder(inputs_embeds=flat_src, attention_mask=flat_mask, object_queries=flat_pos).last_hidden_state
            dec_t = detr.model.decoder(
                inputs_embeds=torch.zeros_like(q_pos),
                encoder_hidden_states=enc_t,
                encoder_attention_mask=flat_mask,
                object_queries=flat_pos,
                query_position_embeddings=q_pos,
            ).last_hidden_state
            t_logits = detr.class_labels_classifier(dec_t).float()
            t_boxes = detr.bbox_predictor(dec_t).sigmoid().float()
            teacher_preds.extend(decode_detr_outputs_to_coco(t_logits, t_boxes, img_ids, orig_whs))

            if bridge is not None and detr_q is not None:
                x_dino = (torch.stack(dino_imgs, 0).to(device) - im_m) / im_s
                _, pat = anchor(x_dino)
                r0 = multi_scale_sample(pat, grid_hw).float()
                r0_n = r0 * (r1_std / max(r0_std, 1e-6))
                tids = torch.full((bsz,), task_id, dtype=torch.long, device=device)
                sids = torch.full((bsz,), scale_id, dtype=torch.long, device=device)
                for n in steps_list:
                    rg = euler_sample(lambda rk, t: bridge(rk.to(torch.bfloat16), t, tids, sids).float(), r0_n, num_steps=n)
                    enc_p = (rg @ detr_q).to(torch.bfloat16)
                    dec_p = detr.model.decoder(
                        inputs_embeds=torch.zeros_like(q_pos),
                        encoder_hidden_states=enc_p,
                        encoder_attention_mask=flat_mask,
                        object_queries=flat_pos,
                        query_position_embeddings=q_pos,
                    ).last_hidden_state
                    p_logits = detr.class_labels_classifier(dec_p).float()
                    p_boxes = detr.bbox_predictor(dec_p).sigmoid().float()
                    bridge_preds[n].extend(decode_detr_outputs_to_coco(p_logits, p_boxes, img_ids, orig_whs))

    out = {"num_images": len(rows), "detr_img_size": detr_img_size, "grid_hw": list(grid_hw)}
    out["detr_teacher"] = run_coco_eval(coco_gt, teacher_preds)
    print(f"[DETR Teacher {detr_img_size}px] mAP={out['detr_teacher']['mAP']:.2f} AP50={out['detr_teacher']['AP50']:.2f} AP75={out['detr_teacher']['AP75']:.2f}", flush=True)
    if bridge is not None:
        for n in steps_list:
            out[f"bridge_step{n}"] = run_coco_eval(coco_gt, bridge_preds[n])
            m = out[f"bridge_step{n}"]
            print(f"[Bridge N={n:2d} {detr_img_size}px] mAP={m['mAP']:.2f} AP50={m['AP50']:.2f} AP75={m['AP75']:.2f}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Official pycocotools COCO val2017 mAP Evaluator")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--dinov2-path", type=str, required=True)
    p.add_argument("--detr-path", type=str, required=True)
    p.add_argument("--coco-dir", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--detr-img-size", type=int, default=512)
    p.add_argument("--dino-img-size", type=int, default=504)
    p.add_argument("--task-id", type=int, default=1)
    p.add_argument("--scale-id", type=int, default=1)
    p.add_argument("--max-images", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda:0")
    anchor = DINOv2Anchor(args.dinov2_path).to(device).eval()
    detr = DetrForObjectDetection.from_pretrained(args.detr_path).to(device).eval()
    coco_gt, rows = build_coco_gt_and_cat_map(args.coco_dir, detr, args.max_images)

    bridge, detr_q, r0_s, r1_s = None, None, 1.0, 1.0
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        bridge = DiTBridge(
            in_dim=cfg.get("in_dim", 768), out_dim=cfg.get("out_dim", 768),
            arch=cfg.get("bridge_arch", "dit_b"),
            num_tasks=cfg.get("num_tasks", 4), max_scales=cfg.get("max_scales", 4),
            max_tokens=cfg.get("max_tokens", 1025),
            task_emb_mode=cfg.get("task_emb_mode", "paper_eq5"),
            scale_conditioning=cfg.get("scale_conditioning", "concat_in_proj"),
        ).to(device).eval()
        bridge.load_state_dict(ck["bridge_state_dict"], strict=True)
        detr_q = ck["detr_q"].to(device).float()
        r0_stds = ck.get("r0_stds", [1.0] * 4)
        r1_stds = ck.get("r1_stds", [1.0] * 4)
        r0_s = float(r0_stds[args.task_id]) if isinstance(r0_stds, list) else float(r0_stds)
        r1_s = float(r1_stds[args.task_id]) if isinstance(r1_stds, list) else float(r1_stds)

    res = evaluate_detr_coco(
        anchor, detr, bridge, detr_q, r0_s, r1_s, coco_gt, rows, device,
        detr_img_size=args.detr_img_size, dino_img_size=args.dino_img_size,
        task_id=args.task_id, scale_id=args.scale_id,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"ckpt": args.ckpt, "coco_detr_val2017": res}, f, indent=2)
    print(f"Saved COCO DETR mAP results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
