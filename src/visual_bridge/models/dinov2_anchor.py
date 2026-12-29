"""Frozen DINOv2-Base universal anchor (16x16 spatial tokens at 224x224) + MultiScaleSample."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


def multi_scale_sample(
    anchor_tokens: torch.Tensor,
    target_hw: tuple[int, int],
) -> torch.Tensor:
    """Spatially resample DINOv2 2D token grid (B, N0, C) -> (B, Ht*Wt, C)."""
    bsz, n0, ch = anchor_tokens.shape
    h0 = int(round(math.sqrt(n0)))
    assert h0 * h0 == n0, f"Expected square token grid, got N={n0}"
    if (h0, h0) == target_hw:
        return anchor_tokens
    fmap = anchor_tokens.transpose(1, 2).reshape(bsz, ch, h0, h0)
    fmap = F.interpolate(fmap, size=target_hw, mode="bilinear", align_corners=False)
    return fmap.flatten(2).transpose(1, 2)


class DINOv2Anchor(nn.Module):
    """Frozen DINOv2-Base extracting universal visual anchor tokens r_0 (B, 1+256, 768)."""

    def __init__(self, model_path: str) -> None:
        super().__init__()
        self.model = AutoModel.from_pretrained(model_path)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.hidden_size: int = int(self.model.config.hidden_size)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (cls_token [B, 1, C], patch_tokens [B, 256, C])."""
        out = self.model(pixel_values=pixel_values)
        seq = out.last_hidden_state
        return seq[:, :1, :], seq[:, 1:, :]

    @torch.no_grad()
    def forward_multistage(
        self,
        pixel_values: torch.Tensor,
        stage_indices: tuple[int, ...] = (9, 10, 11, 12),
    ) -> list[torch.Tensor]:
        """Return multi-stage hidden states [B, 257, C] directly from DINOv2 (zero teacher backbone)."""
        out = self.model(pixel_values=pixel_values, output_hidden_states=True)
        hs = out.hidden_states
        return [hs[idx] for idx in stage_indices]
