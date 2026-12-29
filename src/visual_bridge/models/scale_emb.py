"""Scale embedding conditioning multi-scale target representations."""

from __future__ import annotations

import torch
import torch.nn as nn


class ScaleEmbedding(nn.Module):
    """Learnable discrete feature pyramid level embedding."""

    def __init__(self, max_scales: int = 8, d_model: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(max_scales, d_model)

    def forward(self, scale_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(scale_ids)
