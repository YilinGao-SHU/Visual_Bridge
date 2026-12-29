"""CircularTaskEmbedding — AAAI 2026 Eq. (5) multi-frequency harmonic circular task encoding."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class CircularTaskEmbedding(nn.Module):
    """Maps discrete task IDs onto evenly spaced angles theta_t = 2*pi*t / T.

    Modes:
      - paper_eq5 (default): Multi-frequency harmonics [cos(k*theta_t), sin(k*theta_t)] for k=1..d/2
      - single_freq:         Legacy single-frequency repeat (for loading old checkpoints)
    """

    def __init__(self, num_tasks: int, d_model: int = 64, mode: str = "paper_eq5") -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got {d_model}")
        if mode not in ("paper_eq5", "single_freq"):
            raise ValueError(f"Unknown CircularTaskEmbedding mode: {mode}")
        self.num_tasks = num_tasks
        self.d_model = d_model
        self.mode = mode

        angles = torch.linspace(0.0, 2.0 * math.pi, num_tasks + 1)[:-1]  # (T,)
        half = d_model // 2
        if mode == "paper_eq5":
            ks = torch.arange(1, half + 1, dtype=torch.float32)  # (d/2,)
            freqs = angles.unsqueeze(1) * ks.unsqueeze(0)        # (T, d/2)
        else:
            freqs = angles.unsqueeze(1).expand(-1, half)
        embedding = torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=1)
        self.register_buffer("embedding", embedding)

    def forward(self, task_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding[task_ids]
