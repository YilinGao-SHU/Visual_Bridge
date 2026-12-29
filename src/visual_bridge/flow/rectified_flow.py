"""Rectified Flow Matching objective (Paper Section 3.3 & Algorithm 1)."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def sample_timesteps(
    bsz: int,
    device: torch.device,
    sampling_mode: str = "continuous",
    num_steps: int = 10,
) -> torch.Tensor:
    """Sample flow timesteps t in [0, 1).

    - discrete_alg1 (Exact Paper Algorithm 1): k ~ Uniform{0, ..., N-1}, t = k / N
    - continuous:                              t ~ Uniform(0, 1)
    """
    if sampling_mode == "discrete_alg1":
        k = torch.randint(0, num_steps, (bsz,), device=device)
        return k.float() / float(num_steps)
    elif sampling_mode == "continuous":
        return torch.rand(bsz, device=device)
    else:
        raise ValueError(f"Unknown sampling_mode: {sampling_mode}")


def rectified_flow_loss(
    v_pred_or_fn: torch.Tensor | Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    r0_tilde: torch.Tensor,
    r_target: torch.Tensor,
    mask: torch.Tensor | None = None,
    sampling_mode: str = "continuous",
    num_steps: int = 10,
) -> torch.Tensor:
    """Paper Eq. (4) velocity matching loss: E[||f_theta(r_k, t) - (r_target - r0_tilde)||^2]."""
    if callable(v_pred_or_fn):
        bsz = r0_tilde.shape[0]
        t = sample_timesteps(bsz, r0_tilde.device, sampling_mode, num_steps)
        t_view = t.view(bsz, *([1] * (r0_tilde.ndim - 1)))
        r_k = (1.0 - t_view) * r0_tilde + t_view * r_target
        v_pred = v_pred_or_fn(r_k, t)
    else:
        v_pred = v_pred_or_fn
    v_gt = r_target - r0_tilde
    if mask is not None:
        sq = (v_pred - v_gt).pow(2).mean(dim=-1)
        return (sq * mask).sum() / mask.sum().clamp_min(1.0)
    return F.mse_loss(v_pred, v_gt)
