"""Algorithm 2: Deterministic N-step Euler ODE integration."""

from __future__ import annotations

from typing import Callable

import torch


@torch.no_grad()
def euler_sample(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    r0_tilde: torch.Tensor,
    num_steps: int = 10,
) -> torch.Tensor:
    """Integrate r_{i+1} = r_i + (1 / N) * f_theta(r_i, i / N) for N steps."""
    bsz = r0_tilde.shape[0]
    r = r0_tilde.clone()
    dt = 1.0 / float(num_steps)
    for step in range(num_steps):
        t = torch.full((bsz,), step * dt, device=r.device, dtype=r.dtype)
        r = r + dt * velocity_fn(r, t)
    return r
