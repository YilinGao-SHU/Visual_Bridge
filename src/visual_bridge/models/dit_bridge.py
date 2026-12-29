"""Conditional DiT-S / DiT-B velocity field f_theta(r_k, t, s, e_t) with AdaLN-Zero & Scale Concat."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from .circular_task_emb import CircularTaskEmbedding
from .scale_emb import ScaleEmbedding


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class DiTBlock(nn.Module):
    """Standard AdaLN-Zero DiT Transformer block."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_dim, hidden_size),
        )
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class DiTBridge(nn.Module):
    """Conditional DiT velocity field predicting v = r_target - r0_tilde.

    Scale conditioning modes:
      - concat_in_proj (default, Paper Eq. 3): Concatenates scale_emb(s) to every token r_k
        before in_proj AND feeds task+scale into AdaLN-Zero conditioning.
      - adaln (legacy): Feeds scale_emb(s) only through AdaLN-Zero cond_proj.
    """

    CONFIGS = {
        "dit_s": dict(hidden_size=384, depth=12, num_heads=6),
        "dit_b": dict(hidden_size=768, depth=12, num_heads=12),
    }

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        arch: str = "dit_b",
        num_tasks: int = 5,
        max_scales: int = 8,
        task_emb_dim: int = 64,
        scale_emb_dim: int = 64,
        max_tokens: int = 1025,
        task_emb_mode: str = "paper_eq5",
        scale_conditioning: str = "concat_in_proj",
    ) -> None:
        super().__init__()
        if scale_conditioning not in ("concat_in_proj", "adaln"):
            raise ValueError(f"Unknown scale_conditioning: {scale_conditioning}")
        cfg = self.CONFIGS[arch]
        h = cfg["hidden_size"]
        self.hidden_size = h
        self.scale_conditioning = scale_conditioning
        self.scale_emb_dim = scale_emb_dim

        proj_in = in_dim + scale_emb_dim if scale_conditioning == "concat_in_proj" else in_dim
        self.in_proj = nn.Linear(proj_in, h)
        self.pos_embed = nn.Parameter(torch.randn(1, max_tokens, h) * 0.02)

        self.t_embed = TimestepEmbedder(h)
        self.task_emb = CircularTaskEmbedding(
            num_tasks=num_tasks, d_model=task_emb_dim, mode=task_emb_mode
        )
        self.scale_emb = ScaleEmbedding(max_scales=max_scales, d_model=scale_emb_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(task_emb_dim + scale_emb_dim, h),
            nn.SiLU(),
            nn.Linear(h, h),
        )

        self.blocks = nn.ModuleList(
            [DiTBlock(h, cfg["num_heads"]) for _ in range(cfg["depth"])]
        )
        self.final_norm = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(h, 2 * h))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.out_proj = nn.Linear(h, out_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        r_k: torch.Tensor,
        t: torch.Tensor,
        task_ids: torch.Tensor,
        scale_ids: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_tok, _ = r_k.shape
        s_emb = self.scale_emb(scale_ids).to(dtype=r_k.dtype)
        if self.scale_conditioning == "concat_in_proj":
            s_tok = s_emb.unsqueeze(1).expand(bsz, n_tok, self.scale_emb_dim)
            x_in = torch.cat([r_k, s_tok], dim=-1)
        else:
            x_in = r_k
        x = self.in_proj(x_in) + self.pos_embed[:, :n_tok, :]
        c_ts = self.cond_proj(
            torch.cat([self.task_emb(task_ids).to(dtype=r_k.dtype), s_emb], dim=-1)
        )
        c = self.t_embed(t) + c_ts
        for blk in self.blocks:
            x = blk(x, c)
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        return self.out_proj(x)
