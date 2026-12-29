"""High-frequency, spatial-structure, variance-preserving, and geometric distillation losses."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def tokens_to_map(x: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """(B, H*W, D) -> (B, D, H, W) float32."""
    B, T, D = x.shape
    assert T == H * W, f"Token count {T} != {H}*{W}"
    return x.float().transpose(1, 2).reshape(B, D, H, W)


def spatial_grad_loss(pred_map: torch.Tensor, tgt_map: torch.Tensor) -> torch.Tensor:
    """Normalized 1st- and 2nd-order 2D spatial gradient matching loss on (B, C, H, W)."""
    p = pred_map.float()
    g = tgt_map.float()
    # Scale-normalized by target gradient RMS so weight is architecture-invariant
    gx = g[:, :, :, 1:] - g[:, :, :, :-1]
    gy = g[:, :, 1:, :] - g[:, :, :-1, :]
    px = p[:, :, :, 1:] - p[:, :, :, :-1]
    py = p[:, :, 1:, :] - p[:, :, :-1, :]
    norm_x = gx.pow(2).mean().clamp_min(1e-4)
    norm_y = gy.pow(2).mean().clamp_min(1e-4)
    loss = 0.5 * (F.mse_loss(px, gx) / norm_x + F.mse_loss(py, gy) / norm_y)
    # 2-pixel stride captures slightly broader edges
    if p.shape[-1] > 4 and p.shape[-2] > 4:
        gx2 = g[:, :, :, 2:] - g[:, :, :, :-2]
        gy2 = g[:, :, 2:, :] - g[:, :, :-2, :]
        px2 = p[:, :, :, 2:] - p[:, :, :, :-2]
        py2 = p[:, :, 2:, :] - p[:, :, :-2, :]
        loss = 0.7 * loss + 0.15 * (
            F.mse_loss(px2, gx2) / gx2.pow(2).mean().clamp_min(1e-4)
            + F.mse_loss(py2, gy2) / gy2.pow(2).mean().clamp_min(1e-4)
        )
    return loss


def fft_highfreq_loss(pred_map: torch.Tensor, tgt_map: torch.Tensor, r_cut: float = 0.45) -> torch.Tensor:
    """2D FFT high-frequency complex matching + amplitude/energy preservation loss."""
    p = pred_map.float()
    g = tgt_map.float()
    _, _, H, W = p.shape
    fp = torch.fft.fftshift(torch.fft.fft2(p, norm="ortho"), dim=(-2, -1))
    fg = torch.fft.fftshift(torch.fft.fft2(g, norm="ortho"), dim=(-2, -1))
    yy = torch.linspace(-1.0, 1.0, H, device=p.device, dtype=torch.float32)
    xx = torch.linspace(-1.0, 1.0, W, device=p.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    rr = torch.sqrt(gy * gy + gx * gx)
    hi = (rr >= r_cut).float().view(1, 1, H, W)
    # Complex difference in high-frequency band normalized by target high-freq power
    diff_pow = ((fp.real - fg.real).pow(2) + (fp.imag - fg.imag).pow(2)) * hi
    tgt_pow = (fg.real.pow(2) + fg.imag.pow(2)) * hi
    complex_loss = diff_pow.sum() / tgt_pow.sum().clamp_min(1e-4)
    # Amplitude preservation prevents MMSE shrinkage of high-freq energy!
    amp_p = torch.sqrt(fp.real.pow(2) + fp.imag.pow(2) + 1e-8) * hi
    amp_g = torch.sqrt(fg.real.pow(2) + fg.imag.pow(2) + 1e-8) * hi
    amp_loss = F.l1_loss(amp_p, amp_g) / (amp_g.mean().clamp_min(1e-4))
    return 0.65 * complex_loss + 0.35 * amp_loss


def variance_preserve_loss(pred_tok: torch.Tensor, tgt_tok: torch.Tensor) -> torch.Tensor:
    """Prevents conditional-mean variance shrinkage across spatial tokens & channels."""
    p = pred_tok.float()
    g = tgt_tok.float()
    # Per-channel spatial std across tokens (B, D)
    ps = p.std(dim=1)
    gs = g.std(dim=1)
    denom = gs.mean().clamp_min(1e-4)
    l_ch = F.smooth_l1_loss(ps / denom, gs / denom, beta=0.2)
    # Per-token L2 norm preservation (B, T)
    pn = p.norm(dim=-1)
    gn = g.norm(dim=-1)
    nden = gn.mean().clamp_min(1e-4)
    l_tok = F.smooth_l1_loss(pn / nden, gn / nden, beta=0.2)
    return 0.5 * l_ch + 0.5 * l_tok


def multiscale_depth_distill_loss(pred_depth: torch.Tensor, tgt_depth: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """MiDaS / Depth-Anything affine-invariant L1 + 4-scale 2D gradient matching loss.
    pred_depth, tgt_depth: (B, H, W) float32 (inverse depth / disparity maps).
    """
    p = pred_depth.float()
    g = tgt_depth.float()
    B = p.shape[0]
    p_norm_list, g_norm_list = [], []
    ssi_losses = []
    for b in range(B):
        if mask is not None:
            m = mask[b]
            if m.sum() < 64:
                continue
            pv, gv = p[b][m], g[b][m]
        else:
            pv, gv = p[b].reshape(-1), g[b].reshape(-1)
        p_med = pv.median()
        p_mad = (pv - p_med).abs().mean().clamp_min(1e-4)
        g_med = gv.median()
        g_mad = (gv - g_med).abs().mean().clamp_min(1e-4)
        ssi_losses.append(F.smooth_l1_loss((pv - p_med) / p_mad, (gv - g_med) / g_mad, beta=0.25))
        p_norm_list.append((p[b] - p_med) / p_mad)
        g_norm_list.append((g[b] - g_med) / g_mad)

    if not ssi_losses:
        return p.sum() * 0.0
    loss_ssi = torch.stack(ssi_losses).mean()

    pn = torch.stack(p_norm_list, 0).unsqueeze(1)  # (B', 1, H, W)
    gn = torch.stack(g_norm_list, 0).unsqueeze(1)
    m4 = mask.float().unsqueeze(1) if mask is not None else None
    grad_loss = p.new_tensor(0.0)
    for sc in range(4):
        if sc > 0:
            pn = F.avg_pool2d(pn, kernel_size=2, stride=2)
            gn = F.avg_pool2d(gn, kernel_size=2, stride=2)
            if m4 is not None:
                m4 = F.avg_pool2d(m4, kernel_size=2, stride=2)
        dx = (pn[:, :, :, 1:] - pn[:, :, :, :-1]) - (gn[:, :, :, 1:] - gn[:, :, :, :-1])
        dy = (pn[:, :, 1:, :] - pn[:, :, :-1, :]) - (gn[:, :, 1:, :] - gn[:, :, :-1, :])
        if m4 is not None:
            mx = (m4[:, :, :, 1:] > 0.99) & (m4[:, :, :, :-1] > 0.99)
            my = (m4[:, :, 1:, :] > 0.99) & (m4[:, :, :-1, :] > 0.99)
            lx = dx.abs()[mx].mean() if mx.any() else p.new_tensor(0.0)
            ly = dy.abs()[my].mean() if my.any() else p.new_tensor(0.0)
            grad_loss = grad_loss + 0.5 * (lx + ly)
        else:
            grad_loss = grad_loss + 0.5 * (dx.abs().mean() + dy.abs().mean())
    return loss_ssi + 0.5 * (grad_loss / 4.0)


@torch.no_grad()
def measure_hf_diagnostics(pred_tok: torch.Tensor, tgt_tok: torch.Tensor, H: int, W: int) -> dict[str, float]:
    """Quick spectral & variance diagnostic on (N, H*W, D) tensors."""
    pf, gf = pred_tok.float(), tgt_tok.float()
    cos = float(F.cosine_similarity(pf, gf, dim=-1).mean())
    std_ratio = float(pf.std() / gf.std().clamp_min(1e-6))
    pm = tokens_to_map(pf, H, W)
    gm = tokens_to_map(gf, H, W)
    fp = torch.fft.fftshift(torch.fft.fft2(pm, norm="ortho"), dim=(-2, -1))
    fg = torch.fft.fftshift(torch.fft.fft2(gm, norm="ortho"), dim=(-2, -1))
    yy = torch.linspace(-1.0, 1.0, H, device=pf.device)
    xx = torch.linspace(-1.0, 1.0, W, device=pf.device)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    rr = torch.sqrt(gy * gy + gx * gx)
    lo = (rr < 0.5).float()
    hi = (rr >= 0.5).float()
    lo_err = float(((fp - fg).abs().pow(2) * lo).sum() / (fg.abs().pow(2) * lo).sum().clamp_min(1e-12))
    hi_err = float(((fp - fg).abs().pow(2) * hi).sum() / (fg.abs().pow(2) * hi).sum().clamp_min(1e-12))
    hi_ret = float((fp.abs().pow(2) * hi).sum() / (fg.abs().pow(2) * hi).sum().clamp_min(1e-12))
    return {
        "cos": round(cos, 4),
        "std_ratio": round(std_ratio, 4),
        "lo_freq_rel_mse": round(lo_err, 4),
        "hi_freq_rel_mse": round(hi_err, 4),
        "hi_energy_retention": round(hi_ret, 4),
    }
