"""Core unit tests for Visual-Bridge U4 architecture, ODE solver, and compat export."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from visual_bridge.flow.euler_sampler import euler_sample
from visual_bridge.models.dit_bridge import DiTBridge
from train_universal_5task_v4_pure import UniversalBridgeV4
from eval_depth_gt import align_inverse_depth_ols, compute_depth_metrics_single


def test_universal_bridge_v4_exact_parameter_count():
    """Verify exact U4 UniversalBridgeV4 encoder parameter count matches README disclosure (133,779,904)."""
    m = UniversalBridgeV4()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 133_779_904, f"Expected 133,779,904 params, got {n_params:,}"


def test_universal_bridge_v4_forward_and_euler_ode_shapes():
    """Verify UniversalBridgeV4 forward_vel and Euler ODE sampling preserve shapes and finiteness."""
    m = UniversalBridgeV4().eval()
    x0 = torch.randn(1, 16, 768)
    tids = torch.zeros(1, dtype=torch.long)
    sids = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        v = m.forward_vel(x0, torch.tensor([0.5]), tids, sids, grid_hw=(4, 4))
        assert v.shape == (1, 16, 768)
        assert torch.isfinite(v).all()
        y = euler_sample(
            lambda r, t_s: m.forward_vel(r, t_s, tids, sids, grid_hw=(4, 4)).float(),
            x0,
            num_steps=2,
        )
        assert y.shape == (1, 16, 768)
        assert torch.isfinite(y).all()


def test_export_u4_dit_compat_exact_tensor_equality(tmp_path: Path):
    """Verify tools/export_u4_dit_compat.py exports bit-exact DiT-B weights from a native V4 checkpoint."""
    m = UniversalBridgeV4().eval()
    native_path = tmp_path / "native.pth"
    compat_path = tmp_path / "compat.pth"
    torch.save(
        {
            "step": 32000,
            "config": {"arch": "dit_b", "num_tasks": 11, "max_scales": 7, "max_tokens": 1500},
            "r0_stds": [1.0] * 11,
            "r1_stds": [1.0] * 11,
            "bridge_v4_state_dict": m.state_dict(),
        },
        native_path,
    )
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools/export_u4_dit_compat.py"), "--src", str(native_path), "--dst", str(compat_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert compat_path.exists(), proc.stdout + proc.stderr
    compat = torch.load(compat_path, map_location="cpu", weights_only=False)
    assert "bridge_state_dict" in compat
    assert "source_bridge_sha256" in compat
    dit = DiTBridge(
        in_dim=768, out_dim=768, arch="dit_b",
        num_tasks=11, max_scales=7, max_tokens=1500,
        task_emb_mode="paper_eq5", scale_conditioning="concat_in_proj",
    )
    dit.load_state_dict(compat["bridge_state_dict"], strict=True)
    for k, v in m.dit.state_dict().items():
        assert torch.equal(v, dit.state_dict()[k]), f"Tensor mismatch on key {k}"


def test_relative_depth_metrics_affine_invariance():
    """Verify inverse-depth OLS relative depth metric is invariant under positive affine rescaling."""
    gt = np.linspace(1.0, 8.0, 64, dtype=np.float32).reshape(8, 8)
    inv_gt = 1.0 / gt
    pred = 3.5 * inv_gt + 0.7
    valid = np.ones_like(gt, dtype=bool)
    aligned = align_inverse_depth_ols(pred, gt, valid, min_depth=1e-3, max_depth=10.0)
    m = compute_depth_metrics_single(aligned, gt, valid)
    assert m["abs_rel"] < 1e-4
    assert m["delta1"] > 0.999


def test_universal_bridge_v4_multiscale_unshuffle_zero_init_and_shapes():
    """Verify MultiScaleDownsample2x exact parameter count, output shape, and zero-init residual."""
    m = UniversalBridgeV4(use_multiscale_unshuffle=True).eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 137330368, f"Expected 137,330,368 params, got {n_params:,}"
    hs4 = tuple(torch.randn(1, 1 + 16 * 16, 768) for _ in range(4))
    with torch.no_grad():
        res = m.ms_down2x(hs4, src_hw=16)
        assert res.shape == (1, 8 * 8, 768)
        assert torch.allclose(res, torch.zeros_like(res), atol=1e-6)


def test_universal_bridge_v4_ade_vel4_shapes():
    """Verify mode='ade_vel4' runs all 4 Mask2Former scales inside a single DDP-safe forward call."""
    m = UniversalBridgeV4().eval()
    t = torch.tensor([0.5])
    rks = [torch.randn(1, 256, 768), torch.randn(1, 1024, 768), torch.randn(1, 1024, 768), torch.randn(1, 1024, 768)]
    with torch.no_grad():
        vs = m(t=t, mode="ade_vel4", ade_rks=rks, ade_sc_ids=[4, 5, 5, 5])
    assert len(vs) == 4
    assert [v.shape for v in vs] == [r.shape for r in rks]
    assert all(torch.isfinite(v).all() for v in vs)
