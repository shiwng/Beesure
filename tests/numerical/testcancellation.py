"""Softmax Cancellation regressions: equality, near-equality, fallback, bf16 (paper Sec. 3)."""
import math

import pytest
import torch

import beesure as rs

DTYPES = [torch.float64, torch.float32, torch.bfloat16]

@pytest.mark.parametrize("dtype", DTYPES)
def test_exact_equality_zero_grad(dtype):
    zT = torch.randn(6, dtype=dtype)
    zS = zT.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
    assert bool((g == 0).all()), f"expected exactly-zero gradient at equality, got {g.tolist()}"

@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_near_equality_matches_fp64(dtype):
    torch.manual_seed(7)
    for scale in (1e-2, 1e-4, 1e-6, 1e-7, 1e-8):
        zT = torch.randn(8, dtype=torch.float64)
        delta = (torch.randn(8, dtype=torch.float64) * scale).to(dtype)
        zS = (zT.to(dtype) + delta)
        zS32 = zS.requires_grad_(True)
        g = torch.autograd.grad(rs.soft_target_cross_entropy(zS32, zT.to(dtype), reduction="sum"), zS32)[0]
        ref = (torch.softmax(zS.detach().double(), -1) - torch.softmax(zT.double(), -1))
        err = float((g.detach().double() - ref).abs().max())
        gmag = float(ref.abs().max())
        tol = (1e-12 if dtype is torch.float64 else 1e-7)
        if scale >= 1e-4 and gmag > 0:
            assert err <= max(tol, 1e-6 * gmag), f"scale={scale} dtype={dtype} abs {err:.3e} rel {err / max(gmag, 1e-30):.3e}"
        else:
            assert err < tol, f"scale={scale} dtype={dtype} max abs err {err:.3e}"

def test_fallback_branch_delta50():
    zT = torch.zeros(3)
    zS = zT + torch.tensor([50.0, -50.0, 0.0])
    zS32 = zS.to(torch.float32).requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS32, zT.to(torch.float32), reduction="sum"), zS32)[0]
    ref = (torch.softmax(zS.double(), -1) - torch.softmax(zT.double(), -1)).to(torch.float32)
    assert torch.allclose(g, ref, rtol=1e-4, atol=1e-7)
    assert abs(float(g.detach().sum())) < 1e-6

def test_fallback_boundary_continuity():
    zT = torch.zeros(3, dtype=torch.float64)
    zS = torch.tensor([2.0, -1.0, -1.0], dtype=torch.float64)
    p = torch.softmax(zT, -1)
    q = torch.exp(torch.log_softmax(zS, -1))
    delta = zS - zT
    d = delta - (p * delta).sum()
    A = (p * torch.expm1(d)).sum()
    interior = torch.log1p(A)
    s = d - interior
    assert bool(((s.abs() > 0.9) & (s.abs() < 1.1)).any()), "fixture should have an element near the |s| = 1 boundary"
    u_a = torch.where(s.abs() < 1, p * torch.expm1(torch.where(s.abs() < 1, s, torch.zeros_like(s))), q - p)
    u_b = q - p
    g_a = u_a - q * u_a.sum()
    g_b = u_b - q * u_b.sum()
    assert float((g_a - g_b).abs().max()) < 1e-12, "branch switch must be continuous at |s| = 1"

def test_bf16_near_equality_measured_ceiling():
    torch.manual_seed(31)
    worst_rel = 0.0
    for _ in range(20):
        zT = torch.randn(8).to(torch.bfloat16)
        zS = (zT.double() + torch.randn(8).double() * 0.01).to(torch.bfloat16)
        zS_r = zS.requires_grad_(True)
        g = torch.autograd.grad(rs.soft_target_cross_entropy(zS_r, zT, reduction="sum"), zS_r)[0]
        ref = (torch.softmax(zS.detach().double(), -1) - torch.softmax(zT.double(), -1))
        gmag = float(ref.abs().max())
        if gmag > 0:
            worst_rel = max(worst_rel, float((g.double() - ref).abs().max()) / gmag)
    assert worst_rel < 2e-2, f"bf16 near-equality relative error {worst_rel:.3e} exceeds the measured ~1.7e-2 envelope"

def test_bf16_eq9_accuracy():
    for dmax in (0.5, 20.0):
        zT = torch.tensor([2.0, 1.0, 0.0], dtype=torch.bfloat16)
        zS = zT + torch.tensor([dmax, -dmax, 0.0], dtype=torch.bfloat16)
        zS_r = zS.requires_grad_(True)
        g = torch.autograd.grad(rs.soft_target_cross_entropy(zS_r, zT, reduction="sum"), zS_r)[0]
        assert bool(torch.isfinite(g).all())
        ref = (torch.softmax(zS.detach().double(), -1) - torch.softmax(zT.double(), -1))
        assert float((g.detach().double() - ref).abs().max()) < 2e-3

def test_dead_row_routing_regression():
    zT = torch.tensor([0.0, -120.0, -120.0], dtype=torch.float32)
    zS = zT + torch.tensor([0.0, 900.0, 0.0])
    zS_r = zS.requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS_r, zT, reduction="sum"), zS_r)[0]
    ref = (torch.softmax(zS.double(), -1) - torch.softmax(zT.double(), -1)).to(torch.float32)
    assert bool(torch.isfinite(g).all())
    assert torch.allclose(g, ref, rtol=1e-5, atol=1e-7), f"got {g.tolist()}, expected {ref.tolist()}"
    assert abs(float(g[0]) + 1.0) < 1e-5

def test_mixed_dead_and_healthy_rows():
    torch.manual_seed(5)
    zT = torch.stack([torch.tensor([0.0, -120.0, -120.0]), torch.tensor([2.0, 1.0, 0.0])]).to(torch.float32)
    zS = torch.stack([zT[0] + torch.tensor([0.0, 900.0, 0.0]),
                      zT[1] + torch.tensor([-2.0**-23, 2.0**-23, 0.0])])
    zS_r = zS.requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS_r, zT, reduction="sum"), zS_r)[0]
    ref = (torch.softmax(zS.double(), -1) - torch.softmax(zT.double(), -1)).to(torch.float32)
    assert bool(torch.isfinite(g).all())
    assert torch.allclose(g, ref, rtol=1e-4, atol=1e-7)
    assert torch.allclose(g[1], ref[1], rtol=1e-4, atol=1e-10)

def test_soft_target_none_reduction_and_masks():
    torch.manual_seed(9)
    zT = torch.randn(4, 6, dtype=torch.float64)
    zS = (zT + torch.randn(4, 6, dtype=torch.float64) * 0.3).requires_grad_(True)
    mask = torch.tensor([True, True, False, True])
    per = rs.soft_target_cross_entropy(zS, zT, reduction="none", mask=mask)
    assert per.shape == (4,) and per[2].item() == 0.0
    g = torch.autograd.grad(per.sum(), zS)[0]
    assert g[2].abs().sum().item() == 0.0
    ref = torch.softmax(zS.detach().double(), -1) - torch.softmax(zT.double(), -1)
    assert torch.allclose(g[0], ref[0], rtol=1e-12, atol=1e-15)
    assert torch.allclose(g[3], ref[3], rtol=1e-12, atol=1e-15)
    g_mean = torch.autograd.grad(rs.soft_target_cross_entropy(zS.detach().clone().requires_grad_(True), zT, reduction="mean", mask=mask), zS)[0] if False else None
    zS2 = zS.detach().clone().requires_grad_(True)
    g_mean = torch.autograd.grad(rs.soft_target_cross_entropy(zS2, zT, reduction="mean", mask=mask), zS2)[0]
    assert torch.allclose(g_mean, (g * mask.unsqueeze(-1).to(torch.float64)) / 3, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="zero valid rows"):
        rs.soft_target_cross_entropy(zS.detach(), zT, reduction="mean", mask=torch.zeros(4, dtype=torch.bool))
    assert rs.soft_target_cross_entropy(zS.detach(), zT, reduction="sum", mask=torch.zeros(4, dtype=torch.bool)).item() == 0.0

def test_soft_target_rank3_dim0():
    torch.manual_seed(10)
    zT = torch.randn(2, 3, 5, dtype=torch.float64)
    zS = (zT + torch.randn(2, 3, 5, dtype=torch.float64) * 0.2).requires_grad_(True)
    mask = torch.ones(3, 5, dtype=torch.bool)
    mask[1, 0] = False
    loss = rs.soft_target_cross_entropy(zS, zT, dim=0, reduction="none", mask=mask)
    g = torch.autograd.grad(loss, zS, torch.ones_like(loss))[0]
    ref = torch.softmax(zS.detach().double(), dim=0) - torch.softmax(zT.double(), dim=0)
    assert g[0, 1, 0].abs().sum().item() == 0.0 and g[1, 1, 0].abs().sum().item() == 0.0
    assert torch.allclose(g[:, 1, 1:], ref[:, 1, 1:], rtol=1e-12, atol=1e-15)
    assert torch.allclose(g[0, 0, 2], ref[0, 0, 2], rtol=1e-12, atol=1e-15)

def test_mixed_dtype_rejected():
    zS = torch.randn(3, dtype=torch.float32)
    zT = torch.randn(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="must equal teacher_logits dtype"):
        rs.soft_target_cross_entropy(zS, zT)

def test_bool_temperature_rejected():
    z = torch.randn(3)
    with pytest.raises(ValueError, match="temperature"):
        rs.soft_target_cross_entropy(z, z, temperature=True)

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_dead_row_routing_dtypes(dtype):
    gap = 760.0 if dtype is torch.float64 else 120.0
    zT = torch.tensor([0.0, -gap, -gap], dtype=dtype)
    zS = zT + torch.tensor([0.0, 900.0, 0.0]).to(dtype)
    p = torch.softmax(zT, -1)
    if not bool((p == 0).any()):
        pytest.skip("dtype does not underflow teacher probabilities at this gap")
    zS_r = zS.requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS_r, zT, reduction="sum"), zS_r)[0]
    ref = (torch.softmax(zS.detach().double(), -1) - torch.softmax(zT.double(), -1)).to(dtype)
    assert torch.allclose(g, ref, rtol=1e-4, atol=1e-6), f"{dtype}: got {g.tolist()} expected {ref.tolist()}"

def test_dead_row_equality_exact_zero_regression():
    zT = torch.tensor([0.3, -0.7, -800.0])
    zS = zT.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
    assert bool((g == 0).all()), f"dead-row equality gradient {g.tolist()} is not exactly zero"

def test_temperature_1_mutation_guard_fires():
    w = torch.randn(4, 4, dtype=torch.float64)
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    zT = torch.randn(3, 4, dtype=torch.float64)
    zS = x @ w.t()
    loss = rs.soft_target_cross_entropy(zS, zT, temperature=1.0, reduction="sum")
    zS.mul_(2.0)
    with pytest.raises(RuntimeError, match="modified"):
        loss.backward()
    zS2 = torch.randn(3, 4, dtype=torch.float64) * torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    loss2 = rs.soft_target_cross_entropy(zS2, zT, temperature=2.0, reduction="sum")
    zS2.mul_(2.0)
    loss2.backward()
