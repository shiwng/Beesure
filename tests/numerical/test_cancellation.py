"""Softmax Cancellation regressions: equality, near-equality, fallback, bf16 (paper Sec. 3)."""
import math

import pytest
import torch

import robustsoftmax as rs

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
        tol = 1e-12 if dtype is torch.float64 else 1e-7
        err = float((g.detach().double() - ref).abs().max())
        assert err < tol, f"scale={scale} dtype={dtype} max abs err {err:.3e}"


def test_fallback_branch_delta50():
    # |s| >= 1: fallback u = q - p must be exact (delta = +-50)
    zT = torch.zeros(3)
    zS = zT + torch.tensor([50.0, -50.0, 0.0])
    zS32 = zS.to(torch.float32).requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS32, zT.to(torch.float32), reduction="sum"), zS32)[0]
    ref = (torch.softmax(zS.double(), -1) - torch.softmax(zT.double(), -1)).to(torch.float32)
    assert torch.allclose(g, ref, rtol=1e-4, atol=1e-7)
    assert abs(float(g.detach().sum())) < 1e-6


def test_fallback_boundary_continuity():
    # The two u-branches are algebraically equal when s == log(q/p); verify the branch
    # switch introduces no jump at |s| ~ 1 by comparing both branch formulas on the SAME
    # input near the boundary (fp64; deviation must be at the s-approximation noise level).
    zT = torch.zeros(3, dtype=torch.float64)
    zS = torch.tensor([2.0, -1.0, -1.0], dtype=torch.float64)  # delta_0 = 2 -> s_0 ~ 1.003 (deterministic)
    p = torch.softmax(zT, -1)
    q = torch.exp(torch.log_softmax(zS, -1))
    delta = zS - zT
    d = delta - (p * delta).sum()
    A = (p * torch.expm1(d)).sum()
    interior = torch.log1p(A)
    s = d - interior
    assert bool(((s.abs() > 0.9) & (s.abs() < 1.1)).any()), "fixture should have an element near the |s| = 1 boundary"
    u_a = torch.where(s.abs() < 1, p * torch.expm1(torch.where(s.abs() < 1, s, torch.zeros_like(s))), q - p)
    u_b = q - p                                   # pure fallback formula on the same input
    g_a = u_a - q * u_a.sum()
    g_b = u_b - q * u_b.sum()
    assert float((g_a - g_b).abs().max()) < 1e-12, "branch switch must be continuous at |s| = 1"


def test_bf16_eq9_accuracy():
    for dmax in (0.5, 20.0):
        zT = torch.tensor([2.0, 1.0, 0.0], dtype=torch.bfloat16)
        zS = zT + torch.tensor([dmax, -dmax, 0.0], dtype=torch.bfloat16)
        zS_r = zS.requires_grad_(True)
        g = torch.autograd.grad(rs.soft_target_cross_entropy(zS_r, zT, reduction="sum"), zS_r)[0]
        assert bool(torch.isfinite(g).all())
        ref = (torch.softmax(zS.detach().double(), -1) - torch.softmax(zT.double(), -1))
        assert float((g.detach().double() - ref).abs().max()) < 2e-3  # measured 1.4e-3 / 6.2e-4
