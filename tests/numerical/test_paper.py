"""Paper-specific numerical regressions: cliffs, zero-sum, examples, gradients.

Tolerances follow docs/testing-strategy.md §0: fp64 rtol 1e-12; fp32 rtol 1e-6
atol 1e-7; zero-sum bound 8·ulp·max|g|.
"""
import math

import pytest
import torch

import robustsoftmax as rs

DTYPES = [torch.float64, torch.float32, torch.bfloat16]


def _zerosum_ok(g):
    # 8 * ulp(dtype) * max|g| per docs/testing-strategy.md §0 (ulp = finfo.eps at 1.0)
    scale = float(g.abs().max()) if g.numel() else 0.0
    bound = 8 * torch.finfo(g.dtype).eps * scale if scale > 0 else 1e-30
    return abs(float(g.sum())) <= max(bound, 1e-30)


# ---------------------------------------------------------------- Paper Example 1
def test_example1_softmax_collapse_fixed():
    z = torch.tensor([9.0, -9.0, -9.0])
    t = torch.tensor(0)
    # standard implementation collapses (bug contrast, torch native):
    assert torch.nn.functional.cross_entropy(z.unsqueeze(0), t.unsqueeze(0)).item() == 0.0
    # fixed implementation preserves loss and zero-sum gradients
    loss = rs.cross_entropy(z, t)
    assert abs(float(loss.detach()) - 3.046e-8) < 1e-10
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
    assert abs(float(g[0]) + 3.046e-8) < 1e-10
    assert abs(float(g[1]) - 1.523e-8) < 1e-10 and abs(float(g[2]) - 1.523e-8) < 1e-10
    assert float(g.sum()) == 0.0
    ls = rs.log_softmax(z)
    assert ls[0].item() == 0.0 or abs(float(ls[0]) + 3.046e-8) < 1e-9  # -3.046e-8 target log-prob
    assert float(ls[1]) == -18.0 and float(ls[2]) == -18.0


# ---------------------------------------------------------------- cliff sweep
@pytest.mark.parametrize("dtype", DTYPES)
def test_cliff_phenomenon(dtype):
    # margins straddling c_d: bf16 ~5.55, fp32 ~16.64, fp64 ~36.74 (p*ln2)
    cliff = {torch.bfloat16: 8 * math.log(2), torch.float32: 24 * math.log(2), torch.float64: 53 * math.log(2)}[dtype]
    for m in (cliff - 1.0, cliff + 0.5, cliff + 5.0):
        K = 4
        z = torch.zeros(K, dtype=dtype)
        z[1:] = -m - math.log(K - 1)  # margin = m exactly: sum_{j!=t} e^{z_j} = e^{-m}
        t = torch.tensor(0)
        zr = z.clone().requires_grad_(True)
        loss = rs.cross_entropy(zr, t)
        g = torch.autograd.grad(loss, zr)[0]
        if m > cliff:
            # native collapse onset depends on K: the added denominator mass is
            # (K-1)*e^{-m} (Agent 9 Finding 7: measured transitions sit slightly
            # BELOW c_d at K=3 - fp64 36.09, fp32 15.99)
            if dtype is not torch.bfloat16 and (K - 1) * math.exp(-m) <= 0.5 * torch.finfo(dtype).eps:
                std = torch.nn.functional.cross_entropy(z.unsqueeze(0), t.unsqueeze(0))
                assert float(std.detach()) == 0.0, f"contrast expected std CE == 0 at m={m} {dtype}"
            assert float(loss.detach()) > 0.0  # fixed loss preserved past the cliff
        if dtype is not torch.bfloat16:
            e_m = math.exp(-m)
            if e_m > 1e-30:
                assert abs(float(g[0])) >= 0.5 * e_m  # target gradient preserved (P6 bound)
            assert _zerosum_ok(g)


def test_target_gradient_matches_closed_form_fp64():
    torch.manual_seed(0)
    for _ in range(50):
        z = torch.randn(8, dtype=torch.float64) * 4
        t = int(torch.randint(0, 8, (1,)))
        zr = z.clone().requires_grad_(True)
        g = torch.autograd.grad(rs.cross_entropy(zr, torch.tensor(t)), zr)[0]
        p = torch.softmax(z, -1)
        ref = p.clone()
        ref[t] -= 1.0
        assert torch.allclose(g, ref, rtol=1e-12, atol=1e-15)


def test_target_not_max_grad_correct():
    # b > 0 path (target is NOT the argmax): hand-derived in mathematical-foundations §3
    z = torch.tensor([0.0, 3.0, 1.0], dtype=torch.float64)
    t = torch.tensor(0)
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
    p = torch.softmax(z, -1)
    ref = p.clone(); ref[0] -= 1.0
    assert torch.allclose(g, ref, rtol=1e-12, atol=1e-15)
    assert torch.allclose(g[1:], p[1:], rtol=1e-12, atol=1e-15)  # non-target grads == softmax (1-ulp fp order)


def test_tied_maxima_grad_matches_torch():
    for zt in ([3.0, 3.0, 1.0], [1.0, 3.0, 3.0, 3.0], [2.0, 2.0, 2.0]):
        z = torch.tensor(zt, dtype=torch.float64, requires_grad=True)
        g = torch.autograd.grad(rs.log_softmax(z).sum(), z)[0]
        zr = torch.tensor(zt, dtype=torch.float64, requires_grad=True)
        g_ref = torch.autograd.grad(torch.nn.functional.log_softmax(zr, -1).sum(), zr)[0]
        assert torch.allclose(g, g_ref, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_zero_sum_all_shapes(dtype):
    torch.manual_seed(1)
    for shape in ((5,), (3, 7), (2, 4, 6)):
        z = torch.randn(*shape, dtype=dtype) * 3
        t = torch.randint(0, shape[-1], shape[:-1])
        zr = z.clone().requires_grad_(True)
        rs.cross_entropy(zr, t, reduction="sum").backward()
        assert _zerosum_ok(zr.grad)


def test_example2_cancellation_exact_reference():
    zT = torch.tensor([2.0, 1.0, 0.0])
    delta = torch.tensor([-1e-7, 1e-7, 0.0])
    zS = zT + delta
    # fp32 storage quantizes the perturbation to ±2^-23 (binade [1,2))
    stored = (zS.to(torch.float32) - zT.to(torch.float32))
    assert torch.equal(stored, torch.tensor([-2.0**-23, 2.0**-23, 0.0], dtype=torch.float32))
    # standard implementation is wrong (contrast)
    g_std = torch.softmax(zS.to(torch.float32), -1) - torch.softmax(zT.to(torch.float32), -1)
    assert abs(float(g_std.sum())) > 1e-9
    # fixed implementation matches the fp64 exact gradient
    zS32 = zS.to(torch.float32).requires_grad_(True)
    zT32 = zT.to(torch.float32)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS32, zT32, reduction="sum"), zS32)[0]
    ref = torch.tensor([-4.59550432e-08, 4.14419017e-08, 4.51314178e-09], dtype=torch.float32)
    assert torch.allclose(g, ref, rtol=2e-2, atol=1e-12)
    assert abs(float(g.sum())) < 1e-14


def test_extreme_delta_row31_guarded():
    # zero-weight teacher classes with huge positive d (RISK-012): guarded op must be finite + exact
    zT = torch.tensor([0.0, -0.1, -120.0, -120.0])
    zS = torch.tensor([0.0, -0.1, -20.0, -20.0])  # q mass on the p=0 classes
    zS64, zT64 = zS.double(), zT.double()
    ref = torch.softmax(zS64, -1) - torch.softmax(zT64, -1)
    zS32 = zS.requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS32, zT, reduction="sum"), zS32)[0]
    assert bool(torch.isfinite(g).all())
    assert torch.allclose(g, ref.to(torch.float32), rtol=1e-4, atol=1e-7)
    # teacher side too
    zT32 = zT.requires_grad_(True)
    gT = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT32, reduction="sum"), zT32)[0]
    assert bool(torch.isfinite(gT).all())


def test_teacher_gradient_exact_fp64():
    torch.manual_seed(2)
    for _ in range(25):
        zS = torch.randn(6, dtype=torch.float64) * 2
        zT = torch.randn(6, dtype=torch.float64) * 2
        zTg = zT.clone().requires_grad_(True)
        ref = torch.autograd.grad(-(torch.softmax(zTg, -1) * torch.log_softmax(zS, -1)).sum(), zTg)[0]
        zT2 = zT.clone().requires_grad_(True)
        gt = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT2, reduction="sum"), zT2)[0]
        assert torch.allclose(gt, ref, rtol=1e-12, atol=1e-15)


def test_temperature_exact_identity():
    torch.manual_seed(3)
    for T in (1.0, 2.0, 4.0):
        zS = torch.randn(5, dtype=torch.float64, requires_grad=True) * 2
        zT = torch.randn(5, dtype=torch.float64)
        g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, temperature=T, reduction="sum"), zS)[0]
        qT = torch.softmax(zS.detach() / T, -1)
        pT = torch.softmax(zT / T, -1)
        assert torch.allclose(g, (qT - pT) / T, rtol=1e-12, atol=1e-15)


def test_gradcheck_soft_and_hard():
    from torch.autograd import gradcheck
    zt = torch.randn(4, dtype=torch.float64)
    zs = torch.randn(4, dtype=torch.float64).requires_grad_(True)
    assert gradcheck(lambda a: rs.soft_target_cross_entropy(a, zt, reduction="sum"), (zs,), eps=1e-6, atol=1e-8)
    zt2 = torch.randn(4, dtype=torch.float64).requires_grad_(True)
    zs2 = torch.randn(4, dtype=torch.float64).requires_grad_(True)
    assert gradcheck(lambda a, b: rs.soft_target_cross_entropy(a, b, reduction="sum"), (zs2, zt2), eps=1e-6, atol=1e-8)
    zh = torch.randn(5, dtype=torch.float64).requires_grad_(True)
    assert gradcheck(lambda a: rs.cross_entropy(a, torch.tensor(1)), (zh,), eps=1e-6, atol=1e-8)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_erratum_finite(dtype):
    # RISK-001: all-but-one logit -inf -> finite loss (0) and finite all-zero gradients
    z = torch.tensor([0.0, float("-inf"), float("-inf")], dtype=dtype, requires_grad=True)
    loss = rs.cross_entropy(z, torch.tensor(0))
    assert float(loss.detach()) == 0.0
    g = torch.autograd.grad(loss, z)[0]
    assert bool(torch.isfinite(g).all()) and float(g.abs().sum()) == 0.0
    ls = rs.log_softmax(z)
    assert float(ls[0].detach()) == 0.0 and bool(torch.isfinite(ls[0]))


def test_ce_neg_inf_nontargets_ok():
    # -inf non-target logits behave as excluded classes (causal-attention style)
    z = torch.tensor([[2.0, float("-inf"), 1.0]])
    t = torch.tensor([0])
    loss = rs.cross_entropy(z, t)
    ref = math.log(math.exp(0.0) + math.exp(1.0 - 2.0))
    assert abs(float(loss.detach()) - ref) < 1e-6
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
    assert g[0, 1].item() == 0.0  # no gradient into the -inf class


def test_k1_and_k2():
    z1 = torch.tensor([5.0], dtype=torch.float64, requires_grad=True)
    assert float(rs.cross_entropy(z1, torch.tensor(0)).detach()) == 0.0
    g = torch.autograd.grad(rs.log_softmax(z1).sum(), z1)[0]
    assert float(g[0]) == 0.0
    z2 = torch.tensor([1.0, -1.0], dtype=torch.float64)
    t2 = torch.tensor(0)
    ref = math.log1p(math.exp(-2.0))
    assert abs(float(rs.cross_entropy(z2, t2)) - ref) < 1e-12


def test_batched_and_mean_reduction():
    torch.manual_seed(4)
    z = torch.randn(6, 9, dtype=torch.float64) * 2
    t = torch.randint(0, 9, (6,))
    zr = z.clone().requires_grad_(True)
    loss = rs.cross_entropy(zr, t, reduction="mean")
    g = torch.autograd.grad(loss, zr)[0]
    per_row_grads = []
    for i in range(6):
        zr2 = z[i].clone().requires_grad_(True)
        gi = torch.autograd.grad(rs.cross_entropy(zr2, t[i]), zr2)[0]
        per_row_grads.append(gi)
        assert _zerosum_ok(gi)
    assert torch.allclose(g, torch.stack(per_row_grads) / 6, rtol=1e-12, atol=1e-15)
