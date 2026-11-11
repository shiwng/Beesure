"""P3-M5/M6: adversarial corpus (mission §8 families) + measured cliffs + autograd contracts.

Cliff transitions are MEASURED here (finest sweep 0.05) and archived to
benchmarks/results/cliff_transitions.json — never hardcoded from paper values.
"""
import json
import math
from pathlib import Path

import pytest
import torch

import robustsoftmax as rs

DTYPES = [torch.float64, torch.float32, torch.bfloat16]
IDEALIZED_CLIFF = {torch.bfloat16: 8 * math.log(2), torch.float32: 24 * math.log(2), torch.float64: 53 * math.log(2)}


def margin_row(m, K=3):
    z = torch.zeros(K)
    z[1:] = -m - math.log(K - 1)  # margin = m exactly
    return z


# ---------------------------------------------------------------- A: measured cliffs
@pytest.mark.parametrize("dtype", DTYPES)
def test_cliff_transition_measured_cpu(dtype):
    """Find the smallest margin where NATIVE CE first returns exactly 0.0 (fp32/fp64)
    or the fixed-form discontinuity appears; assert RobustSoftmax stays nonzero past it."""
    lo, hi, step = IDEALIZED_CLIFF[dtype] - 6.0, IDEALIZED_CLIFF[dtype] + 8.0, 0.05
    t = torch.tensor(0)
    transition = None
    m = lo
    while m <= hi:
        z = margin_row(m).to(dtype)
        std = float(torch.nn.functional.cross_entropy(z.unsqueeze(0), t.unsqueeze(0)).detach())
        if std == 0.0 and transition is None:
            transition = round(m, 2)
        m += step
    # RobustSoftmax: nonzero wherever e^{-m} is representable in the dtype
    for m in (transition + 0.5 if transition else hi, IDEALIZED_CLIFF[dtype] + 5.0):
        z = margin_row(min(m, 90.0)).to(dtype)
        loss = rs.cross_entropy(z, t)
        e_m = math.exp(-m)
        representable = e_m > torch.finfo(dtype).tiny
        if representable:
            assert float(loss.detach()) > 0.0, f"{dtype}: rs loss collapsed at m={m}"
        zr = z.clone().requires_grad_(True)
        g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
        assert bool(torch.isfinite(g).all())
        if dtype is not torch.bfloat16:
            scale = float(g.abs().max())
            assert abs(float(g.sum())) <= max(8 * torch.finfo(dtype).eps * scale, 1e-30)
    # record the measured transition (archived artifact)
    rec = {"dtype": str(dtype), "native_transition_margin": transition,
           "idealized_c_d": IDEALIZED_CLIFF[dtype]}
    path = Path("benchmarks/results/cliff_transitions.json")
    data = json.loads(path.read_text()) if path.exists() else {}
    data[f"cpu-{str(dtype).split('.')[-1]}"] = rec
    path.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------- B/C/D/E/F/G: margin & shape families
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_dominant_nontarget_individual_grads(dtype):
    # family C: maximum is NOT the target - every gradient component checked independently
    z = torch.tensor([1.0, 5.0, -2.0, 0.5], dtype=dtype)
    t = torch.tensor(0)
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
    p = torch.softmax(z.double(), -1)
    ref = p.clone(); ref[0] -= 1.0
    tol = 1e-12 if dtype is torch.float64 else 8 * torch.finfo(dtype).eps
    for i in range(4):
        assert abs(float(g[i]) - float(ref[i])) <= tol + tol * abs(float(ref[i])), i


def test_exact_ties_permutation_and_grads():
    # family D: tied maxima - permutation equivariance + equal gradients for tied entries
    # (fp64: ties are bitwise-identical only when the whole computation is fp64)
    for perm in ([0, 1, 2, 3], [1, 0, 3, 2], [3, 2, 1, 0]):
        base = torch.tensor([3.0, 3.0, 1.0, -2.0], dtype=torch.float64)
        z = base[perm].clone().requires_grad_(True)
        g = torch.autograd.grad(rs.log_softmax(z).sum(), z)[0]
        # tied-max entries (values 3.0) must have identical gradients
        tied = [i for i, v in enumerate(base) if v == 3.0]
        tied_perm = [perm.index(i) for i in tied]
        assert torch.allclose(g[tied_perm[0]], g[tied_perm[1]], rtol=1e-12, atol=1e-15)  # 1-ulp fp order tolerance
        # permutation equivariance: unpermuting recovers the canonical gradient
        zc = base.clone().requires_grad_(True)
        gc = torch.autograd.grad(rs.log_softmax(zc).sum(), zc)[0]
        assert torch.allclose(g[[perm.index(i) for i in range(4)]], gc, rtol=1e-12, atol=1e-15)


def test_near_ties_no_pathology():
    # family E: one-ULP near ties at several magnitudes
    for scale in (1.0, 100.0, 1e6):
        z = torch.tensor([scale, math.nextafter(scale, math.inf), scale - math.ulp(scale)], dtype=torch.float64)
        t = torch.tensor(0)
        zr = z.clone().requires_grad_(True)
        g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
        assert bool(torch.isfinite(g).all())
        scale_ref = float(g.abs().max())
        assert abs(float(g.sum())) <= max(8 * torch.finfo(torch.float64).eps * scale_ref, 1e-30)


def test_large_spread_mixed_signs():
    # family G: very large positive and negative finite values together
    z = torch.tensor([700.0, -700.0, 0.0, 350.0], dtype=torch.float64)
    t = torch.tensor(2)
    loss = rs.cross_entropy(z, t)
    assert abs(float(loss.detach()) - 700.0) < 1e-9  # LSE - z_t = 700 - 0
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
    p = torch.softmax(z.double(), -1)
    ref = p.clone(); ref[2] -= 1.0
    assert torch.allclose(g, ref, rtol=1e-12, atol=1e-300)


def test_translation_invariance_representable_shift():
    # family F: large common offset, fp64 (representable)
    z = torch.randn(6, dtype=torch.float64) * 3
    a = rs.log_softmax(z)
    b = rs.log_softmax(z + 500.0)
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------- H: underflow of non-max exps
def test_underflow_keeps_representable_gradient():
    # fp32: margin 90 -> e^-90 is denormal (survives); margin 110 -> 0
    for m, expect_zero in ((90.0, False), (110.0, True)):
        z = margin_row(m).to(torch.float32)
        t = torch.tensor(0)
        zr = z.clone().requires_grad_(True)
        loss = rs.cross_entropy(zr, t)
        g = torch.autograd.grad(loss, zr)[0]
        if expect_zero:
            assert float(g.abs().sum().detach()) == 0.0
        else:
            assert float(g[0].detach()) != 0.0
        assert bool(torch.isfinite(g).all())


# ---------------------------------------------------------------- S/T/Z: hetero rows, non-contiguous, repeated
def test_heterogeneous_batch_row_routing():
    z = torch.stack([
        torch.tensor([0.0, -120.0, -120.0]),          # dead row (teacher underflow; soft-target test below)
        torch.randn(3),
        margin_row(25.0),                              # past the cliff
        torch.tensor([float("-inf"), 0.0, float("-inf")]),  # erratum-style
    ])
    t = torch.tensor([0, 1, 0, 1])
    zr = z.clone().requires_grad_(True)
    loss = rs.cross_entropy(zr, t, reduction="sum")
    g = torch.autograd.grad(loss, zr)[0]
    assert bool(torch.isfinite(g).all())
    assert g[3].abs().sum().item() == 0.0              # erratum row: zero gradient, finite
    per_row = rs.cross_entropy(z, t, reduction="none")
    assert float(per_row[3]) == 0.0
    assert float(per_row[2]) > 0.0                      # cliff row preserved


def test_non_contiguous_inputs():
    z = torch.randn(8, 6).t()                          # (6, 8) non-contiguous
    assert not z.is_contiguous()
    p = rs.softmax(z, dim=-1)
    p_cont = rs.softmax(z.contiguous(), dim=-1)
    assert torch.allclose(p, p_cont)
    t = torch.randint(0, 8, (6,))
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t, reduction="sum"), zr)[0]
    zr2 = z.contiguous().clone().requires_grad_(True)
    g2 = torch.autograd.grad(rs.cross_entropy(zr2, t, reduction="sum"), zr2)[0]
    assert torch.allclose(g, g2)


def test_repeated_invocations_independent_graphs():
    z = torch.randn(3, 4)
    zT = torch.randn(3, 4)
    pairs = []
    for _ in range(3):
        zr = z.clone().requires_grad_(True)
        pairs.append((rs.soft_target_cross_entropy(zr, zT, reduction="sum"), zr))
    assert torch.allclose(pairs[0][0].detach(), pairs[2][0].detach())
    g0 = torch.autograd.grad(pairs[0][0], pairs[0][1])[0]
    g2 = torch.autograd.grad(pairs[2][0], pairs[2][1])[0]
    assert torch.equal(g0, g2)  # deterministic across repeated independent graphs


# ---------------------------------------------------------------- M6: autograd upstream-grad contracts
def test_upstream_nonuniform_none_reduction():
    torch.manual_seed(20)
    zT = torch.randn(4, 5, dtype=torch.float64)
    zS = (zT + torch.randn(4, 5, dtype=torch.float64) * 0.3).requires_grad_(True)
    w = torch.rand(4, dtype=torch.float64) + 0.5       # arbitrary nonuniform upstream
    per = rs.soft_target_cross_entropy(zS, zT, reduction="none")
    g = torch.autograd.grad(per, zS, w)[0]             # d(sum_i w_i * per_i)/dz_S
    ref = w.unsqueeze(-1) * (torch.softmax(zS.detach().double(), -1) - torch.softmax(zT.double(), -1))
    assert torch.allclose(g, ref, rtol=1e-12, atol=1e-15)


def test_upstream_nonuniform_rank3_dim0():
    torch.manual_seed(21)
    zT = torch.randn(2, 3, 5, dtype=torch.float64)
    zS = (zT + torch.randn(2, 3, 5, dtype=torch.float64) * 0.3).requires_grad_(True)
    w = torch.rand(3, 5, dtype=torch.float64) + 0.5
    per = rs.soft_target_cross_entropy(zS, zT, dim=0, reduction="none")
    g = torch.autograd.grad(per, zS, w)[0]
    ref = w.unsqueeze(0) * (torch.softmax(zS.detach().double(), dim=0) - torch.softmax(zT.double(), dim=0))
    assert torch.allclose(g, ref, rtol=1e-12, atol=1e-15)


def test_flagship_distinct_leaves_and_aliasing():
    torch.manual_seed(22)
    init = torch.randn(4, dtype=torch.float64)
    # Y: distinct equal leaves - student grad EXACTLY zero; teacher grad = exact formula
    student = init.clone().detach().requires_grad_(True)
    teacher = init.clone().detach().requires_grad_(True)
    loss = rs.soft_target_cross_entropy(student, teacher, reduction="sum")
    g_s, g_t = torch.autograd.grad(loss, (student, teacher))
    assert bool((g_s == 0).all())
    p = torch.softmax(init.double(), -1)
    L = float(-(p * torch.log_softmax(init.double(), -1)).sum())
    ref_t = -p * (torch.log_softmax(init.double(), -1) + L)
    assert torch.allclose(g_t, ref_t, rtol=1e-12, atol=1e-15)
    # X: same leaf twice - gradient ACCUMULATES student + teacher paths (documented;
    # this is why the aliasing pattern must never be used as a student-only test)
    shared = init.clone().detach().requires_grad_(True)
    loss_a = rs.soft_target_cross_entropy(shared, shared, reduction="sum")
    g_a = torch.autograd.grad(loss_a, shared)[0]
    assert torch.allclose(g_a, g_s + g_t, rtol=1e-12, atol=1e-15)


def test_teacher_only_and_student_only_grad():
    torch.manual_seed(23)
    zS = torch.randn(4, dtype=torch.float64)
    zT = torch.randn(4, dtype=torch.float64)
    # teacher only requires grad
    t_only = zT.clone().requires_grad_(True)
    loss = rs.soft_target_cross_entropy(zS, t_only, reduction="sum")
    g_t = torch.autograd.grad(loss, t_only)[0]
    ref = torch.autograd.grad(-(torch.softmax(t_only, -1) * torch.log_softmax(zS, -1)).sum(), t_only)[0]
    assert torch.allclose(g_t, ref, rtol=1e-12, atol=1e-15)
    # student only requires grad (teacher implicitly constant)
    s_only = zS.clone().requires_grad_(True)
    g_s = torch.autograd.grad(rs.soft_target_cross_entropy(s_only, zT, reduction="sum"), s_only)[0]
    ref_s = torch.softmax(s_only.detach().double(), -1) - torch.softmax(zT.double(), -1)
    assert torch.allclose(g_s, ref_s, rtol=1e-12, atol=1e-15)


def test_teacher_detached_by_caller():
    torch.manual_seed(24)
    teacher = torch.randn(4, dtype=torch.float64, requires_grad=True)
    zS = torch.randn(4, dtype=torch.float64, requires_grad=True)
    loss = rs.soft_target_cross_entropy(zS, teacher.detach(), reduction="sum")  # caller-detached frozen teacher
    loss.backward()
    assert teacher.grad is None  # detached teacher: no gradient by construction


def test_no_grad_forward():
    z = torch.randn(3, 4)
    with torch.no_grad():
        p = rs.softmax(z)
        lp = rs.log_softmax(z)
        loss = rs.cross_entropy(z, torch.tensor([0, 1, 2]))
        soft = rs.soft_target_cross_entropy(z, z.roll(1, -1), reduction="mean")
    assert not p.requires_grad and not lp.requires_grad and not loss.requires_grad and not soft.requires_grad


def test_p4_layout_parity_characterization():
    # The P4 layout adapter reassociates sums, so dim!=last results differ from the
    # the P4 layout adapter changes summation reassociation, so dim!=last results on
    # long class axes differ from the pre-P4 strided computation by 1-2 ulp. This test
    # pins the POST-P4 parity contract: (a) agreement with the pre-P4 strided formula
    # within a few ulp (not bitwise); (b) the EXACT contracts survive (equality
    # gradients bitwise zero, hard-CE gradient sums bitwise zero at the documented
    # fixture). Bit-identity across versions is NOT claimed for dim!=last.
    z = torch.randn(64, 5000, dtype=torch.float32)

    def pre_p4_core(zz, dim):
        i_max = torch.argmax(zz, dim=dim, keepdim=True)
        z_max = torch.take_along_dim(zz, i_max, dim=dim)
        is_max = torch.zeros_like(zz, dtype=torch.bool)
        is_max.scatter_(dim, i_max, True)
        zero = torch.zeros((), dtype=zz.dtype, device=zz.device)
        shifted = torch.where(is_max, zero, zz - z_max)
        s = torch.where(is_max, zero, torch.exp(shifted)).sum(dim=dim, keepdim=True)
        return shifted - torch.log1p(s)

    new = rs.log_softmax(z, dim=0)
    old = pre_p4_core(z, 0)
    diff = float((new - old).abs().max())
    assert diff <= 4 * torch.finfo(torch.float32).eps * 2, (
        f"layout parity drifted beyond few-ulp: {diff:.3e}")
    # exact contracts survive on this shape
    zT = torch.tensor([0.3, -0.7] + [-800.0] * 62)
    zS = zT.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
    assert bool((g == 0).all()), "dead-row equality gradient must remain exactly zero on K=64"
    zr = margin_row(25.0, K=3).to(torch.float32).clone().requires_grad_(True)
    g25 = torch.autograd.grad(rs.cross_entropy(zr, torch.tensor(0)), zr)[0]
    assert float(g25.sum()) == 0.0, "hard-CE gradient sum must remain bitwise zero at the fixture"


def test_double_backward_characterization():
    # documented limitation (P2): second derivative support is out of scope. The
    # honest characterization: create_graph=True returns finite first-order grads
    # that are DETACHED (no silent partial second-order support).
    z = torch.randn(4, dtype=torch.float64, requires_grad=True)
    zT = torch.randn(4, dtype=torch.float64)
    loss = rs.soft_target_cross_entropy(z, zT, reduction="sum")
    (g,) = torch.autograd.grad(loss, z, create_graph=True)
    assert bool(torch.isfinite(g).all())
    assert not g.requires_grad  # second-order graph is NOT built - explicit limitation
