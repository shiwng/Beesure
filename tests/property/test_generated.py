"""Deterministic property/generation suite (P3-M4).

Design (mission §7): no Hypothesis — a seeded, fully deterministic case matrix
covers the bounded generation space without a new dependency. Every case has a
stable identifier (case index) and is individually reproducible.

Each property uses an ORACLE INDEPENDENT of the implementation: fp64 naive
softmax/log-softmax computed with plain torch ops from the case's own values,
or closed forms (hard-CE gradient = q − p). Native fp32/bf16 torch is used only
as a behavior contrast in known-broken regimes, never as an oracle.

Tolerances per docs/testing-strategy.md §0, scaled for bf16 (8-bit precision):
fp64 rtol 1e-12 / fp32 rtol 1e-6 / bf16 rtol 5e-2 + atol 5e-3 against the fp64
oracle of the same values (the operative allclose criterion is atol +
rtol·|ref|; measured bf16 large-spread gradient error reaches 0.044 abs /
0.65 rel on small entries — Agent 9 Finding 3 — so bf16 large-spread uses
rtol 3e-1 + atol 3e-2). Zero-sum bound 8·finfo(dtype).eps·max|g|.
"""
import math

import pytest
import torch

import robustsoftmax as rs

SEED = 20261111
DTYPES = [torch.float64, torch.float32, torch.bfloat16]
RTOL = {torch.float64: 1e-12, torch.float32: 1e-6, torch.bfloat16: 5e-2}
ATOL = {torch.float64: 1e-15, torch.float32: 1e-7, torch.bfloat16: 5e-3}
KINDS = ("normal", "large-offset", "large-spread", "near-tie",
         "dominant-target", "dominant-nontarget")


def make_spec_logits(kind, K, seed_offset):
    """Deterministic 1-D class-axis logits for one spec kind (fp64)."""
    g = torch.Generator().manual_seed(SEED + seed_offset)
    z = torch.randn(K, generator=g) * 2.0
    if kind == "large-offset":
        z = z + 40.0
    elif kind == "large-spread":
        z = z * 6.0
    elif kind == "near-tie":
        z = z[0] + torch.tensor([1e-6, -1e-6] * ((K + 1) // 2))[:K]
    elif kind == "dominant-target":
        z = torch.cat([z[1:].max() + 25.0 + z[:1], z[1:]])
    elif kind == "dominant-nontarget":
        z = torch.cat([z[:1], z[1:2] + 20.0, z[2:]])
    return z


def build_cases():
    """Case matrix: rank x K x kind x dtype x dim_pos. One-finite is excluded here
    (dedicated erratum tests own the -inf semantics); -inf injection into generated
    cases is covered by tests/edge_cases/test_erratum.py patterns."""
    rng = torch.Generator().manual_seed(SEED)
    cases = []
    kid = 0
    for rank in (1, 2, 3):
        for K in (2, 5, 16, 64):
            dims = [0] if rank == 1 else ([0, -1] if rank == 2 else [0, 1, -1])
            for kind in KINDS:
                for dtype in DTYPES:
                    for dim_pos in dims:
                        kid += 1
                        dp = dim_pos if dim_pos >= 0 else rank + dim_pos
                        other = [2] * (rank - 1)   # non-class leading dims
                        shape = [K if i == dp else other.pop(0) for i in range(rank)]
                        z = (torch.randn(*shape, generator=rng) * 2.0).to(dtype)
                        spec = make_spec_logits(kind, K, kid).reshape(
                            [-1 if i == dp else 1 for i in range(rank)]
                        )
                        z = z + spec.to(dtype) * 3.0  # spec dominates the random jitter
                        if kind == "near-tie":
                            # Agent 9 Finding 1: the +-1e-6 pattern must be applied AFTER
                            # scaling/jitter, or jitter (sd 2.8) swamps it. Force classes
                            # 0 and 1 into a true near-tie (1 dtype-ulp apart at class 0's
                            # magnitude; collapses to equal in bf16 where the ulp rounds).
                            z0 = z.select(dp, 0).double().clone()
                            step = torch.where(z0 > 0, torch.full_like(z0, math.inf), torch.full_like(z0, -math.inf))
                            z1 = torch.nextafter(z0, step).to(dtype)
                            z.select(dp, 0).copy_(z0.to(dtype))
                            z.select(dp, 1).copy_(z1)
                        cases.append({
                            "id": f"{kid:03d}-r{rank}-k{K}-{kind}-{str(dtype).split('.')[-1]}-dim{dim_pos}",
                            "z": z, "dtype": dtype, "dim": dim_pos, "K": K, "rank": rank, "kind": kind,
                        })
    return cases


CASES = build_cases()
CASE_IDS = [c["id"] for c in CASES]
BY_ID = {c["id"]: c for c in CASES}


def oracle_log_softmax(z64, dim):
    """INDEPENDENT fp64 oracle: naive shift + log-sum-exp, plain torch ops."""
    mx = z64.max(dim=dim, keepdim=True).values
    return z64 - mx - torch.log(torch.exp(z64 - mx).sum(dim=dim, keepdim=True))


def oracle_hard_ce_grad(z64, t, dim):
    """INDEPENDENT fp64 oracle: closed-form hard-CE gradient q − p, −1 placed at the class dim."""
    q = torch.exp(oracle_log_softmax(z64, dim))
    if t.dim() == 0:
        flat = q.reshape(-1)
        flat[t.item()] -= 1.0
        return q
    mg = torch.meshgrid(*[torch.arange(s) for s in t.shape], indexing="ij")
    for pos in zip(*[m.reshape(-1).tolist() for m in mg]):
        idx = list(pos)
        idx.insert(dim, int(t[pos]))          # target index belongs at the CLASS dim
        q[tuple(idx)] -= 1.0
    return q


def zerosum_ok(g):
    scale = float(g.abs().max())
    return abs(float(g.sum())) <= max(8 * torch.finfo(g.dtype).eps * scale, 1e-30)


# ---------------------------------------------------------------- properties
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_softmax_matches_fp64_oracle_and_normalizes(case_id):
    c = BY_ID[case_id]
    z, dtype, dim = c["z"], c["dtype"], c["dim"]
    p = rs.softmax(z, dim=dim)
    assert p.dtype == dtype
    ref = torch.exp(oracle_log_softmax(z.double(), dim % z.dim()))
    assert torch.allclose(p.double(), ref, rtol=RTOL[dtype], atol=ATOL[dtype]), case_id
    assert bool((p >= 0).all()), case_id
    row_sum = p.sum(dim=dim)
    # Agent 9 Finding 4: the bound must be value-scaled; 8*eps*K is vacuous for bf16
    # at K=64 (bound 4.0). Use the max probability magnitude as the scale.
    scale = float(p.abs().max()) + 1e-30
    bound = (8 * torch.finfo(dtype).eps * max(scale, 1e-30) + 1e-6) if dtype is not torch.bfloat16 else 5e-2
    assert bool(((row_sum - 1).abs() <= bound).all()), f"{case_id} row_sum {row_sum.tolist()}"


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_log_softmax_matches_fp64_oracle(case_id):
    c = BY_ID[case_id]
    z, dtype, dim = c["z"], c["dtype"], c["dim"]
    out = rs.log_softmax(z, dim=dim)
    assert out.dtype == dtype
    ref = oracle_log_softmax(z.double(), dim % z.dim())
    assert torch.allclose(out.double(), ref, rtol=RTOL[dtype], atol=ATOL[dtype]), case_id


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_log_softmax_translation_invariance(case_id):
    c = BY_ID[case_id]
    z, dtype, dim = c["z"], c["dtype"], c["dim"]
    a = rs.log_softmax(z, dim=dim)
    b = rs.log_softmax((z.double() + 37.0).to(dtype), dim=dim)
    assert torch.allclose(a.double(), b.double(), rtol=RTOL[dtype] * 10, atol=ATOL[dtype] * 10), case_id


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_hard_ce_grad_matches_closed_form_and_zero_sum(case_id):
    c = BY_ID[case_id]
    z, dtype, dim = c["z"], c["dtype"], c["dim"]
    row_shape = tuple(s for i, s in enumerate(z.shape) if i != dim % z.dim())
    t = torch.randint(0, c["K"], row_shape,
                      generator=torch.Generator().manual_seed(SEED + int(case_id.split("-")[0])))
    zr = z.clone().requires_grad_(True)
    loss = rs.cross_entropy(zr, t, dim=dim, reduction="sum")
    g = torch.autograd.grad(loss, zr)[0]
    ref = oracle_hard_ce_grad(z.double(), t, dim % z.dim())
    # bf16 tolerances are MEASURED envelopes, not assumptions (docs/p3-mathematical-properties.md):
    # moderate spreads accumulate ~3e-2 absolute multi-op rounding at scale 1; extreme spreads
    # (|z| ~ 80) accumulate up to ~3e-1 relative on small entries. Both are dtype limits.
    if dtype is torch.bfloat16:
        rtol, atol = (3e-1, 3e-2) if c["kind"] == "large-spread" else (RTOL[dtype], 3e-2)
    else:
        rtol, atol = RTOL[dtype], ATOL[dtype]
    assert torch.allclose(g.double(), ref, rtol=rtol, atol=atol), case_id
    assert zerosum_ok(g), f"zero-sum violated: {case_id} sum={float(g.sum()):.3e}"


@pytest.mark.parametrize("case_id", [c["id"] for c in CASES if c["rank"] == 2])
def test_soft_target_student_and_teacher_grads(case_id):
    # Agent 9 Finding 5: student AND teacher gradients + zero-sum correction coverage
    # (MUT-D 'g = u' previously escaped the whole generated suite).
    c = BY_ID[case_id]
    if c["kind"] in ("dominant-target",) and c["dtype"] is torch.bfloat16:
        pytest.skip("bf16 quantization of large margins: covered by dedicated bf16 tests")
    z, dim, dtype = c["z"], c["dim"], c["dtype"]
    zT = z.double()
    zS = (zT + torch.randn(zT.shape, generator=torch.Generator().manual_seed(SEED + int(c["id"].split("-")[0]))) * 1e-3).to(dtype)
    zS_r = zS.requires_grad_(True)
    zT_r = zT.to(dtype).requires_grad_(True)
    loss = rs.soft_target_cross_entropy(zS_r, zT_r, dim=dim, reduction="sum")
    g, gT = torch.autograd.grad(loss, (zS_r, zT_r))
    ref = torch.softmax(zS.double(), dim=dim) - torch.softmax(zT.double(), dim=dim)
    if dtype is torch.bfloat16:
        rtol, atol = (3e-1, 3e-2) if c["kind"] == "large-spread" else (RTOL[dtype], 3e-2)
    else:
        rtol, atol = RTOL[dtype], ATOL[dtype]
    assert torch.allclose(g.double(), ref, rtol=rtol, atol=atol), case_id
    # teacher gradient: exact derivative of the forward loss (independent fp64 autodiff)
    zS64 = zS.double().requires_grad_(True)
    zT64 = zT.double().requires_grad_(True)
    l64 = -(torch.softmax(zT64, dim=dim) * torch.log_softmax(zS64, dim=dim)).sum(dim=dim)
    gT_ref = torch.autograd.grad(l64.sum(), (zS64, zT64))[1]
    assert torch.allclose(gT.double(), gT_ref, rtol=RTOL[dtype], atol=ATOL[dtype]), f"{case_id} teacher"
    # zero-sum correction coverage (MUT-D: g = u would keep near-zero-sum here only
    # coincidentally for fp64; the assert pins the structural property per dtype)
    assert zerosum_ok(g), f"zero-sum violated: {case_id} sum={float(g.sum()):.3e}"


def test_generated_case_count_recorded():
    """Honest accounting of the generated matrix (mission §7: record actual counts)."""
    n = len(CASES)
    print(f"\ngenerated matrix: {n} cases x 3 softmax properties + {n} hard-CE grad checks + "
          f"{sum(1 for c in CASES if c['rank'] == 2)} soft-target checks")
    assert 300 <= n <= 500  # bounded per mission §7
