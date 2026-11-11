#!/usr/bin/env python
"""RobustSoftmax P1 -- independent mathematical verification of arXiv:2610.31642v3.

Research artifact, NOT the library (implementation is P2). Every check prints
PASS/FAIL with computed values. Run:

    .venv/bin/python research/verification/verify_core.py

Checks:
  1. Precision cliffs c16/c32/c64 (paper: ~5.5 / ~16.6 / ~36.7)
  2. Paper Example 1 (z=[9,-9,-9], t=0, fp32): Softmax Collapse + fixed port
  3. Paper Example 2 (z_T=[2,1,0] + 1e-7 perturbation, fp32): Cancellation + Eq 9 port
  4. Eq 9 identities over random fp64 draws
  5. Hard-target CE listing incl. target-not-the-max (b > 0 path)
  6. Erratum mechanism: softplus(log s) vs log1p(s) at s = 0
  7. Margin equilibrium m*(eps) ~ log(1/eps) vs Table 1
"""
import math
import numpy as np

f32 = np.float32
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n       {detail}" if detail else ""))


# ---------------------------------------------------------------- bf16 emulation
def bf16(x):
    """Round fp32 -> bf16 values (round-to-nearest-even) via bit manipulation.

    Exact for the finite inputs used here. Caveat: real bf16 hardware may flush
    subnormals to zero; not exercised in these checks.
    """
    u = np.ascontiguousarray(np.atleast_1d(np.asarray(x, dtype=np.float32))).view(np.uint32)
    r = ((u >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u + r) & np.uint32(0xFFFF0000)).view(np.float32).copy()


def bf16_scalar(x):
    return float(bf16(x)[0])


# ============================================================ 1. precision cliffs
print("== 1. Precision cliffs: smallest m with 1 + 2^-m == 1.0 ==")


def cliff_dt(dt):
    one = dt(1.0)
    m = 1
    while dt(1.0) + dt(2.0 ** -m) != one:
        m += 1
    return m


m32 = cliff_dt(f32)
m64_c = cliff_dt(np.float64)


def cliff_bf16():
    m = 1
    while bf16_scalar(np.float64(1.0) + np.float64(2.0 ** -m)) != 1.0:
        m += 1
    return m


m16 = cliff_bf16()
print(f"    bf16: m={m16} -> c16 = {m16 * math.log(2):.2f}")
print(f"    fp32: m={m32} -> c32 = {m32 * math.log(2):.2f}")
print(f"    fp64: m={m64_c} -> c64 = {m64_c * math.log(2):.2f}")
check("1a. bf16 cliff ~5.5 (paper)", m16 == 8, f"c16 = {m16 * math.log(2):.3f}")
check("1b. fp32 cliff ~16.6 (paper)", m32 == 24, f"c32 = {m32 * math.log(2):.3f}")
check("1c. fp64 cliff ~36.7 (paper)", m64_c == 53, f"c64 = {m64_c * math.log(2):.3f}")

# ============================================================ 2. Example 1
print("== 2. Example 1: z=[9,-9,-9], t=0, fp32 (Softmax Collapse) ==")


def std_log_softmax(z):
    """Standard framework formula: x - max - log(sum(exp(x - max)))."""
    z = np.asarray(z, dtype=f32)
    mx = z.max(axis=-1, keepdims=True)
    shifted = (z - mx).astype(f32)
    lse = (mx + np.log(np.exp(shifted).sum(axis=-1, keepdims=True, dtype=f32))).astype(f32)
    return (z - lse).astype(f32)


def fixed_log_softmax(z):
    """Port of the paper's Eq 5 JAX listing."""
    z = np.asarray(z, dtype=f32)
    i_max = np.argmax(z, axis=-1)
    z_max = np.take_along_axis(z, i_max[..., None], axis=-1)
    is_max = np.zeros(z.shape, dtype=bool)
    np.put_along_axis(is_max, i_max[..., None], True, axis=-1)
    shifted = np.where(is_max, f32(0.0), (z - z_max).astype(f32))  # exact 0 at argmax
    exp_others = np.where(is_max, f32(0.0), np.exp(shifted))
    s = exp_others.sum(axis=-1, keepdims=True, dtype=f32)
    return (shifted - np.log1p(s)).astype(f32)


def fixed_cross_entropy(z, t):
    """Port of the paper's hard-target CE listing (handles target != argmax)."""
    z = np.asarray(z, dtype=f32)
    t = np.asarray(t)
    z_t = np.take_along_axis(z, t[..., None], axis=-1)
    is_t = np.zeros(z.shape, dtype=bool)
    np.put_along_axis(is_t, t[..., None], True, axis=-1)
    shifted = np.where(is_t, f32(0.0), (z - z_t).astype(f32))
    b = shifted.max(axis=-1, keepdims=True)
    s = np.where(is_t, f32(0.0), np.exp((shifted - b).astype(f32))).sum(axis=-1, dtype=f32)
    return (b[..., 0] + np.log1p(s + np.expm1(-b[..., 0]))).astype(f32)


z1 = np.array([9.0, -9.0, -9.0], dtype=f32)
t1 = np.array(0)
m_true = 18.0 - math.log(2.0)  # 17.3069...
print(f"    true margin m = 18 - ln2 = {m_true:.4f};  e^-m = {math.exp(-m_true):.4e}")

ls_std = std_log_softmax(z1)
ls_fix = fixed_log_softmax(z1)
ce_std = -ls_std[t1]
ce_fix = fixed_cross_entropy(z1, t1)
print(f"    std  log_softmax: {ls_std}   fixed: {ls_fix}")
print(f"    std  CE loss: {ce_std}   fixed CE loss: {ce_fix}")

check("2a. std log_softmax target rounds to 0.0", ls_std[t1] == f32(0.0), f"got {ls_std[t1]!r}")
check("2b. fixed log_softmax target = -3.046e-8", abs(float(ls_fix[t1]) + 3.046e-8) < 1e-10, f"got {ls_fix[t1]!r}")
check("2c. std CE loss rounds to 0.0 (bug)", ce_std == f32(0.0), f"got {ce_std!r}")
check("2d. fixed CE loss = 3.046e-8 (matches paper)", abs(float(ce_fix) - 3.046e-8) < 1e-10, f"got {ce_fix!r}")

# Gradients: closed forms of Eq 3/4 (what autodiff produces), fp32 evaluation
e_m = f32(math.exp(-m_true))  # 3.046e-8
g_fix = np.array([-(e_m / (1 + e_m)), math.exp(-18.0) / (1 + e_m), math.exp(-18.0) / (1 + e_m)], dtype=f32)
q_std = np.exp(ls_std)
g_std = (q_std - np.array([1.0, 0, 0], f32)).astype(f32)
print(f"    std  grads: {g_std}  sum = {float(g_std.sum()):.6e}")
print(f"    fixed grads: {g_fix}  sum = {float(g_fix.sum()):.3e}")
check("2e. std target grad collapses to 0", g_std[0] == f32(0.0), f"got {g_std[0]!r}")
check("2f. std grads do NOT sum to 0 (Eq 4)", abs(float(g_std.sum()) - float(e_m)) < 1e-9,
      f"sum = {float(g_std.sum()):.4e} vs e^-m = {float(e_m):.4e}")
check("2g. fixed grads sum to 0", abs(float(g_fix.sum())) < 1e-9, f"sum = {float(g_fix.sum()):.3e}")
check("2h. fixed target grad ~ -e^-m", abs(float(g_fix[0]) + float(e_m)) / float(e_m) < 1e-5)

m_ref = -np.log(np.sum(np.exp(np.float64(z1[1:]) - np.float64(z1[0]))))  # e^{-m} = sum_j e^{z_j - z_t}
loss_ref = np.log1p(np.exp(-m_ref))
check("2i. fixed fp32 loss matches fp64 reference", abs(float(ce_fix) - float(loss_ref)) / float(loss_ref) < 1e-5,
      f"fp32 {float(ce_fix):.6e} vs fp64 {float(loss_ref):.6e}")

# ============================================================ 3. Example 2
print("== 3. Example 2: soft-target cancellation, fp32 ==")


def fixed_soft_ce(z_S, z_T):
    """Port of the paper's Eq 9 soft-target listing. Returns (loss, g)."""
    z_S = np.asarray(z_S, f32)
    z_T = np.asarray(z_T, f32)
    log_q = fixed_log_softmax(z_S)
    q = np.exp(log_q)
    p = np.exp(std_log_softmax(z_T))
    delta = (z_S - z_T).astype(f32)
    d = (delta - (p * delta).sum(axis=-1, keepdims=True, dtype=f32)).astype(f32)
    s = (d - np.log1p((p * np.expm1(d)).sum(axis=-1, keepdims=True, dtype=f32))).astype(f32)
    u = np.where(np.abs(s) < 1, (p * np.expm1(s)).astype(f32), (q - p).astype(f32))
    g = (u - q * u.sum(axis=-1, keepdims=True, dtype=f32)).astype(f32)
    loss = -(p * log_q).sum(axis=-1, dtype=f32)
    return loss, g


zT = np.array([2.0, 1.0, 0.0], dtype=f32)
delta_in = np.array([-1e-7, 1e-7, 0.0], dtype=f32)
zS = (zT + delta_in).astype(f32)
delta_actual = (zS - zT).astype(f32)
print(f"    fp32-stored perturbation delta = {delta_actual}  (1e-7 quantizes to 2^-23 near 1.0/2.0)")

zS64, zT64 = zS.astype(np.float64), zT.astype(np.float64)
q_ref = np.exp(zS64 - (zS64.max() + np.log(np.exp(zS64 - zS64.max()).sum())))
p_ref = np.exp(zT64 - (zT64.max() + np.log(np.exp(zT64 - zT64.max()).sum())))
g_exact = q_ref - p_ref

q_std32 = np.exp(std_log_softmax(zS))
p_std32 = np.exp(std_log_softmax(zT))
g_std_soft = (q_std32 - p_std32).astype(f32)

loss_fix, g_fix_soft = fixed_soft_ce(zS, zT)
print(f"    exact  (fp64 ref): {g_exact}")
print(f"    fixed  (fp32)    : {g_fix_soft}")
print(f"    std    (fp32)    : {g_std_soft}")
rel = np.max(np.abs(g_fix_soft - g_exact) / np.maximum(np.abs(g_exact), 1e-12))
check("3a. fixed soft-target grad matches fp64 exact", rel < 2e-2, f"max rel diff = {rel:.2e}")
check("3b. fixed soft-target grad sums to 0", abs(float(g_fix_soft.sum())) < 1e-9, f"sum = {float(g_fix_soft.sum()):.2e}")
rel_std = np.max(np.abs(g_std_soft - g_exact) / np.maximum(np.abs(g_exact), 1e-12))
check("3c. standard grad deviates from exact (>25% on some entry)", rel_std > 0.25, f"max rel err = {rel_std:.2e}")
check("3d. standard grad does not sum to 0", abs(float(g_std_soft.sum())) > 1e-9, f"sum = {float(g_std_soft.sum()):.2e}")
paper_exact = np.array([-4.596e-8, 4.144e-8, 4.513e-9])
check("3e. exact grad reproduces paper's printed values", np.allclose(g_exact, paper_exact, rtol=1e-3),
      f"computed {g_exact} vs paper {paper_exact}")

# ============================================================ 4. Eq 9 identities (fp64, random)
print("== 4. Eq 9 identities, fp64, 1000 random draws ==")
rng = np.random.default_rng(0)
K = 8
max_s_err = max_u_err = max_gsum = 0.0
for _ in range(1000):
    zT = rng.normal(0, 3, K)
    zS = zT + rng.normal(0, 0.5, K)
    p = np.exp(zT - zT.max() - np.log(np.exp(zT - zT.max()).sum()))
    q = np.exp(zS - zS.max() - np.log(np.exp(zS - zS.max()).sum()))
    delta = zS - zT
    d = delta - (p * delta).sum()
    s = d - np.log1p((p * np.expm1(d)).sum())
    u = np.where(np.abs(s) < 1, p * np.expm1(s), q - p)
    g = u - q * u.sum()
    max_s_err = max(max_s_err, float(np.max(np.abs(s - np.log(q / p)))))
    max_u_err = max(max_u_err, float(np.max(np.abs(u - (q - p)))))
    max_gsum = max(max_gsum, abs(float(g.sum())))
# exact-zero check at identical logits
zT = rng.normal(0, 3, K)
p = np.exp(zT - zT.max() - np.log(np.exp(zT - zT.max()).sum()))
d0 = -(p * 0.0).sum()
s0v = d0 - np.log1p((p * np.expm1(d0)).sum())
u0 = np.where(np.abs(s0v) < 1, p * np.expm1(s0v), 0.0)
g0 = u0 - p * u0.sum()
check("4a. s == log(q/p) to fp64 precision", max_s_err < 1e-12, f"max err = {max_s_err:.2e}")
check("4b. u == q - p to fp64 precision", max_u_err < 1e-12, f"max err = {max_u_err:.2e}")
check("4c. sum(g) == 0", max_gsum < 1e-15, f"max |sum| = {max_gsum:.2e}")
check("4d. g exactly 0 when z_S == z_T", bool(np.all(g0 == 0.0)))

# ============================================================ 5. Hard CE: target != max
print("== 5. Hard-target CE vs -log_softmax (incl. target not max), 2000 draws ==")
worst32 = worst64 = 0.0
for _ in range(2000):
    z = rng.normal(0, 4, K)
    t = int(rng.integers(0, K))
    z32 = z.astype(f32)
    ce32 = fixed_cross_entropy(z32, np.array(t))
    ref32 = -fixed_log_softmax(z32)[t]
    worst32 = max(worst32, abs(float(ce32 - ref32)))
    # fp64: paper's b-shifted form vs direct LSE form
    zz = z - z[t]
    ref64 = np.log(np.sum(np.exp(zz)))
    b = max(0.0, float((np.delete(z, t) - z[t]).max()))
    ssum = float(np.sum(np.exp(np.delete(z, t) - z[t] - b)))
    ce64_paper = b + np.log1p(ssum + np.expm1(-b))
    worst64 = max(worst64, abs(ce64_paper - ref64))
check("5a. paper CE == -log_softmax[t] in fp32 (incl. target not max)", worst32 < 5e-6, f"max abs diff = {worst32:.2e}")
check("5b. paper CE form == direct LSE form in fp64", worst64 < 1e-12, f"max abs diff = {worst64:.2e}")

# ============================================================ 6. Erratum mechanism
print("== 6. Erratum: softplus(log s) vs log1p(s) at s = 0 ==")
with np.errstate(divide="ignore", invalid="ignore"):
    s_zero = f32(0.0)
    log_s0 = np.log(s_zero)                  # -inf
    sp_fwd = np.log1p(np.exp(f32(-np.inf)))  # softplus(-inf) forward
    log1p_fwd = np.log1p(s_zero)
    inner = np.exp(log_s0)                   # e^{-inf} = 0
    sp_grad_inner = inner / (1 + inner)      # 0
    dlogds = 1 / s_zero                      # +inf
    grad_B = sp_grad_inner * dlogds          # 0 * inf -> NaN
    grad_A = 1 / (1 + s_zero)                # 1
print(f"    forward: log1p(0) = {log1p_fwd}, softplus(log 0) = log(1+exp(-inf)) = {sp_fwd}")
print(f"    backward: log1p'(0) = {grad_A};  softplus'(log s)|s=0 = ({sp_grad_inner}) * (1/s = {dlogds}) = {grad_B}")
check("6a. forwards agree (= 0)", log1p_fwd == 0.0 and sp_fwd == 0.0)
check("6b. log1p backward is finite (1.0)", bool(np.isfinite(grad_A)))
check("6c. softplus(log s) backward is NaN", bool(np.isnan(grad_B)), "0 * inf = NaN -> parameter gradients become NaN")

# Fixed implementation on the triggering input z = [0, -inf, -inf] (manual, -inf-safe)
z_inf = np.array([0.0, -np.inf, -np.inf], dtype=f32)
shifted_inf = z_inf - f32(0.0)               # [0, -inf, -inf], finite max
exp_others_inf = np.where(np.array([True, False, False]), f32(0.0), np.exp(shifted_inf))
s_inf = exp_others_inf.sum()
out0 = f32(0.0) - np.log1p(s_inf)
check("6d. fixed impl forward on [0,-inf,-inf]: target log-prob finite (0)",
      bool(np.isfinite(out0)) and out0 == f32(0.0), f"s = {s_inf}, out_target = {out0}")

# ============================================================ 7. Margin equilibrium
print("== 7. Margin equilibrium m*(eps) ~ log(1/eps) vs Table 1 ==")
table = [(1e-8, 17.9), (1e-12, 27.4), (1e-16, 36.8)]
for eps, table_m in table:
    pred = math.log(1 / eps)
    print(f"    eps={eps:.0e}: log(1/eps) = {pred:.2f};  Table 1 final margin = {table_m}  (delta = {table_m - pred:+.2f})")
check("7a. Table 1 margins consistent with log(1/eps) (within 0.55)",
      all(abs(table_m - math.log(1 / eps)) < 0.55 for eps, table_m in table))
check("7b. fp32 exponent underflow ~ m=88 (paper claim)",
      abs(126 * math.log(2) - 87.34) < 0.01 and 87.3 < 88 < 103.3,
      "min normal fp32 = 2^-126 -> m = 126*ln2 = 87.34; denormal min 2^-149 -> m = 103.28")

# ============================================================ summary
n_pass = sum(1 for _, ok in results if ok)
print(f"\n===== SUMMARY: {n_pass}/{len(results)} checks passed =====")
if n_pass < len(results):
    for name, ok in results:
        if not ok:
            print(f"  FAILED: {name}")
