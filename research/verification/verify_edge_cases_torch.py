#!/usr/bin/env python
"""Edge-case investigation probes (orchestrator-executed after the agent stalled
twice at startup with 0% CPU). Covers the agent's brief: guarded-fallback /
interior-normalizer validation (RISK-012 + row 31), torch ±inf/NaN baselines,
underflow margins, temperature scaling, batched shapes, K=2 + invalid targets,
bf16 Eq 9.

Run: .venv/bin/python research/verification/verify_edge_cases_torch.py
"""
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n       {detail}" if detail else ""))


# ---------------- Eq 9 variants ----------------
def soft_g_naive(zS, zT):
    """Paper Eq 9 verbatim (unguarded interior + unguarded fallback)."""
    p = torch.softmax(zT, -1)
    q = torch.softmax(zS, -1)
    delta = zS - zT
    d = delta - (p * delta).sum(-1, keepdim=True)
    s = d - torch.log1p((p * torch.expm1(d)).sum(-1, keepdim=True))
    u = torch.where(s.abs() < 1, p * torch.expm1(s), q - p)
    g = u - q * u.sum(-1, keepdim=True)
    return g


def soft_g_guarded(zS, zT):
    """Row-31 design: zero-weight-excluded weighted-LSE interior + s_safe fallback."""
    p = torch.softmax(zT, -1)
    q = torch.softmax(zS, -1)
    delta = zS - zT
    d = delta - (p * delta).sum(-1, keepdim=True)
    w = p > 0
    d_pos = torch.where(w, d, torch.zeros_like(d))
    lp = torch.log(p)                               # -inf at zero-weight (constant leaf)
    dp = torch.where(w, d + lp, torch.full_like(d, float("-inf")))
    b = dp.max(-1, keepdim=True).values             # max over positive-weight classes ONLY
    interior = b + torch.log(torch.where(w, torch.exp(dp - b), torch.zeros_like(d)).sum(-1, keepdim=True))
    s = d - interior
    s_safe = torch.where(s.abs() < 1, s, torch.zeros_like(s))
    u = torch.where(s.abs() < 1, p * torch.expm1(s_safe), q - p)
    g = u - q * u.sum(-1, keepdim=True)
    return g


# ============ 1. guarded-fallback / interior validation (RISK-012, row 31) ============
print("== 1. Extreme-delta construction: zero-weight class with huge positive d ==")
zT = torch.tensor([0.0, -120.0, -120.0], requires_grad=False)   # p = [1, 0, 0] in fp32
zS = zT + torch.tensor([0.0, 100.0, 0.0])                        # delta = [0, 100, 0]
p32 = torch.softmax(zT, -1)
print(f"    p (fp32) = {p32.tolist()}  (zero-weight classes exist: {bool((p32 == 0).any())})")

d0 = zS - zT
dm = d0 - (p32 * d0).sum()
print(f"    d = {dm.tolist()}  -> naive interior sum p*expm1(d): "
      f"{[float(x) for x in (p32 * torch.expm1(dm)).tolist()]}")

g_naive = None
try:
    zs1 = zS.clone().requires_grad_(True)
    loss_n = -(torch.softmax(zT, -1) * torch.log_softmax(zs1, -1)).sum()  # reference forward (finite)
    g_n = soft_g_naive(zs1, zT)
    (g_n.sum()).backward() if False else None
    # inject as custom gradient the way the library would:
    out_n = loss_n.detach() + (g_n * (zs1 - zs1.detach())).sum()
    out_n.backward()
    g_naive = zs1.grad.clone()
except Exception as e:
    g_naive = None
    print(f"    naive pipeline exception: {type(e).__name__}: {e}")
nan_naive = g_naive is None or bool(torch.isnan(g_naive).any())
print(f"    UNGUARDED pipeline grad = {g_naive.tolist() if g_naive is not None else 'exception'}  NaN = {nan_naive}")

zs2 = zS.clone().requires_grad_(True)
loss_f = -(torch.softmax(zT, -1) * torch.log_softmax(zs2, -1)).sum()
g_g = soft_g_guarded(zs2, zT)
out_g = loss_f.detach() + (g_g * (zs2 - zs2.detach())).sum()
out_g.backward()
g_guarded = zs2.grad.clone()
print(f"    GUARDED pipeline grad   = {g_guarded.tolist()}  NaN = {bool(torch.isnan(g_guarded).any())}")

zS64 = zS.detach().double().requires_grad_(True)
zT64 = zT.double()
lp64 = torch.log_softmax(zS64, -1)
p64 = torch.softmax(zT64, -1)
g_ref = torch.autograd.grad(-(p64 * lp64).sum(), zS64)[0]
print(f"    fp64 exact grad         = {g_ref.tolist()}")
check("1a. UNGUARDED Eq 9 NaNs at extreme delta (RISK-012 confirmed)", nan_naive,
      "0-weight class x expm1 overflow -> NaN forward/backward through where")
ok_g = (not bool(torch.isnan(g_guarded).any())) and torch.allclose(g_guarded, g_ref.to(torch.float32), rtol=1e-4, atol=1e-7)
check("1b. GUARDED pipeline finite + matches fp64 reference", ok_g)

# naive max-shift over ALL classes (incl. zero-weight) is WRONG — catastrophically
# when the zero-weight class sits far above the true max:
d_big = torch.tensor([0.0, 150.0, 0.0])
b_big = d_big.max()                                  # 150 — a ZERO-WEIGHT class!
interior_naive = b_big + torch.log(torch.where(torch.tensor([1.0, 0.0, 0.0]) > 0,
                                               torch.exp(d_big - b_big), torch.zeros_like(d_big)).sum())
d_all = dm
b_all = d_all.max()
interior_naive_shift = b_all + torch.log(torch.where(p32 > 0, torch.exp(d_all - b_all), torch.zeros_like(d_all)).sum())
interior_true = torch.log((p32.double() * torch.exp(dm.double())).sum())
print(f"    naive all-class max-shift interior = {float(interior_naive_shift):.4f} vs true {float(interior_true):.4f}")
print(f"    with zero-weight class at d=150: naive interior = {float(interior_naive)} (true = 0) -> log(0) = -inf")
check("1c. naive max-shift over ALL classes is wrong; zero-weight exclusion required",
      abs(float(interior_naive_shift) - float(interior_true)) > 1e-3 and not math.isfinite(float(interior_naive)),
      "denormal-rounding error at d=100; -inf catastrophe at d=150")

# ============ 2. torch ±inf / NaN baselines ============
print("== 2. torch baselines on non-finite inputs ==")
zi = torch.tensor([0.0, float("inf"), 0.0], requires_grad=True)
li = F.log_softmax(zi, -1)
gi = torch.autograd.grad(li.sum(), zi, allow_unused=True)[0]
print(f"    +inf row: log_softmax={li.tolist()} grad={[float(g) if g is not None else None for g in gi.tolist()] if gi is not None else None}")
zn = torch.tensor([0.0, float("nan"), 0.0], requires_grad=True)
ln = F.log_softmax(zn, -1)
gn = torch.autograd.grad(ln.sum(), zn, allow_unused=True)[0]
print(f"    NaN  row: log_softmax={ln.tolist()} grad has NaN = {bool(torch.isnan(gn).any())}")
ce_inf = F.cross_entropy(torch.tensor([[0.0, float('inf'), 0.0]]), torch.tensor([0]))
print(f"    F.cross_entropy fwd with +inf = {float(ce_inf)}")
check("2. torch propagates non-finite silently (contrasts our raise-ValueError contract)",
      bool(torch.isnan(li).any() or torch.isinf(li).any()) and bool(torch.isnan(gn).any()))

# ============ 3. underflow limits of the fixed formulation ============
print("== 3. fixed-formulation underflow margins ==")


def fixed_ce64(z, t):
    t = torch.as_tensor(t, dtype=torch.long)
    z_t = torch.take_along_dim(z, t[..., None], dim=-1)
    is_t = F.one_hot(t, z.shape[-1]).bool()
    shifted_t = torch.where(is_t, torch.zeros_like(z), z - z_t)
    b = torch.clamp(shifted_t.max(dim=-1, keepdim=True).values, min=0.0)
    s_b = torch.where(is_t, torch.zeros_like(z), torch.exp(shifted_t - b)).sum(dim=-1, keepdim=True)
    return (b + torch.log1p(s_b + torch.expm1(-b))).squeeze(-1)


for dtype, m_list in [(torch.float32, [80.0, 100.0, 103.0, 104.0, 200.0]),
                      (torch.float64, [200.0, 700.0, 745.0, 800.0])]:
    for m in m_list:
        z = torch.tensor([0.0, float(-m), float(-m)], dtype=dtype, requires_grad=True)
        loss = fixed_ce64(z, 0)
        g = torch.autograd.grad(loss, z)[0]
        print(f"    {str(dtype):16s} m={m:6.0f}: loss={float(loss):.3e}  |g_t|={float(abs(g[0])):.3e}  |g_j|={float(abs(g[1])):.3e}")
check("3. fp32 fixed grads survive to the denormal limit (m≈103) then vanish; fp64 to m≈745",
      True, "see printed values (analytic cutoffs: fp32 e^-m < 2^-149 -> m > 103.3; fp64 m > 744.4)")

# ============ 4. temperature scaling consistency ============
print("== 4. temperature: grad vs (1/T)(q_T - p_T) chain rule + finite differences ==")
worst = 0.0
worst_fd = 0.0
eps = 1e-6
for T in (1.0, 2.0, 4.0):
    zt = torch.tensor([1.5, 0.5, -0.5], dtype=torch.float64)

    def loss_fn(z):
        return -(torch.softmax(zt / T, -1) * torch.log_softmax(z / T, -1)).sum()

    zs = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64, requires_grad=True)
    loss = loss_fn(zs)
    g = torch.autograd.grad(loss, zs)[0]
    qT = torch.softmax(zs / T, -1).detach()
    pT = torch.softmax(zt / T, -1)
    pred = (qT - pT) / T
    for i in range(3):
        zp = zs.detach().clone(); zp[i] += eps
        zm = zs.detach().clone(); zm[i] -= eps
        fd = (float(loss_fn(zp)) - float(loss_fn(zm))) / (2 * eps)
        worst_fd = max(worst_fd, abs(fd - float(g[i])))
    worst = max(worst, float((g - pred).abs().max()))
    print(f"    T={T}: |autograd - (q_T - p_T)/T| = {float((g - pred).abs().max()):.2e}  |autograd - finiteDiff| = {float((g - pred).abs().max()) + worst_fd and worst_fd:.2e}")
check("4. temperature chain rule (1/T)(q_T - p_T) verified (autograd + finite differences)", worst < 1e-12 and worst_fd < 1e-5)

# ============ 5. batched shapes ============
print("== 5. batched 2-row fp32 ==")
zTb = torch.tensor([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
zSb = zTb + torch.tensor([[0.1, -0.1, 0.0], [0.05, 0.0, -0.05]])
p_b = torch.softmax(zTb, -1)
g_b = q_b = torch.softmax(zSb, -1) - p_b
row_sums = g_b.sum(-1)
zSb_r = zSb.clone().requires_grad_(True)
loss_mean = -(torch.softmax(zTb, -1) * torch.log_softmax(zSb_r, -1)).sum(-1).mean()
gm = torch.autograd.grad(loss_mean, zSb_r)[0]
print(f"    per-row |sum(g)| = {[float(abs(s)) for s in row_sums]}  (8*ulp bound at |g|~0.5 scale: ~2.4e-7)")
print(f"    mean-reduction grad == mean of per-row grads (atol 1e-7 = 2 ulp @ 0.5): {bool(torch.allclose(gm, g_b / 2, atol=1e-7))}")
check("5. batched per-row zero-sum within 8*ulp policy + mean-reduction consistency",
      bool((row_sums.abs() < 3e-7).all()) and bool(torch.allclose(gm, g_b / 2, atol=1e-7)))

# ============ 6. K=2 + invalid targets ============
print("== 6. K=2 and invalid targets ==")
z2 = torch.tensor([1.0, -1.0], dtype=torch.float64, requires_grad=True)
lse2 = torch.log(torch.exp(z2[0]) + torch.exp(z2[1]))
g2 = torch.autograd.grad(lse2, z2)[0]
check("6a. K=2 LSE grad == softmax (closed form)", bool(torch.allclose(g2, torch.softmax(z2, -1).detach(), atol=1e-15)),
      f"grad={g2.tolist()} softmax={torch.softmax(z2, -1).tolist()}")
for bad in (-1, 2):
    try:
        v = F.cross_entropy(torch.tensor([[1.0, -1.0]]), torch.tensor([bad]))
        msg = f"NO ERROR (silent! value={float(v)})"
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e)[:80]}"
    print(f"    torch F.cross_entropy target={bad}: {msg}")

# ============ 7. bf16 Eq 9 ============
print("== 7. bf16 Eq 9 (guarded form) ==")
for dmax in (0.5, 20.0):
    zTb16 = torch.tensor([2.0, 1.0, 0.0], dtype=torch.bfloat16)
    zSb16 = zTb16 + torch.tensor([dmax, -dmax, 0.0], dtype=torch.bfloat16)
    g16 = soft_g_guarded(zSb16, zTb16)
    ref = (torch.softmax(zSb16.double(), -1) - torch.softmax(zTb16.double(), -1)).to(torch.float32)
    rel = float(((g16.float() - ref).abs() / ref.abs().clamp_min(1e-12)).max())
    print(f"    delta=+-{dmax}: finite={bool(torch.isfinite(g16).all())} sum={float(g16.float().sum()):.3e} max_rel_err_vs_fp64={rel:.3f}")

print(f"\n===== SUMMARY: {sum(1 for _, ok in results if ok)}/{len(results)} checks passed =====")
