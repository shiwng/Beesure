#!/usr/bin/env python
"""Closes the auditor's blind spots: autodiff gradients for the hard-target CE
listing (incl. target-not-the-max), structural zero-sum past the cliff, the
Eq 9 |s|>=1 fallback branch, and exact-zero soft-target gradient at z_S == z_T.

Run: .venv/bin/python research/verification/verify_ce_grad_torch.py
"""
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
print(f"torch {torch.__version__}\n")


def fixed_log_softmax(z):
    i_max = torch.argmax(z, dim=-1)
    z_max = torch.take_along_dim(z, i_max[..., None], dim=-1)
    is_max = F.one_hot(i_max, z.shape[-1]).bool()
    shifted = torch.where(is_max, torch.zeros_like(z), z - z_max.unsqueeze(-1))
    s = torch.where(is_max, torch.zeros_like(z), torch.exp(shifted)).sum(dim=-1, keepdim=True)
    return shifted - torch.log1p(s)


def fixed_ce(z, t):
    """Port of the paper's hard-target CE listing (target-shifted, b-shifted)."""
    t = torch.as_tensor(t, dtype=torch.long)
    z_t = torch.take_along_dim(z, t[..., None], dim=-1)
    is_t = F.one_hot(t, z.shape[-1]).bool()
    shifted_t = torch.where(is_t, torch.zeros_like(z), z - z_t)
    b = torch.clamp(shifted_t.max(dim=-1, keepdim=True).values, min=0.0)
    s_b = torch.where(is_t, torch.zeros_like(z), torch.exp(shifted_t - b)).sum(dim=-1, keepdim=True)
    return (b + torch.log1p(s_b + torch.expm1(-b))).squeeze(-1)


# ---- 1. hard CE autograd gradient vs closed form (random, incl. target-not-max) ----
worst = 0.0
n_notmax = 0
for i in range(500):
    z = torch.randn(8) * 4
    t = int(torch.randint(0, 8, (1,)))
    if t != int(torch.argmax(z)):
        n_notmax += 1
    zr = z.clone().requires_grad_(True)
    loss = fixed_ce(zr, t)
    g = torch.autograd.grad(loss, zr)[0]
    p = torch.softmax(z, dim=-1)
    g_ref = p.clone(); g_ref[t] -= 1.0
    worst = max(worst, float((g - g_ref).abs().max()))
print(f"1. hard CE autograd grad vs closed form (500 draws, {n_notmax} target-not-max): max |diff| = {worst:.2e}")
assert worst < 1e-12

# ---- 2. structural zero-sum past the fp32 cliff: fixed vs torch built-in ----
z32 = (torch.tensor([25.0, -5.0, -5.0], dtype=torch.float32) - 0.0).requires_grad_(True)  # m = 30 - ln2 ~ 29.3 > 16.6
t32 = torch.tensor(0)
loss_std = F.cross_entropy(z32.detach(), t32)
g_std = torch.autograd.grad(F.cross_entropy(z32, t32), z32)[0]
z32f = torch.tensor([25.0, -5.0, -5.0], dtype=torch.float32).requires_grad_(True)
g_fix = torch.autograd.grad(fixed_ce(z32f, t32), z32f)[0]
print(f"2. m~29.3 fp32: std CE loss={float(loss_std):.1f} grad_sum={float(g_std.sum()):.3e} | "
      f"fixed grad={g_fix.tolist()} grad_sum={float(g_fix.sum()):.3e}")
assert float(loss_std) == 0.0 and abs(float(g_std.sum())) > 1e-15  # sum = e^{-m} ~ 1.9e-13 scale
assert abs(float(g_fix.sum())) < 1e-8 and g_fix[0] != 0

# ---- 3. Eq 9 |s|>=1 fallback branch exercised (delta = +-50) ----
def soft_g(zS, zT):
    p = torch.softmax(zT, dim=-1); q = torch.softmax(zS, dim=-1)
    delta = zS - zT
    d = delta - (p * delta).sum()
    s = d - torch.log1p((p * torch.expm1(d)).sum())
    u = torch.where(s.abs() < 1, p * torch.expm1(torch.where(s.abs() < 1, s, torch.zeros_like(s))), q - p)
    return u - q * u.sum(), s

zT = torch.zeros(3, dtype=torch.float32)
zS = (zT + torch.tensor([50.0, -50.0, 0.0], dtype=torch.float32))
g, s = soft_g(zS, zT)
g_ref = torch.softmax(zS, dim=-1, dtype=torch.float64) - torch.softmax(zT, dim=-1, dtype=torch.float64)
print(f"3. delta=+-50: s = {s.tolist()} (|s_0|>=1 -> fallback) | g = {g.tolist()}")
print(f"   vs fp64 q-p reference = {g_ref.to(torch.float32).tolist()}")
assert bool((s.abs() >= 1).any()) and torch.allclose(g, g_ref.to(torch.float32), rtol=1e-4, atol=1e-7)

# ---- 4. soft-target g exactly 0 at z_S == z_T (fp32 port of Eq 9) ----
zTe = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float32)
g0, s0 = soft_g(zTe, zTe)
print(f"4. z_S == z_T: g = {g0.tolist()} (exactly zero: {bool((g0 == 0).all())})")
assert bool((g0 == 0).all())

# ---- 5. bf16 smoke: Eq 9 finite + zero-sum at moderate delta ----
zTb = torch.tensor([2.0, 1.0, 0.0], dtype=torch.bfloat16)
zSb = zTb + torch.tensor([0.1, -0.1, 0.0], dtype=torch.bfloat16)
gb, sb = soft_g(zSb, zTb)
print(f"5. bf16 delta=+-0.1: g finite={bool(torch.isfinite(gb).all())} sum={float(gb.sum()):.2e}")
assert bool(torch.isfinite(gb).all())

print("\nAll auditor-blind-spot checks passed.")
