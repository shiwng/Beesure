#!/usr/bin/env python
"""RISK-001 (paper erratum) verified with REAL autodiff (torch 2.15), plus quick
edge-case probes that close the critical path of the edge-case investigation.

Run: .venv/bin/python research/verification/verify_erratum_torch.py
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
print(f"torch {torch.__version__}\n")

# ---------------------------------------------------------- RISK-001: erratum
# Fixed log-softmax core: s = sum of non-max exponentials (z = [0, -inf, -inf]).
z = torch.tensor([0.0, -torch.inf, -torch.inf], requires_grad=True)
i_max = torch.argmax(z)
z_max = z[i_max]
is_max = F.one_hot(i_max, z.numel()).bool()
shifted = torch.where(is_max, torch.tensor(0.0), z - z_max)      # [0, -inf, -inf]
exp_others = torch.where(is_max, torch.tensor(0.0), torch.exp(shifted))
s = exp_others.sum()
print(f"s = {s.item()}  (all non-max exponentials underflow/are -inf -> 0)")

loss_A = torch.log1p(s)                    # shipped paper listing form
z.grad = None; loss_A.backward()
grad_A = z.grad.clone()
print(f"variant A  log1p(s):        loss={loss_A.item():.1f}  z.grad={grad_A.tolist()}  finite={bool(torch.isfinite(grad_A).all())}")

z2 = torch.tensor([0.0, -torch.inf, -torch.inf], requires_grad=True)
z_max2 = z2[torch.argmax(z2)]
is_max2 = F.one_hot(torch.argmax(z2), z2.numel()).bool()
shifted2 = torch.where(is_max2, torch.tensor(0.0), z2 - z_max2)
exp_others2 = torch.where(is_max2, torch.tensor(0.0), torch.exp(shifted2))
s2 = exp_others2.sum()
loss_B = F.softplus(torch.log(s2))         # ERRATUM form: softplus(log s)
z2.grad = None; loss_B.backward()
grad_B = z2.grad.clone()
print(f"variant B  softplus(log s): loss={loss_B.item():.1f}  z.grad={grad_B.tolist()}  NaN={bool(torch.isnan(grad_B).any())}")
assert torch.isnan(grad_B).any(), "expected NaN from softplus(log s) path"
assert torch.isfinite(grad_A).all() and loss_A.item() == 0.0
print("RISK-001 CONFIRMED with real autodiff: forwards agree (0.0), backward NaNs only via log(0).\n")

# ---------------------------------------------------------- (2a) tied maxima
def fixed_log_softmax(z):
    i_max = torch.argmax(z, dim=-1)
    z_max = torch.take_along_dim(z, i_max[..., None], dim=-1)
    is_max = F.one_hot(i_max, z.shape[-1]).bool()
    shifted = torch.where(is_max, torch.tensor(0.0, dtype=z.dtype), z - z_max.unsqueeze(-1))
    exp_others = torch.where(is_max, torch.tensor(0.0, dtype=z.dtype), torch.exp(shifted))
    s = exp_others.sum(dim=-1, keepdim=True)
    return shifted - torch.log1p(s)

for zt in ([3.0, 3.0, 1.0], [1.0, 3.0, 3.0, 3.0], [2.0, 2.0, 2.0]):
    zt64 = torch.tensor(zt, dtype=torch.float64, requires_grad=True)
    out = fixed_log_softmax(zt64)
    g_fixed = torch.autograd.grad(out.sum(), zt64)[0]
    zt_ref = torch.tensor(zt, dtype=torch.float64, requires_grad=True)
    g_ref = torch.autograd.grad(F.log_softmax(zt_ref, dim=-1).sum(), zt_ref)[0]
    ok = torch.allclose(g_fixed, g_ref, atol=1e-14)
    print(f"tied maxima {zt}: fixed grad {g_fixed.tolist()} == torch grad {g_ref.tolist()} -> {ok}")
    assert ok
print("(2a) tied maxima: fixed implementation gradients correct vs torch reference\n")

# ---------------------------------------------------------- (2b) K=1 single class
z1 = torch.tensor([5.0], dtype=torch.float64, requires_grad=True)
out1 = fixed_log_softmax(z1)
g1 = torch.autograd.grad(out1.sum(), z1)[0]
print(f"(2b) K=1: log_softmax={out1.tolist()} grad={g1.tolist()} -> defined (loss 0, prob 1, grad 0)")
assert out1.item() == 0.0 and g1.item() == 0.0

# ---------------------------------------------------------- (2c) all -inf row
zall = torch.tensor([-torch.inf, -torch.inf])
diff = zall - zall.max()
print(f"(2c) all-(−inf) row: z − z.max() = {diff.tolist()}  -> NaN; API must raise ValueError, not return this")
assert bool(torch.isnan(diff).any())
print("\nAll erratum/edge probes passed.")
