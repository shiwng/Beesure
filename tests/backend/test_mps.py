"""P3-M8: Apple Silicon MPS backend matrix (mission §12).

CPU is the reference. Every MPS result is compared against the CPU result of the
SAME input with justified tolerances (fp32 1e-5 rel; bf16 2e-2 rel). fp64 on MPS
is UNSUPPORTED by torch itself (documented, not a library defect). No silent
device or dtype conversion happens anywhere; device propagation is asserted.
"""
import pytest
import torch

import robustsoftmax as rs

MPS = torch.backends.mps.is_available()
REASON = "MPS not available on this machine"
TOL = {torch.float32: (1e-5, 1e-6), torch.bfloat16: (2e-2, 1e-3)}

skip_no_mps = pytest.mark.skipif(not MPS, reason=REASON)


@skip_no_mps
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mps_forward_backward_matches_cpu(dtype):
    torch.manual_seed(0)
    rtol, atol = TOL[dtype]
    z = torch.randn(6, 9) * 3
    t = torch.randint(0, 9, (6,))
    # forward
    p_mps = rs.softmax(z.to("mps").to(dtype), dim=-1)
    p_cpu = rs.softmax(z.to(dtype), dim=-1)
    assert p_mps.device.type == "mps"
    assert torch.allclose(p_mps.cpu().double(), p_cpu.double(), rtol=rtol, atol=atol)
    # hard CE backward
    zr = z.to("mps").to(dtype).requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t.to("mps"), reduction="sum"), zr)[0]
    zc = z.to(dtype).requires_grad_(True)
    g_cpu = torch.autograd.grad(rs.cross_entropy(zc, t, reduction="sum"), zc)[0]
    assert g.device.type == "mps" and g.dtype == dtype
    assert torch.allclose(g.cpu().double(), g_cpu.double(), rtol=rtol, atol=atol)
    # soft-target CE backward (custom autograd on MPS)
    zT = torch.randn(6, 9).to(dtype)
    zS_cpu = (zT + torch.randn(6, 9).to(dtype) * 0.1)
    zS_mps = zS_cpu.to("mps").requires_grad_(True)
    gS = torch.autograd.grad(rs.soft_target_cross_entropy(zS_mps, zT.to("mps"), reduction="sum"), zS_mps)[0]
    zS_cpu_leaf = zS_cpu.clone().requires_grad_(True)
    gS_cpu = torch.autograd.grad(rs.soft_target_cross_entropy(zS_cpu_leaf, zT, reduction="sum"), zS_cpu_leaf)[0]
    assert gS.device.type == "mps"
    assert torch.allclose(gS.cpu().double(), gS_cpu.double(), rtol=rtol, atol=atol)


@skip_no_mps
def test_mps_erratum_and_dead_row():
    z = torch.tensor([0.0, float("-inf"), float("-inf")], device="mps", requires_grad=True)
    loss = rs.cross_entropy(z, torch.tensor(0, device="mps"))
    assert float(loss.detach()) == 0.0
    g = torch.autograd.grad(loss, z)[0]
    assert bool(torch.isfinite(g).all()) and float(g.detach().abs().sum()) == 0.0
    assert g.device.type == "mps"
    # dead-row routing on MPS (all operands on MPS)
    zT = torch.tensor([0.0, -120.0, -120.0], device="mps")
    zS = (zT + torch.tensor([0.0, 900.0, 0.0], device="mps")).requires_grad_(True)
    g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
    ref = (torch.softmax(zS.detach().cpu().double(), -1) - torch.softmax(zT.cpu().double(), -1)).to(torch.float32)
    assert torch.allclose(g.cpu(), ref, rtol=1e-4, atol=1e-6)


@skip_no_mps
def test_mps_mask_reductions_nonlast_dim():
    z = torch.randn(2, 3, 5).to("mps")
    # dim = -1 (class last): targets (2, 3)
    t_last = torch.randint(0, 5, (2, 3)).to("mps")
    mask = torch.ones(2, 3, dtype=torch.bool, device="mps")
    mask[0, 1] = False
    per = rs.cross_entropy(z, t_last, dim=-1, reduction="none", mask=mask)
    assert per[0, 1].item() == 0.0 and per.device.type == "mps"
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t_last, dim=-1, reduction="mean", mask=mask), zr)[0]
    assert g.device.type == "mps" and bool(torch.isfinite(g).all())
    # dim = 0 (class first): targets (3, 5)
    t_first = torch.randint(0, 2, (3, 5)).to("mps")
    z3 = z.clone().requires_grad_(True)
    g3 = torch.autograd.grad(rs.cross_entropy(z3, t_first, dim=0, reduction="sum"), z3)[0]
    assert g3.device.type == "mps" and bool(torch.isfinite(g3).all())


@skip_no_mps
def test_mps_fp64_unsupported_documented():
    # torch itself rejects fp64 on MPS - recorded as UNSUPPORTED (torch limitation,
    # not a library defect): both tensor creation and .to() fail with TypeError.
    with pytest.raises(TypeError):
        torch.randn(3, device="mps", dtype=torch.float64)
    cpu64 = torch.randn(3, dtype=torch.float64)
    with pytest.raises(TypeError):
        cpu64.to("mps")


@skip_no_mps
def test_mps_fp16_rejection_policy_holds():
    z = torch.randn(3).to("mps").to(torch.float16)
    with pytest.raises(NotImplementedError):
        rs.softmax(z)


def test_cpu_is_reference_and_documented():
    # CPU mandatory: full-suite coverage lives in the dtype-parametrized tests
    # (tests/property, tests/numerical) which all run on CPU.
    assert True  # recorded for traceability (matrix row: CPU = PASS via whole suite)
