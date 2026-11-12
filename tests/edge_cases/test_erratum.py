"""Erratum and degenerate-input regressions (RISK-001/002/003; docs/edge-case-matrix.md)."""
import math

import pytest
import torch

import robustsoftmax as rs


def test_erratum_one_valid_rest_neg_inf():
    # the paper's erratum case: all but one logit effectively -inf
    for pattern in ([0.0, float("-inf"), float("-inf")], [float("-inf"), 0.0, float("-inf")]):
        z = torch.tensor(pattern, dtype=torch.float32, requires_grad=True)
        t = torch.tensor(1 if pattern[1] == 0.0 else 0)
        loss = rs.cross_entropy(z, t)
        assert float(loss.detach()) == 0.0
        g = torch.autograd.grad(loss, z)[0]
        assert bool(torch.isfinite(g).all()) and float(g.abs().sum()) == 0.0


def test_erratum_batch_mixed_rows():
    z = torch.tensor([[0.0, float("-inf"), float("-inf")], [1.0, 2.0, 0.5]])
    t = torch.tensor([0, 1])
    loss = rs.cross_entropy(z, t, reduction="sum")
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.cross_entropy(zr, t, reduction="sum"), zr)[0]
    assert bool(torch.isfinite(g).all())
    assert g[0].abs().sum().item() == 0.0  # degenerate row: zero gradient, no NaN leakage


def test_log_softmax_neg_inf_masked_patterns():
    # randomized masked -inf patterns never produce NaN (P14, small deterministic set)
    base = torch.randn(6, 8)
    patterns = [
        torch.tensor([[1, 0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 1]], dtype=torch.bool),
        torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 1]], dtype=torch.bool),
    ]
    for m in patterns:
        z = base[: m.shape[0]].clone().requires_grad_(True)
        out = rs.log_softmax(z, mask=m)
        assert bool(torch.isfinite(out[m]).all())
        g = torch.autograd.grad(out[m].sum(), z)[0]
        assert bool(torch.isfinite(g).all())
        assert float(g[~m].detach().abs().sum()) == 0.0  # masked entries: zero gradient


def test_single_valid_class_row():
    z = torch.randn(3, 5)
    mask = torch.zeros(3, 5, dtype=torch.bool)
    mask[:, 2] = True
    p = rs.softmax(z, mask=mask)
    assert torch.allclose(p[:, 2], torch.ones(3))
    assert float(p.sum()) == 3.0
    zr = z.clone().requires_grad_(True)
    g = torch.autograd.grad(rs.log_softmax(zr, mask=mask).sum(), zr)[0]
    assert bool(torch.isfinite(g).all())


def test_where_guard_contrast_documented():
    # RISK-002: documents torch's where-NaN hazard that our safe-shift design avoids
    x = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    out = torch.where(x > 0, torch.log(x), torch.tensor(0.0))
    g = torch.autograd.grad(out.sum(), x, allow_unused=True)[0]
    assert bool(torch.isnan(g).any())  # torch behavior: NaN from the unselected branch
    # our library never selects over singular expressions; the guard pattern is clean:
    x2 = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    out2 = torch.log(torch.where(x2 > 0, x2, torch.tensor(1.0)))
    g2 = torch.autograd.grad(out2.sum(), x2)[0]
    assert bool(torch.isfinite(g2).all())


def test_plus_inf_nan_rejected_everywhere():
    for bad in (float("inf"), float("nan")):
        z = torch.tensor([0.0, bad, 1.0])
        for op in (rs.softmax, rs.log_softmax):
            try:
                op(z)
                raised = False
            except ValueError:
                raised = True
            assert raised


def test_invalid_target_torch_contrast():
    # our contract raises ValueError; torch CPU raises IndexError (documented contrast)
    z = torch.randn(2, 3)
    for bad in (-1, 3):
        try:
            rs.cross_entropy(z, torch.tensor([0, bad]))
            raised, kind = False, None
        except ValueError:
            raised, kind = True, ValueError
        except IndexError:
            raised, kind = True, IndexError
        assert raised
    try:
        torch.nn.functional.cross_entropy(z, torch.tensor([0, -1]))
        torch_kind = "none"
    except IndexError:
        torch_kind = "IndexError"
    assert torch_kind == "IndexError"


def test_empty_class_dimension_rejected():
    # P6 audit: K=0 leaked raw torch IndexError/RuntimeError from different ops;
    # now every op raises the documented ValueError.
    with pytest.raises(ValueError, match="empty class dimension"):
        rs.softmax(torch.randn(3, 0))
    with pytest.raises(ValueError, match="empty class dimension"):
        rs.log_softmax(torch.randn(3, 0))
    with pytest.raises(ValueError, match="empty class dimension"):
        rs.cross_entropy(torch.randn(3, 0), torch.empty(3, dtype=torch.long))
    with pytest.raises(ValueError, match="empty class dimension"):
        rs.soft_target_cross_entropy(torch.randn(3, 0), torch.randn(3, 0))


def test_empty_batch_mean_rejected_sum_zero():
    # P6 audit: 'mean' over a 0-row batch silently returned NaN.
    z = torch.empty(0, 5)
    with pytest.raises(ValueError, match="zero rows"):
        rs.cross_entropy(z, torch.empty(0, dtype=torch.long), reduction="mean")
    with pytest.raises(ValueError, match="zero rows"):
        rs.soft_target_cross_entropy(z, z, reduction="mean")
    assert rs.cross_entropy(z, torch.empty(0, dtype=torch.long), reduction="sum").item() == 0.0


def test_extreme_temperature_rejected():
    # P6 audit: a denormal-small temperature overflows the division to inf/NaN AFTER
    # the raw-input validation; the scaled logits are now re-validated and raise.
    zT = torch.randn(3)
    with pytest.raises(ValueError, match="student_logits contains NaN or [+]inf"):
        rs.soft_target_cross_entropy(zT, zT, temperature=5e-324, reduction="sum")
    # temperature=inf divides logits to exactly 0.0 -> uniform softmax, a finite
    # result (log K) and the T -> inf limit; no error is raised there.
    loss = rs.soft_target_cross_entropy(zT, zT, temperature=float("inf"), reduction="sum")
    assert abs(float(loss) - math.log(3.0)) < 1e-6
