"""API contract tests: imports, dtypes, errors, reductions, masks (docs/api-contract.md)."""
import pytest
import torch

import robustsoftmax as rs
from robustsoftmax import cross_entropy, log_softmax, softmax, soft_target_cross_entropy


def test_public_imports():
    assert rs.__version__
    assert rs.softmax is softmax and rs.log_softmax is log_softmax
    assert rs.cross_entropy is cross_entropy and rs.soft_target_cross_entropy is soft_target_cross_entropy


@pytest.mark.parametrize("op", [softmax, log_softmax])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_dtype_preserved(op, dtype):
    z = torch.randn(3, 5, dtype=dtype)
    assert op(z).dtype == dtype
    zr = z.clone().requires_grad_(True)
    op(zr).sum().backward()
    assert zr.grad.dtype == dtype


def test_fp16_rejected():
    z = torch.randn(3, dtype=torch.float16)
    with pytest.raises(NotImplementedError, match="float16"):
        softmax(z)
    with pytest.raises(NotImplementedError):
        cross_entropy(z.unsqueeze(0), torch.tensor([0]))
    with pytest.raises(NotImplementedError):
        soft_target_cross_entropy(z, z)


def test_non_float_rejected():
    with pytest.raises(TypeError):
        softmax(torch.arange(3))
    with pytest.raises(TypeError):
        cross_entropy(torch.randn(2, 3), torch.tensor([0.5, 0.5]))  # float targets
    with pytest.raises(TypeError):
        cross_entropy(torch.randn(2, 3), torch.tensor([True, False]))  # bool targets


def test_nan_and_posinf_rejected():
    for bad in (float("nan"), float("inf")):
        z = torch.tensor([0.0, bad, 1.0])
        with pytest.raises(ValueError, match="NaN or \\+inf"):
            log_softmax(z)
        with pytest.raises(ValueError):
            softmax(z)
        with pytest.raises(ValueError):
            cross_entropy(z.unsqueeze(0), torch.tensor([0]))
        with pytest.raises(ValueError):
            soft_target_cross_entropy(z, torch.randn(3))


def test_neg_inf_allowed_as_excluded_class():
    z = torch.tensor([0.0, float("-inf"), 1.0])
    p = softmax(z)
    assert p[1].item() == 0.0 and abs(float(p.sum()) - 1.0) < 1e-6


def test_all_neg_inf_row_rejected():
    z = torch.tensor([float("-inf"), float("-inf")])
    with pytest.raises(ValueError, match="every entry is -inf"):
        log_softmax(z)
    # via masking too
    with pytest.raises(ValueError, match="every entry is -inf"):
        log_softmax(torch.randn(2), mask=torch.tensor([False, False]))


def test_neg_inf_target_rejected():
    z = torch.tensor([[0.0, float("-inf"), 1.0]])
    with pytest.raises(ValueError, match="target logit is -inf"):
        cross_entropy(z, torch.tensor([1]))


def test_dim_normalization_and_range():
    z = torch.randn(2, 3, 4)
    a = log_softmax(z, dim=-1)
    b = log_softmax(z, dim=2)
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="out of range"):
        log_softmax(torch.randn(2, 3), dim=2)


def test_target_range_shape_and_dtype():
    z = torch.randn(2, 3)
    with pytest.raises(ValueError, match="out of range"):
        cross_entropy(z, torch.tensor([0, 3]))
    with pytest.raises(ValueError, match="out of range"):
        cross_entropy(z, torch.tensor([0, -1]))
    with pytest.raises(ValueError, match="shape"):
        cross_entropy(z, torch.tensor([0]))  # wrong shape


def test_reductions():
    z = torch.randn(4, 5)
    t = torch.randint(0, 5, (4,))
    per = cross_entropy(z, t, reduction="none")
    assert per.shape == (4,)
    assert torch.allclose(cross_entropy(z, t, reduction="sum"), per.sum())
    assert torch.allclose(cross_entropy(z, t, reduction="mean"), per.mean())
    with pytest.raises(ValueError, match="reduction"):
        cross_entropy(z, t, reduction="avg")


def test_mask_row_semantics_ce():
    z = torch.randn(4, 5)
    t = torch.randint(0, 5, (4,))
    mask = torch.tensor([True, True, False, True])
    per = cross_entropy(z, t, reduction="none", mask=mask)
    assert per[2].item() == 0.0 and per[0] == cross_entropy(z, t, reduction="none")[0]
    assert torch.allclose(cross_entropy(z, t, reduction="sum", mask=mask), per[[0, 1]].sum() + per[3])
    assert torch.allclose(cross_entropy(z, t, reduction="mean", mask=mask), (per[0] + per[1] + per[3]) / 3)
    # masked rows get zero gradient
    zr = z.clone().requires_grad_(True)
    cross_entropy(zr, t, reduction="sum", mask=mask).backward()
    assert zr.grad[2].abs().sum().item() == 0.0 and zr.grad[0].abs().sum().item() > 0


def test_mask_class_semantics_softmax():
    z = torch.randn(3, 4)
    mask = torch.tensor([[True, True, False, True]])  # excludes class 2 in every row
    p = softmax(z, mask=mask)
    assert bool((p[..., 2] == 0).all())
    assert abs(float(p.sum(-1).sum()) - 3.0) < 1e-5  # each row sums to 1


def test_mean_zero_valid_rows_raises():
    z = torch.randn(2, 3)
    with pytest.raises(ValueError, match="zero valid rows"):
        cross_entropy(z, torch.tensor([0, 1]), reduction="mean", mask=torch.tensor([False, False]))
    assert cross_entropy(z, torch.tensor([0, 1]), reduction="sum", mask=torch.tensor([False, False])).item() == 0.0


def test_temperature_validation():
    z = torch.randn(3)
    with pytest.raises(ValueError, match="temperature"):
        soft_target_cross_entropy(z, z, temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        soft_target_cross_entropy(z, z, temperature=-1.0)
    with pytest.raises(ValueError, match="temperature"):
        soft_target_cross_entropy(z, z, temperature=torch.tensor(2.0))


def test_student_teacher_shape_mismatch():
    with pytest.raises(ValueError, match="shape"):
        soft_target_cross_entropy(torch.randn(2, 3), torch.randn(2, 4))


def test_no_device_move():
    z = torch.randn(3, 5)  # CPU tensor stays on CPU regardless
    assert softmax(z).device == z.device
    assert log_softmax(z).device == z.device


def test_docstrings_present():
    for f in (softmax, log_softmax, cross_entropy, soft_target_cross_entropy):
        assert f.__doc__ and "Example" in f.__doc__
