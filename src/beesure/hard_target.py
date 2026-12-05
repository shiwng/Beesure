"""Stable softmax, log-softmax, and hard-target cross-entropy (paper Eqs 5-7).

Fixes Softmax Collapse (arXiv:2610.31642v3, Sec. 2): past the precision cliff
c_d = p*ln2 (bf16 ~5.5, fp32 ~16.6, fp64 ~36.7), standard implementations round
the target logit's gradient to exactly 0 while non-target gradients survive,
breaking the zero-sum property. The formulation here keeps e^{-m} in the
numerator via log1p and makes the argmax/target slot an exact constant 0, so
zero-sum gradients hold structurally (derivation in docs/mathematical-foundations.md).
"""
import torch

from .numerics import (
    _is_compiling,
    check_all_neg_inf_rows,
    check_class_dim,
    check_float,
    check_mask,
    log_softmax_core,
    normalize_dim,
    reduce_rows,
    validate_logits,
)

__all__ = ["softmax", "log_softmax", "cross_entropy"]


def log_softmax(z, dim=-1, mask=None, validate=True):
    """Numerically robust log-softmax (paper Eq 5).

    Args:
        z: logits tensor, any rank >= 1, dtype float64/float32/bfloat16.
        dim: class dimension (negative allowed).
        mask: optional boolean tensor broadcastable to ``z``; True = valid,
            False = excluded (treated as -inf: probability 0, gradient 0).
        validate: if True (default), eagerly reject NaN/+inf and all-(-inf) rows.
            Set False in compiled/GPU hot paths to avoid host-device syncs.

    Returns:
        Log-probabilities with the same shape and dtype as ``z``. The argmax
        entry is an exact constant-0 slot in the computation, so gradients sum
        to zero over the class dimension (within fp tolerance) at any margin.

    Raises:
        ValueError: NaN or +inf in ``z``; a row where every entry is -inf
            (including via masking).
        NotImplementedError: unsupported dtype (e.g. float16).
        TypeError: non-floating input, non-integer dim, or non-boolean mask.

    Example:
        >>> import torch, beesure as rs
        >>> z = torch.tensor([9.0, -9.0, -9.0])          # margin 17.3 > fp32 cliff
        >>> rs.log_softmax(z)                            # doctest: +ELLIPSIS
        tensor([-3.04...e-08, -1.8...e+01, -1.8...e+01])
    """
    d = normalize_dim(dim, z.dim())
    do_val = validate and not _is_compiling()
    if do_val:
        validate_logits(z, "logits")
    else:
        check_float(z, "logits")
    check_class_dim(z, d)
    if mask is not None:
        m = check_mask(mask, z, "mask")
        z_work = torch.where(m, z, torch.full_like(z, float("-inf")))
    else:
        z_work = z
    if do_val:
        check_all_neg_inf_rows(z_work, d)
    return log_softmax_core(z_work, d)


def softmax(z, dim=-1, mask=None, validate=True):
    """Numerically robust softmax: ``exp(log_softmax(z))`` (the paper's definition).

    Same args/behavior/exceptions as :func:`log_softmax`; probabilities are
    non-negative and sum to 1 over valid positions (within fp tolerance).

    Example:
        >>> import torch, beesure as rs
        >>> rs.softmax(torch.tensor([9.0, -9.0, -9.0]))  # doctest: +ELLIPSIS
        tensor([1.0..., 1.52...e-08, 1.52...e-08])
    """
    return torch.exp(log_softmax(z, dim=dim, mask=mask, validate=validate))


def cross_entropy(logits, targets, dim=-1, reduction="mean", mask=None, validate=True):
    """Hard-target cross-entropy with target-gradient preservation (paper Eqs 6-7).

    Loss for one row: ``L = b + log1p(s_b + expm1(-b))`` where the target slot is
    an exact constant 0, ``b = max(0, max_{j!=t}(z_j - z_t))`` and
    ``s_b = sum_{j!=t} exp(z_j - z_t - b)``. This equals ``log(1 + sum_{j!=t}
    e^{z_j - z_t})`` without ever forming ``1 + e^{-m}``, so the loss and the
    target gradient survive the fp32 precision cliff (standard implementations
    return exactly 0.0 there). Gradients come from ordinary autodiff through this
    formulation - the constant-0 target slot makes zero-sum gradients structural;
    no custom backward is needed.

    Args:
        logits: tensor, any rank >= 1, dtype float64/float32/bfloat16. -inf is
            allowed at non-target positions (excluded class); a -inf target
            logit is rejected.
        targets: integer class indices, shape = ``logits.shape`` without ``dim``.
        dim: class dimension (negative allowed).
        reduction: 'none' (per-row, masked rows are 0), 'sum', or 'mean'
            (over contributing rows; zero valid rows raise).
        mask: optional boolean tensor broadcastable to the per-row loss shape
            (logits shape without ``dim``); True = row contributes.
        validate: if True (default), eagerly validate input values, target bounds,
            and -inf targets. Set False in compiled/GPU hot paths to avoid syncs.

    Returns:
        Scalar (reduction 'sum'/'mean') or per-row tensor ('none'), same dtype.

    Raises:
        ValueError: NaN/+inf in logits; -inf target logit; target index out of
            range; shape mismatch; bad reduction; 'mean' over zero valid rows.
        NotImplementedError / TypeError: unsupported dtypes or non-integer dim.

    Example:
        >>> import torch, beesure as rs
        >>> z = torch.tensor([9.0, -9.0, -9.0]); t = torch.tensor(0)
        >>> rs.cross_entropy(z, t)                       # doctest: +ELLIPSIS
        tensor(3.04...e-08)
    """
    d = normalize_dim(dim, logits.dim())
    do_val = validate and not _is_compiling()
    if do_val:
        validate_logits(logits, "logits")
    else:
        check_float(logits, "logits")
    check_class_dim(logits, d)
    if targets.dtype == torch.bool or torch.is_floating_point(targets):
        raise TypeError(f"targets must be integer class indices, got {targets.dtype}")
    t_shape = tuple(s for i, s in enumerate(logits.shape) if i != d)
    if tuple(targets.shape) != t_shape:
        raise ValueError(f"targets shape {tuple(targets.shape)} must equal logits shape without dim {dim}: {t_shape}")
    t = targets.to(torch.int64)
    K = logits.shape[d]
    if do_val:
        bad = (t < 0) | (t >= K)
        if bool(bad.any()):
            idx = tuple(bad.nonzero()[0].tolist())
            raise ValueError(f"target index {int(t[idx])} out of range [0, {K}) at position {idx if idx else '()'}")
    z_t = torch.take_along_dim(logits, t.unsqueeze(d), dim=d)
    if do_val:
        if bool((z_t == float("-inf")).any()):
            raise ValueError("target logit is -inf: the loss is undefined for an excluded target class")
    # Paper Eq 6 listing: target slot exact 0, overflow-safe b-shift.
    is_t = torch.zeros_like(logits, dtype=torch.bool)
    is_t.scatter_(d, t.unsqueeze(d), True)
    zero = torch.zeros((), dtype=logits.dtype, device=logits.device)
    raw_shifted = logits - z_t
    if do_val:
        overflow_row = torch.isposinf(raw_shifted).any(dim=d, keepdim=True)
        shifted = torch.where(is_t | overflow_row, zero, raw_shifted)
        b = torch.amax(shifted, dim=d, keepdim=True)            # >= 0 (target slot is 0)
        s = torch.where(is_t, zero, torch.exp(shifted - b)).sum(dim=d, keepdim=True)
        per_row_eq6 = (b + torch.log1p(s + torch.expm1(-b))).squeeze(d)
        if bool(overflow_row.any()):
            # When z_max - z_t overflows finfo.max, -log_softmax(z)_t gives exact +inf
            # loss and exact finite zero-sum gradients without (+inf) - (+inf) = NaN.
            lsm = log_softmax_core(logits, d)
            per_row_fb = -torch.take_along_dim(lsm, t.unsqueeze(d), dim=d).squeeze(d)
            per_row = torch.where(overflow_row.squeeze(d), per_row_fb, per_row_eq6)
        else:
            per_row = per_row_eq6
    else:
        shifted = torch.where(is_t, zero, raw_shifted)
        b = torch.amax(shifted, dim=d, keepdim=True)            # >= 0 (target slot is 0)
        s = torch.where(is_t, zero, torch.exp(shifted - b)).sum(dim=d, keepdim=True)
        per_row = (b + torch.log1p(s + torch.expm1(-b))).squeeze(d)
    valid = None if mask is None else check_mask(mask, per_row, "mask").expand(per_row.shape)
    return reduce_rows(per_row, reduction, valid, validate=validate)
