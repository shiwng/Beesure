"""Soft-target cross-entropy for distillation (paper Sec. 3, Eq 9).

Fixes Softmax Cancellation (arXiv:2610.31642v3, Sec. 3): the standard
``softmax(z_S) - softmax(z_T)`` gradient quantizes to the ulp grid when student
and teacher logits are close (non-zero even at exact equality). Eq 9 computes
the student gradient g = q - p in log space from the logit difference delta,
never subtracting nearly-equal probabilities:

    d_k = delta_k - sum_i p_i delta_i                 (centered under p; sum_i p_i d_i = 0)
    s_k = d_k - log1p(sum_i p_i expm1(d_i))           (log-ratio log(q_k/p_k); argument >= 0)
    u_k = p_k * expm1(s_k)   if |s_k| < 1  else q_k - p_k      (fallback avoids 0 * inf)
    g_k  = u_k - q_k * sum_i u_i                      (exact zero-sum correction)

Two rules go beyond the paper's listing (both from adversarial testing, see
docs/numerical-failure-analysis.md):

  * the interior normalizer ``log1p(A)`` with ``A = sum_i p_i expm1(d_i)`` runs
    over positive-weight classes only (zero-weight classes contribute exactly 0
    via a guarded d), falling back to a zero-weight-excluded weighted LSE when
    ``A`` overflows - a naive all-class max-shift is wrong (-inf at gap 150);
  * ``s`` and ``g`` are computed under ``no_grad`` inside the custom backward,
    never as live autograd through ``log(p)`` at p = 0.

The forward loss is the plain ``-sum p * log_softmax_fixed(z_S)``; the custom
backward substitutes the numerically corrected student gradient and the exact
teacher gradient -p * (log_q + L_row). Identical logits give the exactly-zero
student gradient.
"""
import torch

from .numerics import (
    check_float,
    check_class_dim,
    check_mask,
    log_softmax_core,
    normalize_dim,
    reduce_rows,
    validate_logits,
)

__all__ = ["soft_target_cross_entropy"]


class _SoftTargetCE(torch.autograd.Function):
    """Forward: per-row soft-target CE. Backward: paper Eq 9 student gradient g
    (no_grad) + exact teacher gradient. Reduction/masking are applied by the
    caller so ordinary autograd handles their scaling. First-order only:
    double-backward attempts fail (autograd requires-grad error; documented
    v0 limitation, pinned by test)."""

    @staticmethod
    def forward(ctx, z_S, z_T, dim):
        with torch.no_grad():
            log_q = log_softmax_core(z_S, dim)
            # p comes from our log-softmax rather than torch.softmax, so q and p are
            # bitwise equal when z_S == z_T -- this keeps the student gradient exactly
            # zero at equality even on teacher-underflow rows.
            p = torch.exp(log_softmax_core(z_T, dim))
            per_row = -(p * log_q).sum(dim=dim)
        # Save the forward's probabilities; the backward then skips two log-softmax
        # chains and two exps (at the cost of holding two input-sized tensors).
        ctx.save_for_backward(z_S, z_T, p, log_q)
        ctx.dim = dim
        return per_row

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        z_S, z_T, p, log_q = ctx.saved_tensors
        dim = ctx.dim
        with torch.no_grad():  # no live autograd through log(p) at p = 0
            q = torch.exp(log_q)
            delta = z_S - z_T
            d = delta - (p * delta).sum(dim=dim, keepdim=True)
            w = p > 0
            d_pos = torch.where(w, d, torch.zeros_like(d))  # zero-weight classes contribute exactly 0
            # A >= 0 in exact arithmetic (fp summation may land +-few-ulp away, which
            # log1p tolerates); it overflows only if a p>0 class has d ~> 88.
            A = (p * torch.expm1(d_pos)).sum(dim=dim, keepdim=True)
            # log1p(A) keeps relative precision near equality; the zero-weight-excluded
            # weighted LSE below takes over per-row when A overflows. When no row
            # overflows, the LSE result would be discarded by the select, so it is
            # skipped outright (bit-identical, saves ~5 ops).
            if bool(torch.isfinite(A).all()):
                interior = torch.log1p(A)
            else:
                lp = torch.log(torch.where(w, p, torch.ones_like(p)))
                dp = torch.where(w, d + lp, torch.full_like(d, float("-inf")))
                b = dp.amax(dim=dim, keepdim=True)
                interior_lse = b + torch.log(torch.where(w, torch.exp(dp - b), torch.zeros_like(d)).sum(dim=dim, keepdim=True))
                interior = torch.where(torch.isfinite(A), torch.log1p(A), interior_lse)
            s = d - interior
            s_safe = torch.where(s.abs() < 1, s, torch.zeros_like(s))
            u_eq9 = torch.where(s.abs() < 1, p * torch.expm1(s_safe), q - p)
            # When a teacher probability underflows to exactly 0, the materialized p
            # breaks the Eq 9 identity (underflowed mass times e^d can be O(1) and
            # silently wrong), so such rows fall back to u = q - p - the same routing
            # the paper's own unguarded listing reaches via its NaN -> |s| >= 1 path.
            dead = (p == 0).any(dim=dim, keepdim=True)
            u = torch.where(dead, q - p, u_eq9)
            g = u - q * u.sum(dim=dim, keepdim=True)
            # Exact teacher gradient: dL_row/dz_T = -p * (log_q + L_row).
            L_row = -(p * log_q).sum(dim=dim)
            g_T = -p * (log_q + L_row.unsqueeze(dim))
        # grad_out is per-row for 'none' or 0-dim for sum/mean; unsqueezing at the
        # class dim broadcasts both correctly against the per-class gradient.
        go = grad_out.unsqueeze(dim)
        return go * g, go * g_T, None


def soft_target_cross_entropy(student_logits, teacher_logits, dim=-1, reduction="mean", temperature=1.0, mask=None):
    """Soft-target cross-entropy between student and teacher LOGITS (paper Eq 9).

    The student gradient is the paper's cancellation-free Eq 9 gradient g; it is
    **exactly zero** when student and teacher logits are identical. At tiny logit
    differences it matches the fp64 q - p reference to ~1e-12 (fp64), ~1e-7
    relative (fp32), and ~1.7e-2 relative (bf16) - regimes where the standard
    ``softmax(z_S) - softmax(z_T)`` fails catastrophically. The teacher gradient
    is the exact derivative of the forward loss wrt the teacher logits (detach
    the teacher yourself if you want a frozen teacher).

    Args:
        student_logits: tensor, any rank >= 1, dtype float64/float32/bfloat16; finite.
        teacher_logits: same shape as student_logits; finite.
        dim: class dimension (negative allowed).
        reduction: 'none' (per-row, masked rows 0), 'sum', 'mean' (over valid rows).
        temperature: positive Python scalar; logits are divided by T once, in the
            input dtype. No T^2 scaling is applied (scale explicitly if desired).
        mask: optional boolean tensor broadcastable to the per-row loss shape;
            True = row contributes.

    Returns:
        Scalar or per-row tensor, same dtype as the inputs.

    Raises:
        ValueError: NaN/±inf in either input (v0 requires finite logits here -
            use the row mask to exclude rows); bad reduction; non-positive
            temperature; zero valid rows with 'mean'.
        NotImplementedError / TypeError: unsupported dtypes.

    Example:
        >>> import torch, robustsoftmax as rs
        >>> zT = torch.tensor([2.0, 1.0, 0.0])
        >>> zS = zT.clone().requires_grad_(True)
        >>> g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
        >>> bool((g == 0).all())                        # exact zero student gradient at equality
        True
    """
    d = normalize_dim(dim, student_logits.dim())
    validate_logits(student_logits, "student_logits")
    validate_logits(teacher_logits, "teacher_logits")
    check_class_dim(student_logits, d)
    if student_logits.dtype != teacher_logits.dtype:
        raise ValueError(
            f"student_logits dtype {student_logits.dtype} must equal teacher_logits dtype "
            f"{teacher_logits.dtype} (no internal promotion)"
        )
    for nm, t_ in (("student_logits", student_logits), ("teacher_logits", teacher_logits)):
        if bool((t_ == float("-inf")).any()):
            raise ValueError(
                f"{nm} contains -inf; soft_target_cross_entropy requires finite logits in v0 "
                "(use the row mask to exclude rows)"
            )
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits shape {tuple(student_logits.shape)} must equal teacher_logits shape {tuple(teacher_logits.shape)}"
        )
    if isinstance(temperature, (bool, torch.Tensor)) or not isinstance(temperature, (int, float)) or not temperature > 0:
        raise ValueError(f"temperature must be a positive Python scalar (int/float), got {temperature!r}")
    if temperature == 1.0:
        # Save the user's tensors directly so in-place mutation between forward and
        # backward fires torch's version guard instead of returning stale gradients.
        z_S, z_T = student_logits, teacher_logits
    else:
        z_S, z_T = student_logits / temperature, teacher_logits / temperature
        # An extreme temperature can overflow the division to inf/NaN; validation
        # ran on the raw logits, so re-check the scaled ones.
        validate_logits(z_S, "student_logits")
        validate_logits(z_T, "teacher_logits")
    per_row = _SoftTargetCE.apply(z_S, z_T, d)
    valid = None if mask is None else check_mask(mask, per_row, "mask").expand(per_row.shape)
    return reduce_rows(per_row, reduction, valid)
