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

Engineering rules beyond the paper's listing (all measured in P1, see
docs/numerical-failure-analysis.md):

  * RISK-012: the interior normalizer is computed as
    ``log1p(A)`` with ``A = sum_i p_i expm1(d_i)`` over positive-weight classes
    (zero-weight classes contribute exactly 0 via a guarded d), falling back to a
    zero-weight-excluded weighted LSE when ``A`` overflows - a naive all-class
    max-shift is wrong (-inf at gap 150).
  * RISK-013: ``s`` and ``g`` are computed under ``no_grad`` inside the custom
    backward - never as live autograd through log(p) at p = 0.

The forward loss is the plain ``-sum p * log_softmax_fixed(z_S)``; the custom
backward substitutes the numerically corrected student gradient and the exact
teacher gradient -p * (log_q + L_row). Both are verified against fp64
references in tests. Identical logits give the exactly-zero student gradient.
"""
import torch

from .numerics import (
    check_float,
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
    caller so ordinary autograd handles their scaling."""

    @staticmethod
    def forward(ctx, z_S, z_T, dim):
        with torch.no_grad():
            log_q = log_softmax_core(z_S, dim)
            p = torch.softmax(z_T, dim=dim)
            per_row = -(p * log_q).sum(dim=dim)
        ctx.save_for_backward(z_S, z_T)
        ctx.dim = dim
        return per_row

    @staticmethod
    def backward(ctx, grad_out):
        z_S, z_T = ctx.saved_tensors
        dim = ctx.dim
        with torch.no_grad():                      # RISK-013: no live autograd here
            log_q = log_softmax_core(z_S, dim)
            q = torch.exp(log_q)
            p = torch.softmax(z_T, dim=dim)
            delta = z_S - z_T
            d = delta - (p * delta).sum(dim=dim, keepdim=True)
            w = p > 0
            d_pos = torch.where(w, d, torch.zeros_like(d))       # zero-weight classes contribute exactly 0
            A = (p * torch.expm1(d_pos)).sum(dim=dim, keepdim=True)   # >= 0; inf only if a p>0 class has d ~> 88
            # Per-row interior (row 31): log1p(A) is the relative-precision path (near-equality
            # regime); the zero-weight-excluded weighted LSE takes over per-row when A overflows.
            lp = torch.log(torch.where(w, p, torch.ones_like(p)))
            dp = torch.where(w, d + lp, torch.full_like(d, float("-inf")))
            b = dp.amax(dim=dim, keepdim=True)
            interior_lse = b + torch.log(torch.where(w, torch.exp(dp - b), torch.zeros_like(d)).sum(dim=dim, keepdim=True))
            interior = torch.where(torch.isfinite(A), torch.log1p(A), interior_lse)
            s = d - interior
            s_safe = torch.where(s.abs() < 1, s, torch.zeros_like(s))
            u_eq9 = torch.where(s.abs() < 1, p * torch.expm1(s_safe), q - p)
            # RISK-012 corner (measured): when a teacher probability underflows to exactly 0,
            # the materialized p no longer satisfies the Eq 9 identity (the underflowed mass
            # times e^d can be O(1)), giving silently wrong O(1) gradients. The honest
            # gradient for such rows is the row-level fallback u = q - p - the same routing
            # the paper's own unguarded listing reaches via its NaN -> |s|>=1 path.
            dead = (p == 0).any(dim=dim, keepdim=True)
            u = torch.where(dead, q - p, u_eq9)
            g = u - q * u.sum(dim=dim, keepdim=True)
            # Exact teacher gradient of the forward loss: dL_row/dz_T = -p * (log_q + L_row).
            L_row = -(p * log_q).sum(dim=dim)
            g_T = -p * (log_q + L_row.unsqueeze(dim))
        # grad_out is per-row (rank = z_S.dim()-1) for the 'none' path downstream of the
        # mask/reduction, or 0-dim for sum/mean; unsqueezing at the class dim broadcasts
        # both correctly against the per-class gradient (auditor finding 5, test-covered).
        go = grad_out.unsqueeze(dim)
        return go * g, go * g_T, None


def soft_target_cross_entropy(student_logits, teacher_logits, dim=-1, reduction="mean", temperature=1.0, mask=None):
    """Soft-target cross-entropy between student and teacher LOGITS (paper Eq 9).

    The student gradient is the paper's cancellation-free Eq 9 gradient g; it is
    **exactly zero** when student and teacher logits are identical, and matches
    the fp64 q - p reference at tiny logit differences where the standard
    ``softmax(z_S) - softmax(z_T)`` fails. The teacher gradient is the exact
    derivative of the forward loss wrt the teacher logits (detach the teacher
    yourself if you want a frozen teacher).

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
    z_S = student_logits / temperature
    z_T = teacher_logits / temperature
    per_row = _SoftTargetCE.apply(z_S, z_T, d)
    valid = None if mask is None else check_mask(mask, per_row, "mask").expand(per_row.shape)
    return reduce_rows(per_row, reduction, valid)
