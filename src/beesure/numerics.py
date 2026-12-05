"""Shared numerical primitives and validation for Beesure.

The stability rules follow the paper's erratum (arXiv:2610.31642v3, p.9):
log1p(s), never softplus(log s) or log(1+s); the argmax/target slot is an
exact constant 0, so zero-sum gradients hold structurally; NaN/+inf inputs
and all-(-inf) rows are rejected up front.
"""
import operator

import torch
import torch.nn.functional as F

__all__ = []

SUPPORTED_FLOAT_DTYPES = (torch.float64, torch.float32, torch.bfloat16)


def _is_compiling():
    return hasattr(torch, "compiler") and torch.compiler.is_compiling()


def check_float(z, name):
    """Floating dtype in the supported set; fp16 is explicitly rejected."""
    if not torch.is_floating_point(z):
        raise TypeError(f"{name} must be a floating-point tensor, got {z.dtype}")
    if z.dtype not in SUPPORTED_FLOAT_DTYPES:
        raise NotImplementedError(
            f"{name}: dtype {z.dtype} is not supported. Supported: float64, float32, bfloat16. "
            "float16 is rejected in v0 because 1e-8-scale logit differences quantize to zero in fp16."
        )


def validate_logits(z, name):
    """Reject NaN and +inf anywhere; -inf is allowed (acts as an excluded class)."""
    check_float(z, name)
    bad = torch.isnan(z) | torch.isposinf(z)
    if bool(bad.any()):
        where = bad.nonzero()[0].tolist()
        raise ValueError(
            f"{name} contains NaN or +inf at index {where}. "
            "NaN/+inf are rejected; -inf is allowed and acts as an excluded class."
        )


def normalize_dim(dim, rank):
    if isinstance(dim, bool):
        raise TypeError(f"dim must be an integer, got bool ({dim!r})")
    try:
        dim = operator.index(dim)
    except TypeError as e:
        raise TypeError(f"dim must be an integer, got {type(dim).__name__} ({dim!r})") from e
    d = dim + rank if dim < 0 else dim
    if not (0 <= d < rank):
        raise ValueError(f"dim={dim} is out of range for a rank-{rank} tensor")
    return d


def check_mask(mask, target, name="mask"):
    """Boolean mask broadcasting to exactly ``target``'s shape. True = valid, False = excluded.

    ``target`` is the tensor the mask indexes: the logits for softmax-family ops,
    the per-row loss for CE-family ops. Broadcasts that would change the target
    shape (e.g. a trailing-1 dim) are rejected with ValueError, not raw RuntimeError.
    """
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must be a boolean tensor, got {mask.dtype}")
    try:
        out_shape = torch.broadcast_shapes(tuple(mask.shape), tuple(target.shape))
    except RuntimeError as e:
        raise ValueError(f"{name} shape {tuple(mask.shape)} cannot broadcast to target shape {tuple(target.shape)}") from e
    if tuple(out_shape) != tuple(target.shape):
        raise ValueError(
            f"{name} shape {tuple(mask.shape)} broadcasts to {tuple(out_shape)}, which does not "
            f"match the target shape {tuple(target.shape)} (a mask may not add or reinterpret dims)"
        )
    return mask


def check_class_dim(z, dim, name="logits"):
    """The class dimension must be non-empty; softmax over zero classes is undefined."""
    if z.shape[dim] == 0:
        raise ValueError(f"{name} has an empty class dimension (size 0 at dim {dim})")


def check_all_neg_inf_rows(z, dim, name="logits"):
    """A row where every logit is -inf has no defined softmax: reject."""
    all_neg = bool((z == float("-inf")).all(dim=dim).any())
    if all_neg:
        raise ValueError(
            f"{name} contains at least one row where every entry is -inf "
            "(possibly via masking). Softmax is undefined there; exclude the row or provide finite logits."
        )


def reduce_rows(per_row, reduction, valid, validate=True):
    """Reduction over per-row losses. valid: bool tensor broadcastable to per_row, or None.

    Uses torch.where instead of multiplication so inf * 0.0 on masked rows never
    produces NaN. 'mean' over zero valid rows raises when validate=True (undefined);
    'sum' over zero rows is 0.
    """
    zero = torch.zeros((), dtype=per_row.dtype, device=per_row.device)
    masked = per_row if valid is None else torch.where(valid, per_row, zero)
    if reduction == "none":
        return masked
    if reduction == "sum":
        return masked.sum()
    if reduction == "mean":
        if valid is None:
            if per_row.numel() == 0:
                raise ValueError("reduction='mean' over zero rows is undefined; use reduction='sum' (which gives 0)")
            return per_row.mean()
        if validate and not _is_compiling():
            n = int(valid.sum())
            if n == 0:
                raise ValueError("reduction='mean' with zero valid rows is undefined; use reduction='sum' (which gives 0)")
            return masked.sum() / n
        return masked.sum() / valid.sum().to(per_row.dtype)
    raise ValueError(f"reduction must be one of 'none', 'sum', 'mean'; got {reduction!r}")


def log_softmax_core(z, dim):
    """Paper Eq 5 log-softmax: argmax slot exact constant 0, log1p of non-max exponentials.

    Assumes validate_logits, check_class_dim, and check_all_neg_inf_rows have run, so
    z is finite-or-(-inf)
    with at least one finite entry per row: z - z_max never produces NaN, exp never
    overflows, and log1p's argument s >= 0 (s = 0 -> derivative 1, the erratum-safe path).

    Layout: class-dim reductions along a non-last dim hit a slow strided CPU kernel
    (argmax was 71.9% of profiled time on a (2,3,5000) dim=0 case), so on CPU the
    computation runs on a moved-contiguous class-last tensor. This reassociates the
    sums: expect 1-2 ulp differences vs the strided form on long class axes (K >= 64);
    bit-equal for K <= 5. Tolerance guarantees are unchanged and the exact contracts
    (bitwise-zero gradient sums at the documented fixtures) hold.
    """
    dim = dim % z.dim()
    # On MPS the moved-contiguous copy costs more than it saves; keep the direct path.
    moved = dim != z.dim() - 1 and z.dim() > 1 and z.is_cpu
    if moved:
        z_work = z.movedim(dim, -1).contiguous()
        dim_work = z_work.dim() - 1
    else:
        z_work, dim_work = z, dim
    i_max = torch.argmax(z_work, dim=dim_work, keepdim=True)
    z_max = torch.take_along_dim(z_work, i_max, dim=dim_work)
    is_max = torch.zeros_like(z_work, dtype=torch.bool)
    is_max.scatter_(dim_work, i_max, True)
    zero = torch.zeros((), dtype=z_work.dtype, device=z_work.device)
    shifted = torch.where(is_max, zero, z_work - z_max)  # exact 0 at the argmax slot
    s = torch.where(is_max, zero, torch.exp(shifted)).sum(dim=dim_work, keepdim=True)
    out = shifted - torch.log1p(s)
    if moved:
        out = out.movedim(-1, dim).contiguous()  # back to the caller's layout
    return out
