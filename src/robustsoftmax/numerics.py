"""Shared numerical primitives and validation for RobustSoftmax.

Every helper here has at least two callers across hard_target.py and
soft_target.py. The stability rules encoded below come from the paper's
erratum (arXiv:2610.31642v3, p.9) and docs/mathematical-foundations.md:

  * log1p(s), never softplus(log s) / log(1+s)  (RISK-001)
  * the argmax/target slot becomes an exact constant 0 (zero-sum by construction)
  * validation rejects NaN/+inf up front and all-(−inf) rows (RISK-003)
"""
import torch
import torch.nn.functional as F

__all__ = []

SUPPORTED_FLOAT_DTYPES = (torch.float64, torch.float32, torch.bfloat16)


def check_float(z, name):
    """Floating dtype in the supported set; explicit fp16 rejection (ratified v0 default)."""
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


def check_all_neg_inf_rows(z, dim, name="logits"):
    """A row where every logit is -inf has no defined softmax (RISK-003): reject."""
    all_neg = bool((z == float("-inf")).all(dim=dim).any())
    if all_neg:
        raise ValueError(
            f"{name} contains at least one row where every entry is -inf "
            "(possibly via masking). Softmax is undefined there; exclude the row or provide finite logits."
        )


def reduce_rows(per_row, reduction, valid):
    """Reduction over per-row losses. valid: bool tensor broadcastable to per_row, or None.

    'mean' over zero valid rows raises (undefined); 'sum' over zero rows is 0.
    """
    if reduction == "none":
        return per_row if valid is None else per_row * valid.to(per_row.dtype)
    if reduction == "sum":
        return per_row.sum() if valid is None else (per_row * valid.to(per_row.dtype)).sum()
    if reduction == "mean":
        if valid is None:
            return per_row.mean()
        n = int(valid.sum())
        if n == 0:
            raise ValueError("reduction='mean' with zero valid rows is undefined; use reduction='sum' (which gives 0)")
        return (per_row * valid.to(per_row.dtype)).sum() / n
    raise ValueError(f"reduction must be one of 'none', 'sum', 'mean'; got {reduction!r}")


def log_softmax_core(z, dim):
    """Paper Eq 5 log-softmax: argmax slot exact constant 0, log1p of non-max exponentials.

    Assumes validate_logits + check_all_neg_inf_rows have run, so z is finite-or-(-inf)
    with at least one finite entry per row: z - z_max never produces NaN, exp never
    overflows, and log1p's argument s >= 0 (s = 0 -> derivative 1, the erratum-safe path).

    Layout (P4, measured): class-dim reductions along a non-last dim hit a slow strided
    CPU kernel (argmax was 71.9% of profiled time on a (2,3,5000) dim=0 case). When the
    class dim is not last (CPU only), compute on a moved-contiguous class-last tensor
    and move the result back. NOTE: this changes summation reassociation, so results
    differ from the strided-axis computation by 1-2 ulp on long class axes (K >= 64,
    fp32/fp64; bit-equal for K <= 5 and for MPS, which is device-gated out). All
    tolerance-based guarantees are unchanged, and the exact contracts (bitwise-zero
    gradient sums at the documented fixtures, exact-zero equality gradients) are
    preserved -- verified by the P4 parity probes.
    """
    dim = dim % z.dim()
    # Device-gated (P4 M10): the strided-reduction pathology was PROFILED on CPU
    # (argmax 71.9% of time). On MPS the moved-contiguous copy costs more than it
    # saves at medium shapes (measured regressions up to 2.4x) -- MPS keeps the
    # direct path.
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
    shifted = torch.where(is_max, zero, z_work - z_max)     # exact 0 at the argmax slot
    s = torch.where(is_max, zero, torch.exp(shifted)).sum(dim=dim_work, keepdim=True)
    out = shifted - torch.log1p(s)
    if moved:
        out = out.movedim(-1, dim).contiguous()             # back to the caller's layout
    return out
