"""RobustSoftmax: numerically robust softmax, log-softmax, and cross-entropy for PyTorch.

Fixes two floating-point bugs of standard implementations (arXiv:2610.31642v3):
Softmax Collapse (target-logit gradient rounds to 0 past a precision cliff,
breaking zero-sum gradients) and Softmax Cancellation (soft-target distillation
gradient is non-zero even when student logits equal teacher logits). Zero-sum
gradients hold structurally; the erratum's NaN-gradient case (all-but-one logit
at -inf) is handled explicitly. See docs/ for the full contract.
"""
from .hard_target import cross_entropy, log_softmax, softmax
from .soft_target import soft_target_cross_entropy

__all__ = ["softmax", "log_softmax", "cross_entropy", "soft_target_cross_entropy"]
__version__ = "0.1.0"
