# RobustSoftmax

Numerically robust `softmax`, `log_softmax`, and cross-entropy for PyTorch — implementing the fixes from Google DeepMind's paper **"A Fix for Softmax and Cross-Entropy"** (Barron, Gnanapragasam, Tschannen; arXiv:2610.31642v3).

## Status: v0.1.0 release candidate (P5)

All four operations are implemented, tested (**1,974 tests + 4 doctests** green with warnings-as-errors, `gradcheck`-verified, MPS matrix), and installable:

## Installation

```bash
python -m pip install robustsoftmax   # from PyPI once published (not yet — P5 prepares, owner publishes)
# or from a local checkout:
python -m pip install .
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.0. Runtime dependency: torch only.

## Quickstart (executed from an installed wheel)

```python
import torch, robustsoftmax as rs

z = torch.tensor([9.0, -9.0, -9.0])            # target class dominates by ~17 nats

p = rs.softmax(z)                               # probabilities: [0.99999994, 1.523e-08, 1.523e-08]
lp = rs.log_softmax(z)                          # target log-prob -3.046e-08 (native: exactly 0.0)
loss = rs.cross_entropy(z, torch.tensor(0))     # 3.046e-08 (native: exactly 0.0)

# distillation: exactly-zero student gradient at identical logits
zT = torch.tensor([2.0, 1.0, 0.0])
zS = zT.clone().requires_grad_(True)
g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
assert (g == 0).all()                           # native: non-zero noise
```

## Support matrix (details: docs/p5-compatibility.md)

| | CPU | MPS (Apple Silicon) | CUDA |
|---|---|---|---|
| fp64 | ✅ tested | ❌ torch limitation | ⚠️ not tested |
| fp32 / bf16 | ✅ tested | ✅ tested | ⚠️ not tested |
| fp16 | ❌ rejected by policy | ❌ | ❌ |

Windows/Linux: pure-Python over torch ops; CI validates (see `.github/workflows/ci.yml`); not yet hand-validated.

```python
import torch, robustsoftmax as rs

p  = rs.softmax(z, dim=-1, mask=None)               # -inf entries act as excluded classes
lp = rs.log_softmax(z, dim=-1, mask=None)
loss = rs.cross_entropy(logits, targets, reduction="mean")              # integer targets
loss = rs.soft_target_cross_entropy(student_logits, teacher_logits,     # teacher LOGITS
                                    temperature=1.0, reduction="mean")
```

Verified behavior (all measured, see `docs/numerical-behavior.md`): zero-sum hard-target gradients (exactly 0.0 at m≈29 fp32 where the native formulation sums to e^{-m}); target gradients preserved past the fp32 precision cliff (native returns exactly 0.0); **exactly-zero student gradient at identical student/teacher logits** (native drifts: 1.9e-3 logit drift over 50 Adam steps in `examples/distillation.py` vs 0.000e+00 for RobustSoftmax); no NaN gradients for −inf-masked inputs (the paper's erratum case); fp64/fp32/bf16 supported, fp16 explicitly rejected; no hidden dtype promotion.

Known limitations are disclosed in `docs/known-limitations.md` (e.g. reference implementation is 3.7–7.5× native on the P2 baseline — optimization is P4; double-backward unsupported for the soft-target op).

## The two bugs being fixed (paper-verified)

1. **Softmax Collapse** — past a precision cliff (≈5.5 bf16 / 16.6 fp32 / 36.7 fp64 margin), standard implementations round the target logit's gradient to exactly 0 while non-target gradients stay non-zero. Gradients stop summing to zero; adaptive optimizers amplify this into "slingshot" loss spikes.
2. **Softmax Cancellation** — soft-target (distillation) gradients `q − p` computed from two separately-softmaxed probability vectors lose the small logit difference δ and are **non-zero even when student logits equal teacher logits**.

The fixes compute everything in log space (`log1p`/`expm1`/softplus, max excluded from the log-sum-exp) with zero-sum gradients **by construction**, in the input's native precision — no fp64 upcasting.

## Public API (v0.1.0)

```python
import robustsoftmax as rs

p  = rs.softmax(z, dim=-1, mask=None)
lp = rs.log_softmax(z, dim=-1, mask=None)
loss = rs.cross_entropy(logits, labels, reduction="mean")            # integer targets
loss = rs.soft_target_cross_entropy(student_logits, teacher_logits,  # teacher LOGITS
                                    temperature=1.0, reduction="mean")
```

Design guarantees (to be enforced by tests): zero-sum hard-target gradients; exact-zero soft-target gradient at identical logits; no NaN gradients for masked −inf inputs (the paper's erratum case); explicit errors for degenerate inputs (all-masked rows, +inf/NaN); no hidden dtype promotion.

## Documentation

| Doc | Contents |
|---|---|
| [docs/paper-analysis.md](docs/paper-analysis.md) | Section-by-section paper comprehension record |
| [docs/mathematical-foundations.md](docs/mathematical-foundations.md) | Independent derivations + verification results |
| [docs/numerical-failure-analysis.md](docs/numerical-failure-analysis.md) | Failure mechanisms + risk register (erratum = RISK-001) |
| [docs/edge-case-matrix.md](docs/edge-case-matrix.md) | Binding numerical contract (31 cases) |
| [docs/architecture.md](docs/architecture.md) | Package design + API decisions |
| [docs/testing-strategy.md](docs/testing-strategy.md) | Test plan (properties, adversarial fixtures) |
| [docs/benchmark-plan.md](docs/benchmark-plan.md) | Fair-benchmark methodology |
| [docs/implementation-research.md](docs/implementation-research.md) | Framework + literature findings |
| [docs/risks-and-limitations.md](docs/risks-and-limitations.md) | Honest risk register |
| [docs/roadmap.md](docs/roadmap.md) | P1→P6 plan | 
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | Milestone tracker |

## Attribution & honesty

RobustSoftmax implements the numerical fixes introduced by Barron, Gnanapragasam & Tschannen (arXiv:2610.31642), building on Prieto et al.'s (ICLR 2025) identification of softmax collapse and on the numerical-analysis lineage of accurate log-sum-exp computation (Blanchard, Higham & Higham 2021, doi:10.1093/imanum/draa038). **We make no claim of algorithmic novelty**: the exclude-max, `log1p` normalizer appears in that 2021 work and in a concurrent follow-up (Maaz, arXiv:2610.36427), and our soft-target path follows Barron et al.'s cancellation-free gradient. **This is not the first implementation**: a draft PyTorch-core PR (pytorch/pytorch#202049, hard-target only), `softmax1p` (collapse-only), `barron-softmax-fix` (both bugs, prototype), and Maaz's `softmax-fix` (both bugs, torch+JAX) already exist, and Liger-Kernel PR #1555 is open. RobustSoftmax's contribution is *engineering completeness*: one maintained PyTorch package fixing **both** failure modes across the standard entry points, with a binding 31-case numerical contract, masking semantics with defined degenerate-row behavior (explicit errors, never silent NaN), property/adversarial test suites, per-backend measured cliffs, and torch.compile parity verification — see `docs/implementation-research.md` §8 for the full comparison.

Paper: [arXiv:2610.31642](https://arxiv.org/abs/2610.31642) (local copy: `papers/arXiv-2610.31642v3.pdf`).
