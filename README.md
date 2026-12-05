<p align="center">
  <img src="assets/logo.png" alt="Beesure logo" width="720">
</p>

<p align="center">
  <strong>Make your AI sure of what to do, and what not to do.</strong>
</p>

<p align="center">
  Stable <code>softmax</code>, <code>log_softmax</code>, and cross-entropy for PyTorch, with the fixes from "A Fix for Softmax and Cross-Entropy" by Barron, Gnanapragasam and Tschannen (arXiv:2610.31642).
</p>

<p align="center">
  <a href="https://github.com/shiwng/Beesure/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/shiwng/Beesure/ci.yml?style=flat-square&label=CI" alt="CI status"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3cb54a?style=flat-square" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-3cb54a?style=flat-square" alt="PyTorch 2.0 or newer">
</p>

## Install

```bash
pip install git+https://github.com/shiwng/Beesure.git
```

That clones this repository and installs the package from it. The only runtime dependency is PyTorch. Python 3.10 or newer is required.

## The problem

Standard softmax and cross-entropy lose information in floating point at large margins, and the loss of information breaks gradients in a specific way.

When one logit leads the rest by more than a precision cliff (about 16.6 nats in fp32, about 36.7 nats in fp64), the usual formulation rounds the target logit's gradient to exactly 0 while the other gradients stay nonzero. The gradient no longer sums to zero. Adaptive optimizers such as Adam read that broken gradient through their second-moment estimates, and the paper behind Beesure ties this pattern to loss spikes during training.

Distillation has a second failure. The soft-target gradient is usually computed as `softmax(student) - softmax(teacher)`. Subtracting two separately rounded probability vectors throws away the small difference between the student and teacher logits. The result is a nonzero gradient even when student and teacher logits are identical, so a student that starts equal to its teacher drifts away from it for no reason.

<p align="center">
  <img src="docs/assets/precision-cliff.svg" alt="Chart of cross-entropy loss against target margin. The native PyTorch line drops to exactly 0.0 at the fp32 cliff. The Beesure line keeps tracking the true loss." width="860">
</p>

The chart was measured in fp32 with four classes. At a margin of 18 nats the native loss is 0.0 and the Beesure loss is 1.523e-08. Regenerate it with `python benchmarks/precision_cliff_chart.py`.

## What Beesure changes

Beesure is a drop-in replacement for the four operations. Shapes, dtypes and devices stay as you pass them. There is no hidden promotion to fp64.

| Case | Native PyTorch | Beesure |
|---|---|---|
| Loss at logits `[9, -9, -9]`, target 0 | `0.0` | `3.046e-08` |
| Student gradient at identical student and teacher logits | nonzero rounding noise | exactly `0` |

The hard-target path keeps the target or argmax slot as an exact constant 0 and puts the rest of the sum inside `log1p`. The value `1 + exp(-margin)` never gets formed, so nothing rounds to 1 and then to a zero gradient. Gradients sum to zero over the class dimension by construction, at any margin the dtype can represent.

The soft-target path computes the student gradient in log space from the logit difference `student - teacher`, following Eq. 9 of the paper. It never subtracts two probability vectors that are nearly equal. Identical logits therefore give an exactly zero student gradient.

## Features

- `softmax`, `log_softmax` and `cross_entropy` use the collapse fix from Eqs. 5 to 7 of the paper.
- `soft_target_cross_entropy` takes student and teacher logits and uses the cancellation fix from Eq. 9, with an exact teacher gradient.
- Masks are supported on all four operations. `-inf` entries act as excluded classes in the softmax family.
- Invalid inputs fail with a clear error instead of a silent NaN. That covers NaN and `+inf` logits, rows where every entry is `-inf`, a `-inf` target logit, empty class dimensions, and targets outside the class range.
- fp64, fp32 and bf16 are supported in the input dtype. fp16 is rejected on purpose, because differences at the 1e-8 scale quantize to zero in fp16.
- `validate=False` skips the eager checks for compiled or GPU hot paths, where those checks would force a device sync.
- The package is three files plus the public `__init__.py`. Runtime dependency: PyTorch only.

## Quickstart

```python
import torch
import beesure as rs

z = torch.tensor([9.0, -9.0, -9.0])            # target class ahead by about 17 nats

p = rs.softmax(z)                               # [1.0000e+00, 1.5230e-08, 1.5230e-08]
lp = rs.log_softmax(z)                          # target log-prob -3.046e-08 (native: exactly 0.0)
loss = rs.cross_entropy(z, torch.tensor(0))     # 3.046e-08 (native: exactly 0.0)

# Distillation with identical student and teacher logits
zT = torch.tensor([2.0, 1.0, 0.0])
zS = zT.clone().requires_grad_(True)
g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
assert (g == 0).all()                           # native: nonzero noise
```

The public API is small enough to list in full:

```python
import beesure as rs

p = rs.softmax(z, dim=-1, mask=None, validate=True)
lp = rs.log_softmax(z, dim=-1, mask=None, validate=True)
loss = rs.cross_entropy(logits, targets, dim=-1, reduction="mean", mask=None, validate=True)
loss = rs.soft_target_cross_entropy(
    student_logits, teacher_logits, dim=-1, reduction="mean", temperature=1.0, mask=None, validate=True
)
```

Examples for classification, extreme margins, distillation and optimizer interaction live in `examples/`. Run them from a checkout with `python examples/extrememargins.py` and similar paths.

## How it works

1. `numerics.py` checks the inputs, normalizes masks, and holds `log_softmax_core`, the shared computation behind both paths. The argmax slot enters that core as an exact constant 0, and the remaining exponentials pass through `log1p`. You can read the derivation in `docs/mathematical-foundations.md`.
2. `hardtarget.py` builds `softmax`, `log_softmax` and `cross_entropy` on that core. Ordinary autograd handles the backward pass, because the zero-sum property already holds in the forward formulation.
3. `softtarget.py` wraps the soft-target loss in a custom `torch.autograd.Function`. The forward value is the plain soft-target loss. The backward pass substitutes the Eq. 9 student gradient, computed under `no_grad` from the centered logit difference, plus the exact teacher gradient.

## Architecture

<p align="center">
  <img src="docs/diagrams/architecture.svg" alt="Beesure architecture diagram. Logits pass through validation in numerics.py, then into hardtarget.py or softtarget.py, and out as a loss whose gradients sum to zero." width="100%">
</p>

The diagram source is `docs/diagrams/architecture.html`, drawn with [diagram-design](https://github.com/cathrynlavery/diagram-design) in its dark editorial style on a black background. The design contract behind the code is in `docs/architecture.md`: correctness first, no backend registry, no configuration system, CPU first.

## Support and limits

| | CPU | MPS (Apple Silicon) | CUDA |
|---|---|---|---|
| fp64 | tested | rejected by torch | not tested locally |
| fp32 and bf16 | tested | tested | not tested locally |
| fp16 | rejected by policy | rejected | rejected |

CI runs the test suite on Ubuntu, macOS and Windows with Python 3.10 to 3.13. The implementation is pure Python over torch operations, so it runs anywhere torch does.

Known limits, stated plainly:

- Beesure is slower than native torch. Measured CPU workloads ran 2.9 to 7.9 times slower in the project's benchmarks. Correctness is the trade being made.
- Past exponent underflow (fp32 margins above about 104 nats on the measured ARM CPU) even the fixed form returns an exact 0. The loss there is below what the dtype can hold.
- Double backward is not supported for `soft_target_cross_entropy`. The custom backward fails loudly instead of returning a wrong second derivative.
- `soft_target_cross_entropy` requires finite logits in this version. Use the row mask to exclude rows you do not want.

The full list is in `docs/known-limitations.md`.

## Tests

```bash
python -m pytest -q
```

CI runs the same suite with warnings treated as errors and with doctests included. The suite covers the numerical contracts in `docs/edge-case-matrix.md`, adversarial margins around each dtype cliff, the distillation equality case, and the MPS backend.

## Documentation

| Doc | What it covers |
|---|---|
| [docs/mathematical-foundations.md](docs/mathematical-foundations.md) | Derivations of both fixes, with verification results |
| [docs/numerical-behavior.md](docs/numerical-behavior.md) | Measured behavior at the cliffs and in dead rows |
| [docs/edge-case-matrix.md](docs/edge-case-matrix.md) | The binding contract for edge cases, 31 cases |
| [docs/api-contract.md](docs/api-contract.md) | Argument, mask and reduction rules for each operation |
| [docs/known-limitations.md](docs/known-limitations.md) | Limits and unsupported cases |
| [CHANGELOG.md](CHANGELOG.md) | Release history |

## Credits

Beesure implements the numerical fixes from Barron, Gnanapragasam and Tschannen, "A Fix for Softmax and Cross-Entropy" (arXiv:2610.31642). Prieto et al. (ICLR 2025) identified softmax collapse, and Blanchard, Higham and Higham (2021) published an accurate log-sum-exp formulation that the exclude-max `log1p` normalizer also appears in.

This package claims no algorithmic novelty, and it is not the first implementation of these fixes. A draft PyTorch core PR, `softmax1p`, `barron-softmax-fix`, Maaz's `softmax-fix`, and a Liger-Kernel PR cover parts of the same ground. What Beesure adds is a single maintained package that fixes both failure modes across the standard entry points, with masking semantics, a tested edge-case contract, and measured behavior per dtype and backend. `docs/implementation-research.md` compares the existing implementations.

Paper: [arXiv:2610.31642](https://arxiv.org/abs/2610.31642)
