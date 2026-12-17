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

## 1. The gradient

![Logits to softmax to cross-entropy, with p minus q on the backward pass](docs/assets/readme-backward.svg)

For one example, let $z$ be the logits and $q$ the target distribution, with $\sum_i q_i=1$.

$$
\begin{aligned}
p_i&=\frac{\exp(z_i)}{\sum_j\exp(z_j)},\\
L(z,q)&=-\sum_i q_i\log p_i
       =\log\sum_j\exp(z_j)-\sum_i q_i z_i,\\
\frac{\partial L}{\partial z_i}&=p_i-q_i,
&\qquad\sum_i\frac{\partial L}{\partial z_i}&=0.
\end{aligned}
$$

## 2. Softmax collapse

Let $t$ be the target class. After shifting by $z_t$, set $r=\sum_{j\ne t}\exp(z_j-z_t)$. If $1+r$ rounds to $1$, the usual target gradient $p_t-1$ can become zero while the other classes still have nonzero gradients.

$$
L=\log(1+r)=\operatorname{log1p}(r),\qquad
g_t=-\frac{r}{1+r},\qquad
g_j=\frac{\exp(z_j-z_t)}{1+r}\quad(j\ne t).
$$

Beesure's shared normalizer excludes the maximum term from the exponential sum and uses `log1p`. It keeps the small tail rather than recovering it by subtracting from a rounded $1$. The gradients sum to zero in exact arithmetic and agree up to floating-point rounding in practice.

![A solid curve decays smoothly through the epsilon scale; the dashed fp32 model falls to zero at the precision cliff](docs/assets/readme-adam-cliff.svg)

*Figure 2. Analytic illustration, not a training benchmark.* For a two-class margin $m$, the stable target-gradient magnitude is $|g_t|=e^{-m}/(1+e^{-m})$. The dashed curve rounds the normalizer in fp32, then computes the modeled gradient. At the rounding cliff, that gradient is already zero even though the stable normalized step is still substantial.

$$
c_b=b\ln 2,\qquad
(c_8,c_{24},c_{53})\approx(5.55,16.64,36.74),\qquad
\frac{|g_t|}{|g_t|+\epsilon}.
$$

Here $b$ counts significand bits for bf16, fp32, or fp64. The normalization shown is Adam's steady-gradient factor, without learning rate or weight decay. Multiple competing logits can shift the margin at which collapse occurs.

For actual PyTorch measurements, see the [precision-cliff benchmark](benchmarks/precision_cliff_chart.py) and [numerical results](docs/numerical-behavior.md).

## 3. Softmax cancellation

For student logits $s$ and teacher logits $u$, write $q=\operatorname{softmax}(u)$ and $d=s-u$. At unit temperature:

$$
\alpha=\log\sum_j q_j e^{d_j},\qquad
p_i-q_i=q_i\operatorname{expm1}(d_i-\alpha).
$$

The custom backward uses the centered logit difference and log-space normalization from [Eq. 9 of the paper](https://arxiv.org/abs/2610.31642). That preserves small differences without subtracting two rounded probability vectors. Equal logits give an exactly zero student gradient. In mixed native computation paths, independently rounded quantities can disagree even at equality; identical computation on both sides would cancel.


## Quickstart

```python
import torch
import beesure as rs

z = torch.tensor([9.0, -9.0, -9.0])            # target class ahead by 18 nats

p = rs.softmax(z)                               # [1.0000e+00, 1.5230e-08, 1.5230e-08]
lp = rs.log_softmax(z)                          # target log-prob -3.046e-08 (native: exactly 0.0)
loss = rs.cross_entropy(z, torch.tensor(0))     # 3.046e-08 (native: exactly 0.0)

# Distillation with identical student and teacher logits
zT = torch.tensor([2.0, 1.0, 0.0])
zS = zT.clone().requires_grad_(True)
g = torch.autograd.grad(rs.soft_target_cross_entropy(zS, zT, reduction="sum"), zS)[0]
assert (g == 0).all()                           # zero student gradient at equality
```

Public API:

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

## Support and limits

- PyTorch only. Supports fp64, fp32 and bf16 without an fp64 promotion. fp16 is rejected by policy.
- CPU and MPS are tested where the dtype is available; MPS does not support fp64. CUDA is not tested locally.
- All four operations accept masks. The softmax family supports excluded logits at −∞. The soft-target path requires finite logits; its mask excludes rows.
- Validation rejects invalid inputs. Use `validate=False` to avoid eager checks in compiled or GPU hot paths.
- Single backward only for soft-target cross-entropy. No implementation can recover a value once it underflows in the input dtype.
- In the project's CPU benchmarks, Beesure was 2.9–7.9× slower than native PyTorch.

## Tests

```bash
python -m pytest -q
```

CI covers Ubuntu, macOS and Windows with Python 3.10–3.13. See the [math notes](docs/mathematical-foundations.md), [API contract](docs/api-contract.md), [edge cases](docs/edge-case-matrix.md), [known limits](docs/known-limitations.md), and [changelog](CHANGELOG.md).

## Credits

An implementation of the fixes by Barron, Gnanapragasam and Tschannen in [A Fix for Softmax and Cross-Entropy](https://arxiv.org/abs/2610.31642). See the [implementation notes](docs/implementation-research.md) for related work.
