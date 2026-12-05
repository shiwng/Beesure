# API Contract — RobustSoftmax v0.1.0 (FROZEN for P2)

Ratified from P1 (`docs/architecture.md`, `docs/edge-case-matrix.md`, `docs/archive/p2-handoff.md` P2-start decisions). This document is the binding behavior spec; the implementation and tests must match it exactly.

## Public API

```python
import robustsoftmax as rs
rs.softmax(z, dim=-1, mask=None)
rs.log_softmax(z, dim=-1, mask=None)
rs.cross_entropy(logits, targets, dim=-1, reduction="mean", mask=None)
rs.soft_target_cross_entropy(student_logits, teacher_logits, dim=-1, reduction="mean", temperature=1.0, mask=None)
```

## Semantics (binding)

**Shapes / dims.** All ops take logits of any rank ≥ 1 with the class dimension given by `dim` (negative allowed). `targets` for `cross_entropy` has the same shape as `logits` **without** the class dimension (integer class indices). Student/teacher logits must have identical shapes for `soft_target_cross_entropy` (no broadcasting of semantically incompatible inputs).

**Mask** (boolean; `True = valid`, `False = excluded`):
- `softmax`/`log_softmax`: broadcastable to the full logits shape — element-wise class masking (excluded entries behave as −inf: probability 0, gradient 0).
- `cross_entropy`/`soft_target_cross_entropy`: broadcastable to the **per-row loss shape** (logits shape without the class dim) — row masking (whole examples excluded from loss and reduction).
- Masked rows/entries must still contain finite (or −inf, for softmax-family) logits; +inf/NaN are rejected everywhere before masking is applied.

**Reduction** (`cross_entropy` and `soft_target_cross_entropy`):
- `"none"`: per-row losses; masked rows are 0.
- `"sum"`: sum over contributing rows.
- `"mean"`: sum / n_valid. **Zero valid rows → `ValueError`** (mean of an empty set is undefined; use `"sum"`, which gives 0).

**Targets.** Integer class indices (`int64`; any integral dtype accepted, converted). Range `[0, K)` enforced → `ValueError` (torch's own contrast raises `IndexError`). Probability-distribution targets are NOT offered in v0 (use `soft_target_cross_entropy` with teacher logits). The target type is never inferred from values.

**Temperature** (`soft_target_cross_entropy`): positive Python scalar (int/float; 0-dim tensors rejected — keep it simple). Logits are divided by `T` once, in the input dtype, before all math. **No conventional T² distillation scaling is applied** — the paper's formulation is unmodified; users scale explicitly if desired. Guarantees are stated on the scaled margin m/T.

**Teacher gradients.** Supported and mathematically exact: `dL/dz_T = −p∘(log_q + L_row)` (the true derivative of the forward loss wrt teacher logits), returned from the custom backward. The paper defines only the student gradient `g`; the teacher formula is our exact derivation, verified against fp64 autodiff in tests.

**Dtypes.** Supported: `float64`, `float32`, `bfloat16` (input dtype is preserved end-to-end: outputs, gradients, no internal promotion). `soft_target_cross_entropy` additionally requires student and teacher dtypes to be equal (mixed dtypes raise `ValueError`). `float16` is **rejected with `NotImplementedError`** in v0 (ratified P1 default: 1e-8-scale differences quantize to zero in fp16; revisit P4 with measured behavior). Non-floating inputs → `TypeError`. Accumulation follows PyTorch's native op behavior in the input dtype (no hidden upcasts; bf16 `sum` accumulates in fp32 on CPU — a torch property we rely on, documented in `numerical-behavior.md`).

**Devices.** Device placement is preserved end-to-end; no tensors are moved behind the user's back. CPU is the reference-tested backend (fp64/fp32/bf16); MPS works for fp32/bf16 but **does not support fp64** (torch limitation); fp64 reference comparisons are CPU-only.

**Non-finite input policy.**
- NaN and +inf: **rejected with `ValueError`** in every op (torch's own contrast: silent all-NaN outputs — measured).
- −inf: **allowed** in `softmax`/`log_softmax`/`cross_entropy` logits — it acts as an excluded class (probability 0, gradient 0; e.g. causal-attention masking). A −inf **target** logit in `cross_entropy` → `ValueError`. A row where **every** logit is −inf (including via masking) → `ValueError` (softmax is undefined; never silent NaN).
- `soft_target_cross_entropy` requires finite logits in v0 (both student and teacher) — the paper's setting; −inf masking is done via the row `mask` instead.

**Errors.** `ValueError` (bad values/shapes/masks), `TypeError` (non-float/non-bool dtypes), `NotImplementedError` (unsupported dtype). Deterministic, with the offending index/shape in the message where cheap.

## Numerical guarantees (binding, tested)

1. Zero-sum hard-target gradients: |Σ_class g| ≤ 8·ulp·max|g| — structurally exact in the fixed formulation (measured: exactly 0.0 at m≈29 fp32).
2. Target gradient preserved past the precision cliff down to exponent underflow: |g_t| ≥ 0.5·e^{−m} for m > c_d.
3. `soft_target_cross_entropy` returns **exactly 0** student gradient at identical logits (all dtypes).
4. Student gradient matches the fp64 `q − p` reference in the near-equality regime (Example-2 fixture, ≤2% rel + atol per testing-strategy §0).
5. No NaN/Inf in loss or gradients for any valid input (including −inf-masked patterns — the paper's erratum case, RISK-001).
6. Softmax normalization: |Σp − 1| ≤ 8·ulp over valid positions.
