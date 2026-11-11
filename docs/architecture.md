# Architecture & API — RobustSoftmax

Principles (binding): **correctness > reliability > performance > simplicity.** Readable reference implementation before optimized kernels; minimal dependencies (PyTorch only at runtime; numpy for research/tests tooling); explicit dtype/device behavior; no backend registry, no configuration system, no premature abstractions (P1 decision, per YAGNI). CPU-first: everything works without GPU.

## 1. Package layout (P2 creates; P1 defines)

```
robustsoftmax/
├── pyproject.toml            # name, torch dependency, py>=3.10
├── src/robustsoftmax/
│   ├── __init__.py           # public API re-exports only (flat namespace)
│   ├── numerics.py           # shared stability primitives + input validation
│   ├── hard_target.py        # log_softmax, softmax, cross_entropy (Collapse fix)
│   └── soft_target.py        # soft_target_cross_entropy (Cancellation fix)
├── tests/
│   ├── unit/                 # per-op behavior, API contract (edge-case-matrix.md)
│   ├── numerical/            # cliffs, cancellation, underflow, fp64 references
│   ├── property/             # Hypothesis: shapes/dtypes/masks/values
│   └── edge_cases/           # erratum regression (RISK-001), degenerate inputs
├── benchmarks/               # separate from runtime package (invariant 9)
├── examples/                 # classification + distillation examples (P3)
├── docs/                     # this research corpus
└── research/                 # P1 verification artifacts (not shipped)
```

Rules: no `utils.py` dumping ground; `numerics.py` holds only genuinely shared pieces (safe-shift masking helper, validation, softplus/log1p composition); each op module is independently readable against its paper section.

## 2. Public API (P1 proposal — final signatures confirmed at P2 start)

```python
softmax(z, dim=-1, mask=None)                    # -> probabilities, same dtype
log_softmax(z, dim=-1, mask=None)                # -> log-probabilities, same dtype
cross_entropy(logits, targets, dim=-1,           # targets: int64 labels
              reduction="mean", mask=None)       # "mean"|"sum"|"none"
soft_target_cross_entropy(student_logits, teacher_logits, dim=-1,
                          reduction="mean", temperature=1.0, mask=None)
                                                 # teacher LOGITS (not probabilities)
```

Decisions recorded:
- **Hard vs soft targets are separate ops** `[D]`. PyTorch conflates them by target dtype; separating makes the Cancellation fix's contract (teacher *logits*) explicit and keeps `cross_entropy` shape/type rules simple. Probability-distribution targets for hard CE are *not* offered in v0 (YAGNI; document workaround).
- **Mask** is `True = valid` (edge-case-matrix.md header). `None` = all valid.
- **No dtype promotion, no silent device moves** (invariant 5/6). fp16 policy per RISK-005 (P2 decision). All-(-inf) rows raise (RISK-003).
- Errors are `ValueError` (bad input) / `NotImplementedError` (unsupported combo) — never silent NaN.

## 3. Core algorithms (PyTorch reference implementations)

### hard_target.py — port of paper Eqs 5–7 listing
- `log_softmax`: differentiable gather of max (`take_along_dim`), exact-0 constant at the max slot, non-max exponential sum `s_max = Σ_{j≠i_max} e^{z̃_j}`, output `shifted − log1p(s_max)`. **Never** `log(1+s)`, **never** `softplus(log s)` (RISK-001).
- `cross_entropy`: shift by the **target** logit — `shifted_t = z_j − z_t` (exact constant 0 at the target slot), `b = max(0, max_{j≠t}(z_j − z_t))`, `s_b = Σ_{j≠t} e^{z_j−z_t−b}`, loss = `b + log1p(s_b + expm1(−b))`. Algebraically `log(1 + Σ_{j≠t} e^{z_j−z_t})` with every exponential bounded by 1 (overflow-safe when target ≠ argmax; verified exact incl. autodiff in checks 5a/5b). **`shifted_t` is the target-shifted array, never the max-shifted one** — shifting by the max instead would make `dL/dz_t ≡ 0` whenever the target is not the argmax (silent wrongness of exactly the class this library exists to fix; Architect review finding #1).
- `softmax = exp(log_softmax)` (paper's own definition; single code path).
- Masking: implement as safe shift, not `where`-over-NaN: validated finite representatives first (RISK-002/003). Forward math identical to the paper's listing; masking is our documented extension.

### soft_target.py — port of paper Eq 9 listing
1. `log_q = log_softmax(z_S)` (fixed path); `p = softmax(z_T)`.
2. `δ = z_S − z_T`; center: `d = δ − Σ p·δ`; `s = d − log1p(Σ p·expm1(d))`.
3. `u = where(|s| < 1, p·expm1(s_safe), q − p)` with **`s_safe = where(|s| < 1, s, 0)`** — the guarded form is mandatory (Architect review finding #3 — docs/agent-reports/architect-review.md): naively selecting over `p·expm1(s)` lets the unselected branch evaluate `0·∞ = NaN` at overflow-scale `s`, which leaks into gradients through `where` backward (RISK-002, empirically confirmed in torch). The paper's own JAX listing has this latent hazard at extreme δ.
4. `g = u − q·Σu` (zero-sum correction).
5. Forward value: `loss = −Σ p·log_q`; custom gradient injection via **`torch.autograd.Function` (primary** — no_grad forward, saved g, backward returns `grad_out·g`; verified in implementation-research.md §5). The detached-forward trick (`loss.detach() + (g.detach()·(z_S − z_S.detach())).sum()`) is demoted to the P13 verification oracle, not the production path. Double-backward: out of scope v0 (Function fails loudly; documented).
- Temperature: a positive Python-scalar, validated (scalar > 0), divided **once** before step 1 in the input dtype; guarantees stated on m/T (RISK-006).

### numerics.py
- Validation: finiteness policy (reject +inf/NaN outside documented −inf masking; reject all-(-inf) rows), shape/dtype checks, mask normalization/broadcast.
- Shared pieces: `safe_shift(z, ref_idx, mask)` (the −inf-safe shifted-logit construction), the `log1p/expm1` compositions, cliff constants table with "approximate, measure per backend" annotation.
- No tensor subclass, no custom autograd node beyond the documented pattern.

## 4. Invariants (from mission §7, adopted verbatim as review checklist)

1. Reference behavior independently testable. 2. Optimized implementations preserve public semantics. 3. Forward/backward numerical behavior documented. 4. Custom gradients isolated and independently verified. 5. No undocumented dtype promotion or device transfers. 6. No unnecessary copies. 7. Explicit masking semantics. 8. Unsupported operations fail clearly. 9. Benchmark code separated from runtime package. 10. Optional GPU acceleration never compromises CPU usability.

## 5. Framework strategy

- **v0: PyTorch only** (CPU + CUDA/MPS as available; correctness suite must pass on CPU fp32/fp64 before any device work).
- **JAX later:** the numerical core is framework-neutral (the paper ships JAX listings; our ports are mechanical). JAX support = new backend module reusing the same math + tests parameterized by framework — scheduled after PyTorch v0 works (P4+), never blocking it.
- **Triton/CUDA:** only if benchmarks (P4) show measurable value under the optimization order in `benchmark-plan.md` §5. Any kernel must pass the identical correctness suite (invariant 2).

## 6. Testing hooks designed in (not bolted on)

- Every op exposes its pure forward math in a form testable without autograd (module-level functions used by the autograd wrapper).
- The custom-gradient path is isolated in one function (`_inject_gradient`) so it can be verified against independently derived gradients (mission invariant 4).
- `research/verification/verify_core.py` remains the P1 math oracle; P2 test suite imports the *library* and re-checks the same 29 properties against it.
