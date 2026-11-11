# P5 API Audit — verified public contract (M0)

Audited from source (`src/robustsoftmax/__init__.py`) and the test suite, 2026-11-11 @ `0d0633a`.

## Exported surface (complete — nothing else is public)

| Symbol | Signature | Semantics doc |
|---|---|---|
| `softmax` | `(z, dim=-1, mask=None)` | docstring + api-contract.md |
| `log_softmax` | `(z, dim=-1, mask=None)` | docstring + api-contract.md |
| `cross_entropy` | `(logits, targets, dim=-1, reduction='mean', mask=None)` | docstring + api-contract.md |
| `soft_target_cross_entropy` | `(student_logits, teacher_logits, dim=-1, reduction='mean', temperature=1.0, mask=None)` | docstring + api-contract.md |
| `__version__` | `'0.1.0'` | matches pyproject.toml ✓ |

Internal modules (`numerics`, `hard_target`, `soft_target`) are importable but not re-exported in `__all__`; no public helper leaks. `_SoftTargetCE` is private. No accidental exports found.

## Verified semantics (each backed by tests — see docs/api-contract.md for the full binding contract)
- dims: any rank ≥ 1, negative dims allowed, non-last class dims supported (rank-3 tests).
- masks: class-mask (softmax-family) / row-mask (CE ops), True = valid; shape-preserving broadcast validation.
- reductions: none/sum/mean; mean over valid rows; zero-valid mean raises.
- dtypes: fp64/fp32/bf16 preserved end-to-end; fp16 → `NotImplementedError`; mixed student/teacher dtypes → ValueError.
- non-finite policy: NaN/+inf rejected; −inf = excluded class (softmax-family/CE non-targets); −inf target and all-(−inf) rows rejected; soft-target requires finite logits.
- teacher gradients: supported and exact (part of the contract, tested).
- temperature: positive Python scalar, no T² scaling.

## P5 disposition
No API changes needed for release. No unstable helpers exposed. Docstrings carry runnable examples (wired into the suite via `--doctest-modules`). Compatibility matrix: `docs/p5-compatibility.md`.
