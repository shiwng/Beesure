# Changelog

All notable changes to Beesure. This project started as a verified implementation of the numerical fixes in Barron, Gnanapragasam & Tschannen, *A Fix for Softmax and Cross-Entropy* (arXiv:2610.31642v3); it is not the first implementation of those fixes — see the README attribution section.

## [0.1.0] — 2026-11-11 (initial release)

### Added
- Four public operations: `softmax`, `log_softmax`, `cross_entropy` (integer targets), and `soft_target_cross_entropy` (student/teacher **logits**, exact teacher gradients).
- **Softmax Collapse fix** (paper Eqs 5–7): argmax/target slot as an exact constant 0, `log1p` normalizer, overflow-safe b-shift. Target gradients and loss are preserved past the dtype precision cliffs (bf16 ≈5.5 / fp32 ≈16.6 / fp64 ≈36.7 nats) down to exponent underflow, with structurally zero-sum gradients.
- **Softmax Cancellation fix** (paper Eq 9): centered log-ratio student gradient via `torch.autograd.Function` — **exactly zero** at identical student/teacher logits (including teacher-underflow dead rows, via shared softmax evaluation), matching the fp64 `q − p` reference where standard implementations quantize to the ulp grid.
- Exact teacher gradient `−p∘(log_q + L_row)`.
- Masking semantics (class masks for softmax-family, row masks for CE ops), documented reductions, input validation (NaN/+inf rejected; −inf as excluded class; all-(−inf) rows rejected), dtype policy (fp64/fp32/bf16; fp16 rejected), no hidden promotion.

### Verified (P3)
- 1,974-test suite + 4 doctests green with warnings-as-errors (1,970 passed + 8 device-gated skips); 1,865-case deterministic property matrix; adversarial corpus (measured precision-cliff transitions, dead rows, ties, underflow, aliasing, upstream-gradient contracts); Apple Silicon MPS matrix (fp32/bf16); three flagship probes independently re-executed.

### Performance (P4)
- Layout-aware core, ctx probability save, and a scalar LSE gate: worst-case soft-target overhead vs native reduced from 34.8× to 7.8× (rank-3 dim=0); 4.12× self-speedup on that workload; ~1.5× broadly on soft-target CE. torch.compile investigated and documented (works, exact parity, slower at measured shapes — not a default path). No custom kernels (no supported route on Apple Silicon).

### Known limitations
- Beesure is slower than native PyTorch (2.9–7.9× on measured CPU workloads) — the price of the numerical guarantees; no universal speedup is claimed.
- fp16 rejected by policy; double-backward unsupported; bf16 near-equality gradient envelope ≈1.7e-2 relative (measured); teacher-underflow rows use a fallback gradient with sub-ULP cancellation limits; MPS fp64 unsupported by torch; Windows/Linux/CUDA not hand-validated (CI matrix runs on ubuntu/macos/windows × Python 3.10–3.13).

### Security & Robustness Hardening
- Fixed empty class dimension (`K=0`), empty-batch `mean` NaN, extreme-temperature overflow (including negative logits overflowing to `-inf`), finite extreme-spread `NaN` in `cross_entropy` and teacher gradients, masked `inf * 0` `NaN` in `reduce_rows`, and strict integer `dim` validation.
- Added `validate=True` flag (and `torch.compiler.is_compiling()` detection) plus `ctx.needs_input_grad` gating in `_SoftTargetCE.backward` for compiled/GPU hot paths.
