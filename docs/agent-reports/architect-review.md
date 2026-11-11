# Agent Report — Architect Review (R9)
Date: 2026-11-11 · Verdict: **APPROVED WITH CHANGES** — direction/API/math sound; 4-5 spec-level defects fixed before P2. All fixes integrated same day (see commit trail in docs).

## Blocking issues (all integrated)
1. architecture.md §3 CE bullet: `b = max(shifted)` ambiguous between max-shifted/target-shifted arrays; the max-shifted reading silently zeroes dL/dz_t when target ≠ argmax. Fixed: target-shifted form pinned verbatim from mathematical-foundations §3; s renamed (s_max vs s_b).
2. Custom-gradient contradiction (architecture said detached-trick primary; implementation-research said Function primary). Fixed: autograd.Function primary everywhere; detached-forward trick demoted to P13 verification oracle.
3. soft_target step 3 violated our own RISK-002: `u = where(|s|<1, p·expm1(s), q−p)` selects over a raw singular expression (0·∞ NaN at extreme s leaks via where-backward; planned tests would miss it). Fixed: guarded form `s_safe = where(|s|<1, s, 0)`; extreme-δ fixtures (±50, ±100) added.
4. Row 20 fallback fires too late: interior term Σ p·expm1(d) NaNs upstream of s when p_k=0 and d_k huge. Fixed: new contract row 31 (max-shifted-LSE normalizer) + RISK-012.
5. Mask shape undefined per op (row 11 class-masking vs row 22 row-masking pull apart). Fixed: binding per-op mask shape spec in matrix header (class-mask for softmax/log_softmax; row-mask for CE ops).

## Non-blocking (integrated unless noted)
- bf16 accuracy carve-out for row 1 (measured +91% near cliff) — added to matrix Notes.
- Max/target gather over masked representatives — added to matrix Notes.
- CUDA sync cost of value-inspecting validation — added to matrix Notes.
- RISK-009: no import-time probing; optional explicit capability check — risk register updated.
- functional.py dropped (YAGNI; exports via __init__.py).
- temperature validation specified (positive scalar, one division in input dtype).
- PROJECT_STATUS.md env/multi-agent staleness — synced.

## Open questions for P2 (resolved into docs/p2-handoff.md "P2-start decisions")
Row-10 skip policy (rec: error-only v0) · fp16 support-or-reject at P2 start (rec: reject v0) · mean denominator under masking (from mask-shape spec) · torch.compile × autograd.Function composition (answered by T2.8).
