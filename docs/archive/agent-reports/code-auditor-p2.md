# Agent Report — Independent Code Auditor (P2-M11)
Date: 2026-11-11 · Verdict: **PASS WITH FINDINGS** — no correctness bugs at HEAD; the M11 dead-row fix verified behaviorally (g = [−1.0, 1.0, 0.0] exactly matches the fp64 oracle). All findings integrated same day.

## Findings → fixes
1. **High: soft_target docstring Example wrong** — same leaf tensor as student AND teacher sums student (0) + teacher (≠0) gradients; doctest failed and misstated the flagship property. FIXED: separate student leaf, grad wrt student.
2. **Med: both hard-target doctests failed** (fp32 print digits 3.0460 vs 3.0459; torch common-exponent printing −1.8e+01). FIXED with exact output strings (captured live); doctests wired into the suite via --doctest-modules (4 pass).
3. **Med: mixed student/teacher dtypes silently promoted** (contract violation). FIXED: dtype equality enforced → ValueError; contract amended.
4. **Low: check_mask** message mislabeled + trailing-1 mask shapes escaped broadcast validation into raw RuntimeError. FIXED: shape-preserving validation (broadcast result must equal target shape) with ValueError.
5. **Low: backward dispatch rank-based** — unreachable-else concern. Orchestrator's first fix (rank-equality) was WRONG (broke the mean path: grad_out for 'mean' arrives per-row-shaped because the Function returns per-row losses); caught immediately by the new tests; final fix: unconditional unsqueeze(dim) — test-covered for none/sum/mean × rank-2/rank-3 × dim ∈ {−1, 0}.
6. **Low: temperature=True accepted** (bool ⊂ int). FIXED: bool explicitly rejected.
7. **Low: validate_logits message** said "flat index" while printing coordinates. FIXED wording.
8. Cosmetic: dead branch in extreme_margins.py removed; api-contract typo (NonImplementedError) fixed.

## Test gaps → tests added
reduction='none' soft-target (rank-2, per-row grad path) + soft-target row-mask semantics (zeroing, zero-grad, mean denominator, zero-valid raise, sum→0) · rank-3 dim=0 loop-reference · mixed-dtype rejection · bool temperature · dead-row routing parametrized over fp32/fp64/bf16.

## Confirmed independently by the auditor
Teacher-grad chain rule; CE b-shift algebra + structural zero-sum; Eq 9 centered identity; M11 dead-row fix correctness; test-quality generally sound (independent oracles, justified tolerances).

## Gaps deferred to P3 (recorded in docs/p3-handoff.md)
test_no_device_move vacuous on CPU-only machine; Hypothesis fuzz; per-backend cliff harness; optimizer-interaction artifact.
