# Agent Report — egm Implementation-Readiness Review (R9)
Date: 2026-11-11 · Verdict: **READY WITH CHANGES**. An implementer can start T2.0–T2.1 immediately; four pass/fail-determining gaps had to be pinned first. All integrated into p2-handoff.md / testing-strategy.md same day.

## Ambiguities (integrated fixes)
1. Numeric tolerances never quantified → testing-strategy.md §0 added: binding tolerance table (fp64 rtol 1e-12; fp32 rtol 1e-6/atol 1e-7; bf16 vs bf16-computed references; P1/P5 8·ulp bounds; |s|=1 straddle ε=2⁻¹⁰).
2. fp64-oracle undefined past fp64 cliff → §0 oracle policy: fixed formulation in fp64 within range; analytic closed forms beyond; naive composite never an oracle; fixtures self-contained.
3. P2-start decisions were recommendations → reworded as ratified defaults (fp16 rejected v0; error-only masking; mean denominator per mask spec; compile discrepancy restricts modes not exit; tolerance policy binding).
4. |s|=1 continuity had no epsilon → ε=2⁻¹⁰ + slope bound pinned in §0/P8.

## Contradictions (integrated fixes)
1. T2.2/T2.5 ordering: row 11 moved out of T2.2's verify; class-masking for softmax/log_softmax wired in T2.2, CE row-masking + P14 fuzz in T2.5.
2. T2.4 re-opened a settled decision → reworded to "record evidence for Function-primary"; detached-forward oracle lives in tests.
3. Unowned contract items → P16 + rows 24/29 added to T2.7; P14 fuzz moved to T2.5.
4. "docs/benchmarks notes" → benchmarks/reports/compile-parity.md.

## Uncheckable verify-steps (integrated fixes)
T2.2 zero-sum → P5 8·ulp bound; T2.6 → property P6 + measured-table guard band (never naive-torch internals); T2.8 → explicit exit criterion (discrepancy restricts documented modes, does not block exit); T2.3 → fixtures embed reference values.
