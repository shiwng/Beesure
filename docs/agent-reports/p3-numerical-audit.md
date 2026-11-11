# Agent Report — Independent Numerical Auditor (P3, Agent 2)
Date: 2026-11-11 · CPU-only (torch 2.15.0). Full report: run output archived in session; summary below. **No Critical/High computational defect found in the probed space** — the core mechanisms (argmax-slot constant 0, log1p-only, s ≥ 0 structure, b-shift, dead-row routing, no_grad backward) survived every adversarial probe.

## Confirmed findings → actions
1. **[Low→fixed] "A ≥ 0" comment overclaim (soft_target.py:71)**: A can be −3.47e-17 at fp32 summation noise (4/20 seeds at δ=1e-8, K=4096). Harmless (log1p valid for A > −1; gradient error 3.8e-18 abs) but the invariant is false in fp. Comment corrected.
2. **[Medium→fixed] bf16 near-equality gradient accuracy untested, only ~6.4e-3 relative** (root: 400/400 bitwise mismatch between exp(log_softmax_core) and torch.softmax in bf16, ~1 ulp of p; docstring claimed unconditional fp64-reference agreement). Docstring dtype-qualified; bf16 near-equality test added pinning the measured ceiling.
3. **Oracle weakness (fixed)**: near-equality test's absolute tolerance didn't scale with δ (could pass a 10× wrong gradient at scale 1e-8); δ quantization thins small-scale coverage (disclosed). Test reworked to relative-error semantics at scales ≥ 1e-4.

## Non-issues probed clean (one line each)
- bf16 exp underflow → s < 0 → log1p NaN: impossible (s ≥ 0 structural); robust op preserves −1.8e-35 where torch bf16 collapses to 0.0 at margin 80.
- CE b-shift at b=±0 (bf16 expm1 exact); amax −0.0 quirk immaterial; all-(−inf)-except-target rows → exact 0 loss; K=2 b=30 drops only sub-ulp e⁻³⁰; bf16 rel err vs fp64 oracle 0.0082 ≈ 2 ulp (output quantization).
- |s| < 1 branch boundary in bf16: jump ≤ ~2 ulp of g at measured points; boundary untestable below bf16 ulp(s) (disclosed).
- Zero-sum 8·eps·max|g| bound honest at bf16: 0/160 violations, 7.7× headroom.
- bf16 ±inf/NaN detection and all validation raise paths correct.
- Temperature: single division in input dtype, exact at T=1.

## Oracle audit
`test_near_equality_matches_fp64` oracle (torch fp64 softmax difference) is genuinely independent (different op sequence; torch fp64 trustworthy at these margins). Weaknesses found and fixed (see 3).

## Uncertainties
bf16 |s| ∈ (0.98, 1.02) unlandable (ulp skips it); boundary verdict rests on measured points + exact identity; MPS excluded (separate agent); H-F dead-row probe degenerated to trivial (bf16 ulp swallows the delta) — real coverage via P2's gap-120 test.
