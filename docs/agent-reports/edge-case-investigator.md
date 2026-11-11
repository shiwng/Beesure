# Agent Report — Edge-Case/Erratum Investigator (resumed run; stalled twice at startup, completed on third)
Date: 2026-11-11 · All probes measured on torch 2.15.0, Apple ARM CPU. Complements the orchestrator's verify_edge_cases_torch.py (independent constructions of the same hazards).

## Guarded-fallback validation (RISK-012) — MEASURED
Construction: z_T = [0, −0.1, −120, −120] → p = [0.524979, 0.475021, 0, 0] (e^{−120} underflows to exact 0); q = [0.25, 0.25, 0.30, 0.20]; s = log(q) − log(p) = [−0.742, −0.642, +inf, +inf] (no_grad-derived). UNGUARDED where(|s|<1, p·expm1(s), q−p): forward finite, autograd grad_p = [−0.5238, −0.4737, nan, nan] — NaN via 0 × expm1(+inf) in the unselected branch. GUARDED (s_safe = where(|s|<1, s, 0)): identical forward, grad [−0.5238, −0.4737, −1, −1] — finite, matches fp64 exactly. **RISK-012 confirmed; guarded form mandatory.**

## NEW — RISK-013 (measured): the Eq-9 guard is insufficient if s carries LIVE autograd through log(p) at p = 0
With Eq 9 guarded but s computed autograd-ably via log(p) at p=0 slots, grad NaNs AGAIN (log backward −1/p = −inf × masked-zero grad). Design rule (now in architecture/p2-handoff): s and g must be derived under no_grad / custom-VJP injection — never live autograd through log(p) or any singular-at-p=0 op. Consistent with the paper's stop-gradient injection idiom. NOTE (orchestrator): RobustSoftmax's Function-primary design computes g in the backward under no_grad, so this is satisfied by design — but it is now a stated invariant + regression test (test_eq9_s_no_live_autograd_through_log_p).

## Probes 2–7 (measured)
- torch ±inf/NaN baseline: [0,+inf,0] and [0,nan,0] → log_softmax all-NaN fwd+grad, CE loss nan — SILENTLY, no exception/warning. Our contract (raise ValueError) is a deliberate contrast; nothing to inherit.
- Underflow: fp32 fixed-form nonzero through m=103 (denormal 2.8e-45), EXACT 0 from m=104; fp64 nonzero through m=745, exact 0 at m=746. Matches analytic denormal cutoffs (103.97 / 746.5). DOC CORRECTION: our "m ≈ 87" (numerical-failure-analysis §1, edge-case-matrix row 17) is the min-NORMAL/FTZ threshold; denormal-preserving backends extend to ~104. Backend-dependent → pin per-backend measured values (RISK-004).
- Temperature: autograd grad matches EXACT identity g = (p−q)/T to ≤5.6e-17 at T ∈ {1,2,4} (FD cross-checked). \|g\|₁ ratio ≈ 1/T² (0.25/0.0625) is an EMERGENT effective scaling (p−q itself shrinks ∝1/T near-uniform), not the chain factor — tests must assert g=(p−q)/T, not literal 1/T². (RISK-006 row wording corrected.)
- Batched 2-row fp32: hard-CE row sums ±2.98e-8, soft-CE 0.0/−5.96e-8 (within 8·ulp); reduction="mean" = rows/2 EXACTLY; zero-sum survives mean reduction.
- K=2: fp32 L vs log1p(e^{−2}) rel 2.8e-7 (within our 1e-6 rtol); fp64 1.1e-16. Invalid targets −1/K: torch CPU raises IndexError "Target … is out of bounds" at forward (CUDA would device-assert; not probed) — contrast for our ValueError contract.
- bf16 Eq 9 (guarded): δ=±0.5 (cancellation branch) max err vs fp64 1.36e-3; δ=±20 (mixed branches) 6.2e-4 — within bf16 rounding (2^-8); no NaN (bf16's fp32-range exponent means no q→0 underflow at δ=20); torch bf16 sum accumulates in fp32.

## Consolidated regression tests (18) — merged into docs/testing-strategy.md §3
Highlights beyond the pre-existing list: test_nonfinite_input_contract (row 2 contrast), test_guarded_eq9_row31_nan_regression (unguarded repro asserted red; guarded == fp64), test_eq9_s_no_live_autograd_through_log_p (RISK-013), test_underflow_limit_fixed_form (per-backend margins 104/746), test_temperature_grad_identity (exact identity + effective 1/T² with ~10% tol), test_invalid_target_contract (ValueError vs torch IndexError contrast), test_bf16_eq9_accuracy (≤2e-3 bound from measured 1.4e-3).

## Uncertainties
CPU-only probes (CUDA device-assert behavior for invalid targets unprobed); bf16 p→0 NaN-grad repro (shift ≳93) not run; the library's final custom-backward path (P13) not re-exercised here — specified in architecture.md.
