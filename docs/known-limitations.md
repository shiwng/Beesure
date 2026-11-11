# Known Limitations — RobustSoftmax v0.1.0

Honest disclosure, per the P2 contract. Nothing here is hidden behavior; all items are documented, tested where applicable, or scheduled.

## Numerical

1. **Underflow is a floor, not a fix.** Past exponent underflow (measured on Apple ARM CPU: fp32 margin m > 104, fp64 > 746; FTZ backends: m ≈ 87) even the fixed implementation returns exact 0.0 loss/gradient. Backend-dependent (RISK-004); per-backend margins are pinned in P2's T2.6 harness extension (P3).
2. **Cliff values are approximate and backend-dependent.** c_d = p·ln2 is the idealized threshold; real kernels shift it by ~ln2 with construction/accumulation order (measured: torch fp32 collapses at ≈15.95 for one K=3 construction vs 16.64 idealized). Tests assert the phenomenon, never exact cliff values.
3. **bf16 forward accuracy near the cliff is poor in general** (measured +91% error at m=5.5 for standard implementations; our implementation is more accurate but bf16 has only 8 precision bits — tolerance claims are bf16-reference-based, not fp64-based).
4. **fp16 is rejected** (`NotImplementedError`): 1e-8-scale differences quantize to 0. Ratified v0 decision; revisit in P4.
5. **Double-backward is unsupported** for `soft_target_cross_entropy` (the custom Function raises/fails loudly rather than returning silently wrong second derivatives). Hard-target ops compose fine with autograd above first order.
6. **Zero-weight-excluded interior LSE fallback** activates only when the expm1-form argument overflows (p>0 class with d ≳ 88): in that regime |s| ≥ 1 and the fallback branch dominates, so near-equality precision is unaffected (verified: near-equality tests never touch the fallback).
7. **Teacher-probability underflow routing (paper-inherited limitation).** When a teacher probability underflows to exactly 0 while the student carries mass there (teacher logit gap ≳ 103 fp32 / ≳ 745 fp64 AND student-teacher difference ≳ 88), the Eq 9 identity is not recoverable from the materialized probabilities; those rows are routed to the row-level fallback gradient `u = q − p` (the paper's own unguarded listing reaches the same routing via NaN → |s| ≥ 1). Measured correct: the paper-literal corner gives exactly [−1, 1, 0]. Healthy rows keep full Eq 9 precision (mixed-batch test).

## API scope

7. `soft_target_cross_entropy` requires **finite** logits (±inf rejected in v0) — use the row mask to exclude rows. `softmax`/`log_softmax`/`cross_entropy` accept −inf non-target logits.
8. Probability-distribution targets are not offered (use teacher logits). Integer targets only for `cross_entropy`.
9. Mask shapes: class-mask for softmax-family, row-mask for CE ops — mixing them is rejected by broadcast rules.
10. `reduction="mean"` over zero valid rows raises (undefined); `"sum"` returns 0.
11. Value-inspecting validation forces a device sync on CUDA — accepted for CPU-first v0, a P4 GPU consideration.

## Environment

12. Validated on macOS/arm64 CPU only (torch 2.15.0). Windows/CUDA: untested (pure-Python over torch ops; expected to work — P5 validates). MPS: fp32/bf16 expected to work but not in the test matrix (fp64 unsupported on MPS).
13. Python 3.15.2 is the development interpreter; packaging declares `>=3.10` (untested below 3.15 — P5 matrix task).

## Performance

14. Reference implementation is 3.7–7.5× native throughput on the P2 baseline (CPU fp32) — deliberate: correctness first; P4 owns optimization with the correctness suite as gate.
