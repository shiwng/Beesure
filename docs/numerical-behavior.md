# Numerical Behavior — RobustSoftmax v0.1.0

What the implementation actually does, per op, with measured evidence. Full theory: `mathematical-foundations.md`; binding contract: `api-contract.md`.

## log_softmax / softmax

Computation (paper Eq 5): argmax slot set to an **exact constant 0** (never `z_t − z_t`), non-max exponentials summed into `s`, output `shifted − log1p(s)`. `softmax = exp(log_softmax)` (single code path). Consequences:

- Past the precision cliff (`c_d = p·ln2`: bf16 5.545 / fp32 16.636 / fp64 36.737 — idealized; real kernels shift by construction-dependent ~ln2 factors), the target log-probability and gradients remain accurate down to exponent underflow. Measured on Apple ARM CPU torch 2.15: fp32 nonzero through m=103, exactly 0 from m=104; fp64 through m=745, 0 at m=746 (denormal-preserving backend; FTZ backends cut off at min-normal, m≈87).
- −inf entries act as excluded classes (probability 0, gradient 0). Rows where every entry is −inf (incl. via masking) raise `ValueError`.
- Gradients sum to zero over the class dimension: structurally exact in the fixed formulation (measured exactly 0.0 at m≈29.3 fp32; ≤ 8·ulp·max|g| generally).

## cross_entropy (hard targets)

Computation (paper Eqs 6–7): target-slot exact constant 0, `b = max(shifted) ≥ 0`, loss `b + log1p(s_b + expm1(−b))`. Gradients flow by ordinary autodiff through this formulation — verified against the closed form `q − p` to 4.4e-16 over 500 draws including target-not-the-max; `torch.autograd.gradcheck` passes in fp64. No custom backward needed or used.

- Standard-implementation contrast (measured, fp32, Example 1): native `F.cross_entropy` → loss exactly 0.0, target gradient exactly 0.0, gradient sum +3.046e-8; ours → loss 3.046e-8, target gradient −3.046e-8, sum 0.0.
- The `b`-shift keeps every exponential ≤ 1, so targets below the argmax (negative margins) are overflow-safe with exact gradients (chain rule hand-verified and autodiff-verified).

## soft_target_cross_entropy (distillation)

Forward loss: `−Σ p·log_softmax_fixed(z_S)` per row (p = softmax(z_T)). Student gradient: paper Eq 9 computed under `no_grad` in `torch.autograd.Function.backward` (RISK-013 rule): centered `d` (Σp·d = 0), interior normalizer `log1p(A)` with `A = Σ_{p>0} p·expm1(d_guarded)`, falling back to a zero-weight-excluded weighted LSE only when `A` overflows (row 31; measured: naive all-class max-shift is wrong by +1.7e-2 at gap 100 and −inf at gap 150); log-ratio `s`; guarded fallback `u = where(|s|<1, p·expm1(s_safe), q−p)` (RISK-012, measured NaN without the guard); zero-sum correction `g = u − q·Σu`. Teacher gradient: the exact derivative `−p∘(log_q + L_row)` (verified ≤1e-15 vs fp64 autodiff over random draws; gradcheck passes on both inputs).

- Student gradient **exactly 0** at identical logits (all dtypes) — measured; Adam training from an identical student keeps max logit drift exactly 0.0 over 50 steps while the standard formulation drifts 1.9e-3 (examples/distillation.py output).
- Teacher-underflow routing (measured): rows where any teacher probability is exactly 0 route to the row-level fallback gradient `u = q − p` (the Eq 9 identity is not recoverable from materialized probabilities there — math-fidelity review Finding 1); healthy rows keep full Eq 9 precision in mixed batches. Corner-case regression: z_T=[0,−120,−120], z_S=[0,780,−120] → gradient exactly [−1, 1, 0].
- Near-equality accuracy: paper Example 2 (δ stored as ±2⁻²³) matches the fp64 reference [−4.5955e-8, 4.1442e-8, 4.5131e-9]; randomized δ ∈ {1e-2 … 1e-8}: max abs error vs fp64 ≤ 1e-12 (fp64) / ≤ 1e-7 (fp32).
- Soft-target gradient error vs fp64 on the benchmark workload (δ ~ 1e-3): **7.3e-14** (fp32).
- Temperature: exact identity `g = (q−p)/T` verified to ≤5.6e-17 at T ∈ {1,2,4}; the often-quoted 1/T² is an emergent effective scaling in the near-uniform regime, not the chain factor.

## Dtype & accumulation facts (measured, this backend)

- No hidden promotion: outputs and gradients carry the input dtype end-to-end (tested).
- torch's CPU `sum` over bf16 accumulates in fp32 (torch property; our zero-sum correction behaves accordingly).
- bf16 near the cliff: forward loss is ALSO inaccurate in the standard impl (+91% at m=5.5 measured in P1) — bf16 tests use bf16-computed references.
- fp16: rejected (`NotImplementedError`) — ratified v0 default.

## Performance baseline (P2, honest)

`benchmarks/results/baseline_cpu_fp32_2026-11-11.txt` (CPU fp32, median of 20): hard CE fwd+bwd 3.7–3.8× native; log_softmax fwd 4.6–7.5×; soft-target CE fwd+bwd 7.1–7.5×. The readable reference path is deliberately unoptimized (P4 owns optimization: allocations → reductions → torch.compile → Triton only if measurable).
