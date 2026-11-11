# Agent Report — Mathematical Verification Lead (P3, Agent 1)
Date: 2026-11-11 · Verdict: implementation faithful on all probed domains EXCEPT two routing findings (fixed same day). Full derivations + numeric sessions in the run; highlights below.

## Contract verification (all ops)
- log_softmax: ∂L_k/∂z_j = 1[k==j] − p_j; argmax tie-break changes neither values nor gradients (non-selected tied slot keeps live shifted ≡ 0.0 bitwise); hard-CE tie gradients exact for both orderings (1e-15); dL/db ≡ 0 identically (e^b·s shift-invariant) so amax tie-splitting cannot corrupt gradients.
- cross_entropy: b + log1p(s + expm1(−b)) ≡ log(1+Σ_{j≠t}e^{z_j−z_t}); negative margins safe (b ≥ 0 structurally).
- soft_target: forward/backward/teacher-grad contract verified; teacher FD check max|analytic − FD| = 1.2e-9 fp64.
- Temperature: division outside the Function → autograd supplies exact 1/T; identity g·T = q′−p′ with tempered probs.

## Eq 9 validity domains (measured error magnitudes)
- fp64 all δ ∈ {1e-8…10}: |s − log(q/p)| ≤ 4.3e-16; |g − (q−p)| ≤ 7.6e-17 (fallback included).
- fp32 normal-tiny p (1e-35, d=50): 7.7e-8 relative — faithful.
- p ~ 1e-30 with d ~ 90 (A = inf → LSE fallback): g = correctly-rounded fp32 of truth (8.2e-10 ≪ ulp(1)/2).
- Denormal-p band (fp32 [1.4e-45, 1.18e-38)): degrades in s (up to 1.7% p̂ quantization) but NOT in g (q-projection suppresses: 3.6e-8 / 2.4e-7 relative) — exact-zero p==0 is the honest routing boundary on this platform (no FTZ).
- p̂ exactly 0 → dead routing (see Finding 1/2).

## Findings
1. **HIGH (fixed): advertised exact-zero-at-equality fails on dead rows.** z=[0.3,−0.7,−800] fp32, z_S = z_T (distinct leaves) → g = ±2.1787e-8 ≠ 0 (20/24 scanned configs; ~1.5 ulp of p). Root: q = exp(log_softmax_core(z)) vs p = torch.softmax(z) — two fp evaluations disagree by 1 ulp; the M11 row-level fallback exposes it. FIX APPLIED: shared evaluation p̂ = exp(log_softmax_core(z_T)) in forward AND backward → q == p̂ bitwise at equality → u = q−p̂ ≡ 0 on dead rows too.
2. **MODERATE (documented as inherited limitation): dead-row fallback re-introduces cancellation for alive classes** (fp64 z_T=[0,−800,0], δ=1e-16: g = 2.78e-17 vs first-order 2.5e-17 — 11%; raw q−p̂ subtraction is cancellation-limited at sub-ulp δ). Row-level fallback is still the honest choice (the true interior is unrecoverable from materialized p); documented in known-limitations. Note: the finding's δ is ~ulp(1)/2 — second-order terms are comparable to the first-order reference, so the 11% partially reflects the pathological perturbation.
3. **LOW — NOT INTEGRATED (reviewer misread): "paper Example 2 inputs/outputs inconsistent"** used z_S = z_T + [−1e-7, 1e-7, **−7.0**]; the paper's third entry is 0.0 (our local parse). P1's δ = ±2⁻²³ reconciliation (matching the paper's printed values to 4 digits) stands.
4. **LOW (fixed, docstring): "exact zero-sum correction" is ulp-accurate, not bitwise** (Σg = Σu·(1−Σq), residuals to 2.4e-17 fp64). Wording softened.
5. **INFO: CE rejects a −inf target even on mask-excluded rows** (validation precedes masking) — documented as intended in api-contract.md.

## Verified robust (no action)
Tie handling; teacher-gradient exactness; mask/reduction exactness; denormal-p band; A=inf → LSE routing; dead-row equality scan (24 configs) now exact after the fix.
