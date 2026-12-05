# Agent Report — Independent Numerical Mathematician (resumed run)
Date: 2026-11-11 · Method: derive-from-paper-FIRST (Phase A), then compare docs (Phase B), then run oracles + independent spot-checks (Phase C). Result: **NO MATHEMATICAL DISCREPANCIES** — the corrected docs match independent derivation; all three oracle scripts reproduce their archived logs byte-identically on re-run.

## Phase A — independent derivations (key numbers)
1. Cliff: 1 + e^{-m} == 1.0 iff e^{-m} ≤ 2^{-p} (tie at exactly 2^{-p} rounds-to-even → 1.0) → c_d = p·ln2 = 5.5452 / 16.6355 / 36.7368 (bf16/fp32/fp64) ✓ paper's ≈5.5/16.6/36.7. Smallest INTEGER m with 1 + e^{-m} == 1.0: **6 / 17 / 37**. The power-of-two probe 1 + 2^{-m} == 1.0 first holds at m = **8 / 24 / 53** (= precision p, since 2^{-p} is the exact tie). Both frames agree; 8/24/53 must not be presented as the e^{-m} cliff integers.
2. Example 1: m = 18 − ln2 = 17.3069 > c₃₂ → cliff triggered; e^{-m} = 2e^{-18} = 3.045996e-8. Std fp32: loss 0.0, target grad 0.0, non-target +1.523e-8 (Σ = +3.046e-8 per Eq 4). Fixed: loss 3.046e-8, grads [−3.046e-8, +1.523e-8, +1.523e-8], Σ = 0.
3. Example 2: stored δ = [−2^{-23}, +2^{-23}, 0] EXACTLY (both perturbed entries land in binade [1,2), ulp 2^{-23}; 0.839 ulp below 2.0 / 0.839 ulp above 1.0 → rounds to 2−2^{-23} and 1+2^{-23}; 19.2% larger than the intended ±1e-7 — the fp32 cliff on δ inflates the gradient ~19% vs the unquantized intent). Exact fp64 grad [−4.59550432e-8, +4.14419017e-8, +4.51314178e-9], Σ = 2.2e-16 — matches doc/oracle/paper.
4. Eq 9 identities all hold (Σp·d = 0 by construction; s = log(q/p); u = q−p; Σg = 0; g ≡ 0 at z_S = z_T).
5. Eq 10–11 EXACT form derived: e^{-m*} = ελ|θ_t|/(1−λ|θ_t|(1+ε)), i.e. m* = log(1/ε) − log(λ|θ_t|) + log(1−λ|θ_t|(1+ε)). Paper's m* ≈ log(1/ε) is the λ|θ| ≪ 1, ε ≪ 1 specialization. Direction: m* ABOVE log(1/ε) iff λ|θ_t| < 1/(2+ε) ≈ 0.5; BELOW for λ|θ_t| ∈ (0.5, 1). Docs' hedged status is accurate; observed below-offsets consistent with λ|θ| modestly > 1/2 or idealization error.
6. Hard-CE listing chain rule (b>0) re-derived: s includes the argmax slot's e^0 = 1; dL/dz_t = −s/(s+e^{−b}) = softmax_t − 1; dL/dz_a = 1/(s+e^{−b}) = softmax_a; at b=1, s=1 → [−0.7310585786300049 (z_t), +0.7310585786300049 (z_a)]. The natural slip (e^{−b}/S at slot a, i.e. keeping 1+s+e^{−b} in the denominator) is refuted — confirms the post-audit corrected §3.

## Phase B — discrepancies
NONE. Three nits: (1) wording — docs' "smallest integer m with 1 + 2^{-m} == 1.0 is 8/24/53" is the tie probe, not the e^{-m} cliff integers (6/17/37); add clarifying clause. (2) §6 can be sharpened with the exact correction term + crossover λ|θ| ≈ 1/2. (3) Agent claims the paper's Example-1 listing comment prints std grad [0.0,0.0,0.0] as a typo — ORCHESTRATOR NOTE: our local parse of page 3 shows [0.0, 1.523e-8, 1.523e-8]; this claimed typo is UNCONFIRMED against our copy and was not integrated.

## Phase C — oracles + spot-checks
- verify_core.py: 29/29 PASS, fresh output byte-identical to archived log. verify_erratum_torch.py + verify_ce_grad_torch.py: outputs identical to logs.
- Independent spot-checks (torch 2.15 + numpy, /tmp): cliffs integer boundaries (6/17/37 and 8/24/53 + tie behavior); corrected §3 at b=1,s=1 vs torch autograd of a faithful listing port (matches −s/S and 1/S to the last bit); Example 2 stored δ array-equal to [−2^{-23}, +2^{-23}, 0], exact grad to ~1e-16; bonus: torch fp32 reproduces Example 1 std and fixed values exactly.

## Verdict per claim
Cliffs VERIFIED · Example 1 VERIFIED · Example 2 VERIFIED (incl. δ quantization) · Eq 9 identities VERIFIED (1e-15 level) · Eq 10–11 VERIFIED as scale-only with exact correction term supplied · CE listing EXACT incl. target-not-max · erratum trap correctly banned.

## Uncertainties
Paper pages 7–8 outside the reading brief (Table 1 checked via oracle quotes only); paper-typo claim unconfirmed (see Phase B note); bf16 cliff via torch CPU emulation (hardware FTZ shifts remain RISK-004); std Example-2 low-order digits not independently reproduced in torch (path-dependent quantization).
