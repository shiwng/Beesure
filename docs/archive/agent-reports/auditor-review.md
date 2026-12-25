# Agent Report — Independent Auditor (R9)
Date: 2026-11-11 · Verdict: **ISSUES FOUND** (core quantitative claims all verified correct and consistent with archived logs; process/derivation issues below). All findings integrated same day.

## Findings (status after integration)
1. **HIGH — mathematical-foundations §3 chain rule algebra wrong** (denominator kept `1+s+e^{−b}` though `log1p`'s 1 is consumed by `expm1(−b)`; checked step was false even though conclusion true; auditor verified numerically: doc expr 0.8446 vs true 0.7311 at b=1,s=1). FIXED: §3 rewritten with s_b including the j=a e^0=1 term, ds_b/dz_a = −(s_b−1), denominator (s_b + e^{−b}); now backed by real autodiff (verify_ce_grad_torch.py: 4.4e-16 over 500 draws, 439 target-not-max).
2. LOW — §1 cliff parenthetical backwards ("at e^{-m}=u the sum is representable" — actually ties-to-even rounds it to 1.0). FIXED.
3. LOW — §6 equilibrium gloss: neglected λ|θ| factor pushes m* ABOVE log(1/ε) under its own assumption, so observed below-prediction offsets aren't explained by it. FIXED (scale-not-exact-value framing in both docs).
4. MED — PROJECT-STATUS.md self-contradiction on torch (env section stale vs R3/R4). FIXED (env line, date, blockers, multi-agent table).
5. LOW — stale status lines (RISK-001/002 "pending autodiff", §5 "must be pinned") predated the Nov-11 torch scripts. FIXED.
6. LOW — failure-analysis §2 std-grad values numpy-port-specific (torch gives different low-order digits). FIXED with path-dependence caveat.
7. LOW — RISK-005 garbled sentence. FIXED.
8. LOW — paper-analysis §9 pointed at manual chain-rule check as "empirical"; now points at real-autodiff script. FIXED.
9. README honesty: SOUND.

## Blind spots in P1 verification scripts (closed where feasible)
- Hard-CE gradients never autodiff-tested (b>0 path!) → CLOSED: verify_ce_grad_torch.py check 1 (4.4e-16, 500 draws incl. 439 target-not-max).
- Structural zero-sum never shown by real autodiff on CE path → CLOSED: check 2 (fixed Σg = exactly 0.0 at m≈29.3 fp32 vs std e^{−m}).
- Eq 9 |s|≥1 fallback never exercised → CLOSED: check 3 (δ=±50, fallback fires, matches fp64 exactly).
- fixed_soft_ce(z,z) exact-zero untested in fp32 port → CLOSED: check 4.
- bf16 gradients/Eq-9-bf16 untested → PARTIALLY closed: check 5 smoke (finite); full bf16 characterization deferred to P2/P3 (documented).
- Batched shapes/reductions/target-below-max loss-only/soft-CE loss value: remain P2/P3 suite scope (testing-strategy.md already plans them).
