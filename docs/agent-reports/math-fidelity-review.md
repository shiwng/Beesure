# Agent Report — Mathematical Fidelity Review (P2-M11)
Date: 2026-11-11 · Verdict: **FAITHFUL WITH NOTES**. Eqs 5–9 implemented op-for-op vs the paper's own JAX listings; measured agreement 1e-15…1e-16 to exact references; all three safety rules hold; numeric confirmations run against the actual package.

## Fidelity highlights
- log_softmax_core, hard CE (incl. b-shift — the paper's own listing), softmax=exp(log_softmax), Eq 9 d/s/u/g: FAITHFUL, op-for-op.
- Teacher gradient −p∘(log_q + L_row): independently derived and confirmed as the true derivative of the shipped forward (1.6e-15 vs reference autograd).
- Safety rules: RISK-001 (log1p only, grep-verified), RISK-012 (guarded), RISK-013 (backward fully under no_grad) — PASS.
- Numeric confirmation vs package: Example 1 exact; Eq 9 identities ≤5.3e-15 (N=4000); student grad bitwise 0 at equality; teacher grad 1.6e-15; fp32 output == exact fp64 of its own inputs ≤1.9e-15.

## Findings (all integrated same day)
1. **MAJOR (fixed): RISK-012 guard breaks the paper's p-underflow fallback.** Teacher p underflowing to exactly 0 (gap ≳103 fp32) + d overflowing expm1 (≳88): materialized-p interior ≠ log Z_S − log Z_T (underflowed mass × e^d can be O(1)); our guarded interior=0 gave silently wrong O(1) grads [−3.7e-44, 0, 0] vs true q−p = [−1, 1, 0] (zero-sum still ≈0 — no signal). FIX: per-row routing — dead rows (any p==0) use u = q−p (the paper's own routing lands there); regression test added.
2. **Minor (fixed): batch-level log1p/LSE selection** switched all rows on one overflowing row → made per-row via torch.where.
3. **Minor (fixed): docstring vs behavior** — soft_target docstring claimed ±inf rejected but −inf passed validate_logits (δ=+inf → accidental NaN-free output). Explicit −inf rejection added to match the contract.
4. Info: paper p.4's printed "exact fp64" first entry (−4.656e-8 per the reviewer's reading; −4.596e-8 in our local parse) — treated as unconfirmed reading, not integrated.
5. Info (docs): paper-inherited Eq 9 limitation — underflowed-teacher-mass classes have no within-formulation repair except row fallback; noted in known-limitations.
6. Nit: backward recomputes log_q/q/p (~2× backward cost) — accepted for the reference implementation; P4 optimization item.

## Deviations & extensions (justified)
Mask support (paper has none) · validation/dtype whitelist · exact teacher gradient (paper redirects only the z_S cotangent) · RISK-012 guard + row routing · s under no_grad (idiom equivalent) · temperature. Hard-CE b-shift, exact-0 slots, log1p everywhere are the paper's OWN listings, not deviations.
