# Testing Strategy — RobustSoftmax

Tests are designed **before** implementation (mission §9). v0 test suite = the contract in `edge-case-matrix.md` made executable. Principle: fp64 references and hand-derived analytics are the oracles; fp64 is *not* treated as infallible at extremes (case 17) — where fp64 itself underflows, expected values are stated analytically.

## 0. Tolerance & oracle policy (binding — added at P1 review)

**Numeric tolerances (quantified; replaces every "within dtype tolerance" phrase):**

| Comparison | Bound |
|---|---|
| fp64 vs analytic closed form | rtol 1e-12 |
| fp32 vs fp64 oracle | rtol 1e-6, atol 1e-7 |
| bf16 | compared against **bf16-computed references** (no blanket rtol; per-case bounds from measured behavior — matrix Notes (a)) |
| Property P1 (Σp=1), P5 (zero-sum) | \|value\| ≤ **8·ulp(dtype)·max(relevant scale)** |
| \|s\|=1 fallback continuity (P8) | straddle ε = 2⁻¹⁰; \|g(1−ε) − g(1+ε)\| ≤ max(ulp-scale, \|q−p\| slope bound) |

**fp64-oracle policy past the fp64 cliff (m ≳ 36.7):** the oracle is (i) the fixed formulation evaluated in fp64 within its valid range, (ii) analytic closed forms (`g_t ≈ −e^{−m}`, exactly-zero sums, loss = log1p(e^{−m})) beyond, (iii) the naive torch composite is used **only** as a bug-reproduction contrast, never as an oracle. Test fixtures in `tests/numerical/` are self-contained (expected values embedded in the fixture file).

## 1. Test layout

| Dir | Contents | Runner |
|---|---|---|
| `tests/unit/` | API contract: signatures, dtypes preserved, error raising (matrix rows 7, 8, 12, 13, 22, 25–28), reduction semantics, mask semantics | pytest |
| `tests/numerical/` | Cliffs (row 4), cancellation (18–20), underflow bounds (17), fp64-reference agreement (1, 5, 19), Example-1/Example-2 paper reproductions | pytest |
| `tests/property/` | Hypothesis-driven invariants below | pytest + hypothesis |
| `tests/edge_cases/` | RISK-001 erratum regression, where-NaN guard (RISK-002), degenerate rows (10), ties (6), K=1 (7) | pytest |

Hypothesis is the one extra dev dependency; if unavailable on a target Python, a seeded-random equivalent ships in `tests/property/_fuzz.py` (ponytail: same strategies, no shrinking — noted upgrade path).

## 2. Property invariants (parameterized over dtype ∈ {bf16, fp32, fp64}, shapes, masks)

P1. `Σ p = 1` over valid positions within k·ulp of dtype.
P2. `p ≥ 0`; `log p ≤ 0`; `log_softmax` consistent with `softmax` where representable.
P3. Shift invariance: `log_softmax(z + c) == log_softmax(z)` (fp-exact for the fixed impl? no — near-exact; assert within tolerance and document that the fixed impl is *more* shift-stable than standard).
P4. Hard-target loss equals fp64 reference within dtype tolerance (random + adversarial logits).
P5. **Zero-sum gradient** for hard-target CE (|Σg| ≤ k·ulp·max|g|).
P6. Target gradient does not collapse: at m > c_d, |g_t| ≥ 0.5·e^{-m} (loose bound absorbing fp error).
P7. **Soft-target: g exactly 0 when z_S == z_T** (all dtypes).
P8. Soft-target continuity: |g(δ)| → 0 smoothly; matches fp64 reference for δ ∈ {1e-8 … 1e-1} scales **and** the extreme-δ fixture set (±50, ±100 — row 31, guarded form).
P9. Masked entries: zero probability, zero gradient, no influence on valid outputs (compare vs manually-sliced reference).
P10. No NaN/Inf for any valid input (fuzz: finite values, ±large, masked −inf patterns).
P11. Reduction scaling: mean = sum / n_contributing; none preserves shape.
P12. Determinism: repeated calls identical.
P13. Custom backward equals independently derived gradient (Eq 7 closed forms; Eq 9 identities) — mission invariant 4.
P14. Erratum fuzz: random masked −inf patterns never produce NaN grads (RISK-001).
P15. **torch.compile parity** (RISK-010): every fixed op compiled (default mode + `fullgraph=True` where possible) matches eager within dtype tolerance on adversarial fixtures — guards against Inductor reassociation silently undoing the fix (reported for torch 2.11 CPU).
P16. Overflow robustness (RISK-011): backward with upstream gradient magnitudes up to fp32 max on adversarial logits — no inf/NaN beyond what the mathematically exact result implies.

## 3. Adversarial fixture set (deterministic, versioned in-repo)

- Paper Example 1: z=[9,−9,−9], t=0, fp32 — exact expected values from the paper (verified in P1).
- Paper Example 2: z_T=[2,1,0], δ=±2⁻²³ — exact fp64 reference (4.5955e-8 family).
- Cliff sweep: m ∈ {c_d−1, c_d, c_d+1, 20, 40} × {bf16, fp32, fp64}.
- Masked −inf patterns: [0,−inf,−inf]; [−inf,0,−inf]; alternating; all-but-one; (all-−inf must raise).
- Ties: [3,3,1], [1,3,3,3], all-equal.
- |s| = 1 fallback boundary: δ magnitudes straddling the branch point (continuity assert).
- **Extreme δ: ±50, ±100 (fp32)** — interior-term `0·∞` territory upstream of s (matrix row 31); guarded-form test, finite loss+grad vs fp64 reference.
- **Extreme-δ NaN regression (row 31/RISK-012, measured)**: z_T=[0,−0.1,−120,−120], q=[.25,.25,.30,.20] — UNGUARDED Eq 9 asserted to produce NaN grads (repro, red if guard removed); GUARDED → finite == fp64 ref [−0.5238, −0.4737, −1, −1]. Plus **RISK-013 regression**: any p=0 slot with q>0 → library gradient finite even though a live `s = log(q)−log(p)` implementation NaNs (asserts the no_grad/custom-VJP derivation of s).
- **Non-finite input contract (row 2 contrast, measured)**: [0,+inf,0] / [0,nan,0] → ValueError; documented torch contrast: silent all-NaN fwd+grad.
- **Underflow limit (measured)**: fixed-style L = log1p(s): fp32 m ∈ {100, 103} → L ≈ s (denormal-safe), m ∈ {104, 200} → exactly 0 loss+grad; fp64 nonzero ≤ 745, 0 at 746; per-backend margins pinned in T2.6.
- **Temperature identity (row 21, measured)**: fp64 grad == (p−q)/T ≤ 1e-15 at T ∈ {1,2,4}; effective |g|₁ ratio ≈ 1/T² with ~10% tol in the near-uniform regime.
- **Invalid-target contract (row 25 contrast, measured)**: target −1 and target K → ValueError; torch contrast: CPU `IndexError: Target … is out of bounds.`
- **bf16 Eq 9 accuracy (measured)**: δ = ±0.5 and ±20 → finite, Σu within 8·ulp, max err vs fp64 ≤ 2e-3 (measured 1.4e-3 / 6.2e-4).
- K=1; K=2; large-K (vocabulary-scale 100k classes, fp32, smoke + zero-sum).
- Finite differences: only in well-conditioned regimes (moderate logits, fp64) — never relied on below numerical resolution (mission §9 rule).

## 4. Success criteria / CI gates (P3)

- Full suite green on CPU (fp64/fp32/bf16) before any optimization lands.
- Coverage target: every edge-case-matrix row maps to ≥1 test (traceability column in P3 review).
- Every bug fix adds a failing-test-first regression (starts red, then green).
- Failing Hypothesis cases: minimized example + seed saved into `tests/edge_cases/repros/`.
