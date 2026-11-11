# Mathematical Foundations — RobustSoftmax

Derivations below are **independently re-derived** (not copied) from arXiv:2610.31642v3 and verified numerically by `research/verification/verify_core.py` (**29/29 checks pass**, log: `research/verification/verify_core_output.txt`, 2026-11-10) plus the torch autodiff scripts of §8. Notation and glossary (binding for all docs in this repository):

- `z ∈ R^K` logits, `t` target index, `K` class count, `δ = z_S − z_T` student–teacher logit difference.
- **`p` has two local meanings, following the paper:** in §1–2 (and the cliff formula `u = 2^{-p}`) it is *precision bits* (bf16 8, fp32 24, fp64 53); in §4 and anywhere `p_k`/`Σ p_i` appears it is the **teacher probability vector** (softmax of teacher logits). Context disambiguates; we keep the paper's symbols for traceability.
- `m` = logit margin (Eq 2 below); `m̂`, `v̂` = Adam/AdamW's bias-corrected first/second-moment moving averages (defined where used, §6).
- **ulp** = unit in the last place — spacing between adjacent floats at a given magnitude ("half an ulp at 1.0" = the largest x that vanishes when added to 1.0 is ≈ ulp(1)/2).
- **LSE** = log-sum-exp: `LSE(x) = log Σ_i e^{x_i}`; `LSE_{j≠t}` means the sum restricted to j ≠ t.
- **Cliff subscripts** `c₁₆ / c₃₂ / c₆₄`: subscript = dtype *width* in bits (bf16/fp32/fp64), **not** precision bits `p`.
- **FTZ** = flush-to-zero (hardware denormal handling that underflows sooner than IEEE denormals).
- `sg(·)` = JAX `stop_gradient` (identity forward, constant backward).

## 1. The precision cliff (why max-shift is not enough)

After max-shifting with `z_t = z_max`, the softmax denominator is `1 + e^{-m}` with margin `m = z_t − LSE_{j≠t}(z_j)` (Eq 2). The addition `1.0 + e^{-m}` rounds back to 1.0 exactly when `e^{-m} ≤ u` (round-to-nearest-even: anything below half an ulp at 1.0 is lost; at exactly `e^{-m} = u` the exact sum sits halfway between adjacent floats and ties-to-even rounds it back to 1.0). Hence the cliff:

```
c_d = −ln(u) = p·ln2     →  c₁₆ = 8·ln2  = 5.545   (paper: ≈5.5)
                             c₃₂ = 24·ln2 = 16.636  (paper: ≈16.6)
                             c₆₄ = 53·ln2 = 36.737  (paper: ≈36.7)
```

Verified numerically: smallest integer m with `1 + 2^{-m} == 1.0` is 8 / 24 / 53 for bf16(emulated)/fp32/fp64 — **this is the power-of-two tie probe, and the integers equal the precision p because 2^{-p} is the exact tie**; for the actual `e^{-m}` addition the smallest integer cliffs are 6 / 17 / 37 (independent derivation, docs/agent-reports/math-verification.md). Both frames agree with c_d = p·ln2. These are thresholds of the *idealized* formula; a real kernel's cliff can shift slightly with op order/fusion — each supported backend must be measured (P2 task T2.6).

Key asymmetry: non-target gradients `g_j = e^{z_j−z_t}/(1+e^{-m})` are formed *near 0* (no `1 +` in the numerator) and stay accurate down to exponent underflow (fp32: min normal `2^{-126}` → m ≈ 87.3; denormal limit `2^{-149}` → m ≈ 103.3 — the paper's "m ≈ 88"). Only the target entry collapses.

## 2. Standard vs fixed target gradient (Eqs 3, 4, 7)

Real arithmetic: `g_t = q_t − 1 = −e^{-m}/(1+e^{-m})` and `g_j = e^{z_j−z_t}/(1+e^{-m})`, sum zero. In floating point past the cliff, standard implementations compute `q_t = 1/(1+e^{-m}) = 1/1.0 = 1.0` → `g̃_t = 0` while `g̃_j > 0`:

```
Σ_k g̃_k = −g̃_t = e^{-m}/(1+e^{-m}) > 0    (Eq 4 — zero-sum property broken)
```

The fixed expression `−e^{-m}/(1+e^{-m})` keeps `e^{-m}` in the numerator: even when the denominator rounds to 1.0, the division preserves `g_t ≈ −e^{-m}` down to exponent underflow. **Verified** (Example 1): z = [9,−9,−9], t=0, fp32 → std grads [0, 1.523e-8, 1.523e-8] (sum +3.046e-8), fixed grads [−3.046e-8, 1.523e-8, 1.523e-8] (sum 0). Note m = 18 − ln2 = 17.307 > c₃₂ = 16.6 here, which is why the example triggers.

**Why the constant-0 slot works (Eq 5/7).** Replacing the t-slot with the constant `0.0` (instead of the expression `z_t − z_t`) means `z_t` appears in `L` *only* through the K−1 differences `z_j − z_t`, so autodiff is forced to produce `g_t` as the negated sum of non-target gradients — the zero-sum property becomes structural, not hoped-for. Same for `i_max` in `log_softmax` (the gradient of the max slot then flows through `z_max`, which is correct — see §5 tied maxima).

## 3. Hard-target CE listing is exact, including target-not-the-max

The listing computes `L = b + log1p(s + expm1(−b))` with `b = max(0, max_{j≠t}(z_j − z_t))`, `s = Σ_{j≠t} e^{z_j−z_t−b}`. Identity: `b + log1p(s + e^{−b} − 1) = log(e^b·s + 1) = log(1 + Σ_{j≠t} e^{z_j−z_t}) = log(1+e^{−m})`. The `b`-shift bounds every exponential by 1 (no overflow when the target is small), and `expm1(−b)` subtracts the spurious `e^{b}` the shift introduced.

**Chain rule (b > 0 path, hand-derived and autodiff-verified).** Write `s_b = Σ_{j≠t} e^{z_j−z_a}` (the code's masked sum — note it *includes* the `e^{z_a−z_a} = 1` term at the argmax slot) and `e^{−b} = e^{z_t−z_a}`, so `Z = e^{z_a}(s_b + e^{−b})` and `L = b + log(s_b + e^{−b})` (the `1` inside `log1p` is consumed by `expm1(−b) = e^{−b} − 1`; an earlier draft of this section wrongly kept `1 + s_b + e^{−b}` in the denominator — caught and corrected by the P1 audit).
- Target: `shifted_j − b = z_j − z_a` is *independent of z_t*, so `ds_b/dz_t = 0`; `db/dz_t = −1`. Then `dL/dz_t = −1 + e^{−b}/(s_b + e^{−b}) = −s_b/(s_b + e^{−b}) = softmax_t − 1` ✓
- `j ≠ t,a`: `dL/dz_j = e^{z_j−z_a}/(s_b + e^{−b}) = softmax_j` ✓
- `j = a`: `db/dz_a = 1`; the j=a term of `s_b` is identically `exp(shifted_a − b) ≡ exp(0)` with `d(shifted_a − b)/dz_a = 1 − 1 = 0`, so `ds_b/dz_a = −(s_b − 1)`; `dL/dz_a = 1 + (−(s_b−1) − e^{−b})/(s_b + e^{−b}) = 1/(s_b + e^{−b}) = e^{z_a}/Z = softmax_a` ✓

**Autodiff verification (`verify_ce_grad_torch.py`, real torch graphs):** the listing's gradient matches the closed form `q − p` to 4.4e-16 over 500 random draws (439 with target-not-the-max); the fixed CE gradient sums to **exactly 0.0** at m ≈ 29.3 fp32 where torch's built-in sums to e^{−m} = 1.87e-13; forward-value equality incl. b > 0 remains checks 5a/5b of `verify_core.py`.

## 4. Soft-target cancellation fix (Eq 9) — derivation

Goal: gradient `g = q − p` computed without forming nearly-equal probabilities. With `δ = z_S − z_T` and `q_k/p_k = e^{δ_k}·Z_T/Z_S`:

1. **Centering:** `d = δ − Σ_i p_i δ_i` makes `Σ_i p_i d_i = 0` identically (both terms equal Σpδ). This is what makes the next step's `log1p` argument non-negative, since `expm1(x) ≥ x`.
2. **Log-ratio:** `log(Z_S/Z_T) = log Σ_i p_i e^{δ_i} = Σpδ + log Σ_i p_i e^{d_i}` and `Σ_i p_i e^{d_i} = 1 + Σ_i p_i expm1(d_i)` (uses Σp = 1), so
   `s_k = log(q_k/p_k) = d_k − log1p(Σ_i p_i expm1(d_i))`.
3. **Difference:** `q_k − p_k = p_k(e^{s_k} − 1) = p_k·expm1(s_k) = u_k`. No `1 +` is ever added to a tiny quantity and no nearly-equal probabilities are subtracted.
4. **Fallback** `u = q − p` when `|s_k| ≥ 1`: if `p_k` rounds to 0.0 while `expm1(s_k)` overflows, the product is `0·∞ = NaN`. For `|s| ≥ 1` the probabilities are well-separated, so direct subtraction loses nothing.
5. **Zero-sum correction:** `g = u − q·Σ_i u_i` gives `Σ_k g_k = Σu(1 − Σq) ≈ 0` exactly in practice (Σu is already ~machine-epsilon-sized; the correction removes the residual). Verified: max |Σg| = 1.11e-16 over 1000 fp64 draws.

**Verified identities** (1000 random draws, fp64, K=8): `s = log(q/p)` (max err 3.7e-15), `u = q−p` (5.4e-16), Σg = 0 (1.1e-16), and **g is exactly 0 when z_S = z_T** (all paths evaluate through `expm1(0) = 0` / `log1p(0) = 0`).

**Paper Example 2 reproduced** (fp32): z_T = [2,1,0], z_S = z_T + [−1e-7, 1e-7, 0]. Subtlety we derived and confirmed: the perturbation **quantizes on storage** — `2.0 − 1e-7` rounds to `2 − 2^{-23}` (spacing just below 2 is `2^{-23}`) and `1.0 + 1e-7` rounds to `1 + 2^{-23}`, so the actual δ = [−1.1921e-7, +1.1921e-7, 0]. From that δ, the exact gradient is [−4.5955e-8, 4.1442e-8, 4.5131e-9] — matching the paper's printed fp64 reference [−4.596e-8, 4.144e-8, 4.513e-9]. Our fp32 port of Eq 9 matches the fp64 reference to 1.1e-7 relative; the standard `softmax(z_S) − softmax(z_T)` in fp32 gives [−5.96e-8, 2.98e-8, 0.0] — quantized to the ulp grid, 100% relative error on an entry, Σ = −2.98e-8 ≠ 0. (The paper's printed *standard* values [−5.960e-8, 1.452e-8, −1.123e-9] differ from ours in the last digits — JAX vs numpy rounding paths — but exhibit the same failure: far from exact, not zero-sum. This is a *path-dependent quantization* effect, itself evidence of the bug.)

## 5. Tied maxima and the argmax slot

If two logits tie at the max, `argmax` selects one; the other has `z̃_j = 0` but is *not* the masked slot, so `e^0 = 1` correctly enters `s`. Gradient check (hand-derived + worth a dedicated test): the unmasked tied logit `j` does not influence `z_max` (take_along_axis differentiates only w.r.t. the selected element), and `d(−log1p(s))/dz_j = −1/(1+s) = −softmax_j` — which equals the true derivative `−e^{z_j}/Σe` at the tie. Correct, and **pinned by a test** (`verify_erratum_torch.py`: the fixed implementation's gradients match torch's own `log_softmax` reference at three tie configurations, agreement ≤1e-14) because argmax ties are a classic silent-wrong-gradient source.

## 6. Margin equilibrium (Eqs 10–11) — derivation and status

AdamW update: `θ ← θ − η(m̂/(√v̂+ε) + λθ)`. At a stationary point with converged moments (`m̂_i = g_i`, `√v̂_i = |g_i|`), zero update requires `g_i/(|g_i|+ε) + λθ_i = 0` (Eq 10) — η, β₁, β₂ cancel (same stationary point for RMSProp/LaProp). Post-memorization `|g| ∝ e^{−m}`; the normalized step has magnitude ≈1 while |g| ≫ ε and decays as g/ε once |g| ≪ ε. Balancing against weight decay needs `|g| ≈ ελ|θ|`, i.e. `e^{−m} ≈ ελ|θ|`, giving `m*(ε) ≈ log(1/ε)` (Eq 11).

**Status: verified as consistent in scale, not a guarantee.** Independent re-derivation (docs/agent-reports/math-verification.md) supplies the exact stationary-point form: `e^{−m*} = ελ|θ_t|/(1 − λ|θ_t|(1+ε))`, i.e. `m* = log(1/ε) − log(λ|θ_t|) + log(1 − λ|θ_t|(1+ε))`; the paper's `m* ≈ log(1/ε)` is the λ|θ| ≪ 1, ε ≪ 1 specialization. **Direction: the correction pushes m* above log(1/ε) iff λ|θ_t| < ≈ 1/2, and below for λ|θ_t| ∈ (0.5, 1)** — so Table 1's margins (17.9 / 27.4 / 36.8) sitting 0.04–0.52 below log(1/ε) (18.42 / 27.63 / 36.84) are consistent with λ|θ| modestly above 1/2 or with the |g| ∝ e^{−m} idealization error. The derivation pins the scale of the plateau, not its exact value (audit finding #3 — docs/agent-reports/auditor-review.md). Edge cases from the derivation: ε = 0 → no equilibrium (margins grow to gradient underflow, m ≈ 81–87 in fp32); λ = 0 → nothing balances the step; both match the paper's Fig 4. Full training reproduction = P4 (needs runs; not attempted in P1).

## 7. Numerical toolbox requirements

| Function | Role | Stability requirement |
|---|---|---|
| `log1p(x)` | `log(1+e^{-m})` without losing tiny e^{-m}; erratum-safe derivative (1 at s=0) | finite derivative at x=0 |
| `expm1(x)` | `e^x − 1` for centered differences; `≥ x` guarantees non-negative log1p input | exact 0 at x=0 |
| `softplus(−m)` | `log(1+e^{-m})` for m ≥ 0 = `log1p(exp(−m))`; never `softplus(log s)` (erratum) | forward ≈ 0, backward finite as m→∞ (underflow at exp's limit is inherent) |
| `logaddexp`-style LSE excluding max | margin computation | never includes the `e^0 = 1` slot |
| take_along_axis gather | differentiable max/target extraction | gradient flows to selected element only |

**Do NOT use:** `log(1+x)` (loses x < half-ulp), `exp(x)−1` (cancels near x=0), `softplus(log s)` (NaN gradients at s=0 — the erratum), `1/(1+e^{-m})` (collapse).

## 8. Verification summary

29/29 checks pass (`verify_core.py`), plus `verify_erratum_torch.py` (real-autodiff erratum repro: log1p path → finite grads [0,0,0], `softplus(log s)` path → NaN; tied maxima, K=1, all-(−inf) probes), `verify_ce_grad_torch.py` (hard-CE autodiff gradients exact to 4.4e-16 incl. target-not-max; structural zero-sum at m≈29.3 fp32; Eq 9 |s|≥1 fallback exercised at δ=±50 matching fp64; g ≡ 0 at z_S = z_T fp32; bf16 smoke), and `verify_edge_cases_torch.py` (8/8: guarded-vs-unguarded Eq 9 at extreme δ — unguarded NaNs, guarded matches fp64; zero-weight-excluded interior LSE required; torch ±inf/NaN silent-NaN baseline; underflow margins; temperature identity; batched zero-sum; K=2). Logs archived alongside the scripts. An independent P1 audit (nov 11) verified all quoted numbers against the logs and corrected one algebra slip in §3 (since fixed). An independent mathematical re-derivation from the paper alone (docs/agent-reports/math-verification.md) then found **no remaining discrepancies**, re-produced all three oracle logs byte-identically, and refined §1 (integer-cliff frames) and §6 (exact correction term). **Not verified in P1:** training-dynamics claims (Figs 2–7, Table 1 accuracies) — P4; batched/reduction-shape semantics and full bf16 gradient characterization — P2/P3 test suite per testing-strategy.md.
