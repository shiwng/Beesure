# Paper Analysis — A Fix for Softmax and Cross-Entropy

**Paper:** Jonathan T. Barron, Dan Gnanapragasam, Michael Tschannen (Google DeepMind),
*A Fix for Softmax and Cross-Entropy*, arXiv:2610.31642v3 [cs.LG], 29 October 2026.
**Local copy:** <https://arxiv.org/abs/2610.31642> (v3 watermark verified on page 1).
**Status:** RESEARCH INPUT — read and analyzed; this document is the section-by-section comprehension record required by the P1 mandate.

## Reading record (honest accounting)

No wall-clock timer was kept in this session; progress is tracked by completed activities, per the P1 mission mandate (project instruction; see PROJECT_STATUS.md for the milestone framework).

| Activity | Status |
|---|---|
| Full document ingested (all 10 pages, text + figures) | DONE |
| Second structured pass against the 13-item reading checklist | DONE |
| Checklist items 1–13 addressed (map below) | 13/13 |
| Independent numerical verification of claims (see `research/verification/`) | 29/29 checks pass |
| Training-run reproduction (Figs 2–7, Table 1) | NOT DONE — deferred to P4 by design (P1 is research, no uncontrolled experiments) |

Checklist map: (1)→§1, (2)→§1.2, (3)→§2, (4)→§2.2, (5)→§3, (6)→§3.2, (7)→§2.3/§3.3, (8)→§4, (9)→§5, (10)→§6, (11)→§7, (12)→§8+refs, (13)→§9 (Erratum).

---

## 1. Abstract & Introduction (paper p.1)

**Claims identified.** Standard softmax / log-softmax / cross-entropy contain two numerical bugs:
1. **Softmax Collapse** — the target logit's gradient rounds to 0.0 once that logit dominates (margin crosses a precision cliff), while non-target gradients stay non-zero → gradients no longer sum to zero.
2. **Softmax Cancellation** — in soft-target distillation, `q − p` computed from two separately-softmaxed probability vectors is non-zero (and wrongly signed) even when student logits equal teacher logits.

**Claimed contributions:** fixed drop-in implementations of log-softmax/softmax/CE; elimination of "slingshot" loss spikes; faster grokking under weight decay; prevention of accuracy collapse without weight decay; stopped student drift in distillation; and the finding that post-memorization logit growth is bounded by an equilibrium between weight decay and Adam's ε (m\* ≈ log(1/ε)).

**Purpose / implication for us:** the library's two core operations map 1:1 to the two bugs — hard-target CE (Collapse) and soft-target CE (Cancellation). Tests must target both mechanisms independently.

## 1.2 Standard formulation (Eq 1, p.1)

`z̃ = z − z_max`; `logsoftmax(z)_k = z̃_k − log Σ_j e^{z̃_j}`; `q = softmax(z)`. Cross-entropy `L(z,p) = −Σ_k p_k logsoftmax(z)_k` with exact gradient **g = q − p**. Max-shifting prevents *overflow* only. Every standard framework (JAX/PyTorch/TF) implements this form.

**Implementation implication:** our fixed ops replace the *internal* reduction structure (exclude max from the LSE, combine with `log1p`/`softplus`), not the API surface.

## 2. Softmax Collapse (paper pp.1–3)

**Mechanism.** When the target logit `z_t = z_max`, shifting sets `z̃_t = 0`, so the denominator is `1 + e^{-m}` where the **logit margin** (Eq 2) is `m = z_t − log Σ_{j≠t} e^{z_j}`. Floating point has fine granularity near 0 but coarse granularity near 1: in fp32, values near 0 reach ~1e-38, but anything below ~6e-8 (half an ulp at 1.0) vanishes when added to 1.0. Once `m > c_d` (the **precision cliff**), `1 + e^{-m}` evaluates to exactly 1.0 → `q_t = 1.0`, loss = 0, target gradient `q_t − 1 = 0`.

**Measured cliffs (paper):** c₁₆ ≈ 5.5 (bf16), c₃₂ ≈ 16.6 (fp32), c₆₄ ≈ 36.7 (fp64). **Independently verified** as `c_d = p·ln2` with p = precision bits (8/24/53 → 5.545 / 16.636 / 36.737). These are rounding-threshold values for the *idealized* formula — real kernels may differ slightly (op fusion, order); we must measure each supported backend (P2).

**The asymmetry (Eq 4).** Non-target gradients `g̃_j = e^{z_j−z_t}/(1+e^{-m})` are computed near 0 *without* adding 1.0 to their numerator, so they stay accurate down to exponent underflow (m ≈ 88 in fp32). Result: `g̃_t = 0`, `g̃_j > 0`, `Σ_k g̃_k = e^{-m}/(1+e^{-m}) > 0` — the zero-sum property (exact in real arithmetic) breaks.

**Fix (Eqs 5–7).** Never add 1 to `e^{-m}`:
- Eq 5: shift only the argmax slot to an exact constant 0; compute `m = −LSE_{j≠i_max} z̃_j`; `logsoftmax(z)_k = z̃_k − softplus(−m)`.
- Eq 6: for hard targets use `t` directly (no argmax): `m = −LSE_{j≠t}(z_j − z_t)`, `L = softplus(−m) = log(1+e^{-m})`.
- Eq 7: because the t-slot is the *constant* 0, `z_t` enters only through the K−1 differences, so autodiff yields `g_j = e^{z_j−z_t−L}` (j≠t) and `g_t = −Σ_{j≠t} g_j = −e^{-m}/(1+e^{-m})` — preserved down to underflow.

**Consequences documented by the paper:** slingshot loss spikes with Adam/AdamW (Thilak 2022; Liu 2026), stalled grokking (Prieto 2025), also affects standalone `softmax` backward (Qiu & Yao 2026). Prior mitigations (surrogate losses, gradient projection, fp64 casting) treat symptoms; this paper fixes the functions.

**Required tests:** cliff-crossing gradient preservation (m sweep through c_d per dtype), zero-sum gradient property, target-gradient ≈ −e^{-m} at high margin.

## 2.3 The JAX listing (p.3) — line-level understanding

`log_softmax`: `argmax` → `take_along_axis` (differentiable w.r.t. the selected element) → `where(is_max, 0.0, z−z_max)` gives an **exact constant 0** at the argmax slot → non-max exponentials summed into `s` → `shifted − log1p(s)`. The `log1p` (not `log(1+s)`) preserves tiny `s`; the constant-0 slot makes the gradient path flow through `z_max` only via the differences. Note `exp(0)=1` is never added into `s`.
`cross_entropy`: uses the **target** `t` (no argmax) and re-shifts by `b = max(shifted) ≥ 0` with `b + log1p(s + expm1(−b))` — algebraically `log(1 + Σ_{j≠t} e^{z_j−z_t})` but overflow-safe when the target is *not* the largest logit. Verified equal to `−logsoftmax(z)_t` incl. the b>0 path (verification check 5).

## 3. Softmax Cancellation (paper pp.3–4)

**Mechanism (Eq 8).** Soft-target CE computes `q = softmax(z_S)` and `p = softmax(z_T)` separately, gradient `q − p`. When `z_S ≈ z_T` the small logit difference δ is destroyed by rounding to probabilities before subtraction; additionally forward `softmax(z_T)` and backward `exp(logsoftmax(z_S))` are different op sequences that don't round identically, so `g̃ ≠ 0` even at `z_S = z_T`.

**Fix (Eq 9).** Pass teacher *logits* directly; compute q−p in log space: center δ under p (`d_k = δ_k − Σ_i p_i δ_i`, so Σp_i d_i = 0), log-ratio `s_k = d_k − log1p(Σ_i p_i expm1(d_i))`, difference `u_k = p_k expm1(s_k)`, with fallback `u = q − p` when `|s_k| ≥ 1` (avoids `0.0 × ∞` if `p_k` rounds to 0 while `expm1` overflows), and final correction `g_k = u_k − q_k Σ_i u_i` to force Σg = 0. `expm1 ≥ x` guarantees the `log1p` argument is non-negative.

**Listing trick (p.4).** `loss + Σ sg(g)·(z_S − sg(z_S))` — forward value unchanged (the difference is 0), backward injects exactly g. This is JAX's custom-VJP-by-stop-gradient idiom; the PyTorch port is `loss + (g.detach() * (z_S − z_S.detach())).sum()`.

**Required tests:** g exactly 0 at z_S = z_T; g matches fp64 reference for near-equal logits; continuous behavior as z_S → z_T; zero-sum.

## 4. Slingshot mechanism (paper pp.4–5)

Narrative: after memorization, margins grow past c_d → target gradients round to 0 while non-target stay positive → batch parameter gradients nearly vanish → Adam's second moment v̂ decays toward 0 while weight decay shrinks θ → weight decay or residual updates push a few examples back below c_d → restored gradients divided by tiny √v̂ → large step → loss spike → v̂ resets → repeat. With the fixed CE, `g_t = −e^{-m}/(1+e^{-m})` never rounds to 0, so m̂ and √v̂ decay smoothly together and spikes disappear.

**Generality caveat (our reading, important):** whether spikes help or hurt depends on norm control — LayerNorm without weight decay (spikes act as accidental LR decay, Thilak/Prieto), weight decay (spikes slow grokking: 94±5% vs 100±0%), neither (single spike destructive: 61%→23%). All evidence is from small grokking tasks (modular arithmetic, 1-layer Transformers / 2-layer MLPs, fp32). The paper itself states extreme margins are "uncommon in standard large-scale training". **Do not generalize to all LLM training.**

## 5. Margin equilibria (paper pp.5–6)

At a stationary point, AdamW moving averages converge (m̂ᵢ = gᵢ, v̂ᵢ = gᵢ²) and setting the update to zero gives Eq 10: `g_i/(|g_i|+ε) + λθ_i = 0` (η, β₁, β₂ cancel — shared by RMSProp/LaProp). Since |g| ∝ e^{-m} post-memorization, the normalized step decays as g/ε once |g| ≪ ε; balancing against λθᵢ requires |g| ≈ ελ|θ|, giving Eq 11: **m\*(ε) ≈ log(1/ε)**.

**Verified consistency:** log(1/ε) = 18.42 / 27.63 / 36.84 vs Table 1 final margins 17.9 / 27.4 / 36.8 (within 0.52; margins sit slightly *below* the prediction — the first-order derivation pins the scale, not the exact offset, see mathematical-foundations.md §6). **This is an approximation, not a guarantee** — it assumes λ|θ| ≪ 1 and the |g| ∝ e^{-m} regime; ε = 0 has no equilibrium (margins grow to gradient underflow); without weight decay nothing balances the step.

## 6. Grokking across precisions and benchmarks (paper pp.6–7)

Setup: 1-layer 4-head width-64 ReLU Transformer, no LayerNorm, a+b mod 31, 50% split, full-batch AdamW, loss precision ∈ {bf16, fp32, fp64}, ε ∈ {1e-8, 1e-12, 1e-16}. Findings: standard CE stalls at c₁₆ in bf16, repeatedly spikes at c₃₂ in fp32, breaks even fp64 at ε=1e-16 (log(1/ε) ≈ 36.8 > c₆₄); fixed CE crosses all cliffs smoothly, ≥98.9% accuracy everywhere (Table 1). Comparisons: "Zero-sum Proj." (Liu 2026) removes spikes but stalls m near 18 and drops below 50% accuracy for ε ≤ 1e-12; "StableMax" (Prieto 2025) replaces exp with a piecewise rational → margins blow to ~1e4 and accuracy lags. Four-task replication at ε=1e-12 (Fig 6). **Reproduction deferred to P4** (needs training runs; not P1 scope).

## 7. Soft-target distillation (paper p.7)

Student 2-layer ReLU MLP initialized *identically to the teacher* (θ_S⁰ = θ_T) on a+b mod 53, T=4, Adam. True gradient is 0 → student should not move. Standard soft-target CE's residual gradient is amplified by Adam's 1/(√v̂+ε): bf16 → student drifts away, accuracy degrades; fp32 → initial KL spike and ~1e-6 KL floor; fp64 → too small to matter. Fixed implementation stays at KL=0, 100% accuracy. **Implication:** the soft-target op must return *exactly* zero gradient at identical logits (verify_core.py check 4d; P2 property P7) — this is the property users actually feel.

## 8. Conclusion & limitations (paper p.8)

Fixed functions are drop-in, log-space (softplus/expm1/log1p), accurate across bf16/fp32/fp64 without internal upcasting, "without meaningful slowdown". The paper honestly scopes itself: extreme margins and near-zero student–teacher gaps are *uncommon in standard large-scale training*; usefulness is for high-confidence predictions and close-teacher distillation. Adopt this framing in our README — no overclaiming.

## 9. Erratum (paper p.9) — mandatory risk item

v3 erratum: an earlier version's Section 2 code produced **NaN gradients when all but one logit was effectively −∞** (causal-attention masking, extreme logits). Cause: writing `softplus(−m)` as `softplus(log s)` with `s = Σ_{j≠i_max} e^{z̃_j}` — forward values agree (both 0 at s=0), but autodiff differentiates through `log 0` (d/ds softplus(log s) = (s/(1+s))·(1/s) = 0·∞ = NaN). The shipped listing uses `log1p(s)` (d/ds = 1/(1+s) = 1 at s=0 — safe). Identified by Maaz (2026). Full mechanism analysis + regression-test requirements: `docs/numerical-failure-analysis.md` §4. Verified empirically: manual chain-rule demonstration (`verify_core.py` check 6) and **real torch autodiff** (`verify_erratum_torch.py`: `log1p(s)` path → finite grads [0,0,0]; `softplus(log s)` path → NaN [nan,nan,nan] on the identical forward value 0.0).

## Reference quick-map

| Cite | Role for us |
|---|---|
| Blanchard, Higham & Higham 2021 (IMA J. Numer. Anal. 41(4), doi:10.1093/imanum/draa038) | Origin of the exclude-max-from-LSE + log1p technique the fix builds on |
| Higham 2002 | Max-shift background (Accuracy and Stability of Numerical Algorithms) |
| Prieto et al. 2025 (ICLR; arXiv:2501.04697) | Identified Softmax Collapse; StableMax = from-scratch alternative activation (not a drop-in fix; underperforms standard CE on ImageNet-1k) |
| Thilak et al. 2022 (Apple; arXiv:2206.04817; TMLR 2024 version) | Slingshot mechanism discovery |
| Liu et al. 2026 (NeurIPS 2026; arXiv:2605.06152) | Low-precision → slingshot via "Numerical Feature Inflation"; zero-sum projection alternative |
| Maaz 2026 (arXiv:2610.36427 + repo softmax-fix) | Found the pre-erratum NaN via property-based testing; established the log1p variant; 4th implementation (torch+JAX, both bugs) |
| Kingma & Ba 2015 / Loshchilov & Hutter 2019 | Adam/AdamW — the optimizers whose ε interacts with cliffs |
| Varma et al. 2023 / Nanda et al. 2023 / Power et al. 2022 / Doshi et al. 2024 | Grokking benchmarks used in the paper's experiments |
| 2026 citing papers (2610.38277, 2611.03344) | Extend the loss-spikes/precision line; no rebuttals found |
