# Numerical Failure Analysis — RobustSoftmax

Companion to `mathematical-foundations.md` (derivations) and `edge-case-matrix.md` (API behavior). This document catalogs *how each failure works*, its observable symptoms, and the risk register. Evidence: our own numpy ports (`research/verification/verify_core.py`, 29/29 pass) unless marked otherwise.

## 1. Softmax Collapse (hard targets)

**Trigger:** target logit dominates; margin `m = z_t − LSE_{j≠t}(z_j)` exceeds the dtype cliff `c_d ≈ p·ln2` (5.5 bf16 / 16.6 fp32 / 36.7 fp64).
**Mechanism:** denominator `1 + e^{-m}` rounds to exactly 1.0 (the `e^{-m}` term is below half an ulp at 1.0) → `q_t = 1.0`, loss = 0, standard target gradient `q_t − 1 = 0.0`. Non-target gradients are formed near 0 and survive → `Σ_k g̃_k = e^{-m}/(1+e^{-m}) > 0`.
**Symptoms:** loss prints exactly 0.0 for high-confidence examples; gradients stop summing to zero; with Adam/AdamW the per-parameter normalization amplifies the asymmetry → "slingshot" loss spikes (Thilak 2022; Liu 2026), stalled grokking (Prieto 2025).
**Verified reproduction (fp32, z=[9,−9,−9], t=0):** std log_softmax target = 0.0, loss −0.0, grads [0, 1.523e-8, 1.523e-8], Σ = +3.046e-8. Fixed: loss 3.046e-8, grads [−3.046e-8, 1.523e-8, 1.523e-8], Σ = 0.
**Fix:** exclude the max slot from the LSE (`s = Σ_{j≠i_max} e^{z̃_j}`), combine with `log1p(s)`; for CE use the target slot as the exact-0 constant and the `b`-shifted form `b + log1p(s + expm1(−b))`.
**Residual limitation (honest):** below exponent underflow even the fixed gradient underflows to 0 — that is a float-format limit, not a bug. Measured on Apple ARM CPU torch 2.15: denormals survive to m = 103 and the loss/gradient are **exactly 0 from m = 104** (fp32), m = 746 (fp64). The often-quoted m ≈ 87 is the min-NORMAL/flush-to-zero threshold — on FTZ backends the cutoff lands there instead; the boundary is backend-dependent (RISK-004) and pinned per backend in P2 (T2.6).

## 2. Softmax Cancellation (soft targets / distillation)

**Trigger:** student logits near teacher logits (`δ = z_S − z_T` small), soft-target CE built as `q = softmax(z_S)`, `p = softmax(z_T)`, `g̃ = q − p`.
**Mechanism:** δ is destroyed when logits are rounded to probabilities (probability ulp near 0.66 is ~6e-8 in fp32 — larger than δ itself); additionally forward `softmax(z_T)` and backward `exp(logsoftmax(z_S))` are different op sequences that don't round identically → `g̃ ≠ 0` even at `z_S = z_T`.
**Symptoms:** non-zero residual gradient at equality; Adam's `1/(√v̂+ε)` amplifies it → student drifts off the teacher (bf16: accuracy degrades; fp32: KL spike + ~1e-6 floor; paper §7).
**Verified reproduction (fp32, z_T=[2,1,0], δ_stored=[−2⁻²³, +2⁻²³, 0]):** std grads (numpy port) [−5.96e-8, 2.98e-8, 0.0] (Σ=−2.98e-8; up to 100% relative error); Eq 9 port matches the fp64 exact gradient [−4.5955e-8, 4.1442e-8, 4.5131e-9] to 1.1e-7 relative, Σ = 2.2e-15; exactly 0 at identical logits (autodiff-verified in `verify_ce_grad_torch.py` check 4). The *standard* implementation's exact low-order digits are path-dependent quantization — torch's autograd gives [−5.96e-8, +4.47e-8, +7.45e-9], Σ = −7.45e-9 (torch 2.15 probes — framework research report: docs/agent-reports/framework-researcher.md, summarized in implementation-research.md §2–6); the failure modes (far from exact, non-zero-sum) are identical across frameworks.
**Fix:** Eq 9 — center δ under p, log-ratio via `log1p`/`expm1`, `|s| ≥ 1` fallback to `q − p` (avoids `0·∞`), `g = u − q·Σu` zero-sum correction, custom-gradient injection (forward loss untouched).
**API consequence:** the soft-target op **must accept teacher logits**, not probabilities — `p` alone cannot recover δ. If a user has only `p`, the fix is not fully applicable (documented limitation; log-space path from p degrades at small p).

## 3. Slingshot interaction (optimizer-level, context)

Not a bug we fix in the loss API, but the reason the fix matters: collapsed target gradients → batch gradients nearly vanish above the cliff → Adam second moment `v̂` decays while weight decay shrinks θ → examples fall back below the cliff → restored gradients hit a tiny `√v̂` denominator → step explodes → loss spike → repeat. Fixed CE keeps `g_t ≈ −e^{-m}` (smooth), so `m̂` and `√v̂` decay together. Evidence is grokking-scale training runs — **not reproduced in P1**; claims inherited from the paper are labeled as such. We do not claim our library removes slingshots in arbitrary training; we claim the *gradient mechanism* the spikes exploit is eliminated.

## 4. RISK REGISTER (authoritative: RISK-001–012 live here; 008–012 also mirrored in risks-and-limitations.md. Review findings cited below: architect-review.md and auditor-review.md under docs/agent-reports/.)

### RISK-001 (MANDATORY, from paper erratum): NaN gradients via `softplus(log s)` at `s = 0`
- **Mechanism (verified, check 6):** with `s = Σ_{j≠i_max} e^{z̃_j}`, forward `log1p(0) = softplus(log 0) = 0` agree, but backward differs: `d/ds log1p(s) = 1/(1+s) = 1` at s=0, while `d/ds softplus(log s) = [e^{log s}/(1+e^{log s})]·(1/s) = 0 · ∞ = NaN`. Any autodiff framework propagates this NaN into parameter gradients. Trigger inputs: `z = [0, −inf, −inf]` (causal-attention masking), or any case where all non-max exponentials underflow to exactly 0.
- **Rule:** the library must express `softplus(−m)` **only** as `log1p(s)` — never `softplus(log s)`, never `log(s)`. This "harmless algebraic simplification" is the exact trap the paper's erratum describes.
- **Regression test (required, P2):** `test_no_nan_grad_masked_inf_logits` — z = [0, −inf, −inf]: forward finite (0), backward finite (all-zero gradient), in fp32/fp64. Property variant: randomized masked −inf patterns never produce NaN/Inf in loss or grad.
- **Status:** verified with **real torch autodiff** (`verify_erratum_torch.py`, 2026-11-11): on z = [0, −inf, −inf], forward values agree (0.0), `log1p(s)` path → grads [0,0,0] (finite), `softplus(log s)` path → grads [nan,nan,nan]. Regression test still mandatory in the P2 suite (this script is the research oracle, not the shipped test).

### RISK-012 (edge-case agent, MEASURED): Eq 9 unguarded fallback NaNs at extreme δ — guarded form mandatory
- **Mechanism (two independent constructions):** with a zero-weight class (p_k = 0 after underflow) holding a large positive d_k, (a) the naive interior term `Σ p·expm1(d)` evaluates `0·(e^{d_k}−1) = 0·inf = NaN` in the forward pass, and (b) even with a finite interior, the unguarded fallback branch evaluates `p·expm1(s)` = `0·inf` at |s| ≥ 89 — where-backward then turns the discarded branch's zero gradient into NaN. Orchestrator construction (verify_edge_cases_torch.py): z_T=[0,−120,−120], δ=[0,100,0] → unguarded grads [nan,nan,nan]; agent construction: z_T=[0,−0.1,−120,−120], q=[.25,.25,.30,.20] → grad_p [−0.5238, −0.4737, nan, nan]. GUARDED form (s_safe = where(|s|<1, s, 0)) is finite and matches the fp64 reference in both.
- **Interior-normalizer precision rule (measured):** the max-shifted LSE for `log(Σ p·e^d)` must (i) exclude zero-weight classes from BOTH the max and the sum (a naive all-class max-shift gives a wrong interior — 1.7e-2 error at gap 100; −inf catastrophe at gap 150 via log(0)), and (ii) guard their d values.

### RISK-013 (edge-case agent, MEASURED — new): no live autograd through log(p) at p = 0, even with the Eq-9 guard
- **Mechanism:** if `s` is derived through `log(p)` (log-ratio from probabilities) with live autograd, log's backward (−1/p = −inf at p = 0) multiplies the where-masked zero gradient → NaN returns EVEN WITH the s_safe guard.
- **Design rule (binding):** `s` and `g` are computed under `no_grad` (inside the `torch.autograd.Function` backward) and injected via the custom gradient — never as live autograd through singular-at-p=0 ops. This is exactly the paper's stop-gradient injection idiom; RobustSoftmax's Function-primary design satisfies it by construction, and it is now a stated invariant with regression test `test_eq9_s_no_live_autograd_through_log_p`.

### RISK-002: `torch.where` does not stop gradients through unselected branches
- **Mechanism:** `y = where(mask, a, b)` sends `(1−mask)·grad` into `b`'s backward; if `b`'s forward value was NaN/±inf from a *singular* op (log(0), 0/0, inf−inf), the singular op's backward multiplies grad by NaN/inf → `0 · inf = NaN`. The paper's JAX listings lean on `jnp.where` masking; a naive PyTorch port inherits the hazard.
- **Concrete hazard in our port:** `shifted = where(is_max, 0.0, z − z_max)` is safe for finite z (the subtraction is linear, never singular). It becomes NaN-producing only if `z − z_max` contains NaN, i.e. **all-−inf rows** (−inf − −inf) or +inf inputs. `exp(shifted)` at −inf is safe in backward (factor `e^x = 0`, times masked grad 0 → 0).
- **Mitigation (design):** (a) reject all-−inf rows per API contract (RISK-003); (b) prefer masking patterns where masked positions cannot be singular — e.g. build `shifted` via safe subtraction on finite representatives rather than where-over-NaN; (c) P2 regression test replicating the classic where-NaN repro.
- **Status:** empirically confirmed in torch 2.15 (torch 2.15 probes — framework research report: docs/agent-reports/framework-researcher.md, summarized in implementation-research.md §2–6): `where(x>0, log(x), 0)` with x=0 masked → `x.grad = [nan, 1.0, 0.5]`; same for 0/0 and sqrt variants, bf16 included. Verified workaround: guard the *input* (`log(where(mask, x, 1))` → clean grads). Audit finding #3 additionally shows the paper's own Eq 9 listing selects over a singular expression at extreme δ — the guarded form is mandatory (RISK-012).

### RISK-003: all-(-inf) rows / degenerate normalizations
- An all-−inf logit row has no defined softmax (LSE = −inf; `z̃ − log(0)` is undefined and `−inf − −inf = NaN`). This is *invalid input* for a probability distribution, not an edge case to silently absorb. **Design decision (proposed):** raise `ValueError` by default; never return silent NaN. Fully documented in `edge-case-matrix.md`; final call confirmed at P2 API review.

### RISK-004: framework cliff drift
- Our cliff values are thresholds of the idealized formula; real kernels (vectorized exp/log, fused reductions, TF32 on some backends) can shift the effective cliff by a fraction of an ulp. Mitigation: per-backend empirical cliff measurement tests (P2), tolerances derived from measured behavior, and documenting that cliffs are approximate.
- Related: bf16 hardware may flush subnormals (our numpy bf16 emulation does not) — any bf16 guarantees must be validated on the actual backend before being documented.

### RISK-005: fp16 and non-standard formats are OUT OF PAPER SCOPE
- The paper covers bf16/fp32/fp64 only. fp16 has p = 11 → idealized cliff c = 11·ln2 ≈ 7.62, but its narrow exponent (min normal 6.1e-5, denormals to 6e-8, often flushed to zero on GPU) makes underflow behavior differ materially from bf16 despite the similar precision. P2 decision: support fp16 with measured behavior or reject it explicitly. No silent "should work".

### RISK-006: temperature scaling interacts with cliffs
- Distillation divides logits by T: the effective margin is m/T. T > 1 keeps m/T below the cliff (the paper exploits this: T=4 keeps m/T < c₁₆). API must apply the temperature *before* the stability-critical computation and document that the collapse/cancellation guarantees are stated in terms of the *scaled* logits. Test: T-sweep at fixed m.

### RISK-007: zero-sum correction strength
- Eq 9's `g = u − q·Σu` forces Σg ≈ 0 *for the custom gradient*, but the forward loss path and the |s|≥1 fallback interact with this. Edge: if `Σq ≠ 1` by an ulp (probability vector sums to 1±k·ulp), the correction residual scales by `Σu·(1−Σq)`. Verified negligible at fp64 (1.1e-16) and fp32 (2.2e-15) in our ports; must be pinned by tests at every supported dtype.

## 5. Failure-to-test traceability

| Failure | Risk | Regression tests (P2/P3) |
|---|---|---|
| Collapse | — | cliff sweep m ∈ {c_d−1, c_d, c_d+1, 20, 40} × dtype; target grad ≈ −e^{-m}; Σg = 0; loss nonzero past cliff |
| Cancellation | — | z_S = z_T ⇒ g exactly 0; near-equal vs fp64 reference; sign correctness; Σg = 0 |
| Erratum NaN | RISK-001 | `test_no_nan_grad_masked_inf_logits` + property fuzz over masked −inf patterns |
| where-backward | RISK-002 | classic where-NaN repro marked expected-behavior; safe-shift pattern test |
| Degenerate rows | RISK-003 | all-−inf row raises; fully-masked row policy test |
| Backend cliffs | RISK-004 | measured-cliff regression per backend/dtype |
| fp16 | RISK-005 | explicit support/reject test |
| Temperature | RISK-006 | T-sweep equivalence: CE(z/T)/T² consistency vs finite differences in well-conditioned regime |
| Zero-sum | RISK-007 | Σg = 0 property across dtypes/shapes/reductions |
