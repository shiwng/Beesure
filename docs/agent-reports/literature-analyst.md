# Agent Report — Literature/Novelty Analyst (resumed run)
Date: 2026-11-11 · 9 web calls + 7 source reads. Verification key: VERIFIED = opened; VERIFIED-secondary = bibliographic detail from an opened source; SNIPPET = unopened.

## Citation landscape
Semantic Scholar (VERIFIED): 3 citing papers, all 2026, no rebuttals: (1) "The Role of Quantization in Loss Spikes" (UMD; arXiv:2610.38277 — SNIPPET-level); (2) "FLAMIA: FLAsh MIcroscaling Attention… Blackwell" (arXiv:2611.03344 — SNIPPET-level); (3) Maaz "Property-Based Testing…" (arXiv:2610.36427 — VERIFIED in full; the key citation: a fix-the-fix follow-up). Non-academic: PyTorch #201986 + draft PR #202049; Liger-Kernel PR #1555 (NEW); Barron X announcement (Oct 23 2026, rattibha mirror); community write-ups (sparsenotes, PaperPeel); project page jonbarron.info/softmaxfix; HF papers page. Trivia: Barron et al. state the bugs were found and fixed using Gemini Flash 3.7 (per Maaz's summary).

## Implementation scan (VERIFIED unless noted)
| Project | Scope | Collapse? | Cancellation? | Evidence/Status |
|---|---|---|---|---|
| PyTorch PR #202049 (ezyang) | log_softmax/softmax/cross_entropy CPU+CUDA hard targets; soft-target forward-only, no backward fix; excludes MPS/compile/sparse | Yes | No (backward) | STILL DRAFT Nov 11 (opened). Oct 27 self-review flagged [P2] backward overflow (logits [1,0,0], huge grad → sum−grad → −inf); guards added. Reviewers want benchmark repro + rewrite of the accuracy note; flagged pre-existing CPU last-dim narrowing issue (65,536 equal half logits overflow). pearu cross-ref'd new issue #202947 (chunked F.linear_cross_entropy loses confident-prediction loss/grad — open). No maintainer merge decision. |
| Liger-Kernel PR #1555 (kashif, `fix-softmax-collapse`) — NEW | CE, fused-linear CE, CE+TVD, vocab-parallel CE, GRPO, fused KL/JSD, softmax kernels | Yes — accumulate sum without target in first pass; dx_y = −sum_others/d; loss = softplus(log(sum_others)+m−x_y); GRPO uses −expm1(logp); KL/JSD argmax gradient per paper Eq 7 | Partial — later commits use the paper's soft-target gradient for forward KL; reviewer measured residual ~2–3 ulp JSD gradient error at student==teacher; uncovered: standalone LigerJSDFunction, CuTe DSL/cuTile/Ascend, bf16 cast in tvd.py | VERIFIED (open, NOT merged; 23 commits, 1/3 checklist, needs 1 approving review; self-reported fused KL 2–3%, JSD 1–2% slower on 3090 Ti) |
| Liger-Kernel main (ops/cross_entropy.py) | Online-softmax fused CE (arXiv:1805.02867 Alg 3) | No — `lse = m + log(d)` keeps max term in d; collapses identically (recomputes dx_y once in fp32 — mitigates bf16 rounding, not the fix) | No | VERIFIED (source read) |
| **mmaaz-git/softmax-fix (Maaz) — NEW, previously unknown** | Research repo: standard_*/barron_*/new_* softmax, log_softmax, cross_entropy, soft-target CE in PyTorch AND JAX; Hypothesis property tests with saved counterexamples | Yes — new_log_softmax = exclude-max + log1p(sum exp(others)) | Yes — reuses Barron's soft-target gradient fix verbatim on the new log_softmax | VERIFIED (entire repo read: pytorch_functions.py, jax_functions.py, tests, README w/ pytest output) |
| softmax1p (zhengxuyu) | torch+JAX+TF, collapse-only, vocab-parallel, 76 tests | Yes | No | carried over |
| barron-softmax-fix (PwnerHarry) | both bugs; 1 star/1 commit; 3.4–6× slower; Inductor quirk torch 2.11 | Yes | Yes | carried over |
| unsloth-zoo | Liger PR page: "related merged work (#2079, #2080)" | Reported, unconfirmed | Unknown | SNIPPET/second-hand |
| vLLM / Megatron-LM / TE / Apex / timm | targeted searches: no exclude-max/log1p or soft-target fix found | — | — | 2 searches, zero hits |

## Prior-work summaries (VERIFIED full text unless noted)
- **Prieto et al., ICLR 2025, arXiv:2501.04697** — "Grokking at the Edge of Numerical Stability" (Prieto, Barsbey, Mediano, Birdal; Imperial). Coins Softmax Collapse (absorption error → loss→0, correct-class grad→0, grokking halts); prevention via higher precision or **StableMax** s(x)=x+1 (x≥0) else 1/(1−x) ≡ softmax(log∘s); also ⊥Grad optimizer. Caveat: StableMax is a from-scratch activation, NOT a drop-in numerical fix; underperforms standard softmax CE on ImageNet-1k (65.87 vs 69.33) and WikiText-103 top-5.
- **Thilak et al. 2022, arXiv:2206.04817** — **Apple** (not DeepMind): "The Slingshot Mechanism…". Terminal-phase last-layer norm growth → spike → plateau cycles; grokking almost exclusively at slingshot onset; large Adam ε suppresses both. TMLR 2024 version: "The Slingshot Effect: A Late-Stage Optimization Anomaly in Adaptive Gradient Methods".
- **Liu et al. 2026, arXiv:2605.06152** — v5 Nov 5 2026, **NeurIPS 2026** (Tsinghua/U-Tokyo). Proves slingshot is a finite-precision artifact: Collapse breaks zero-sum → **Numerical Feature Inflation** (exponential growth of classifier/feature means) until the correct-class gradient re-emerges → spike; fp64 loss casting or zero-sum gradient projection eliminates spikes. Builds on Prieto; does NOT cite Barron.
- **Maaz 2026, arXiv:2610.36427** — VERIFIED (full text + repo). Encodes both bugs as Hypothesis properties (softmax Jacobian rows sum to zero; soft-target grad zero at student==teacher); rediscovers both in PyTorch and JAX; shows Barron et al.'s fix fails the Jacobian property with NaN gradients when the excluded set is all −∞ (e.g. [1.8e308, −9.98e291], causal-attention first row); replacement log1p(sum exp(others)) has finite derivative 1 at S=0; credits Blanchard et al. (2021) for log1p-LSE.
- **Blanchard, D.J. Higham & N.J. Higham 2021** — VERIFIED-secondary: "Accurately computing the log-sum-exp and softmax functions," IMA J. Numer. Anal. 41(4):2311–2330, doi:10.1093/imanum/draa038. Origin of the exclude-max + log1p normalizer (predates the 2026 ML papers by 5 years).

## Community discussion (SNIPPET unless noted)
pytorch #202947 (VERIFIED via PR page cross-ref; open), #31829 "Improve gradient stability of logsumexp/softmax/log_softmax/CE" (NaN grads with all-−inf; old), #190746; jax#13529 (log_softmax instability, worse in bf16); DirectML#739 (zero/incorrect CE grads); ms-swift#10354 (masked CE loses corrective gradient at extreme probabilities). None found for vLLM/Megatron/TE/Apex/timm.

## Thresholds worth citing
Collapse margin > p·ln2 (fp32 ≈ 16.6, bf16 ≈ 5.5, fp64 ≈ 36.7) — independently derived by Maaz, matching Prieto/Barron experiments.

## README-ready novelty paragraph
> RobustSoftmax implements the numerical fixes for softmax and cross-entropy introduced by Barron, Gnanapragasam & Tschannen (arXiv:2610.31642), building on Prieto et al.'s (ICLR 2025) identification of softmax collapse in grokking and on the long numerical-analysis lineage of accurate log-sum-exp computation (Blanchard, Higham & Higham, 2021). We make no claim of algorithmic novelty: the exclude-maximum, log1p log-normalizer we use appears both in that 2021 numerical-analysis work and in a concurrent follow-up (Maaz, arXiv:2610.36427), and our soft-target path follows Barron et al.'s cancellation-free gradient. What RobustSoftmax contributes is engineering completeness: a single maintained PyTorch package fixing both failure modes — hard-target gradient collapse at high confidence and soft-target gradient cancellation under teacher-student agreement — across the standard softmax, log_softmax, and cross_entropy entry points, with forward and backward correctness, property-based and threshold tests, and documented precision and performance trade-offs. As of November 2026, the ecosystem's fixes remain partial or in flight: PyTorch's draft PR #202049 covers hard targets only (CPU/CUDA, excluding MPS and compile paths), Liger-Kernel's PR #1555 is open and kernel-scoped, and the public reference implementations are small research repositories. RobustSoftmax is intended as the batteries-included version of this fix, validated against the known failure cases (including the all-−∞ masked-row edge case of arXiv:2610.36427).

## Corrections for our docs
1. Prieto title already correct in our docs; ADD: StableMax is from-scratch (ImageNet −3.5 pts) — reinforces our existing "not a drop-in fix" note.
2. ADD 4th implementation: mmaaz-git/softmax-fix (both bugs, torch+JAX, property tests).
3. LINEAGE NUANCE: paper Eq 5 presents softplus(−m); paper v3's shipped listing already uses log1p (post-erratum); Maaz found the pre-v3 softplus(log s) NaN + established log1p (crediting Blanchard 2021). Our docs' erratum story is consistent with this; make attribution explicit.
4. ADD Liger PR #1555 (open, kernel-scoped, partial soft-target, residual ~2–3 ulp at student==teacher).
5. Thilak = Apple; TMLR 2024 version exists.
6. Blanchard doi: 10.1093/imanum/draa038.
7. ADD citing papers 2610.38277, 2611.03344; Liu = NeurIPS 2026.
8. ADD tracker issues #202947, #31829, #190746, jax#13529, DirectML#739, ms-swift#10354.

## Unverified
unsloth-zoo #2079/#2080 (second-hand); jax#13529/#31829/#190746/DirectML#739/ms-swift#10354 content (snippets); 2610.38277 & 2611.03344 (metadata only); Blanchard paper itself (not opened); Scholar/alphaXiv counts (rate-limited); Liger PR CI/merge state (may have changed post-fetch).
