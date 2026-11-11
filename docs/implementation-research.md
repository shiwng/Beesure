# Implementation Research — Frameworks & Literature

Sources: our own P1 verification (`research/verification/`), the Framework Researcher agent's empirical probes on this machine (report: `agent-reports/framework-researcher.md` — torch 2.15.0 installed and probed), and official docs. Distinction maintained: **[V]** verified empirically here, **[D]** documented semantics (docs/source, not yet probed), **[Q]** queued (pending agent).

## 1. Environment resolution

- **torch 2.15.0 installs on Python 3.15.2** (cp315 macOS arm64 wheel, 138.6 MB, PyPI) — RISK-008 resolved for the dev machine; a supported-Python matrix is still needed for packaging (cp310+ wheels exist per PyPI metadata [D]).
- MPS available (Apple M5). **fp64 unsupported on MPS** [V] → all fp64 reference comparisons run on CPU (P2 rule).
- numpy 2.5.4 interop with torch verified [V].

## 2. Both paper bugs reproduce in real PyTorch [V]

- **Collapse:** z=[9,−9,−9], t=0, fp32 → `F.cross_entropy` loss **0.0**, grads [0, +1.523e-8, +1.523e-8] (Σ=3.046e-8) — matches the paper's printed JAX outputs to all digits. Loss and target gradient hit exactly 0.0 at the same margin; bf16 and fp64 reproduce too.
- **Measured cliffs in torch: bf16 ≈ 5.55, fp32 ≈ 15.95, fp64 ≈ 36.05** — the fp32/fp64 thresholds sit exactly ln2 below the canonical 16.64/36.74 because the probe's K=3 construction adds e^{-m}/2 per term (accumulation-order dependence). **P2 rule adopted: never assert exact cliff values; assert the phenomenon and measure per backend.**
- **Cancellation:** fp32 std grad for the paper's Example 2 has per-entry errors up to ~100% and non-zero sum; at bitwise z_S == z_T the standard composite produces [+5.96e-8, +1.49e-8, +7.45e-9] ≠ 0 (forward/backward op-sequence mismatch). Forward loss is accurate — the bug is gradient-side, as the paper states.
- **Standalone softmax backward** zeroes the max-slot gradient past the cliff [V] (Qiu & Yao 2026 claim confirmed).

## 3. torch API mapping for the port (torch 2.15) [V]

| Paper listing (JAX) | PyTorch equivalent | Note |
|---|---|---|
| `jnp.take_along_axis` | `torch.take_along_dim` / `torch.gather` | `take_along_axis` does not exist in torch; take_along_dim autograd verified, bf16 OK |
| `jax.nn.one_hot(..., dtype=bool)` | `F.one_hot(...).bool()` | `torch.one_hot` absent |
| `jax.lax.stop_gradient` | `Tensor.detach()` | identity trick verified: forward unchanged, backward exactly g |
| `jnp.log1p/expm1` | `torch.log1p/expm1` (special.expm1) | accurate in fp32/bf16/fp64 CPU, fp32/bf16 MPS [V] |
| `jnp.where` | `torch.where` | **NaN-gradient hazard confirmed** — see §4 |
| softplus | build from log1p+exp (argument −m ≤ 0) or `F.softplus` (threshold=20 semantics; our arg is ≤ 0, far below) [V] | |

## 4. Framework hazards confirmed (feeds RISK-002)

`torch.where` does not stop gradients through unselected branches: `where(x>0, log(x), 0)` with x=0 in the masked-out position gives `x.grad = [nan, 1.0, 0.5]` (0·inf). Same for division and sqrt variants; bf16 too. **Verified workaround:** guard the *input* (`log(where(mask, x, 1))`) so the singular op never evaluates at masked positions. JAX has the same hazard class. P2 requirement: audit every `where` in the port; mask by constructing safe representatives, never select over raw singular expressions.

## 5. Custom-gradient pattern decision [V]

Both patterns verified on torch 2.15:
- (a) Detached-forward trick (verbatim paper port): `loss.detach() + (g * (z_S − z_S.detach())).sum()` — forward value unchanged, backward returns exactly g; grad matches the paper's printed fp64 row to every printed digit; z_S == z_T → exactly [0,0,0].
- (b) `torch.autograd.Function`: no_grad forward + saved g; identical numbers; handles batch and grad_out scaling.
**Decision:** (b) is primary for P2 (cleaner, no zero-valued identity term in the graph, explicit); (a) is the documented mechanism check. Double-backward: out of scope v0 (documented).

## 6. Dtype/device support matrix (torch 2.15, this machine) [V]

| | CPU | MPS |
|---|---|---|
| fp64 | full fwd+autograd (reference checks) | **unsupported** |
| fp32 | full | full |
| bf16 | full — collapse reproduces (kernels do NOT hide the bug via internal fp32) | full |
| fp16 | works but unsuitable for 1e-8-scale δ (quantizes to 0.0) | works, same caveat |
| non-contiguous | bitwise-equal results; no hazard | — |

bf16 caveat [V]: forward loss near the cliff is also inaccurate (+91% at m=5.5) — treat bf16 *forward* values as unreliable near the cliff, not just gradients.

## 7. JAX/Optax semantics (for the later JAX backend) [D]

`jax.nn.log_softmax(x, axis=-1, where=None)`, +inf input → all NaN (documented). `optax.softmax_cross_entropy_with_integer_labels` = `logsumexp(logits) − label_logit` (code authoritative; docstring rendering drops the minus). `optax.softmax_cross_entropy` takes probability labels, no 1/K division; per-example vector. `optax.safe_softmax_cross_entropy` adds the 0·log0=0 convention (relevant for −inf logits). `jax.lax.stop_gradient` stops nested grads too; JAX wraps softmax's max-shift in stop_gradient.

## 8. Literature & ecosystem scan (orchestrator web research, 2026-11-11; planned agent failed on quota)

**Prior work [V = fetched/read; P-cited = cited in the paper, not independently fetched]:**
- **Prieto et al. 2025, "Grokking at the Edge of Numerical Stability"** [V] — ICLR 2025, Imperial College. Introduced the Softmax Collapse observation and **StableMax** (a modified softmax using an "α-encoding" piecewise rational instead of exp) to accelerate grokking. OpenReview TvfkSyHZRA; arXiv:2501.04697. Loss-function change, not a softmax fix (paper §6 shows margins blow to ~1e4).
- **Thilak et al. 2022, slingshot mechanism** (arXiv:2206.04817) [P-cited] — discovered post-memorization loss spikes with adaptive optimizers.
- **Liu et al. 2026** (arXiv:2605.06152), **Maaz 2026** (arXiv:2610.36427 — property-based testing; found the paper's erratum), **Blanchard/Higham/Higham 2021** (LSE/softmax accuracy — source of the exclude-max technique), **Power 2022 / Varma 2023 / Nanda 2023 / Doshi 2024** (grokking benchmarks) [P-cited].
- Project page: https://jonbarron.info/softmaxfix [V].

**Existing implementations — CRITICAL for positioning [V]:**

| Project | Scope | Fixes Collapse? | Fixes Cancellation? | Masking? | Maturity | Evidence |
|---|---|---|---|---|---|---|
| **PyTorch PR #202049** (ezyang, **still DRAFT as of 2026-11-11**) | `log_softmax`/`softmax`/`cross_entropy` CPU+CUDA internals; excludes argmax from sum + `log1p(R)` | Yes (hard targets; soft targets forward-only, **no soft-target backward fix**) | **No** (backward) | No (ignore_index only) | in-tree draft; reviewer found a big-gradient overflow case (guards since added); maintainers requested benchmark repro + accuracy-note rewrite; pearu cross-ref'd new issue #202947 (chunked `F.linear_cross_entropy` loses confident-prediction loss/grad — open); no merge decision | github.com/pytorch/pytorch/pull/202049 + issue #201986 |
| **`softmax1p`** (zhengxuyu) | drop-in `log_softmax/softmax/cross_entropy` for PyTorch+JAX+TF; vocab-parallel variants | Yes | No | `ignore_index` only | 1 star, 8 commits, MIT, 76 tests | github.com/zhengxuyu/softmax1p |
| **`barron-softmax-fix`** (PwnerHarry) | `barron_log_softmax/softmax/cross_entropy/soft_target_cross_entropy` (teacher logits), torch ≥ 2.0 | Yes | **Yes** | none documented | 1 star, 1 commit, MIT; self-reported 3.4–6× slower; **Inductor quirk in torch 2.11 can undo the fix on CPU** | github.com/PwnerHarry/barron-softmax-fix |
| **`softmax-fix`** (mmaaz-git — the Maaz 2026 paper's own repo; found by literature agent) | `standard_*/barron_*/new_*` softmax, log_softmax, CE, soft-target CE in **PyTorch AND JAX**; Hypothesis property tests with saved counterexamples | Yes (`new_log_softmax` = exclude-max + `log1p`) | **Yes** (Barron's soft-target gradient on the new log_softmax) | — | research repo, property-tested; the paper behind the erratum | github.com/mmaaz-git/softmax-fix (arXiv:2610.36427) |
| **Liger-Kernel PR #1555** (kashif, open — found by literature agent) | fused CE / fused-linear CE / CE+TVD / vocab-parallel CE / GRPO / fused KL+JSD / softmax kernels | Yes (first-pass sum excludes target; `dx_y = −sum_others/d`; loss = softplus(log sum_others + m − x_y)) | **Partial** (paper's soft-target gradient for forward KL; reviewer measured residual ~2–3 ulp JSD grad error at student==teacher; JSD standalone + CuTe/Ascend + bf16 tvd paths uncovered) | — | open PR, NOT merged (23 commits, needs 1 review; self-reported KL 2–3% / JSD 1–2% slower) | github.com/linkedin/Liger-Kernel/pull/1555 |
| Liger-Kernel **main** | online-softmax fused CE (arXiv:1805.02867 Alg 3) | **No** — `lse = m + log(d)` keeps the max term in `d`; collapses identically (fp32 dx_y recompute mitigates bf16 rounding only) | No (hard labels) | — | VERIFIED by source read (agent) | ops/cross_entropy.py |
| vLLM / Megatron-LM / NVIDIA TE / Apex / timm | targeted searches: no exclude-max/log1p or soft-target fix found | — | — | — | not found | (agent, 2 searches) |

**Formulation lineage (precise, agent-verified):** the paper's Eq 5 *presents* `softplus(−m)`; the pre-erratum code used `softplus(log s)` (the NaN-at-all-−∞ bug Maaz found — e.g. logits [1.8e308, −9.98e291] and causal-attention first rows); paper **v3's shipped listing already uses `log1p(s)`** post-erratum; Maaz (arXiv:2610.36427) independently established the `log1p` variant with property tests, crediting **Blanchard, Higham & Higham 2021** (IMA J. Numer. Anal. 41(4):2311–2330, doi:10.1093/imanum/draa038) as the origin of the technique. **RobustSoftmax's chosen formulation is therefore the post-erratum `log1p` one, with the lineage: Blanchard 2021 → Maaz 2026 (verification + naming the S=0 hazard) → Barron v3.**

**Citation landscape (Semantic Scholar, agent-verified):** 3 citing papers, all 2026, no rebuttals — Maaz (2610.36427), "The Role of Quantization in Loss Spikes" (2610.38277), FLAMIA (2611.03344). Tracker issues beyond the PR: pytorch #202947 (open), #31829 (NaN grads with all-−inf, long-standing), #190746; jax#13529 (log_softmax instability worse in bf16); DirectML#739; ms-swift#10354. Prior-work facts corrected/added: Thilak et al. 2022 is **Apple** (TMLR 2024 version: "The Slingshot Effect…"); Liu et al. 2026 is **NeurIPS 2026** and proves the slingshot via "Numerical Feature Inflation" (does not cite Barron); Prieto's StableMax is a from-scratch activation that underperforms standard CE on ImageNet-1k (65.87 vs 69.33) — reinforcing "loss change, not drop-in fix".

**Consequence for RobustSoftmax (binding honesty rule):** we are **not first**. The Collapse fix exists in community form (twice) and is proposed for PyTorch core; both-bug implementations exist at prototype maturity. Our contribution must be stated as: (1) a **binding numerical contract** (30-row edge-case matrix, explicit degenerate-input errors — existing projects document none of this); (2) **masking semantics with defined all-masked-row behavior** (nobody covers it; PR #202049 explicitly doesn't); (3) **property/adversarial test suite + per-backend measured cliffs** (incl. the torch.compile/Inductor parity nobody tests); (4) the soft-target backward fix with exactly-zero gradient at z_S = z_T (PR #202049 lacks it; softmax1p lacks it entirely); (5) maintained, documented, honestly-benchmarked packaging. **No "first"/"novel fix" language anywhere.**

**New risks from this scan:** RISK-009 (upstream merge changes the landscape — version detection + repositioning plan), RISK-010 (torch.compile/Inductor may silently undo the fix — compile-parity tests required). The PR reviewer's overflow finding (huge upstream grads → `sum − grad` overflow in the rearranged backward) becomes a P2 design check for our formulation: verify autodiff of `shifted − log1p(s)` does not overflow under extreme upstream gradient magnitudes.
