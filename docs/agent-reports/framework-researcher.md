# Agent Report — Framework Researcher (PyTorch/JAX)
Date: 2026-11-10 · Scope: torch installation + empirical probes of Collapse/Cancellation/building blocks/custom-gradient patterns on this machine (Apple M5, CPU + MPS).

## Environment findings
- torch 2.15.0 (cp315 wheel, 138.6 MB) installed into project .venv from PyPI — Python 3.15.2 supported, no build. Deps: sympy/networkx/jinja2/fsspec/filelock/typing-extensions/MarkupSafe/mpmath/setuptools. pypdf also installed (paper listing extraction). JAX not installed.
- MPS available (Apple M5); numpy 2.5.4 interop verified.

## Softmax Collapse — CONFIRMED
- z=[log2,−m,−m], t=0, fp32: loss and target grad hit exactly 0.0 at the same margin (m≈16); non-target grads ≈ +e^{-m}/(1+e^{-m}); gradient sum jumps to +e^{-m} scale. Also confirmed bf16 (cliff ≈5.55) and fp64 (≈36.05).
- Measured cliffs: bf16 ≈ 5.55, fp32 ≈ 15.95, fp64 ≈ 36.05 — shifted by exactly ln2 from canonical 16.64/36.74 because the K=3 probe adds e^{-m}/2 per term (accumulation order/view dependence). Implication: do NOT assert exact cliff values in tests; assert the phenomenon (P2 rule adopted).
- Paper's literal example z=[9,−9,−9], t=0 fp32: torch F.cross_entropy → 0.0, grad [0, +1.5229979e-8, +1.5229979e-8] (sum 3.046e-8) — matches paper's printed JAX output to all digits. Standalone softmax backward zeroes the target entry too (m=16.5).
- bf16 collapse reproduces on CPU ⇒ torch bf16 kernels do not hide the bug via internal fp32; bf16 property tests are meaningful.

## Softmax Cancellation — CONFIRMED
- z_T=[2,1,0], z_S=z_T+[−1e-7,1e-7,0] fp32 (effective perturbation ±2^-23 after storage): std autograd grad [−5.9605e-8, +4.4703e-8, +7.4506e-9], sum −7.45e-9; fp64 formula gives [−3.855e-8, 3.476e-8, 3.786e-9] (exact-arithmetic for the stored perturbation: [−4.596, 4.144, 4.513]e-8). Per-entry errors 55%/29%/97%. z_S == z_T bitwise: std grad [+5.96e-8, +1.49e-8, +7.45e-9] ≠ 0 (op-sequence mismatch). Forward loss is fine — bug is gradient-side, as the paper says.
- Note: paper's printed std row differs in low-order bits from torch's (JAX-vs-torch libm ulp); all claimed failure modes reproduce.

## Building blocks (torch 2.15)
- Present: log1p, expm1 (= special.expm1), logaddexp, where, gather, F.one_hot, F.softplus (threshold=20 semantics; our −m ≤ 0 far below), take_along_dim. ABSENT: torch.take_along_axis (use take_along_dim/gather), torch.one_hot (use F.one_hot(...).bool()).
- expm1/log1p accurate in fp32/bf16/fp64 CPU and fp32/bf16 MPS (expm1(−1e-10) fp32 → −1.0000000134e-10 vs naive exp−1 → 0.0).

## torch.where NaN hazard — CONFIRMED (RISK-002)
- where(x>0, log(x), 0), x=[0,1,2]: forward clean, x.grad = [nan, 1.0, 0.5]. Same for 0/0 and sqrt(negative) variants; bf16 too. Workaround verified: guard the input (log(where(mask, x, 1))) → clean grads. JAX has the same hazard class — audit every jnp.where in the paper's listings at port time.

## Custom-gradient patterns — both work
- (a) Detached-forward trick (verbatim paper port): fwd value unchanged; backward returns exactly g. Paper scenario fp32 grad [−4.5955e-8, 4.1442e-8, 4.5131e-9], sum −1.33e-15 — matches paper's printed fp64 row to every printed digit. z_S==z_T → grad exactly [0,0,0].
- (b) torch.autograd.Function with no_grad forward + saved g: identical results; batch/chaining/grad_out scaling OK. RECOMMENDED for P2 (cleaner, no zero-valued identity term, handles batch dims).

## Device/dtype
- MPS: fp32/bf16/fp16 log_softmax+CE+autograd work; fp64 NOT supported on MPS (TypeError). fp64 reference comparisons must run on CPU.
- Non-contiguous inputs: results bitwise-equal to contiguous clones; no hazard.
- fp16 unsuitable for the tiny-difference regime (1e-8-scale δ quantizes to 0.0) — supports RISK-005 "explicitly reject or document".

## JAX/Optax notes (docs + optax source)
- optax.softmax_cross_entropy_with_integer_labels computes logsumexp(logits) − label_logit (code authoritative over docstring rendering). optax.softmax_cross_entropy takes probability labels, no 1/K division. optax.safe_softmax_cross_entropy adds 0·log0=0 convention. jax.nn.log_softmax: +inf input → all NaN (documented).

## P2 implications
- Build on: log1p/expm1/logaddexp/where/take_along_dim/gather/F.one_hot; softplus-equivalent from log1p+exp (argument −m ≤ 0 never hits threshold semantics).
- Gradient injection: autograd.Function primary, detached-forward trick secondary.
- Tests: bf16 property tests past the cliff; no exact-cliff asserts; fp64 references on CPU; audit all where() calls; per-backend cliff measurement (CPU vs MPS may shift).

## Uncertainties
- Kernel accumulation orders inferred from cliff locations, not read from source. bf16 forward values near the cliff are inaccurate (+91% at m=5.5) — treat bf16 forward as unreliable near cliff, not just gradients. MPS accumulation orders unprobed in depth. Optax readthedocs autosummary 404'd — semantics from source.
