# P6 Security Audit — RobustSoftmax v0.1.0

Date: 2026-11-12 · Auditor: orchestrator (independent of the P2–P5 implementation decisions; all probes executed fresh) · HEAD at audit start: `0d0633a`; fixes committed at `7c0a98f`. Methodology: white-box static review + local adversarial probes (owner's own repository — active local execution authorized; no registry/network scans performed, noted in Scope).

## Threat model

RobustSoftmax is a pure-tensor numerical library: no network I/O, no filesystem access, no deserialization, no subprocess, no auth, no persistence. Attack surfaces, ranked by reachability:

| Boundary | Attacker model | What they control |
|---|---|---|
| TB1 — tensor inputs to the 4 public ops | A model/checkpoint/pipeline that loads attacker-influenced tensors into a victim's process | tensor values, shapes, dtypes, strides; `dim`; `targets` (values/dtype/shape/device); `mask` (dtype/shape); `temperature` |
| TB2 — install supply chain | Anyone on the package distribution path | wheel/sdist contents, build backend, dependency resolution |
| TB3 — CI supply chain | Contributor/compromised action | workflow triggers, actions, tokens |
| TB4 — git history | Anyone with repo read access | committed secrets |

There is no privileged boundary (no server, no multi-tenancy, no admin surface), so the highest-consequence attacker outcomes available are **denial-of-service / silent wrong results inside the victim's training process** (TB1) and **supply-chain compromise** (TB2/TB3).

## Audit coverage

Swept: all 4 source modules (every line), pyproject/CI/workflows, git history (secret-pattern grep over full `log --all -p`), wheel/sdist contents, `git ls-files` for credential-shaped names, import-time execution path, and the public-API input-validation surface (adversarial probe battery: K=0, 0-row batches, stride-0/expanded tensors, aliased student/teacher, ±inf/NaN, fp32-max magnitudes, dim abuse (float/tensor/out-of-range), temperature abuse (denormal/inf/1e308/−0.0/bool/tensor), mask dtype/shape misuse, non-contiguous layouts). Categories not applicable to this codebase and explicitly not assessed: SQL/command/XSS/SSRF injection sinks (none exist), authentication/authorization (none exists), LLM integrations (none), cryptography (none used), server deployment config (none).

## Confirmed findings (fixed in this audit)

| ID | Sev | Finding | Root cause | Fix + regression test |
|---|---|---|---|---|
| F1 | **Medium** | Empty class dimension (K=0) leaked raw torch errors that differed per operation: soft-CE → bare `IndexError: argmax(): ...`; CE → unreachable without triggering a torch randint failure first; softmax family raised a *misleading* ValueError ("every entry is -inf") for an input that is simply empty. A malformed checkpoint loaded into a victim's process gets an opaque crash instead of a diagnosable error. | No `K ≥ 1` validation anywhere; the all-(−inf) row check degenerates to vacuously true over an empty axis | `check_class_dim` added and wired into all four ops (numerics.py, hard_target.py ×2, soft_target.py) → uniform `ValueError: ... empty class dimension`. Regression: `test_empty_class_dimension_rejected` (4 ops) |
| F2 | **Medium** | `reduction="mean"` over a 0-row batch returned **silent NaN** for both CE ops (torch warns; under a warnings-as-errors app policy this is a crash; NaN then poisons downstream gradients) | `per_row.mean()` on an empty tensor; the masked zero-valid path already raised, so the behavior was also internally inconsistent | Empty-batch mean now raises the same documented `ValueError` as the masked case; `sum` stays 0.0. Regression: `test_empty_batch_mean_rejected_sum_zero` |
| F3 | **Medium** | `temperature=5e-324` (denormal min) divided the logits to ±inf → NaN loss **returned silently**, bypassing validation entirely (validation ran on the raw logits, before the division). A checkpoint-supplied temperature in that range poisons a training run with NaNs. `temperature=inf` divides to exact 0.0 → uniform softmax with a finite loss (log K) — mathematically consistent, left as-is | Division performed after validation; no re-check of the scaled logits | Post-division `validate_logits(z_S/z_T)` on the T≠1 path → `ValueError` naming the argument. Regression: `test_extreme_temperature_rejected` (raises for denormal T; asserts the finite uniform-limit result for T=inf) |

Severity rationale: no RCE/injection/auth surface exists; the attacker (malformed tensor metadata) gets at most a crash, a NaN-poisoned run, or an opaque error — Medium by the reachability/impact scale (requires the victim to load attacker-shaped inputs, impact is process-local DoS/wrong-numerics).

## Probed clean (traced-safe — no finding)

- Import-time execution: zero network/file/subprocess/eval/exec/pickle sinks in `src/` (grep-verified); import touches only torch + the package modules.
- `git log --all -p` secret-pattern sweep: only documentation prose mentioning the word "credentials"; no credential-shaped strings, no tracked key/token/env files.
- Wheel/sdist contents: exactly the 4 package modules + dist-info; no tests, docs, papers, caches, or build scripts shipped (P5 finding re-verified on the rebuilt artifacts).
- Non-finite policy: NaN/+inf rejected with the argument named; −inf-as-excluded-class semantics hold on all ops; fp32 max-magnitude logits (±3e38) produce the mathematically correct underflowed loss (0.0), not NaN.
- Stride-0 (expanded) and aliased student/teacher tensors: correct results, no autograd corruption.
- `dim` abuse: float/out-of-range → ValueError; 0-dim integer tensor → works (Informational: undocumented but harmless — accepts torch-style integer tensor dims).
- Mask contracts: dtype/shape violations raise as documented.
- CI workflow: no secrets, no `continue-on-error`, no untrusted interpolation, actions tag-pinned (`@v4`/`@v5`); residual: tag-pinned rather than SHA-pinned, and `pull_request` runs without secrets — standard posture, recorded as hardening below.

## Hardening notes (not vulnerabilities)
- Pin CI actions by commit SHA instead of release tags.
- Add `pip audit`/` Dependabot` dependency-CVE gating to CI when the project gains a release channel.
- MPS unmasked-tensor first-call timings vary ~2× across processes (P4 finding) — measurement, not security.

## Scope and limitations
White-box static review + local CPU probes on the owner's machine; MPS-specific security behavior not separately probed (same Python code path, device-gated); no dynamic network testing (nothing to test — no network surface); no fuzzing beyond the 1,865-case property matrix and the probe battery above. Torch-level memory safety is out of scope (owned by PyTorch).

## Dependency and CI assessment
Runtime deps: exactly `torch>=2.0` — no lockfile (deliberate, documented); no known CVE pathway in the APIs we consume (pure tensor arithmetic). CI: 6 test jobs (3 OS × 2 Python) + build/clean-install job; fail-fast disabled per-matrix; artifacts uploaded; no publishing credentials.

## Artifact verification (rebuilt post-fix)
- `robustsoftmax-0.1.0-py3-none-any.whl` — sha256 `3cb8bf33536793e40dcf43098ca154fed9af3ae9f5a6b053ea23c21a54f77ce0`
- `robustsoftmax-0.1.0.tar.gz` — sha256 `f7312de922a2d1206af01a20a711fba09c614637ae2550d28f18a02afec0e195`
- Clean-venv install re-verified: import from site-packages; 3 flagship probes; all 3 security fixes raise the documented `ValueError`s from the installed wheel.

## Final test results
`.venv/bin/python -m pytest -q -W error --doctest-modules src tests` → **1973 passed, 8 skipped, 0 failed** (3 new regression tests; P3/P4 baseline was 1970+8). 4 examples exit 0. `pip check` clean. `compileall` clean. Git tree clean at `7c0a98f`.

## Verdict: **PASS WITH FINDINGS**
No Critical or High findings. Three Medium input-validation gaps (F1–F3) were confirmed by probe, fixed with minimal validation-only changes, and regression-tested. No numerical contract changed: dead-row equality, bitwise-zero hard-CE sums, cliff transitions, and all P3/P4 guarantees re-verified on the rebuilt artifacts. Residual risks: license decision still pending (release blocker from P5, unchanged); torch-level and platform-level memory safety out of scope; CI action pinning by tag (hardening note).
