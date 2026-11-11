# P2 Handoff — Core Implementation (exact task list)

Handoff from P1 (2026-11-11). Everything needed to start P2 without re-doing research. Sources: architecture.md (API), edge-case-matrix.md (contract), testing-strategy.md (tests + binding tolerance/oracle policy §0), implementation-research.md (torch facts + ecosystem), numerical-failure-analysis.md §4 (authoritative risk register RISK-001–012), mathematical-foundations.md (math + notation glossary), agent-reports/ (review evidence).

## Entry criteria — status at handoff
- [x] Math verified: 29/29 checks (`research/verification/verify_core.py`) + real-autodiff erratum repro (`verify_erratum_torch.py`).
- [x] torch 2.15.0 in project `.venv` (Python 3.15.2, macOS arm64; MPS present, fp64 CPU-only).
- [x] Framework facts: `take_along_dim`/`gather` (NO `take_along_axis`), `F.one_hot(...).bool()` (NO `torch.one_hot`), `torch.log1p/expm1` accurate, `torch.where` NaN-gradient hazard confirmed, autograd.Function pattern verified, MPS lacks fp64.
- [x] Ecosystem scan done: PyTorch PR #202049 (draft, hard-target-only), softmax1p, barron-softmax-fix — no novelty claims; compile-parity required (RISK-010).

## P2 tasks (ordered, each with verify step)

**T2.0 Packaging.** `pyproject.toml` (name `robustsoftmax`, dep: torch>=2.0, py>=3.10; src layout; dev extras: pytest, hypothesis). Verify: `pip install -e .` clean in a fresh venv.

**T2.1 numerics.py.** Input validation (reject +inf/NaN outside documented −inf masking; reject all-(−inf) rows → ValueError; K=0 → ValueError; shape/dtype checks; mask normalization True=valid); `safe_shift` helper (mask by constructing finite representatives — never `where` over raw singular expressions); cliff constants table annotated "approximate, measure per backend". Verify: unit tests for each rejection + mask broadcast.

**T2.2 hard_target.py.** `log_softmax` (argmax slot → exact constant 0; `s_max` over non-max exps; out = `shifted − log1p(s_max)`); `softmax = exp(log_softmax)`; `cross_entropy` (target slot constant 0; `b = max(0, max_{j≠t}(z_j − z_t))`; `b + log1p(s_b + expm1(−b))`); reductions ("none"/"sum"/"mean" over contributing rows); **class-masking for softmax/log_softmax wired here through T2.1's safe_shift**; NO custom backward (autodiff through the formulation is the fix — mathematically verified). Verify: paper Example 1 test (loss 3.046e-8, zero-sum per P5 bound 8·ulp·max|g|, target grad −e^{-m}); edge-matrix rows 1–8 (unmasked); tied-maxima gradient test (fp64 vs torch reference — pattern in verify_erratum_torch.py). Row 11 (masked) moves to T2.5 by design.

**T2.3 soft_target.py.** Eq 9 port with `torch.autograd.Function` (no_grad forward computing `−Σ p·log_q`; backward returns g = `u − q·Σu`); **guarded fallback**: `s_safe = where(|s| < 1, s, 0)` then `u = where(|s| < 1, p·expm1(s_safe), q − p)` — never select over raw `p·expm1(s)` (RISK-002/012); interior normalizer `log(Σ p·e^d)` computed as a **zero-weight-excluded weighted LSE** (matrix row 31, measured: naive all-class max-shift is wrong — −inf at gap 150); **RISK-013 (measured): `s` and `g` computed entirely under `no_grad` inside the Function backward — no live autograd through `log(p)` or any singular-at-p=0 op**; temperature applied once before all math (validated positive scalar). Verify: paper Example 2 test (fixture self-contained with embedded fp64 reference values); Σg=0 per P5 bound; z_S == z_T ⇒ grad exactly 0 per dtype; |s|=1 boundary continuity per P8 ε=2⁻¹⁰ rule; extreme-δ fixtures ±50/±100; row 20/31 fallback branches.

**T2.4 Custom-gradient decision record.** Record evidence for the **Function-primary** decision (already ratified in architecture.md §3 / implementation-research.md §5): composition inside larger graphs, batch dims, grad_out scaling, double-backward error message quality. The detached-forward oracle lives in `tests/numerical/` (P13 oracle), never in the library. Verify: both patterns match the fp64 reference on the Example-2 fixture.

**T2.5 Masking integration.** Row-mask semantics for CE ops + finalize class-mask path; masked entries p=0, grad=0; fully-masked rows raise; **P14 erratum fuzz** (random masked −inf patterns, no NaN grads) implemented here, not just the single fixture. Verify: RISK-001 regression (`test_no_nan_grad_masked_inf_logits` — z=[0,−inf,−inf] fwd 0, grads finite), RISK-002 where-NaN audit (grep all `where` calls), matrix rows 10–13 + 11.

**T2.6 Backend cliff measurement.** Harness sweeping margin per dtype/backend (CPU fp32/fp64/bf16; MPS fp32/bf16) recording the measured collapse threshold. Verify: numbers recorded in `benchmarks/reports/`; tests assert the *phenomenon* via property P6 (|g_t| ≥ 0.5·e^{−m} for m > c_d) + a regression that re-reads the measured table with a guard band — never naive-torch internals (version-coupled), never exact cliff values (framework research report docs/agent-reports/framework-researcher.md shows ln2-scale shifts with construction).

**T2.7 Regression suite from testing-strategy.md §3 fixtures.** All adversarial fixtures + properties P1–P7, P10, P12, **P16 (upstream-gradient overflow, RISK-011)**, **matrix rows 24 (stride-permuted equivalence) and 29 (softmax gradient at high margin)** (Hypothesis optional; seeded-random fallback allowed). Verify: suite green CPU fp32/fp64/bf16.

**T2.8 compile-parity smoke (P3 full).** Fixed ops under `torch.compile` vs eager on the fixture set; record any Inductor discrepancy in `benchmarks/reports/compile-parity.md`. **Exit criterion: a discrepancy does NOT block P2 exit — it restricts the documented supported compile modes** (P2-start decision #4) and opens a P3 work item. Verify: parity report checked into benchmarks/reports/.

## P2-start decisions (ratified defaults — adopted unless explicitly overridden at kickoff)
1. **fp16 (RISK-005): REJECTED in v0** — explicit `NotImplementedError`; revisit in P4 with measured behavior.
2. **Fully-masked-row policy (matrix row 10): error-only in v0** — no opt-in skip mode; add only if a real use case appears.
3. **`reduction="mean"` denominator under masking:** defined by the per-op mask shape spec in edge-case-matrix.md header (row-mask for CE ops; mean over contributing rows).
4. **torch.compile + autograd.Function composition:** answered empirically by T2.8 (graph break vs `allow_in_graph`); a discrepancy restricts documented compile modes but does not block P2 exit.
5. **bf16 accuracy carve-out:** matrix row 1's fp64-reference promise excludes bf16 forward near the cliff (see matrix Notes); bf16 tests use bf16-computed references.
6. **Tolerance & oracle policy:** testing-strategy.md §0 is binding (fp64 rtol 1e-12; fp32 rtol 1e-6/atol 1e-7; 8·ulp property bounds; fixed-formulation-in-fp64 oracle with analytic closed forms past the fp64 cliff).

## Known traps for the implementer (from P1 evidence)
1. Never write `softplus(log s)` / `log(1+s)` / `exp(x)−1` (RISK-001/§7 toolbox table).
2. Never assert exact cliff values (construction/accumulation shifts them by ~ln2).
3. Mask via safe representatives, not `where` over NaN-forming expressions (RISK-002).
4. All-(−inf) rows must raise — torch gives NaN silently (verified).
5. fp64 references: CPU only (MPS lacks fp64).
6. bf16 forward values near the cliff are inaccurate too — don't test bf16 forward equality against fp32-derived expectations.
7. TorchScript/Inductor may reassociate — parity test before claiming compile support.
8. No hidden dtype promotion: operate in input dtype (fp64 upcasting would mask the bug we exist to fix).
9. Underflow boundaries are backend-dependent: measured exact-zero onset m=104 (fp32) / m=746 (fp64) on denormal-preserving Apple ARM CPU; FTZ backends cut off at m≈87 — pin per-backend values (T2.6), never hardcode 87.
10. Temperature tests assert the exact identity g = (q−p)/T (≤1e-15 fp64) — not a literal 1/T² ratio (1/T² is an emergent effective scaling only in the near-uniform regime).
11. **Teacher-underflow dead-row routing (measured, math-fidelity review)**: rows with any teacher probability exactly 0 must route to `u = q − p` — the Eq 9 identity silently breaks there (materialized p ≠ true p; underflowed mass × e^d can be O(1)). Zero-sum does NOT catch this failure mode (the wrong g still sums to ~0). Regression: tests/numerical/test_cancellation.py::test_dead_row_routing_regression.

## Out of P2 scope (later phases)
Optimization/Triton/JAX (P4), full property fuzz + CI (P3), packaging release (P5), security audit (P6).
