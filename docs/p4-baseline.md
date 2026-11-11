# P4 Baseline — verified before any optimization (M0)

Recorded 2026-11-11. All values re-queried, not copied from reports.

## Repository / environment
- Branch `main`, HEAD `d7ea02a` ("P3-M14"), **clean working tree** (`git status --short` empty).
- Python 3.15.2 (`.venv`), torch 2.15.0, MPS available, CUDA absent. Apple M5, 10 cores, 16 GB unified. pytest 9.2.0, numpy 2.5.4.

## Baseline reproduction (executed)
| Gate | Result |
|---|---|
| `pytest -q -W error --doctest-modules src tests` | **1969 passed, 8 skipped** in 2.85 s |
| `pip check` | clean |
| `compileall -q src` | OK |
| 4 examples | exit 0 each (P3 execution) |

## Operation inventory / call-path map (from source, src/robustsoftmax/)

| Op | Forward path | Backward path | Known extra work vs native |
|---|---|---|---|
| `softmax` | `log_softmax_core` → `exp` | autodiff through log-softmax formulation | excludes max from LSE sum (extra `where` + scatter mask) |
| `log_softmax` | `argmax` → `take_along_dim` → `scatter_` mask → `where` → `exp` → `sum` → `log1p` → subtract | autodiff (same graph) | mask construction + two `where` passes vs native's single fused kernel |
| `cross_entropy` | target gather → `where` → `amax` → `exp(shifted−b)` → `sum` → `log1p(s+expm1(−b))` | autodiff through that graph | `scatter_` one-hot + 2 `where` + `expm1` vs native's fused log_softmax+NLL |
| `soft_target_cross_entropy` | `_SoftTargetCE.forward`: `log_softmax_core(z_S)` + `exp(log_softmax_core(z_T))` (shared evaluation) + row-sum | `_SoftTargetCE.backward` (no_grad): recomputes `log_softmax_core(z_S)` + `exp` + `exp(log_softmax_core(z_T))`, then Eq 9: `d`, guarded `A=Σ p·expm1(d_pos)`, per-row `interior = log1p(A) vs LSE(d+log p)` **both computed**, `s`, `s_safe`, `u`, `g = u − q·Σu`; teacher `g_T = −p∘(log_q+L_row)` | backward recomputes both log-softmaxes + 2 exps (forward already computed them); interior LSE computed unconditionally (5+ ops) even when the log1p path is taken; multiple `where` chains |

## P3 measurement baseline (benchmarks/results/baseline_cpu_fp32_2026-11-11.txt)
hard CE fwd+bwd 3.7–3.8× native; log_softmax fwd 4.6–7.5×; soft-target fwd+bwd 7.1–7.5× native (CPU fp32). Soft-target gradient error vs fp64: 7.3e-14.

## Initial bottleneck hypotheses (to be verified by profiling, M3 — not assumed)
H1: soft-target backward recomputes two log-softmax chains + exps that forward already computed (≈40% of backward cost?).
H2: interior LSE computed unconditionally per backward call (≈5 tensor ops wasted in the common finite-A case).
H3: Python-level op count (mask `where`/`scatter_` chains) dominates small-tensor latency for all ops.
H4: `torch.compile` may fuse the eager chains (P3 smoke showed exact parity).

## Measurement limitations recorded up front
- Laptop thermal variability: medians of ≥20 runs, 5 warm-up; important comparisons re-run separately.
- MPS is asynchronous: timed regions wrapped in `torch.mps.synchronize()`.
- torch.profiler events on MPS may be incomplete; CPU profiling is authoritative for op-level analysis.
- Benchmark inputs are seeded and deterministic; numerical-stress workloads are separate from throughput workloads.
