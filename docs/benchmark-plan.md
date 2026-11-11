# Benchmark Plan — RobustSoftmax

Purpose: measure the cost of numerical correctness honestly. **No performance claims without measurements** (mission §10). The paper claims "no meaningful slowdown" — our job is to verify that on our implementation, not assert it.

## 1. Baselines (identical shapes/dtypes/devices/execution settings)

- `torch.nn.functional.softmax` / `log_softmax` / `cross_entropy` (hard targets)
- Soft-target composite: `-(softmax(z_T) * log_softmax(z_S)).sum(dim)` (the standard formulation the paper fixes)
- Optional (if JAX phase happens): `jax.nn.*`, `optax.softmax_cross_entropy*`
- Internal A/B: reference implementation vs any optimized kernel (must pass identical correctness suite first)

## 2. Workloads

| Family | Shape | Notes |
|---|---|---|
| small classification | (128, 10), (1024, 100) | typical head |
| large class count | (32, 50_000), (8, 200_000) | vocabulary-ish; memory pressure |
| batch/sequence | (8, 2048, 32000) | LM-head-like flattened |
| precision | bf16, fp32, fp64 | per dtype |
| targets | hard labels / soft teacher logits | both ops |
| masks | none / partial row / many partial rows | masking overhead |
| memory layout | contiguous vs stride-permuted | non-contiguous cost |
| phase | forward-only, forward+backward | backward dominates for the Eq 9 path |

## 3. Metrics & methodology

- Latency: median + P95 over ≥100 timed iterations after ≥20 warm-up; `time.perf_counter` (CPU) / `torch.cuda.synchronize` (GPU). Report per-phase (fwd, fwd+bwd) separately.
- Throughput: elements/s for the large-K families.
- Peak memory: `torch.cuda.max_memory_allocated` / `resource.getrusage` RSS delta (CPU); temporary allocations noted where measurable.
- Numerical error as a reported metric: max relative deviation from fp64 reference per workload (so speed numbers never float free of accuracy).
- Environment record (every result table): OS, CPU/GPU model, torch version, thread count, dtype, shape, date. Raw CSVs committed under `benchmarks/results/` with the generating script.
- Compilation (torch.compile) measured **separately**: cold-compile time vs steady-state; never blended into steady-state numbers.

## 4. Fairness rules

Same tensors reused across implementations (same memory state); interleave implementations across iterations to decorrelate thermal/frequency effects; forbid benchmark-only fast paths (e.g., skipping validation the library actually performs — measure the library as shipped); pinned seeds; no cherry-picking runs (all runs reported or clearly marked as outliers with reason).

## 5. Optimization order (only after reference impl is correct + benchmarked)

1. Remove unnecessary allocations/copies (mask normalization, contiguity handling).
2. Redundant reductions (single pass over shifted logits where possible).
3. Memory access / vectorization-friendly layouts.
4. `torch.compile` on the reference implementation (measure graph-break count).
5. Triton fused kernel (fwd+bwd for soft-target CE is the candidate with real payoff).
6. Custom CUDA — only if a P4 profile shows a bottleneck Triton cannot express.

Each step: hypothesis → expected benefit → measurement → **keep only if measurable and correctness suite stays green**; else revert (mission §14 P4 rule).

## 6. Local feasibility (this machine)

Apple M5, 10 cores, 16 GB RAM, no CUDA: all CPU families above are executable locally; GPU numbers require separate hardware and are explicitly out of local scope (documented per result table). Large-K workloads sized to stay well under 16 GB (largest: 8×2048×200000 fp32 ≈ 13 GB — cap at (4, 200_000) locally and note the constraint).
