# P4 Profiling — bottleneck analysis (M3)

Method: `torch.profiler` (CPU, authoritative for op-level analysis), 10 iterations after warm-up, per-op self/total CPU time. Profiled shapes chosen from the benchmark matrix outliers.

## Profile 1 — soft-target CE fwd+bwd, (2,3,5000) dim=0, fp32 (the 30.9× outlier)

| Op | Self CPU | # calls | Verdict |
|---|---|---|---|
| `aten::argmax` | **71.87%** (28.5ms) | 40 (712µs each) | **Bottleneck**: class-dim reduction along dim 0 of a (2,3,5000) tensor hits a slow strided CPU kernel |
| aten::exp | 3.86% | 80 | shared evaluation exps |
| aten::where | 3.54% | 160 | mask chains |
| aten::remainder | 2.65% | 40 | (torch-internal, from argmax kernel) |
| aten::log1p | 2.25% | 50 | normalizer |
| _SoftTargetCEBackward | 1.97% self (55.95% total) | 10 | backward body |
| aten::scatter_ | 1.69% | 40 | mask construction |
| aten::expm1 | 1.67% | 20 | Eq 9 |

**Mechanism found (with numbers)**: argmax along a non-last dimension of a strided tensor reduces across a 5000-element stride — the CPU kernel is ~700µs per call vs ~20µs for class-last reductions. 4 argmax calls per fwd+bwd (2 forward shared-evaluation + 2 backward recompute).

**End-to-end attribution (corrected per Agent F's causal re-measurement)**: the profiled argmax share explains the OPT-1 layout win (~2.1×, verified by swapping the old core into the shipped pipeline: 2.028–2.122 ms with OPT-2/M5 active). The remaining ~half of the 4.12× wall-clock gain came from OPT-2/M5 (backward recompute elimination + LSE gate) — the earlier version of this document understated that contribution ("H1/H2 ~2% each" described the op-level profile shares, not the end-to-end attribution). Both mechanisms are real; their weighted shares differ between the op-level profile and wall-clock.

## Profile corrections to the P3 hypotheses (honesty record)
- H1 (backward recompute) — real, but NOT the dominant cost on the outlier shape.
- H2 (unconditional LSE) — real, ~5 wasted ops; fixed in M5 with a bit-identical gate.
- H3 (op count) — partially right: the strided-layout pathology IS an op-shape problem, fixed by layout change rather than op removal.

## Profile 2 — post-optimization (same shape)
After OPT-1 (layout-aware core) + OPT-2 (ctx-save) + M5 (LSE gate): soft-target fwd+bwd 3.851ms → **0.972ms** (3.96×); remaining profile is dominated by the moved-contiguous copies and the (irreducible) Eq 9 chain.

## Raw artifacts
- `benchmarks/results/p4_bench_preopt.csv` / `.json` — pre-optimization matrix (310 measurements)
- `benchmarks/results/p4_bench.csv` / `.json` — post-optimization matrix (310 measurements)
- `benchmarks/results/cliff_transitions.json` — measured cliffs (P3, unchanged)
- Profiler tables reproduced in this document; full traces are process-local (not committed — machine-specific, per mission §17)
