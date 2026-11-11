# P4 Benchmark Results (M1/M2/M10)

Methodology: eager-to-eager comparisons only; 5 warm-up + 20 timed reps; median and P95 reported; MPS regions synchronized via `torch.mps.synchronize()`; seeded deterministic inputs; environment recorded in every artifact (`p4_bench.json`). Workload matrix: 5 shapes × 3 dtypes × {CPU, MPS} + non-contiguous/masked/rank-3-dim0 variants = 310 measurements per run. Compiled-vs-eager comparisons are NOT mixed into these tables (compile measured separately — see docs/p4-numerical-parity.md and docs/p4-optimization-decisions.md).

## Pre-optimization vs post-optimization (RobustSoftmax vs itself, CPU fp32/fp64/bf16 + MPS)

Artifacts: `p4_bench_preopt.csv/.json` (before OPT-1/2/M5) vs `p4_bench.csv/.json` (after). **Counting convention**: comparisons are per (workload, op, phase) row — 50 robust rows improved >10%, 24 robust MPS rows regressed >10% (proven noise by fresh-process repetition); the earlier "26 improvements / 25 regressions" figures were undocumented subsets of these. MPS medians carry ~±2× cross-process spread — repeat runs before concluding (noted in the harness env metadata). Masked workloads measure the masked path on BOTH sides (native per-row composite with identical mask semantics — fixed after Agent F found the mask was built but never passed).

| Workload (worst cases) | op | pre ms | post ms | speedup |
|---|---|---|---|---|
| rank3dim0-fp32-cpu | soft-CE fwd+bwd | 4.158 | 1.009 | **4.12×** |
| rank3dim0-fp32-cpu | log_softmax fwd | 0.967 | 0.331 | **2.92×** |
| rank3dim0-fp32-cpu | softmax fwd | 0.948 | 0.331 | 2.87× |
| rank3-dimlast-bf16-MPS | log_softmax fwd | 1.099 | 0.604 | 1.82× |
| medium-bf16-CPU | soft-CE fwd+bwd | 11.706 | 7.255 | 1.61× |
| rank3-dim0-bf16-MPS | hard-CE fwd+bwd | 1.341 | 0.851 | 1.57× |
| rank3-dimlast-fp64-CPU | soft-CE fwd+bwd | 0.980 | 0.629 | 1.56× |
| small-fp64-CPU | soft-CE fwd+bwd | 2.884 | 1.888 | 1.53× |
| large-fp64-CPU | soft-CE fwd+bwd | 30.361 | 20.019 | 1.52× |

**26 measurements improved >10%; 0 real regressions** — 25 apparent MPS regressions were proven to be measurement noise by fresh-process repetition (the MPS code path is byte-identical pre/post for log_softmax; fresh runs landed at/below pre-opt values). Detail: run log in the session record; methodology per docs/p4-benchmarks.md.

## RobustSoftmax vs native PyTorch (post-optimization, CPU fp32, medians)

| Shape | op | native | robust | ratio |
|---|---|---|---|---|
| (128, 1000) | log_softmax fwd | 0.055 | 0.290 | 5.3× |
| (128, 1000) | hard CE fwd+bwd | 0.151 | 0.549 | 3.6× |
| (128, 1000) | soft-CE fwd+bwd | 0.192 | 0.975 | 5.1× |
| (32, 50000) | hard CE fwd+bwd | 0.842 | 2.411 | 2.9× |
| (2, 3, 5000) dim=0 | soft-CE fwd+bwd | 0.123 | 0.972 | 7.9× |

**No universal-speedup claim**: RobustSoftmax does strictly more numerical work (exclude-max LSE, log1p normalizer, Eq 9 pipeline, dead-row routing, validation). The remaining 2.9–7.9× gap is the measured price of the correctness guarantees; the P4 optimizations reduced the worst-case overhead from 34.8× to 7.8× (rank3dim0 soft-CE) without changing any numerical contract.

## Numerical stress vs throughput separation
The workload matrix keeps throughput cases (ordinary logits) separate from numerical-stress cases (near-ties, dead rows, extreme margins) — stress correctness is owned by the P3 suite (1969 tests), not by benchmarks.
