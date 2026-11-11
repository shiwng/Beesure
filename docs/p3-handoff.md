# P3 Handoff — Correctness & Reliability (exact task list)

Handoff from P2 (2026-11-11). P3 mandate: deep correctness, adversarial verification, and reliability — extending and challenging the ACTUAL P2 code, not re-implementing it.

## State at handoff
- 4 ops implemented (`src/robustsoftmax/`), 61/61 tests green with `-W error`, 3 examples run, benchmark baseline recorded, packaging verified.
- Compile-parity smoke: `rs.cross_entropy` under `torch.compile` matches eager exactly (grad diff 0.000e+00 at m ∈ {20, 40} fp32, past the cliff). Graph-break warnings from dynamo noted — P3 adds a proper parity suite.

## P3 tasks (each with verify step)
1. **T3.1 Property fuzzing.** Hypothesis strategies: shapes (rank 1–5), dtypes, masks, targets, temperatures; properties P1–P16 of `docs/testing-strategy.md` incl. erratum fuzz (P14), compile-parity (P15), upstream-gradient overflow (P16/RISK-011). Verify: fuzz suite green; failing cases minimized into `tests/edge_cases/repros/` with seeds.
2. **T3.2 Per-backend cliff measurement harness.** Measured collapse thresholds recorded per dtype/backend (CPU fp32/fp64/bf16; MPS fp32/bf16) with guard bands; extends RISK-004's table. Verify: `benchmarks/reports/cliffs.md` + regression reading the measured table.
3. **T3.3 Optimizer interaction study.** Small bounded grokking-style run (a+b mod p, 1-layer Transformer per paper §4-6 setup scaled down): demonstrate slingshot spikes with native CE vs smooth trajectory with fixed CE; AdamW/LaProp; ε sweep. Verify: reproducible spike-vs-smooth artifact + recorded margins vs m*(ε) prediction. Bound runtime (< 10 min CPU).
4. **T3.4 bf16/fp16 policy execution.** bf16 property tests past the cliff with bf16-computed references (done partially in P2 — extend); re-evaluate the fp16 rejection with measured behavior (P2 rejected by ratified default). Verify: bf16 suite green; fp16 decision documented with evidence.
5. **T3.5 MPS device matrix.** Run the suite on MPS (fp32/bf16); fp64 tests stay CPU-only (documented torch limitation). Verify: device-matrix test file + recorded results.
6. **T3.6 Adversarial input corpus.** Versioned fixtures: extreme logits (±740 fp64), K ∈ {1,2,100000} (vocabulary-scale smoke), stride-permuted tensors (row 24), class-dim-not-last (row: dim≠−1 across all ops), fully-masked batches, mixed batches, |s| boundary sweep. Verify: all fixtures pass through all applicable ops.
7. **T3.7 docstring/doctest activation.** The docstrings contain runnable examples — wire `pytest --doctest-modules src` (ELLIPSIS flags already in place). Verify: doctests green.
8. **T3.8 Zero-sum & reference-matrix completion.** Edge-case-matrix rows not yet individually tested (rows 2, 22 full sweep, 23 rank sweep, 24, 28-30) get dedicated tests per the traceability column. Verify: matrix-row → test mapping documented in the suite.

## Unresolved risks carried into P3 (from the register)
RISK-001 (erratum NaN — regression exists, property fuzz pending), RISK-002 (where-NaN — safe-shift design verified; audit all new `where` uses), RISK-004 (backend cliff drift — T3.2), RISK-010 (compile/Inductor — smoke passed; full suite T3.1/P15), RISK-011 (upstream-gradient overflow — P16 untested), RISK-012/013 (measured; guarded design implemented — property-fuzz it).

## Defects found & fixed during P2 (regression-tested)
1. CE keepdim broadcast bug (2-D+ inputs returned wrong shape/gradients) — fixed; covered by reduction/batched tests.
2. Docstring example required-grad ordering — fixed.
3. Test-side tolerance/aliasing issues (fp32 vs fp64 ulp bounds, in-place `requires_grad_` aliasing) — fixed; suite runs clean under `-W error`.

## Tests NOT yet written (explicit P3 scope)
Hypothesis property suite; compile-parity suite; MPS matrix; vocabulary-scale K; stride-permuted equivalence; upstream-gradient overflow (P16); optimizer-interaction artifact tests; docstring doctest wiring; edge-case-matrix full traceability sweep.
