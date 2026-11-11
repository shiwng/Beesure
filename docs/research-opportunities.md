# Research Opportunities — RobustSoftmax

Investigate, do not prematurely implement (mission §11). Each item: hypothesis, justification, expected benefit, complexity, success/failure criteria. Engineering improvement vs research contribution is labeled.

| # | Extension | Hypothesis | Justification | Expected benefit | Complexity | Success criterion | Failure condition | Type |
|---|---|---|---|---|---|---|---|---|
| E1 | Fused stable CE fwd+bwd (Triton) | One kernel beats op-composed path at large K | Soft-target Eq 9 touches logits 3–4×; fusion cuts memory traffic | 1.5–3× fwd+bwd at K ≥ 50k | Med-High | ≥1.3× measured, correctness suite green | <1.1× or numeric drift → revert | Eng |
| E2 | Large-vocab chunked CE | Chunked margin computation keeps full accuracy | Streaming reductions can exclude max incrementally | constant-memory large-K | Med | identical fp64-ref error vs dense | error grows with chunking → reject | Eng |
| E3 | Robust causal/padding mask kernels | Mask-as-shift formulation avoids where-NaN entirely | RISK-002; attention is the main real-world −inf source | safe + fast masking | Med | fuzz P14 passes; no perf regression | where-NaN repro still fires → redesign | Eng |
| E4 | Extreme-margin regime study | Characterize fixed-impl error from c_d to underflow empirically | Paper states underflow limit; error curve undocumented | documented guarantee envelope | Low | error curve fitted + published in docs | curve not smooth/predictable → document bounds only | Research |
| E5 | Distillation at tiny δ | Does exact-zero gradient at δ=0 measurably help real distillation? | Paper's §7 is one small task; δ≈0 is rare at scale | evidence for README claims | Med (needs training runs) | reproducible KL=0 vs baseline gap on ≥2 tasks | no measurable difference at realistic δ → soften claims | Research |
| E6 | Slingshot elimination at scale | Fixed CE removes spikes in a mid-scale training run | Paper evidence is grokking-scale only | major credibility for adoption | High (infra) | spike-free vs spiky paired runs | spikes persist → investigate second mechanism | Research |
| E7 | JAX backend | Paper's native framework; same math | cost: test parameterization | wider adoption | Med | 29-check suite ported green | divergence in framework rounding → per-backend docs | Eng |
| E8 | Optimizer-ε guidance | m\* = log(1/ε) as practical tuning advice | Eq 11 verified consistent (P1) | users pick ε to avoid cliffs deliberately | Low | doc + notebook demonstrating prediction | predictions fail off-grokking tasks → label grokking-specific | Research |

Priority for P4: E1 > E3 > E7 (engineering value first); E4/E8 cheap and doc-worthy; E5/E6 need infrastructure not available locally — explicitly out of local scope.
