# Optimizer Interaction Experiment (P3-M9)

Bounded, reproducible demonstration of the paper's slingshot/precision mechanism (arXiv:2610.31642v3 Sec. 4–5). **This demonstrates numerical behaviour in a controlled setup — not a claim about broad model-quality improvement.**

## Command

```
python3 examples/optimizer_interaction.py
# artifact: benchmarks/results/optimizer_interaction.csv (per-step records, every 25 steps)
```

## Setup (all parameters stated)

Linear model `logits = W x`, K=2, D=30, fixed input with ‖x‖ ≈ 30 (so logits can reach cliff-scale magnitudes), AdamW(lr=5e-2, weight_decay=1.0, eps=1e-8), fp32, 2000 steps, seed 0. Weight decay bounds ‖W‖ while training pushes the target-logit margin up; the margin crosses c32 ≈ 16.64 and weight decay pulls it back — the slingshot cycle window.

## Investigated-and-rejected parameterizations (honest record)

1. **Directly-parameterized logits** (`nn.Parameter` logits, AdamW λ=1): margins pinned at ≈0.004 — the decay force dominates the normalized gradient at every margin; no divergence. (First P3 attempt — negative result, reported.)
2. **Scalar θ·u directional parameterization**: one parameter — no per-logit v̂ decay, so a slingshot cycle is structurally impossible.
3. **Linear model on amplified input** (shipped): minimal faithful setup — the paper's mechanism emerges.

## Measured result (step 25, margin 26.60 — past the cliff)

| | native CE | robust CE |
|---|---|---|
| loss | **0.0 (exactly)** | 1.151e-12 (the true e^{−m}) |
| target gradient | **0.0 (exactly)** | 1.4e-11 |

Both configs then return to margin ≈ 7.8 (weight-decay equilibrium). The native collapse signature (loss = 0 AND target gradient = 0 exactly, at a representable e^{−m} = 2.8e-12) is the paper's Softmax Collapse in a training loop; the fixed loss/gradient track e^{−m} through the same window. Loss-jump counts alone (2 vs 2) do NOT discriminate — the cliff-window values do (a summary-metric lesson recorded in the defect ledger).

## Limitations of the experiment

- Single seed, single configuration, 2000 steps, K=2, linear model — far smaller than the paper's grokking benchmarks (1-layer Transformer, 10k epochs, K=31/113).
- The margin crosses the cliff only transiently (overshoot), unlike the paper's sustained saturation — the collapse signature is still captured, but the repeated-spike cycle of Fig 2a is not reproduced in this bounded run.
- fp32 only; ε fixed at 1e-8 for the headline (ε=1e-12 rows in the CSV).
- No claim is made beyond: the fixed implementation's loss/gradient remain mathematically correct in a training loop where the native implementation's collapse is observable.
