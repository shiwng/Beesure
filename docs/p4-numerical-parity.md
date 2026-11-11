# P4 Numerical Parity & Backend Matrix (M9/M10)

## Differential parity (pre- vs post-optimization)

Every optimization was gated on the **full P3 suite** (1969 tests + doctests, `-W error`) plus targeted corner probes:

| Guarantee | Status after P4 | Evidence |
|---|---|---|
| Dead-row equality → exactly [0.0, 0.0, 0.0] student grad (distinct leaves) | PRESERVED (verified after OPT-1, OPT-2, M5) | test_cancellation.py::test_dead_row_equality_exact_zero_regression + live probes |
| Hard-CE gradient sum bitwise 0.0 at fp32 margin 25 | PRESERVED (re-probed post-OPT) | test_paper.py::test_example1..., adversarial zero-sum family |
| Slingshot signature (native 0/0 vs robust nonzero past cliff) | PRESERVED | optimizer_interaction.csv step 25 rows |
| Measured cliffs (fp64 36.09 / fp32 15.99 / bf16 5.55 ±1.0) | PRESERVED (validating test green) | cliff_transitions.json + validating test |
| bf16 near-equality envelope ~1.7e-2 rel | PRESERVED | test_bf16_near_equality_measured_ceiling |
| M11 teacher-underflow corner [−1, 1, 0] | PRESERVED | test_dead_row_routing_regression |
| Mixed-batch dead+healthy rows | PRESERVED | test_mixed_dead_and_healthy_rows |
| Reductions/masks/rank/dim contracts | PRESERVED | property suite (1865 cases) + adversarial upstream-grad tests |
| T=1 version guard fires on mutation | PRESERVED | test_temperature_1_mutation_guard_fires |

No tolerance was widened; no test was weakened or removed; the one behavior-adjacent change (per-row → gated LSE computation) is bit-identical by construction (the gate skips only a discarded value) and covered by the overflow-corner test.

## Backend matrix (post-P4)

| | CPU fp64 | CPU fp32 | CPU bf16 | MPS fp32 | MPS bf16 | MPS fp64 | fp16 any |
|---|---|---|---|---|---|---|---|
| softmax / log_softmax | PASS | PASS | PASS | PASS | PASS | UNSUPPORTED (torch) | REJECTED (policy) |
| cross_entropy | PASS | PASS | PASS | PASS | PASS | UNSUPPORTED (torch) | REJECTED |
| soft_target_cross_entropy | PASS | PASS | PASS | PASS | PASS | UNSUPPORTED (torch) | REJECTED |
| torch.compile | works, exact parity (2.2e-10), 1.45–2.45× slower — NOT a default path | | | works on MPS (smoke) | | n/a | n/a |
| Custom kernels | NO-GO (no supported route on Apple Silicon; no ≥2× profiled headroom) | | | | | | |

## Compile compatibility notes
- Works with exact eager parity on all public ops (P3 smoke + P4 measurement).
- Graph breaks from validation scalar checks (`bool(bad.any())`) — inherent to the validation-first design; documented, not hidden.
- Compiled steady-state was SLOWER than eager at measured shapes → compiled path is available but not recommended; no default change (mission M6).
