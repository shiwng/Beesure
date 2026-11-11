# P3 Dtype / Backend / Device Matrix

Evidence-based (every cell points to a test). CPU is the mandatory reference backend; MPS is genuinely available on this machine and tested; fp64 on MPS is a torch-level limitation.

## Per-operation dtype/device support

| Op | fp64 CPU | fp32 CPU | bf16 CPU | fp16 (any device) | fp32/bf16 MPS | fp64 MPS |
|---|---|---|---|---|---|---|
| softmax | PASS (property suite) | PASS | PASS | **REJECTED** `NotImplementedError` (tests/unit/test_api.py::test_fp16_rejected) | PASS (tests/backend/test_mps.py) | UNSUPPORTED — torch raises TypeError (test_mps_fp64_unsupported_documented) |
| log_softmax | PASS | PASS | PASS | REJECTED | PASS | UNSUPPORTED (torch) |
| cross_entropy | PASS | PASS | PASS | REJECTED | PASS | UNSUPPORTED (torch) |
| soft_target_cross_entropy | PASS (gradcheck + generated) | PASS | PASS (equality exact; near-equality ~1.7e-2 rel measured envelope) | REJECTED | PASS (custom Function runs on MPS) | UNSUPPORTED (torch) |

## Dtype policy details

- **No hidden promotion**: outputs/gradients carry the input dtype end-to-end (tests/unit/test_api.py::test_dtype_preserved, parametrized).
- **Mixed student/teacher dtypes**: rejected with `ValueError` (tests/numerical/test_cancellation.py::test_mixed_dtype_rejected) — ratified contract, no silent promotion.
- **fp16 policy**: rejected by ratified v0 decision (1e-8-scale differences quantize to 0); tested at the public boundary on CPU and MPS.
- **Targets**: integer tensors only (float/bool → TypeError); range [0, K) → ValueError; shape must equal logits-without-class-dim.
- **Masks**: boolean only (TypeError otherwise); shape-preserving broadcast validation (ValueError on reinterpreting dims).
- **Temperature**: positive Python scalar; bool/tensor/zero/negative → ValueError.
- **Devices**: output/gradient device preserved (asserted in MPS tests); no silent `.cpu()`/dtype cast anywhere in the library.

## Device-mismatch policy

Mixing devices across student/teacher (or logits/targets) surfaces torch's own error ("Expected all tensors to be on the same device") — P3 decision: torch's message is clear and the failure is loud; no redundant pre-check added (YAGNI, recorded in the defect-ledger discussion).

## Summary counts (this machine)

- CPU: 4 ops × {fp64, fp32, bf16} — full forward/backward/mask/reduction coverage via 1969 tests.
- MPS: 4 ops × {fp32, bf16} — forward/backward/mask/reduction/erratum/dead-row coverage via 7 dedicated tests (device-gated).
- MPS fp64: UNSUPPORTED (torch). fp16: REJECTED by policy. CUDA/Windows: NOT TESTED (P5).
