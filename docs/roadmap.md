# Roadmap — RobustSoftmax

Five engineering phases + independent security audit (mission §14). Status markers: NOT STARTED / IN PROGRESS / VERIFIED (evidence required).

## P1 — Research & Architecture (CURRENT — this delivery)
- [x] R0 environment/repo audit (VERIFIED: docs + PROJECT_STATUS.md)
- [x] R1 paper reading, all 10 pages, 13/13 checklist (VERIFIED: paper-analysis.md)
- [x] R2 math verification, 29/29 checks (VERIFIED: mathematical-foundations.md + research/verification/)
- [x] R3 erratum mechanism analysis + RISK-001 (VERIFIED: numerical-failure-analysis.md; autodiff repro pending agent)
- [x] R6 numerical contract, 30-row matrix (VERIFIED: edge-case-matrix.md)
- [x] R7 architecture/API (VERIFIED: architecture.md)
- [x] R8 testing + benchmark plans (VERIFIED: testing-strategy.md, benchmark-plan.md)
- [~] R4 framework research (agent running; PyTorch wheel availability on Py3.15 = open question)
- [~] R5 literature/novelty scan (agent queued — concurrency limit)
- [~] R9 independent review (review batch scheduled after agents)
- [ ] R10 P1 handoff (this report)

## P2 — Core Implementation (next)
Entry criteria: R4/R5 agents integrated; review batch findings addressed.
Tasks (each with verify step):
1. `pyproject.toml` + package skeleton; resolve Python/torch version matrix (T2.0; verify: `pip install -e .` clean).
2. `numerics.py` validation + safe-shift helper (T2.1; verify: unit tests on invalid inputs raise).
3. `hard_target.py` log_softmax/softmax/CE port (T2.2; verify: paper Example 1 reproduction test green; zero-sum property).
4. `soft_target.py` Eq 9 port + gradient injection (T2.3; verify: paper Example 2 test; g exactly 0 at z_S=z_T).
5. Custom-gradient vs autograd.Function decision (T2.4; verify: double-backward behavior documented).
6. Masking + validation integration (T2.5; verify: RISK-001/002/003 regression tests green).
7. Backend cliff measurement harness (T2.6; verify: measured cliffs recorded per dtype; bf16 validated on real backend, not emulation).
8. Basic regression suite from testing-strategy.md §3 fixtures (T2.7; verify: suite green on CPU fp32/fp64/bf16).
Exit: functioning CPU-first library, no optimized kernels yet, honest README.

## P3 — Correctness & Reliability
Full property suite (Hypothesis), adversarial cases, erratum fuzzing, optimizer-interaction smoke test (small Adam loop demonstrating spike-vs-smooth on a toy grokking task — optional, bounded), classification + distillation examples, defect fixing. Exit: CI gate green; edge-case-matrix traceability complete.

## P4 — Performance & Research
Benchmarks per benchmark-plan.md; profiling; optimization ladder (allocations → reductions → layouts → torch.compile → Triton → CUDA if justified); optional JAX backend; E4/E8 research items. Reject any change failing correctness or lacking measurable value.

## P5 — Integration & Release
Defect resolution; clean install on fresh venv; full suite; reproducible benchmark artifacts; documentation pass; versioned release candidate; Windows validation checklist; independent engineering review.

## P6 — Independent Security Audit (separate, after P5)
Dependencies/supply chain, packaging/build workflow, benchmark scripts, input handling (tensor validation DoS surface), unsafe serialization/execution absence, CI secrets, repo hygiene. Audit does not replace numerical correctness testing.
