# PROJECT STATUS — RobustSoftmax

Last updated: 2026-11-11 (P5 execution — productization & release readiness).
Current phase: **P5 — NOT RELEASE READY (one rebuild away)**: all engineering gates pass; the sole release blocker is the LICENSE decision, which requires owner authorization (options presented: MIT recommended / Apache-2.0 / BSD-3; deliberately not chosen for the owner per mission M2).

## Milestone tracker (mission §15 — statuses evidence-backed, no invented percentages)

| ID | Milestone | Status | Evidence |
|---|---|---|---|
| R0 | Repository / environment inspection | VERIFIED | Empty workspace found → project created; env audit below; no user work overwritten |
| R1 | Complete paper reading | VERIFIED | docs/paper-analysis.md (10/10 pages, 13/13 checklist) |
| R2 | Mathematical comprehension + independent verification | VERIFIED | verify_core.py **29/29** + verify_ce_grad_torch.py + verify_edge_cases_torch.py **8/8**; independent agent re-derivation from the paper alone found **no discrepancies** and reproduced all oracle logs byte-identically (agent-reports/math-verification.md) |
| R3 | Erratum investigation | VERIFIED | RISK-001 confirmed with real torch autodiff; **RISK-012 measured** (unguarded Eq 9 NaNs at extreme δ — two independent constructions) and **RISK-013 discovered** (no live autograd through log(p); no_grad rule added to architecture/p2-handoff); agent-reports/edge-case-investigator.md + orchestrator verify_edge_cases_torch.py 8/8 |
| R4 | PyTorch/JAX framework research | VERIFIED | agent-reports/framework-researcher.md: torch 2.15.0 (cp315 wheel) installed + probed; both bugs reproduce; where-NaN hazard confirmed; custom-gradient patterns verified |
| R5 | Literature review | VERIFIED (agent-run + orchestrator scan) | implementation-research.md §8 + agent-reports/literature-analyst.md: **5 ecosystem implementations** now catalogued (PyTorch draft PR #202049 hard-only; softmax1p collapse-only; barron-softmax-fix both-bugs; **Maaz's softmax-fix both-bugs torch+JAX**; **Liger-Kernel PR #1555 open, kernel-scoped, partial soft-target**) + citation landscape (3 citing papers, no rebuttals) + formulation lineage (Blanchard 2021 → Maaz 2026 → Barron v3 log1p). Positioning: engineering completeness, no novelty claims. |
| R6 | Numerical contract / edge-case matrix | VERIFIED | docs/edge-case-matrix.md (30 rows) |
| R7 | Architecture / API | VERIFIED | docs/architecture.md |
| R8 | Test & benchmark plans | VERIFIED | docs/testing-strategy.md, docs/benchmark-plan.md |
| R9 | Multi-agent independent review | VERIFIED | 4 reviews completed: Architect (APPROVED WITH CHANGES — 5 blocking spec defects, all fixed), Independent Auditor (ISSUES FOUND — 1 High algebra slip fixed + 4 verification blind spots closed via verify_ce_grad_torch.py), egm-implementation-readiness (READY WITH CHANGES — tolerances/oracle/ordering pinned), egm-comprehension (COMPREHENSIBLE WITH GAPS — notation glossary + evidence pointers added). Reports: docs/agent-reports/. Research agents 1/3/4 hit plan quota limits; critical scopes covered by orchestrator (attributed honestly). |
| R10 | P1 handoff | VERIFIED | Final report delivered in session; docs/p2-handoff.md = exact P2 task list T2.0–T2.8 with ratified defaults, binding tolerance/oracle policy, and trap list |

## Environment (audited, not assumed)

- macOS 27.2 (darwin 27.2.0), **Apple M5, 10 cores, 16 GB RAM**, 197 GB free disk. **Not Windows 11** as mission anticipated — documented discrepancy; CPU-first unaffected; CUDA unavailable (MPS at most, P4 concern).
- Python 3.15.2 (Homebrew `/opt/homebrew`), pip 26.2.2. **No system packages installed.**
- Project venv `.venv`: **torch 2.15.0 (cp315 wheel) + numpy 2.5.4** installed (controlled, documented; RISK-008 resolved). MPS present; fp64 is CPU-only. JAX not installed (P4 concern).
- Workspace was empty; paper PDF preserved at `papers/arXiv-2610.31642v3.pdf` (v3, 29 Oct 2026 — watermark verified).

## Multi-agent status

| Agent | Role | Status |
|---|---|---|
| 1 | Numerical Mathematician (independent derivation + numeric checks) | FAILED (plan quota) — critical scope covered by orchestrator's 29/29 suite |
| 2 | Framework Researcher (PyTorch probes, wheel availability) | **DONE** — report in docs/agent-reports/framework-researcher.md |
| 3 | Edge-Case/Erratum Investigator | FAILED (plan quota) — critical scope covered by orchestrator (verify_erratum_torch.py: real-autodiff NaN repro, tied maxima, K=1, all-(−inf)) |
| 4 | Literature Analyst | FAILED (plan quota) — critical scope covered by orchestrator web research (implementation-research.md §8) |
| 5 | Architect review (R9) | **DONE** — APPROVED WITH CHANGES; 5 blocking spec defects found and integrated (mask-shape spec, guarded soft-target branch, target-shift disambiguation, Function-primary, extreme-δ row 31) |
| 6 | Independent Auditor (R9) | RUNNING |
| 7–8 | egm implementation-readiness / comprehension review (R9) | PENDING after Auditor |

## Known blockers / open questions

- **RELEASE BLOCKER: license decision** — no LICENSE file ships (correctly documented, not silently closed); publication must wait for the owner's choice. Everything else is release-grade (P5-M15 independent audit).

1. ~~torch wheel for Python 3.15~~ RESOLVED: torch 2.15.0 cp315 wheel installed cleanly. Packaging still needs a supported-Python matrix decision (P2 T2.0).
2. Research agents 1/3/4 exceeded the plan's quota limit mid-task; their critical scopes were completed by the orchestrator and are documented in the R2/R3/R5 rows above. Nothing claimed as agent output was produced by the orchestrator without attribution.
3. bf16 guarantees require real-backend validation (P1 used RNE emulation + torch bf16 probes; property tests on real bf16 land in P2/P3).
4. P2-start design decisions listed in docs/p2-handoff.md (fp16 policy, fully-masked-row policy, compile+Function composition) — resolved at P2 start per the handoff.


---

# P2 MILESTONE TRACKER

| Milestone | Status | Evidence |
|---|---|---|
| P2-M0 state recovery | VERIFIED | repo inspected (P1 docs intact, src/tests empty); env re-audited (docs/environment.md) |
| P2-M1 interface freeze | VERIFIED | docs/api-contract.md (ratified P1 defaults encoded; deviations: none from P1) |
| P2-M2 package skeleton | VERIFIED | pyproject.toml v0.1.0, src layout, editable install, pip check clean |
| P2-M3 stable softmax | VERIFIED | log_softmax/softmax + mask semantics; cliff/erratum/tie tests |
| P2-M4 hard-target CE | VERIFIED | Eqs 6-7; closed-form grad test 50 draws; target-not-max; reductions |
| P2-M5 soft-target CE | VERIFIED | Eq 9 custom backward; exact-zero equality grads (3 dtypes); teacher grad exact; gradcheck |
| P2-M6 shared numerics + erratum | VERIFIED | numerics.py; all-(−inf) rows raise; −inf excluded-class semantics; RISK-001 regression |
| P2-M7 autograd integration | VERIFIED | gradcheck fp64 (hard CE; soft CE student+teacher); training-loop tests |
| P2-M8 regression suite | VERIFIED | 61 tests green with -W error (pytest.ini testpaths=tests) |
| P2-M9 examples | VERIFIED | 3 examples executed (outputs recorded); docs use executed snippets |
| P2-M10 packaging | VERIFIED | editable install; pip check; compileall; import check |
| P2-M11 independent review | VERIFIED | math-fidelity review: FAITHFUL WITH NOTES → Major dead-row bug found+fixed (agent-reports/math-fidelity-review.md); code audit: PASS WITH FINDINGS → all 8 findings fixed, 11 gap tests added (agent-reports/code-auditor-p2.md) |
| P2-M12 integration & acceptance | VERIFIED | 74/74 (tests + doctests) green with -W error; packaging clean; P3 handoff: docs/p3-handoff.md |

Commit trail: d06cda4 (P1 baseline) → 3a16cef (P2 implementation) → docs/review fixes.


---

# P3 MILESTONE TRACKER (all evidence-backed; agent reports in docs/agent-reports/)

| Milestone | Status | Evidence |
|---|---|---|
| P3-M0/M1 inspection + baseline | VERIFIED | docs/p3-baseline.md: 74/74 at 398f57e, clean tree, MPS built+available |
| P3-M2 mathematical derivation | VERIFIED | docs/p3-mathematical-properties.md (exact/approximate status per claim) |
| P3-M3 agent reviews | VERIFIED | 4 agents (math lead, numerical auditor, autograd specialist, test-quality auditor); reports archived; findings = ledger P3-1..P3-8 |
| P3-M4 property tests | VERIFIED | tests/property/test_generated.py: 1865 deterministic cases, seeded, bounded |
| P3-M5 adversarial corpus | VERIFIED | tests/numerical/test_adversarial.py: measured cliffs (archived+validated), families B-Z |
| P3-M6 autograd verification | VERIFIED | upstream-grad contracts (none/sum/mean x rank/dim), aliasing vs distinct leaves, double-backward characterization |
| P3-M7 dtype/API contract | VERIFIED | mixed-dtype rejected; fp16 policy tested; docs/api-contract.md updated |
| P3-M8 backend matrix | VERIFIED | tests/backend/test_mps.py 7/7; docs/p3-dtype-backend-matrix.md (MPS fp64 = torch limitation) |
| P3-M9 optimizer experiment | VERIFIED | examples/optimizer_interaction.py: native loss/grad bitwise 0 at m=26.6 vs robust 1.15e-12/1.4e-11; 2 negative parameterizations honestly recorded |
| P3-M10 traceability | VERIFIED | docs/edge-case-matrix.md + p3-mathematical-properties.md (claim -> test mapping) |
| P3-M11 fixes + regression | VERIFIED | docs/p3-defect-ledger.md: 1 High fixed, 15 findings dispositioned, each with regression |
| P3-M12 independent final review | VERIFIED | Agent 12: P3 COMPLETE WITH LIMITATIONS; 3 flagship claims probe-verified |
| P3-M13 final validation | VERIFIED | 1969 passed + 8 skipped with -W error incl. doctests; pip check; compileall; 4 examples exit 0 |
| P3-M14 P4 handoff | VERIFIED | docs/p3-handoff.md (performance baseline + deferred optimization tasks) |
