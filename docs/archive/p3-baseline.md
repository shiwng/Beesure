# P3 Baseline — P2 reproduction (M0/M1)

Recorded 2026-11-11. All commands run from the repository root with the project venv.

## Repository state at P3 start
- Branch `main`, HEAD `398f57e` ("P2-M12: PROJECT_STATUS finalized"), **clean working tree** (verified `git status --short` empty).
- P2 commit trail intact: `d06cda4` → `3a16cef` → `bca715c` → `a833119` → `2a9a1cf` → `d3be08f` → `398f57e`.

## Environment (re-verified, not assumed)
| Component | Value |
|---|---|
| Python (venv) | 3.15.2 |
| torch | 2.15.0 (CPU+MPS build) |
| CUDA | False |
| MPS | built=True, available=True |
| pytest | 9.2.0 |
| numpy | 2.5.4 |
| Machine | Apple M5, 10 cores, 16 GB unified (macOS 27.2, arm64) |

## Baseline reproduction (all commands executed, output inspected)
| Command | Result |
|---|---|
| `.venv/bin/python -m pytest -q -W error --doctest-modules src tests` | **74 passed** in 1.05 s — matches the P2 report |
| `.venv/bin/python -m pip check` | "No broken requirements found" |
| `.venv/bin/python -m compileall -q src` | exit 0 |
| `.venv/bin/python -c 'import robustsoftmax; print(...)'` | import OK, editable path → `src/robustsoftmax/__init__.py` |
| examples (P2 execution) | classification 100% acc; distillation drift 0.000e+00 vs 1.895e-03; extreme-margins table rendered |

**Baseline classification: no failures** — zero environment, dependency, regression, test, or source defects at P3 start. P2 acceptance state reproduced exactly as reported. The P3 defect ledger therefore starts empty and accumulates only P3 findings.
