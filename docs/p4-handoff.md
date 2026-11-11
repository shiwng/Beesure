# P5 Handoff — Productization & Release Readiness (prepare-only; written at P4 completion)

P4 delivered an optimized, fully verified implementation at commit `1b20bc8` (main). P5 scope: final productization — packaging, user documentation, compatibility validation, and release readiness. **Do not re-do P3/P4 correctness or performance work; extend and validate it.**

## State at handoff
- v0.1.0, 4 public ops, 1969 tests + doctests green with `-W error`, 4 examples, benchmark harness + artifacts, measured cliffs + slingshot experiment committed, MPS fp32/bf16 verified, fp16 rejected by policy, torch.compile documented (works, slower, not a default).
- Known limitations: docs/known-limitations.md (14 items) — all current.

## Prioritized P5 checklist
1. **T5.1 Supported-platform matrix validation** (P3/P4 ran macOS arm64 only): install + full suite on (a) Windows (the project's original stated target), (b) Linux x86-64 + CUDA if available, (c) Python 3.10–3.14 matrix (declared `>=3.10`, tested only on 3.15). Objective criterion: suite green on each declared combination or the combination is removed from the README claims.
2. **T5.2 Packaging & release artifacts**: wheel build (`python -m build`), sdist install test in a fresh venv (not editable), dependency pin review (`torch>=2.0` — verify oldest-supported behavior or raise the floor), version decision (0.1.0 vs 0.2.0 given P3/P4 changes), LICENSE decision (still absent — owner must choose, blocked on license approval).
3. **T5.3 User documentation pass**: quickstart in README verified verbatim on a fresh install; tutorial-level example (the 4 examples are demos, not tutorials); API reference completeness check against `docs/api-contract.md`; explicit unsupported-behavior list in the README (fp16, double-backward, MPS fp64, mixed dtypes).
4. **T5.4 Error-message & validation final review**: contract test sweep over every documented error (mission §11 list) on a fresh interpreter; ensure stable message fragments.
5. **T5.5 CI pipeline**: GitHub Actions (or equivalent) running the suite on push for the validated matrix; doctests wired (`--doctest-modules src`); benchmark smoke job (quick mode) to catch perf regressions coarsely.
6. **T5.6 Repository hygiene**: move `research/` decision on shipping (currently ships in repo — fine for transparency; consider marking dev-only), `.gitignore` review, tag the release commit, changelog (P1→P4 history condensed).
7. **T5.7 Release-blocking defect sweep**: rerun `docs/p3-defect-ledger.md` + P4 dispositions against the final code; confirm no regression re-opened.

## Incomplete work inherited from P4 (explicit)
- torch.compile is documented but NOT a supported fast path (slower at measured shapes); a `capture_scalar_outputs` investigation could remove the graph break — optional, low priority.
- MPS fp64 and fp16 remain unsupported/rejected (torch limitation / policy).
- Benchmark artifacts are macOS-arm64-specific; cross-platform numbers require T5.1 hardware.
- `benchmarks/run.py` thread settings are recorded but not pinned — pin via env in CI for reproducible numbers.

## Acceptance criteria for P5
Suite green on every declared platform; wheel installs and imports on a fresh interpreter; README claims map 1:1 to verified behavior; every documented limitation still accurate; release tag + changelog present; no Critical/High defects open.
