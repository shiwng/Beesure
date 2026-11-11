# P5 Acceptance Report — RobustSoftmax v0.1.0

Date: 2026-11-11 · Auditor: independent release-audit agent (P5-M15) + orchestrator execution

## Verdict: **NOT RELEASE READY — exactly one blocker remains**

**Sole blocker: the LICENSE decision requires owner authorization** (presented: MIT recommended / Apache-2.0 / BSD-3; deliberately not chosen for the owner per mission M2). Every engineering gate passes. Once the owner picks a license: add `LICENSE`, set the license field/classifier in pyproject, rebuild the artifacts, re-run the clean-install probe (~5 minutes) — then the verdict becomes RELEASE READY.

## Verified state

| Gate | Status | Evidence |
|---|---|---|
| P4 baseline + numerical guarantees reproduced | PASS | 1970 passed + 8 skipped, `-W error`, doctests included (independently re-run at HEAD `8cce500`) |
| Package metadata | PASS | Name robustsoftmax, v0.1.0, `torch>=2.0` only, no license field (matches blocker), METADATA verified in the rebuilt wheel |
| Wheel + sdist built from HEAD | PASS (rebuilt) | `robustsoftmax-0.1.0-py3-none-any.whl` sha256 `77122a0b…`, `.tar.gz` sha256 `cf07497a…`; contents = 4 modules + metadata only; long_description = current release README (verified: Quickstart/Support-matrix/1,974-count present) |
| Clean-environment installs | PASS | Wheel and sdist each installed into fresh venvs; imports resolve from site-packages, NOT the repo; all 4 ops + flagship probes executed from the installed wheel |
| Public API + examples | PASS | 4 ops audited (docs/p5-api-audit.md); README quickstart verified verbatim; 4 examples exit 0 |
| Compatibility claims | PASS (scoped) | docs/p5-compatibility.md: TESTED / EXPECTED-TO-WORK (CI-validated) / UNSUPPORTED / NOT TESTED categories; Windows/Linux via CI matrix; CUDA NOT TESTED; fp16 REJECTED; MPS fp64 UNSUPPORTED (torch) |
| CI | PASS (config) | .github/workflows/ci.yml: ubuntu/macos/windows × py3.12/3.13 + build/clean-install job; no secrets; no continue-on-error; actions tag-pinned |
| Docs | PASS | README (release framing, honest scoping), CHANGELOG 0.1.0 (counts corrected), api-contract, numerical-behavior (OPT-1 tolerance-parity documented), known-limitations (14 items) |
| Performance claims | PASS (scoped) | P4 evidence cited with exact workloads/environment; slower-than-native disclosed; attribution corrected (OPT-1 ≈2.1× of the 4.12×) |
| Flagship probes (rebuilt wheel) | PASS | (a) dead-row equality exactly [0,0,0]; (b) hard-CE sum bitwise 0.0; (c) fp16/+inf contracts fire |
| Hygiene | PASS (one item fixed) | Personal-path log untracked + gitignored; no credentials; clean tree at `8cce500` |
| **LICENSE** | **BLOCKED (owner)** | No LICENSE file; no license metadata — deliberate per mission M2; documented in PROJECT_STATUS.md Known-blockers |
| Security audit (P6) | NOT PERFORMED | Separate phase by design — the release must not claim it |

## Publication steps (owner actions, in order)
1. Choose and commit the license (MIT recommended): add `LICENSE`, set `license = {text = "MIT"}` + classifier in pyproject.
2. Rebuild: `python -m build` (artifacts pick up the license metadata automatically).
3. Optional: push to GitHub — CI (.github/workflows/ci.yml) validates ubuntu/macos/windows × py3.12/3.13 on push.
4. Tag `v0.1.0` and publish (`python -m twine upload dist/*` — requires PyPI credentials; owner-authorized only).
5. Commission P6 (independent security audit) before or immediately after public announcement.

## Reproduce
```
python -m build
python -m venv /tmp/verify && /tmp/verify/bin/pip install dist/robustsoftmax-0.1.0-py3-none-any.whl
/tmp/verify/bin/python -c "import robustsoftmax as rs; print(rs.__version__)"
.venv/bin/python -m pytest -q -W error --doctest-modules src tests
```

## Artifact hashes (rebuilt from `8cce500`)
- `robustsoftmax-0.1.0-py3-none-any.whl` — sha256 `77122a0bcb36ab70d96173fe87c250ab2b0a72ab7ab61c59dbf52970690cc398` (13,891 B)
- `robustsoftmax-0.1.0.tar.gz` — sha256 `cf07497aef40a4bc2e108b6412bb99c38c671a888696c68a4fcb64593e85ae7a` (14,046 B)
