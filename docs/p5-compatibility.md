# P5 Compatibility Matrix (M5/M6) — evidence-based

Categories: **TESTED** (executed on this machine), **EXPECTED-TO-WORK** (CI will validate; no known blocker), **UNSUPPORTED** (rejected by policy or torch limitation), **NOT TESTED** (no evidence — do not rely on).

## Python

| Version | Status | Evidence |
|---|---|---|
| 3.15.2 | TESTED | full dev environment; entire suite (1970 items) green |
| 3.12 / 3.13 | EXPECTED-TO-WORK | CI matrix (.github/workflows/ci.yml) runs the full suite on these versions; syntax/API used is ≥3.10-compatible |
| 3.10 / 3.11 | NOT TESTED | declared `>=3.10` in packaging; CI matrix starts at 3.12 (runner availability) — use at own risk until CI evidence accumulates |
| < 3.10 | UNSUPPORTED | `requires-python = ">=3.10"` |

## PyTorch

| Version | Status | Evidence |
|---|---|---|
| 2.15.0 | TESTED | full suite + benchmarks |
| ≥ 2.0 | EXPECTED-TO-WORK | declared dependency floor; APIs used (log1p/expm1/take_along_dim/scatter_/autograd.Function/MPS sync) exist in 2.x; NOT verified on 2.0–2.14 |

## OS / backend

| Platform | CPU | MPS | CUDA | Evidence |
|---|---|---|---|---|
| macOS arm64 (27.2, M5) | **TESTED** (whole suite) | **TESTED** fp32/bf16 (7-test matrix) | n/a | this machine |
| macOS fp64 | TESTED (CPU only) | UNSUPPORTED | n/a | torch limitation (test_mps_fp64_unsupported_documented) |
| Windows | EXPECTED-TO-WORK | — | NOT TESTED | CI windows-latest job runs the full suite (pure-Python over torch ops; no platform-specific code found in the M6 static audit: no os-specific paths, no subprocess, no hardcoded separators) |
| Linux | EXPECTED-TO-WORK | — | NOT TESTED (no CUDA runner) | CI ubuntu job |
| CUDA (any OS) | — | — | NOT TESTED | no CUDA hardware/runner; do not rely on it |

## Static cross-platform audit (M6)
`grep`-level inspection of `src/robustsoftmax/`: no OS-specific imports (`os.path` not used for dispatch; no `subprocess`; no hardcoded path separators; no environment-variable dependencies; no platform branches). The package is pure Python over torch operations — platform risk is confined to torch itself.

## Dtypes (ratified policy, unchanged)

| dtype | Status |
|---|---|
| fp64 / fp32 / bf16 | TESTED (CPU; bf16+fp32 on MPS) |
| fp16 | UNSUPPORTED — rejected by policy (`NotImplementedError`); 1e-8-scale differences quantize to zero |

## bf16 accuracy envelope
Near-equality gradient accuracy ≈1.7e-2 relative (measured envelope, pinned by test at 2e-2) — a dtype limit, documented, not hidden.
