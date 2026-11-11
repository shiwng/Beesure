# Environment — RobustSoftmax development

Audited (not assumed). The mission anticipated Windows 11; the actual machine is macOS — commands below are adapted and cross-platform `python -m` forms are used throughout.

| Component | Value |
|---|---|
| OS | macOS 27.2 (darwin 27.2.0), arm64 |
| CPU | Apple M5, 10 cores |
| RAM / disk | 16 GB / 197 GB free |
| Python | 3.15.2 (Homebrew `/opt/homebrew`) |
| venv | `.venv/` (project-local; nothing installed system-wide) |
| torch | 2.15.0 (cp315 macOS arm64 wheel, CPU+MPS) |
| numpy | 2.5.4 (test/dev reference use) |
| pytest | 9.2.0 (dev extra) |
| CUDA | not available (Apple Silicon) |
| MPS | available; fp64 unsupported on MPS (torch limitation) |

Commands (from the repository root):

```
.venv/bin/python -m pip install -e .      # editable install
.venv/bin/python -m pytest -q             # full suite (61 tests)
.venv/bin/python examples/classification.py
.venv/bin/python examples/distillation.py
.venv/bin/python examples/extreme_margins.py
.venv/bin/python benchmarks/baseline.py
```

Windows 11 compatibility: the package is pure Python over torch ops (no compiled extensions, no platform-specific code); expected to work on Windows + CUDA, but per the honesty rule this is UNTESTED until validated on that platform (P5 checklist item).
