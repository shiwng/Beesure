# Risks & Limitations — RobustSoftmax

## Technical risks (full mechanisms and authoritative register: numerical-failure-analysis.md §4 — RISK-001–012)

| ID | Risk | Severity | Mitigation | Status |
|---|---|---|---|---|
| RISK-001 | NaN gradients via `softplus(log s)` at s=0 (paper erratum) | High — silent training poison | `log1p(s)` only; mandatory regression test P2/P3 | mechanism verified (P1) |
| RISK-002 | `torch.where` gradient NaN through singular unselected branches | High in PyTorch port | safe-shift masking design; dedicated test | analysis; P2 empirical confirm |
| RISK-003 | All-(-inf) rows / degenerate normalization | Med | raise ValueError; documented policy | decision proposed, P2 confirm |
| RISK-004 | Framework cliff drift (fusion, FTZ, backend exp/log differences) | Med | per-backend measured-cliff tests | P2 task |
| RISK-005 | fp16 out of paper scope (FTZ, narrow exponent) | Med | explicit support-or-reject decision | P2 task |
| RISK-006 | Temperature interacts with cliffs (guarantees on m/T) | Low-Med | divide once, document scaled guarantee | designed in |
| RISK-007 | Zero-sum correction residual at dtype edges | Low | pinned by property tests per dtype | verified fp32/fp64 (P1) |
| RISK-008 | PyTorch 3.15 wheel availability for torch (dev env Python 3.15.2) | Med (env) | **RESOLVED P1**: torch 2.15.0 cp315 wheel installed cleanly |
| RISK-009 | Upstream PyTorch merges #202049 (hard-target fix native) → overlap with our hard-target ops | Med (positioning) | **no import-time probing**; optional explicit capability-check function; document overlap; differentiate on soft-target backward + masking + contract | identified P1 (literature scan) |
| RISK-010 | torch.compile/Inductor reassociation can silently undo the fix (reported for torch 2.11 CPU by barron-softmax-fix) | High (silent wrongness) | compile-parity tests: fixed ops under torch.compile must match eager to fp tolerance; document supported compile modes; autograd.Function composition (graph break vs allow_in_graph) answered in T2.8 | identified P1 |
| RISK-011 | Overflow in rearranged backward forms under extreme upstream gradients (PR #202049 reviewer found `sum − grad` → −inf) | Med | P2 design check: our `shifted − log1p(s)` autodiff must be overflow-tested with |grad| up to fp32 max | identified P1 |
| RISK-012 | Soft-target interior term `Σ p·expm1(d)` NaNs upstream of the |s| fallback at extreme δ (Architect finding #4 — docs/agent-reports/architect-review.md) | **High — MEASURED** (two independent torch constructions reproduce NaN grads; edge-case-investigator.md) | guarded s_safe form + zero-weight-excluded interior LSE (matrix row 31); extreme-δ fixtures ±50/±100 | measured P1 | 
| RISK-013 | No live autograd through `log(p)` at p = 0 — NaN even with the Eq-9 guard (log backward −1/0 = −inf × masked grad) | **High — MEASURED** (edge-case agent) | s/g computed under no_grad in the Function backward; invariant + regression test | measured P1 |

## Honest limitations of the underlying research (inherited)

1. **Scale of evidence.** All training-dynamics claims (slingshot elimination, grokking speedup, distillation stability) come from small modular-arithmetic tasks (1-layer Transformers, 2-layer MLPs, ≤113 classes). The paper itself says extreme margins and near-zero student–teacher gaps are "uncommon in standard large-scale training".
2. **m\* ≈ log(1/ε) is an approximation** (assumes λ|θ| ≪ 1, |g| ∝ e^{-m} regime), not a universal guarantee; ε=0 and λ=0 have no equilibrium.
3. **Cliff values are approximate** and backend-dependent; they derive from round-to-nearest at 1.0 and can shift with kernel implementation.
4. **bf16 emulation caveat:** our P1 bf16 checks use RNE emulation in fp32; real bf16 hardware may flush subnormals. Backend validation required before documenting bf16 guarantees (P2).
5. **fp16 is unaddressed by the paper** — we must either measure or refuse, never assume.
6. **Underflow is a floor, not a fix:** below exponent underflow (fp32 m ≈ 87+), even fixed gradients go to 0.

## Project-level limitations (current state)

- P1 only: **no library code exists yet** — README/API/analysis documents describe verified research and a designed-but-unimplemented contract. Nothing may claim working functionality until P2 lands with tests.
- No git history yet (repo not initialized — P2 task), no CI, no packaging.
- Local environment is macOS/Apple Silicon: CUDA numbers cannot be produced here; Windows 11 (mission's expected target) untested — CPU-first code should be portable, but Windows validation is a P5 checklist item.
- Multi-agent P1 coverage: 2 of 4 planned research agents ran into a platform concurrency limit and are queued (edge-case/erratum, literature) — their findings will be integrated when they run; the orchestrator's own verification (29/29) covers the core math meanwhile.

## What would make us wrong (falsifiers to watch)

- A backend where the fixed implementation's gradient is *less* accurate than standard below the cliff (would contradict the mechanism — investigate immediately).
- A real workload where exact-zero gradient at z_S = z_T hurts (e.g., if a nonzero residual were load-bearing in some pipeline).
- Evidence that slingshot spikes have a second cause independent of collapse (Liu et al. 2026 suggests precision interplay — our fix addresses one mechanism only).
