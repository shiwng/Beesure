# P4 Optimization Decisions (M4/M5/M6/M7/M8)

Each optimization with hypothesis, measurement, decision, and preserved guarantees. Raw artifacts: `benchmarks/results/p4_bench_preopt.csv/.json` (before), `p4_bench.csv/.json` (after).

## OPT-1 — Layout-aware log-softmax core (M4, ACCEPTED)
- **Hypothesis (from profiling, not intuition)**: class-dim reductions along a non-last dim hit a slow strided CPU kernel — argmax was 71.9% of profiled time (28.5ms/39.6ms, 712µs/call) on (2,3,5000) dim=0.
- **Change**: `log_softmax_core` computes on a moved-contiguous class-last tensor when the class dim is not last, and moves the result back. Values/gradients unchanged (layout only).
- **Measured**: worst case 3.851 → 1.637 ms (2.35×) standalone; 4.12× end-to-end in the matrix; log_softmax fwd 0.967 → 0.331 ms.
- **Numerical risk**: none — same ops, different memory layout. Verified: dead-row equality exact, M11 corner exact, full P3 suite green after the change.
- **M10 amendment (measured)**: on MPS the moved-contiguous copy cost more than it saved at medium shapes (up to 2.4× regression) → **device-gated to CPU** (`z.is_cpu`), where the pathology was profiled. MPS reverts to the direct path; MPS medium-bf16 re-measured at/below pre-opt levels.

## OPT-2 — Save forward probabilities in ctx (M4, ACCEPTED)
- **Hypothesis**: the backward recomputed two log-softmax chains + two exps that the forward already computed (P3 handoff priority 1).
- **Change**: `ctx.save_for_backward(z_S, z_T, p, log_q)`; backward reads them instead of recomputing. Memory cost: 2 extra input-sized tensors held between forward and backward (bounded by input size; documented trade-off).
- **Measured**: worst case 1.637 → 1.084 ms; matrix-wide soft-CE improvements 1.5×+ (fp64 large: 30.4 → 20.0 ms).
- **Preserved guarantees**: dead-row routing, shared evaluation, RISK-013 no_grad rule (backward still reads saved tensors under no_grad), T=1 version-guard (unchanged), aliasing semantics (verified by suite).

## OPT-3 — Scalar LSE gate (M5, ACCEPTED)
- **Hypothesis**: the per-row interior select computed the weighted-LSE fallback unconditionally (~5 ops) even when every row takes the log1p path.
- **Change**: `if bool(torch.isfinite(A).all()): interior = log1p(A) else: <per-row select>`. **Safety argument**: the gate only skips computing a value the per-row select then discards — the returned tensor is bit-identical in both regimes (no precision-profile change, unlike the P2 batch-level variant that switched ALL rows' formula).
- **Measured**: 1.084 → 0.972 ms standalone; overflow corner still exact ([-1, 1, 0]).
- **Risk assessment**: the gate condition (`isfinite(A).all()`) is exactly the row-31 routing condition — it cannot miss a known failure (A=inf is the only trigger for the LSE path).

## NO-GO — torch.compile as a default path (M6, DOCUMENTED)
- Measured: compiled steady-state 1.45–2.45× SLOWER than eager at representative shapes; parity exact (2.2e-10); graph breaks from validation scalar checks (`bool(bad.any())` → Tensor.item()).
- Decision: eager remains the default and only advertised path; compile compatibility documented (works, exact parity, slower here). No dispatch layer added (YAGNI).

## NO-GO — custom kernels / Triton / CUDA (M8, DOCUMENTED)
- This project's environment is Apple Silicon (MPS/Metal). Triton does not target MPS; CUDA is unavailable. No profiled bottleneck leaves ≥2× headroom reachable by a supported custom-kernel route (post-OPT ratios are 2.9–7.9× native, and the remaining gap is the correctness work itself). Decision: continue with PyTorch-level optimizations only; revisit only if a supported backend (CUDA) becomes a real deployment target with profiling evidence.

## PRESERVED (explicitly verified after each change)
Dead-row equality exact-zero (distinct leaves) · M11 teacher-underflow corner [−1, 1, 0] · shared softmax evaluation (no ULP-split evaluations reintroduced) · bitwise-zero hard-CE gradient sums · measured cliff transitions · bf16 envelope 1.7e-2 · masks/reductions/rank/dim contracts · T=1 version guard. Full P3 suite green after every optimization (1969 passed, 8 skipped, -W error).
