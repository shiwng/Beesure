# P3 Mathematical Properties — exact/approximate status per operation

Every advertised property with its domain, dtype scope, exact/approximate status, and the measured tolerance. Evidence: tests + agent reports (docs/agent-reports/). Signed-off tolerance conventions live in `testing-strategy.md §0` and the property-suite header.

## Legend
E = exact (bitwise/structural); A(τ) = approximate with measured tolerance τ; domain restrictions stated inline. CPU fp64/fp32/bf16 unless noted. MPS: fp32/bf16 verified (tests/backend/test_mps.py), fp64 UNSUPPORTED by torch.

## softmax / log_softmax (paper Eq 5)
| Property | Status | Domain / tolerance |
|---|---|---|
| p_i = exp(z_i)/Σ_{j∈I} exp(z_j) | A: fp64 ≤1e-12, fp32 ≤1e-6+1e-7, bf16 ≤5e-2+5e-3 rel/abs vs fp64 oracle | all finite/−inf inputs, ranks 1–3, dim 0/mid/last (1865-case matrix) |
| Non-negativity; Σp = 1 over valid classes | A: 8·eps·scale (fp32/fp64); bf16 row-sum ≤5e-2 | — |
| Excluded class (−inf or mask): p = 0, grad = 0 | E (0.0 bitwise) | — |
| Translation invariance (representable shifts) | A: ≤10× property tolerance | fp64 shifts up to 500 verified |
| Tied maxima: equal probabilities; tie-break does not change values/gradients beyond 1-ulp fp order | A(1e-12) fp64 | verified for all 3 permutations; tie slots equal within 1-ulp (summation order) |
| One finite class: p = 1, logp = 0 | E | — |
| All-(−inf) rows / all-masked rows | ValueError (E: never NaN) | — |
| Target-gradient preservation past the cliff | A: |g_t| ≥ 0.5·e^{−m} for m > c_d; measured fp32 nonzero through m=103, exactly 0 from m=104 (denormal-preserving backend; FTZ: m≈87) | underflow is a float-format limit, disclosed |
| Zero-sum hard-CE gradients | A: ≤8·eps·max|g|; measured EXACTLY 0.0 at m≈29.3 fp32 | native contrast: +e^{−m} |

## cross_entropy (paper Eqs 6–7)
| Property | Status | Domain |
|---|---|---|
| Loss ≡ log(1+Σ_{j≠t}e^{z_j−z_t}) incl. target-not-max (b>0) | A: closed-form match ≤4.4e-16 (500 draws fp64) | — |
| ∂L/∂z_i = p_i − 1[i=t], every component | A: 1e-12 fp64 (component-wise, not just sums) | — |
| −inf non-targets act as excluded classes | E (p=0, grad=0) | −inf target rejected; validation precedes masking |
| Reductions none/sum/mean; mean over valid rows | E relationships; zero-valid mean raises | — |

## soft_target_cross_entropy (paper Eqs 8–9)
| Property | Status | Domain |
|---|---|---|
| Forward = −Σ p·log q | E by construction (shared evaluation) | — |
| Student gradient **exactly 0** at identical logits | E — including dead rows (teacher-probability underflow), via shared softmax evaluation | all dtypes; distinct leaves |
| Student gradient = q−p near equality | A: ≤1e-12 fp64; ≤1e-7 fp32; **bf16 ~1.7e-2 relative (measured envelope; distribution-dependent, pinned by test at 2e-2)** | δ ∈ {1e-8…1e-2}; δ quantizes on storage (documented) |
| \|s\| ≥ 1 fallback: u = q−p, continuous at the boundary | A(fp64): branch agreement ≤1e-12; bf16 boundary untestable below ulp(s) (disclosed) | — |
| Zero-sum correction g = u − q·Σu | A: ulp-accurate (Σg ≤ 2.4e-17 fp64), NOT bitwise | — |
| Teacher gradient −p∘(log_q + L_row) | A: ≤1e-15 vs fp64 autodiff (25 draws); gradcheck passes on both inputs | teacher gradient is part of the public contract |
| Dead-row routing (any p = 0 → row fallback u = q−p) | A: corner case exact ([−1,1,0]); alive-class sub-ULP cancellation on dead rows is an inherited paper limitation (documented) | teacher gap ≳103 fp32 / ≳745 fp64 |
| Temperature: g = (q−p)/T | A: ≤5.6e-17 fp64 at T ∈ {1,2,4}; NO T² scaling (explicit) | T positive Python scalar |
| Double backward | UNSUPPORTED: create_graph returns detached first-order grads (characterization test) | — |

## Measured precision-cliff transitions (native collapse onset, CPU, K=3)
| dtype | idealized c_d | measured native transition | source |
|---|---|---|---|
| bf16 | 5.545 | ≈5.55 | cliff_transitions.json |
| fp32 | 16.636 | ≈15.99 | cliff_transitions.json (K-dependent: added mass = (K−1)e^{−m}) |
| fp64 | 36.737 | ≈36.09 | cliff_transitions.json |

Transitions sit slightly below the idealized value at K=3 (Agent 9 Finding 7); thresholds depend on K and op order — never asserted as constants.
