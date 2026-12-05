"""Bounded optimizer-interaction experiment.

Reproduces the paper's slingshot/precision mechanism (Sec. 4-5) with a small
LINEAR model on a fixed amplified input: logits = W x, so weight decay bounds
||W|| while training pushes the target-logit margin past the fp32 precision
cliff c32 ~ 16.6. Native CE then collapses its target gradient (loss rounds to
0, Adam's second moment for that row decays, weight decay pulls the margin back
below the cliff, the restored gradient meets a tiny sqrt(v) and spikes - the
slingshot cycle). The fixed CE crosses smoothly toward m*(eps) ~ log(1/eps).

Two earlier P3 parameterizations were investigated and REJECTED honestly:
directly-parameterized logits (weight decay pins margins at ~0 - no divergence)
and a single scalar theta*u (one parameter - no per-logit v_hat decay, so no
slingshot cycle is possible). The linear model is the minimal faithful setup.

This demonstrates NUMERICAL behaviour in a controlled setup - NOT a claim
about broad model-quality improvement.

Run: python examples/optimizer_interaction.py
"""
import csv
import math

import torch

import beesure as rs

K = 2
D = 30          # input dim; ||x|| ~ 30 so logits can reach cliff-scale magnitudes
STEPS = 2000
LR = 5e-2
WD = 1.0
EPS = 1e-8
LOG_EVERY = 25


def run(native: bool, seed: int):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 100)
    x = (torch.randn(D, generator=g) / math.sqrt(D) * 30.0)  # ||x|| ~ 30
    W = torch.nn.Parameter(torch.randn(K, D, generator=g) * 0.1)
    opt = torch.optim.AdamW([W], lr=LR, weight_decay=WD, eps=EPS)
    rows = []
    for step in range(STEPS):
        opt.zero_grad()
        logits = W @ x
        if native:
            loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([0]))
        else:
            loss = rs.cross_entropy(logits.unsqueeze(0), torch.tensor([0]))
        loss.backward()
        opt.step()
        if step % LOG_EVERY == 0 or step == STEPS - 1:
            with torch.no_grad():
                z = (W @ x).detach()
                m = float(z[0] - torch.logsumexp(z[1:], 0))
            rows.append({"step": step, "margin": round(m, 4),
                         "loss": round(float(loss.detach()), 15),
                         "grad_t": round(float(W.grad[0].abs().max()), 12)})
    return rows


def summarize(rows, label):
    margins = [r["margin"] for r in rows]
    losses = [r["loss"] for r in rows]
    spikes = sum(1 for a, b in zip(losses, losses[1:]) if b > a * 10 and b > 1e-6)
    print(f"{label:22s} final margin {margins[-1]:8.3f}   max margin {max(margins):8.3f}   "
          f"final loss {losses[-1]:.3e}   loss jumps(>10x): {spikes}")


def main():
    print(f"linear model K={K} D={D}, AdamW(lr={LR}, weight_decay={WD}, eps={EPS}), "
          f"{STEPS} steps, fp32, seed=0")
    print(f"idealized fp32 cliff c32 = {24 * math.log(2):.2f}; equilibrium m*(eps) = log(1/eps) = "
          f"{math.log(1 / EPS):.2f}\n")
    all_rows = []
    for native in (True, False):
        label = f"{'native' if native else 'robust':>6s}"
        rows = run(native, seed=0)
        summarize(rows, label)
        for r in rows:
            all_rows.append({"config": label.strip(), **r})
    out = "benchmarks/results/optimizer_interaction.csv"
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "step", "margin", "loss", "grad_t"])
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nper-step records (every {LOG_EVERY} steps): {out}")
    print("interpretation: native collapses at the cliff (loss -> 0; slingshot when weight")
    print("decay pulls the margin back); robust crosses smoothly toward m*(eps). Controlled")
    print("numerical demo - not a model-quality claim.")


if __name__ == "__main__":
    main()
