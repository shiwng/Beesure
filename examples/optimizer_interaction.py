"""P3-M9: bounded optimizer-interaction experiment (mission §13).

Reproduces the paper's slingshot/precision mechanism (Sec. 4-5) in a controlled
logit parameterization: a single learnable logits row, fixed target, AdamW with
weight decay. Native CE collapses its target gradient past the fp32 cliff ->
Adam's second moment decays -> weight decay pulls margins back -> restored
gradients hit a tiny denominator -> spike cycle. The fixed CE crosses smoothly
to the equilibrium m*(eps) ~ log(1/eps).

This demonstrates NUMERICAL behaviour in a controlled setup - it is NOT a claim
about broad model-quality improvement.

Run: python examples/optimizer_interaction.py
"""
import csv
import math

import torch

import robustsoftmax as rs

K = 8
TARGET = 0
STEPS = 2000
LR = 1e-2
WD = 1.0
LOG_EVERY = 100


def run(native: bool, eps: float, seed: int):
    torch.manual_seed(seed)
    z = torch.nn.Parameter(torch.randn(K) * 0.5)
    opt = torch.optim.AdamW([z], lr=LR, weight_decay=WD, eps=eps)
    rows = []
    for step in range(STEPS):
        opt.zero_grad()
        if native:
            loss = torch.nn.functional.cross_entropy(z.unsqueeze(0), torch.tensor([TARGET]))
        else:
            loss = rs.cross_entropy(z.unsqueeze(0), torch.tensor([TARGET]))
        loss.backward()
        opt.step()
        if step % LOG_EVERY == 0 or step == STEPS - 1:
            with torch.no_grad():
                m = float(z[TARGET] - torch.logsumexp(z[[i for i in range(K) if i != TARGET]], 0))
            rows.append({"step": step, "margin": round(m, 4),
                         "loss": round(float(loss.detach()), 10),
                         "grad_t": round(float(z.grad[TARGET]), 12),
                         "sum_g": round(float(z.grad.sum()), 12)})
    return rows


def summarize(rows, label):
    margins = [r["margin"] for r in rows]
    losses = [r["loss"] for r in rows]
    spikes = sum(1 for a, b in zip(losses, losses[1:]) if b > a * 10 and b > 1e-6)
    print(f"{label:34s} final margin {margins[-1]:8.3f}   max margin {max(margins):8.3f}   "
          f"final loss {losses[-1]:.3e}   loss spikes {spikes}")


def main():
    torch.manual_seed(0)
    print(f"AdamW(lr={LR}, weight_decay={WD}), K={K}, {STEPS} steps, fp32, seed=0")
    print(f"idealized fp32 cliff c32 = {24 * math.log(2):.2f}; equilibrium m*(eps) = log(1/eps)\n")
    all_rows = []
    for eps in (1e-8, 1e-12):
        for native in (True, False):
            label = f"{'native' if native else 'robust':>7s} eps={eps:.0e}"
            rows = run(native, eps, seed=0)
            summarize(rows, label)
            for r in rows:
                all_rows.append({"config": label.strip(), **r})
    out = "benchmarks/results/optimizer_interaction.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "step", "margin", "loss", "grad_t", "sum_g"])
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nper-step records (every {LOG_EVERY} steps): {out}")
    print("interpretation: native stalls at/below the cliff with loss spikes; robust crosses")
    print("smoothly toward m*(eps). Controlled numerical demo - not a model-quality claim.")


if __name__ == "__main__":
    main()
