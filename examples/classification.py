"""Example A — Classification: train a small model with RobustSoftmax cross-entropy.

Run: python examples/classification.py
"""
import torch

import robustsoftmax as rs


def main():
    torch.manual_seed(0)
    # synthetic 2D problem: two Gaussian blobs
    n = 64
    X = torch.cat([torch.randn(n // 2, 2) + torch.tensor([2.0, 0.0]),
                   torch.randn(n // 2, 2) + torch.tensor([-2.0, 0.0])])
    y = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n // 2, dtype=torch.long)])

    model = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)

    for step in range(100):
        opt.zero_grad()
        loss = rs.cross_entropy(model(X), y, reduction="mean")
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == 99:
            acc = (model(X).argmax(-1) == y).float().mean()
            print(f"step {step:3d}  loss {float(loss.detach()):.4f}  accuracy {float(acc) * 100:.1f}%")

    print("\nfinal loss:", float(loss.detach()))
    print("final accuracy:", f"{float((model(X).argmax(-1) == y).float().mean()) * 100:.1f}%")


if __name__ == "__main__":
    main()
