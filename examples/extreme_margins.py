"""Example C — Extreme confidence: margins swept through the precision cliffs.

Standard cross-entropy returns loss == 0 and target-gradient == 0 past the
precision cliff (c = p*ln2: bf16 ~5.5, fp32 ~16.6, fp64 ~36.7); RobustSoftmax
preserves both down to exponent underflow, with zero-sum gradients throughout.

Run: python examples/extreme_margins.py
"""
import math

import torch

import robustsoftmax as rs


def row(margin, K=4):
    z = torch.zeros(K)
    z[1:] = -margin - math.log(K - 1)  # margin = m exactly
    return z


def main():
    torch.manual_seed(0)
    for dtype, cliffs in ((torch.float32, 24 * math.log(2)), (torch.bfloat16, 8 * math.log(2)), (torch.float64, 53 * math.log(2))):
        print(f"\n=== {str(dtype):16s} (cliff c_d = {cliffs:.2f}) ===")
        print(f"{'margin':>8} {'std CE':>12} {'rs CE':>12} {'std g_t':>12} {'rs g_t':>12} {'rs sum(g)':>12}")
        for m in (10.0, 16.0, 20.0, 40.0):
            if m < cliffs - 2 and dtype is torch.float64:
                pass  # still interesting: below the fp64 cliff everything agrees
            z = row(m).to(dtype)
            t = torch.tensor(0)
            std_loss = torch.nn.functional.cross_entropy(z.unsqueeze(0), t.unsqueeze(0)).item()
            rs_loss = rs.cross_entropy(z, t).item()
            std_g = torch.autograd.grad(torch.nn.functional.cross_entropy(z.requires_grad_(True).unsqueeze(0), t.unsqueeze(0)), z.requires_grad_(True))[0][0].item()
            zr = z.clone().requires_grad_(True)
            g = torch.autograd.grad(rs.cross_entropy(zr, t), zr)[0]
            print(f"{m:8.1f} {std_loss:12.3e} {rs_loss:12.3e} {std_g:12.3e} {float(g[0]):12.3e} {float(g.sum()):12.3e}")
    print("\nStandard CE collapses to exact 0 past its cliff; RobustSoftmax tracks e^{-m}")
    print("until genuine exponent underflow, with gradients summing to zero throughout.")


if __name__ == "__main__":
    main()
