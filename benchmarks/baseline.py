"""Minimal P2 performance baseline: RobustSoftmax vs native PyTorch (CPU, fp32).

Honest numbers only - extensive profiling/optimization is P4 scope.
Run: python benchmarks/baseline.py
"""
import time

import torch

import robustsoftmax as rs


def bench(fn, n_warm=5, n=20):
    for _ in range(n_warm):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def main():
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, CPU, fp32, median of 20 (after 5 warm-up)\n")
    print(f"{'shape':>16} {'op':>28} {'native ms':>10} {'robust ms':>10} {'ratio':>7}")
    for B, K in ((128, 1_000), (32, 50_000)):
        z = torch.randn(B, K)
        t = torch.randint(0, K, (B,))
        zT = torch.randn(B, K)
        zS = zT + torch.randn(B, K) * 1e-3
        zS64 = zS.to(torch.float64)

        # hard CE fwd+bwd
        def native_ce():
            zr = z.detach().requires_grad_(True)
            torch.nn.functional.cross_entropy(zr, t, reduction="mean").backward()
        def rs_ce():
            zr = z.detach().requires_grad_(True)
            rs.cross_entropy(zr, t, reduction="mean").backward()
        tn, tr = bench(native_ce), bench(rs_ce)
        print(f"{f'({B},{K})':>16} {'hard CE fwd+bwd':>28} {tn*1e3:10.3f} {tr*1e3:10.3f} {tr/tn:7.2f}")

        # log_softmax fwd only
        def native_ls():
            torch.nn.functional.log_softmax(z, -1)
        def rs_ls():
            rs.log_softmax(z, -1)
        tn, tr = bench(native_ls), bench(rs_ls)
        print(f"{f'({B},{K})':>16} {'log_softmax fwd':>28} {tn*1e3:10.3f} {tr*1e3:10.3f} {tr/tn:7.2f}")

        # soft-target CE fwd+bwd
        def native_soft():
            zr = zS.detach().requires_grad_(True)
            loss = -(torch.softmax(zT, -1) * torch.nn.functional.log_softmax(zr, -1)).sum(-1).mean()
            loss.backward()
        def rs_soft():
            zr = zS.detach().requires_grad_(True)
            rs.soft_target_cross_entropy(zr, zT, reduction="mean").backward()
        tn, tr = bench(native_soft), bench(rs_soft)
        print(f"{f'({B},{K})':>16} {'soft-target CE fwd+bwd':>28} {tn*1e3:10.3f} {tr*1e3:10.3f} {tr/tn:7.2f}")

        # numerical error of the soft-target gradient vs fp64 on this workload
        zr64 = zS64.clone().requires_grad_(True)
        zT64 = zT.to(torch.float64)
        g64 = torch.autograd.grad(-(torch.softmax(zT64, -1) * torch.nn.functional.log_softmax(zr64, -1)).sum(-1).mean(), zr64)[0]
        zr32 = zS.detach().requires_grad_(True)
        g32 = torch.autograd.grad(rs.soft_target_cross_entropy(zr32, zT, reduction="mean"), zr32)[0]
        err = float((g32.double() - g64).abs().max())
        print(f"{'':>16} {'soft-target grad |err| vs fp64':>28} {'':>10} {err:10.3e}\n")


if __name__ == "__main__":
    main()
