"""P4-M1/M2: reproducible benchmark harness (eager-to-eager comparisons).

Methodology (mission §5): warm-up then median + P95 over repeated runs; MPS
regions synchronized; raw results in CSV + JSON; environment recorded; native
PyTorch vs RobustSoftmax under IDENTICAL eager semantics (no compile mixing).
Seeded deterministic inputs. Workload matrix per mission §6: shapes (small/
medium/large K), batch sizes, contiguous/non-contiguous, dim=-1 and dim=0,
rank 1-3, masks, hard/soft targets, fp32/fp64/bf16, CPU and MPS separately.

Run: python benchmarks/run.py [--quick]
Artifacts: benchmarks/results/p4_bench.csv, p4_bench.json
"""
import argparse
import csv
import json
import platform
import statistics
import sys
import time

import torch

import robustsoftmax as rs

WARMUP = 5
REPS = 20


def timed_device(fn, device):
    """Timed with proper device synchronization (MPS: torch.mps.synchronize)."""
    for _ in range(WARMUP):
        fn()
    if device == "mps":
        torch.mps.synchronize()
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        if device == "mps":
            torch.mps.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return {"median_ms": times[len(times) // 2] * 1e3,
            "p95_ms": times[int(len(times) * 0.95)] * 1e3,
            "mean_ms": statistics.fmean(times) * 1e3}


def make_workloads(quick=False):
    """Workload matrix (mission §6). Each entry: (name, family, shape, dim, dtype, device, kind)."""
    shapes = [
        ("small", (128, 1000)),
        ("medium", (128, 8192)),
        ("large", (32, 50000)),
        ("rank3-dim0", (2, 3, 5000)),
        ("rank3-dimlast", (2, 3, 5000)),
    ]
    if quick:
        shapes = shapes[:2]
    dtypes = [torch.float32, torch.float64, torch.bfloat16]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    wl = []
    for name, shape in shapes:
        for dtype in dtypes:
            for device in devices:
                if device == "mps" and dtype is torch.float64:
                    continue  # torch limitation (documented)
                wl.append({"name": f"{name}-{str(dtype).split('.')[-1]}-{device}",
                           "shape": shape, "dtype": dtype, "device": device,
                           "dim": -1, "kind": "throughput"})
    # non-contiguous + dim=0 + rank variants (fp32 CPU/MPS only, bounded)
    for device in devices:
        wl.append({"name": f"noncontig-fp32-{device}", "shape": (128, 1000), "dtype": torch.float32,
                   "device": device, "dim": -1, "kind": "noncontig"})
        wl.append({"name": f"rank3dim0-fp32-{device}", "shape": (2, 3, 5000), "dtype": torch.float32,
                   "device": device, "dim": 0, "kind": "throughput"})
        wl.append({"name": f"masked-fp32-{device}", "shape": (128, 1000), "dtype": torch.float32,
                   "device": device, "dim": -1, "kind": "masked"})
    return wl


def build_inputs(w, seed=0):
    g = torch.Generator().manual_seed(seed)
    B = 1 if w["dim"] == 0 else None
    shape = list(w["shape"])
    K = shape[w["dim"] % len(shape)]
    row_shape = [s for i, s in enumerate(shape) if i != w["dim"] % len(shape)]
    if w["kind"] == "noncontig":
        z = torch.randn(shape[0], shape[1] * 2, generator=g)[:, ::2]
        zT = torch.randn(shape[0], shape[1] * 2, generator=g)[:, ::2]
        t = torch.randint(0, shape[1], (shape[0],), generator=g)
        mask = torch.ones(shape[0], dtype=torch.bool)
        mask[shape[0] // 2:] = False
        return z.to(w["dtype"]), zT.to(w["dtype"]), t, mask
    z = (torch.randn(*shape, generator=g) * 2.0).to(w["dtype"])
    zT = (torch.randn(*shape, generator=g) * 2.0).to(w["dtype"])
    t = torch.randint(0, K, row_shape, generator=g)
    mask = torch.ones(row_shape, dtype=torch.bool)
    if w["kind"] == "masked" and row_shape:
        mask[row_shape[0] // 2:] = False
    return z, zT, t, mask


def run_case(w):
    """Returns list of measurement rows for one workload: native vs robust, fwd and fwd+bwd."""
    z, zT, t, mask = build_inputs(w)
    device = w["device"]
    z_m, zT_m, t_m, mask_m = (a.to(device) if torch.is_tensor(a) else a for a in (z, zT, t, mask))
    rows = []
    use_mask = w["kind"] == "masked"  # Agent F Finding 1: masked workloads must time the MASKED path

    # ---- log_softmax forward
    rows.append(("log_softmax-fwd",
                 timed_device(lambda: torch.nn.functional.log_softmax(z_m, dim=w["dim"]), device),
                 timed_device(lambda: rs.log_softmax(z_m, dim=w["dim"]), device)))

    # ---- hard CE fwd+bwd (native torch semantics: class dim must sit at position 1
    # for ndim >= 3; rank-2 class-last is already (N, C))
    if z_m.dim() == 2 and w["dim"] in (-1, 1):
        native_z = z_m
    else:
        native_z = z_m.movedim(w["dim"] % z_m.dim(), 1)
    if use_mask:
        # masked path, measured on BOTH sides with equivalent semantics: per-row losses
        # masked then averaged over valid rows (our reduce_rows definition)
        def native_ce():
            zr = native_z.detach().requires_grad_(True)
            per = torch.nn.functional.cross_entropy(zr, t_m, reduction="none")
            (per * mask_m).sum() / mask_m.sum().backward() if False else ((per * mask_m).sum() / mask_m.sum()).backward()
        def rs_ce():
            zr = z_m.detach().requires_grad_(True)
            rs.cross_entropy(zr, t_m, dim=w["dim"], reduction="mean", mask=mask_m).backward()
        rows.append(("hard-CE-fwdbwd-masked", timed_device(native_ce, device), timed_device(rs_ce, device)))
        def native_ce_f():
            per = torch.nn.functional.cross_entropy(native_z, t_m, reduction="none")
            (per * mask_m).sum() / mask_m.sum()
        def rs_ce_f():
            rs.cross_entropy(z_m, t_m, dim=w["dim"], reduction="mean", mask=mask_m)
        rows.append(("hard-CE-fwd-masked", timed_device(native_ce_f, device), timed_device(rs_ce_f, device)))
    else:
        def native_ce():
            zr = native_z.detach().requires_grad_(True)
            torch.nn.functional.cross_entropy(zr, t_m, reduction="mean").backward()
        def rs_ce():
            zr = z_m.detach().requires_grad_(True)
            rs.cross_entropy(zr, t_m, dim=w["dim"], reduction="mean").backward()
        rows.append(("hard-CE-fwdbwd", timed_device(native_ce, device), timed_device(rs_ce, device)))
        def native_ce_f():
            torch.nn.functional.cross_entropy(native_z, t_m, reduction="mean")
        def rs_ce_f():
            rs.cross_entropy(z_m, t_m, dim=w["dim"], reduction="mean")
        rows.append(("hard-CE-fwd", timed_device(native_ce_f, device), timed_device(rs_ce_f, device)))

    # ---- soft-target CE fwd+bwd (native formulation = the standard composite)
    def native_soft():
        zr = z_m.detach().requires_grad_(True)
        loss = -(torch.softmax(zT_m.to(w["dtype"]), dim=w["dim"]) *
                 torch.nn.functional.log_softmax(zr, dim=w["dim"])).sum(dim=w["dim"])
        if use_mask:
            loss = (loss * mask_m.to(loss.dtype)).sum() / mask_m.sum()
        else:
            loss = loss.mean()
        loss.backward()
    def rs_soft():
        zr = z_m.detach().requires_grad_(True)
        rs.soft_target_cross_entropy(zr, zT_m.to(w["dtype"]), dim=w["dim"], reduction="mean", mask=mask_m if use_mask else None).backward()
    rows.append(("soft-CE-fwdbwd" + ("-masked" if use_mask else ""), timed_device(native_soft, device), timed_device(rs_soft, device)))

    # ---- softmax fwd
    def native_sm():
        torch.nn.functional.softmax(z_m, dim=w["dim"])
    def rs_sm():
        rs.softmax(z_m, dim=w["dim"])
    rows.append(("softmax-fwd", timed_device(native_sm, device), timed_device(rs_sm, device)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    import subprocess, datetime
    ts = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    try:
        cpu_model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        cpu_model = platform.processor()
    env = {
        "timestamp": ts, "git_commit": commit, "cpu": cpu_model,
        "python": sys.version.split()[0], "torch": torch.__version__,
        "platform": platform.platform(), "machine": platform.machine(),
        "mps": torch.backends.mps.is_available(), "threads": torch.get_num_threads(),
        "seed": 0, "warmup": WARMUP, "reps": REPS, "mode": "eager",
        "note": "MPS medians carry ~2x cross-process spread (P4 audit) - repeat runs before concluding",
    }
    workloads = make_workloads(quick=args.quick)
    out_rows = []
    for w in workloads:
        for op, native_t, rs_t in run_case(w):
            for phase, t in (("native", native_t), ("robust", rs_t)):
                out_rows.append({"workload": w["name"], "op": op, "phase": phase,
                                 "device": w["device"], "dtype": str(w["dtype"]).split(".")[-1],
                                 "dim": w["dim"], "kind": w["kind"], **t})
        last = [r for r in out_rows if r["workload"] == w["name"]]
        line = f"{w['name']:24s}"
        for op in ("log_softmax-fwd", "hard-CE-fwdbwd", "hard-CE-fwdbwd-masked", "soft-CE-fwdbwd", "soft-CE-fwdbwd-masked"):
            n_rows = [r for r in last if r["op"] == op and r["phase"] == "native"]
            if not n_rows:
                continue
            n = n_rows[0]["median_ms"]
            r_ = next(r["median_ms"] for r in last if r["op"] == op and r["phase"] == "robust")
            line += f"  {op}:{r_/n:5.2f}x"
        print(line)

    with open("benchmarks/results/p4_bench.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    with open("benchmarks/results/p4_bench.json", "w") as f:
        json.dump({"env": env, "results": out_rows}, f, indent=1)
    print(f"\n{len(out_rows)} measurements -> benchmarks/results/p4_bench.csv,.json")
    print(f"env: {env}")


if __name__ == "__main__":
    main()
