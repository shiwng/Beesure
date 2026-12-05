"""Generate docs/assets/precision-cliff.svg from live runs (fp32, K=4).

Run: python benchmarks/precision_cliff_chart.py
The chart plots cross-entropy loss against target margin. Native PyTorch
returns exactly 0.0 past the fp32 precision cliff. Beesure tracks the loss
down to exponent underflow.
"""

import math
from pathlib import Path

import torch

import beesure as rs

MARGINS = [float(m) for m in range(0, 41, 2)]
W, H = 960, 520
X0, X1 = 96, 896
Y0, Y1 = 72, 432  # plot box: y top (1e0) to bottom (1e-18)
LOG_LO, LOG_HI = -18.0, 0.0


def x_of(margin):
    return X0 + (margin / 40.0) * (X1 - X0)


def y_of(loss):
    if loss <= 0:
        return Y1
    frac = (math.log10(loss) - LOG_HI) / (LOG_LO - LOG_HI)
    return Y0 + frac * (Y1 - Y0)


def main():
    native, sure = [], []
    for m in MARGINS:
        z = torch.zeros(4)
        z[1:] = -(m + math.log(3))
        t = torch.tensor(0)
        native.append((m, torch.nn.functional.cross_entropy(z, t).item()))
        sure.append((m, rs.cross_entropy(z, t).item()))

    def path(points, floor=False):
        pts = []
        prev_m = None
        for m, loss in points:
            if loss <= 0 and floor:
                # vertical drop at the last nonzero margin, then along the floor
                pts.append(f"L{x_of(prev_m):.1f},{Y1:.1f}")
                pts.append(f"L{x_of(m):.1f},{Y1:.1f}")
                break
            pts.append(f"{'M' if not pts else 'L'}{x_of(m):.1f},{y_of(loss):.1f}")
            prev_m = m
        return "".join(pts)

    grid = []
    for exp in (0, -5, -10, -15, -18):
        y = Y0 + ((exp - LOG_HI) / (LOG_LO - LOG_HI)) * (Y1 - Y0)
        label = "1" if exp == 0 else f"1e{exp}"
        grid.append(
            f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" stroke="rgba(245,245,245,0.14)" stroke-width="1"/>'
            f'<text x="{X0 - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="ui-monospace, monospace" font-size="12" fill="#bfc0c0">{label}</text>'
        )
    ticks = "".join(
        f'<text x="{x_of(m):.1f}" y="{Y1 + 24}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" fill="#bfc0c0">{int(m)}</text>'
        for m in (0, 10, 20, 30, 40)
    )
    cliff_x = x_of(17)
    native_path = path(native, floor=True)
    sure_path = path(sure)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="cliff-title cliff-desc">
  <title id="cliff-title">Native cross-entropy returns 0.0 past the precision cliff, Beesure does not</title>
  <desc id="cliff-desc">Line chart of cross-entropy loss against target margin in fp32. The native PyTorch line falls to exactly zero at a margin near 17. The Beesure line keeps descending as the true loss does.</desc>
  <rect width="{W}" height="{H}" fill="#000000"/>
  <text x="{X0}" y="36" font-family="Georgia, serif" font-size="24" fill="#f5f5f5">Loss as the target margin grows (fp32)</text>
  {''.join(grid)}
  <rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" fill="none" stroke="rgba(245,245,245,0.35)" stroke-width="1"/>
  <path d="{native_path}" fill="none" stroke="#bfc0c0" stroke-width="2.5"/>
  <path d="{sure_path}" fill="none" stroke="#3cb54a" stroke-width="2.5"/>
  <circle cx="{x_of(16):.1f}" cy="{Y1}" r="5" fill="#bfc0c0"/>
  {ticks}
  <text x="{(X0 + X1) // 2}" y="{Y1 + 52}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="14" fill="#f5f5f5">target margin (nats)</text>
  <text x="{X1 - 8}" y="{Y1 - 120}" text-anchor="end" font-family="ui-monospace, monospace" font-size="13" fill="#3cb54a">Beesure</text>
  <text x="{x_of(16) + 14:.1f}" y="{Y1 - 22}" font-family="ui-monospace, monospace" font-size="13" fill="#bfc0c0">native: exactly 0.0 past the cliff</text>
</svg>
"""
    out = Path(__file__).resolve().parent.parent / "docs" / "assets" / "precision-cliff.svg"
    out.write_text(svg)
    print(f"wrote {out}")
    for (m, n), (_, s) in zip(native, sure):
        if m in (16.0, 18.0, 40.0):
            print(f"margin {m:.0f}: native {n:.3e} beesure {s:.3e}")


if __name__ == "__main__":
    main()
