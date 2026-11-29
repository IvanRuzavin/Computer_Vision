"""Turns data/measurements.csv (from jetson/05_measure_distance.py) into a table and two plots.

Theory for the discussion: Z = f*B/d, so a disparity error of dd pixels causes a depth error of
    dZ = Z^2 / (f*B) * dd
i.e. the error grows with the SQUARE of the distance. The second plot compares this curve
(for dd = 0.25 px, a typical sub-pixel matching error) with what was measured.

Run on any computer:  python analysis/analyze_measurements.py [path/to/measurements.csv]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "measurements.csv"
out_dir = ROOT / "data" / "plots"
out_dir.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)
focal_px = baseline_m = None
with open(csv_path) as f:
    for row in csv.DictReader(f):
        groups[float(row["true_m"])].append(float(row["measured_m"]))
        focal_px, baseline_m = float(row["focal_px"]), float(row["baseline_m"])

true = np.array(sorted(groups))
mean = np.array([np.mean(groups[t]) for t in true])
std = np.array([np.std(groups[t]) for t in true])
abs_err = np.abs(mean - true)

print(f"f = {focal_px:.1f} px (processing scale), B = {baseline_m * 100:.2f} cm\n")
print(f"{'true [m]':>9} {'mean [m]':>9} {'std [cm]':>9} {'abs err [cm]':>13} {'rel err':>8} {'n':>4}")
for t, m, s, e in zip(true, mean, std, abs_err):
    print(f"{t:9.2f} {m:9.3f} {s * 100:9.2f} {e * 100:13.2f} {e / t:8.1%} {len(groups[t]):4d}")
print(f"\nMean absolute error: {abs_err.mean() * 100:.1f} cm,  mean relative error: {np.mean(abs_err / true):.1%}")

fig, ax = plt.subplots(figsize=(5, 5))
ax.errorbar(true, mean, yerr=std, fmt="o", capsize=4, label="measured (mean ± std)")
lim = [0, true.max() * 1.1]
ax.plot(lim, lim, "--", color="gray", label="perfect")
ax.set(xlabel="true distance [m]", ylabel="stereo distance [m]", xlim=lim, ylim=lim,
       title="Stereo distance vs. tape measure")
ax.legend()
fig.tight_layout()
fig.savefig(out_dir / "measured_vs_true.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 4))
z = np.linspace(0.1, true.max() * 1.1, 200)
ax.plot(z, z ** 2 / (focal_px * baseline_m) * 0.25 * 100, label="theory, 0.25 px disparity error")
ax.plot(true, abs_err * 100, "o", label="measured |error|")
ax.plot(true, std * 100, "s", alpha=0.6, label="measured std (noise)")
ax.set(xlabel="distance [m]", ylabel="error [cm]", title="Depth error grows with distance²")
ax.legend()
fig.tight_layout()
fig.savefig(out_dir / "error_vs_distance.png", dpi=150)
print(f"Plots saved in {out_dir}")
