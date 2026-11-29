"""Turns data/measurements.csv (from jetson/05_measure_distance.py) into a table and two plots.

Two methods are compared:
  net  depth network (Depth Anything V2 metric)
  geo  pinhole geometry Z = f * H / h

Theory for the discussion (pinhole): if the box height h is off by dh pixels, then
    dZ = Z^2 / (f * H) * dh
i.e. the error grows with the SQUARE of the distance, because a far object is only a few
pixels tall. The second plot draws this curve for dh = 2 px (a typical box-edge error).

Run on any computer:  python analysis/analyze_measurements.py [path/to/measurements.csv]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# --- Input and output paths ---
# Default input is data/measurements.csv; another file can be given as the first argument.
ROOT = Path(__file__).resolve().parent.parent
csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "measurements.csv"
out_dir = ROOT / "data" / "plots"
out_dir.mkdir(parents=True, exist_ok=True)

# --- Read the CSV and group the frames ---
# One group per (what was measured, true distance), e.g. ("bottle", 1.0) -> 30 values.
net = defaultdict(list)   # (label, true) -> values
geo = defaultdict(list)
focal_px, known_h = None, {}
with open(csv_path) as f:
    for row in csv.DictReader(f):
        key = (row["label"], float(row["true_m"]))
        net[key].append(float(row["net_m"]))
        if row["geo_m"]:  # empty when geometry was not possible (cut off, unknown size)
            geo[key].append(float(row["geo_m"]))
            known_h[row["label"]] = float(row["known_height_m"])  # H, for the theory curve
        focal_px = float(row["focal_px"])  # f, for the theory curve (same in every row)


def summarize(groups):
    """Per group: (label, true distance, mean, standard deviation, |mean - true|, number of frames)."""
    rows = []
    for (label, t), values in sorted(groups.items()):
        v = np.array(values)
        # mean - true = systematic error (bias); std = random noise between frames.
        rows.append((label, t, v.mean(), v.std(), abs(v.mean() - t), len(v)))
    return rows


# --- Tables in the terminal ---
print(f"f = {focal_px:.1f} px\n")
for name, groups in (("Depth network", net), ("Pinhole geometry", geo)):
    rows = summarize(groups)
    if not rows:
        continue
    print(name)
    print(f"{'label':>10} {'true [m]':>9} {'mean [m]':>9} {'std [cm]':>9} {'abs err [cm]':>13} {'rel err':>8} {'n':>4}")
    for label, t, m, s, e, n in rows:
        # rel err = absolute error / true distance, e.g. 3 cm at 1.5 m = 2 %.
        print(f"{label:>10} {t:9.2f} {m:9.3f} {s * 100:9.2f} {e * 100:13.2f} {e / t:8.1%} {n:4d}")
    errs = np.array([r[4] for r in rows])
    trues = np.array([r[1] for r in rows])
    print(f"Mean absolute error: {errs.mean() * 100:.1f} cm,  mean relative error: {np.mean(errs / trues):.1%}\n")

# Plot 1: measured vs true, both methods
# A perfect method puts every point on the dashed diagonal (estimated = true).
# Error bars = standard deviation over the 30 frames.
fig, ax = plt.subplots(figsize=(5.5, 5.5))
max_t = max(t for _, t in net)
for groups, marker, name in ((net, "o", "depth network"), (geo, "s", "pinhole geometry")):
    for label in sorted({k[0] for k in groups}):
        rows = [r for r in summarize(groups) if r[0] == label]
        ax.errorbar([r[1] for r in rows], [r[2] for r in rows], yerr=[r[3] for r in rows],
                    fmt=marker, capsize=4, label=f"{name} ({label})")
lim = [0, max_t * 1.15]
ax.plot(lim, lim, "--", color="gray", label="perfect")
ax.set(xlabel="true distance [m]", ylabel="estimated distance [m]", xlim=lim, ylim=lim,
       title="Estimated distance vs. tape measure")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out_dir / "measured_vs_true.png", dpi=150)

# Plot 2: absolute error vs distance, with the pinhole theory curve
# Theory: dZ = Z^2 / (f * H) * dh with dh = 2 px, drawn in cm (* 100) for each object height H.
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for groups, marker, name in ((net, "o", "depth network"), (geo, "s", "pinhole geometry")):
    rows = summarize(groups)
    if rows:
        ax.plot([r[1] for r in rows], [r[4] * 100 for r in rows], marker, label=f"{name} |error|")
z = np.linspace(0.1, max_t * 1.1, 200)
for label, H in known_h.items():
    ax.plot(z, z ** 2 / (focal_px * H) * 2 * 100, "--", label=f"pinhole theory, dh = 2 px ({label}, H = {H} m)")
ax.set(xlabel="distance [m]", ylabel="error [cm]", title="Distance error vs. distance")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out_dir / "error_vs_distance.png", dpi=150)
print(f"Plots saved in {out_dir}")
