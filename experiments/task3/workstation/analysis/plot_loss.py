"""Training-loss curves for the report (one PNG + a CSV of the plotted points).

LeRobot logs every --log_freq steps (250 here) a line "step:<rounded> smpl:.. ep:.. epch:<epochs> loss:<loss> ...";
the step field is rounded (e.g. "1K"), so the exact step is recovered from the line order and checked against it.
Usage: plot_loss.py --out analysis/figures/loss --run "Baseline (100 demos)=logs/a.log" --run "Iteration 1=logs/b.log"
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOG_FREQ = 250
LINE = re.compile(r"step:(\S+) smpl:\S+ ep:\S+ epch:([\d.]+) loss:([\d.]+)")
# Reference palette, categorical slots 1-3 in fixed order (color follows the run, never its rank).
COLORS = ("#257de0", "#f47230", "#00b894")
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def rounded(value: str) -> float:
    scale = {"K": 1e3, "M": 1e6}.get(value[-1], 1.0)
    return float(value.rstrip("KM")) * scale


def parse(path: Path) -> list[tuple[int, float, float]]:
    points = []
    for match in LINE.finditer(path.read_text(encoding="utf-8", errors="replace")):
        step = LOG_FREQ * (len(points) + 1)
        logged = rounded(match.group(1))
        if abs(logged - step) > max(0.5 * 10 ** (len(str(int(logged))) - 1), 1000):
            raise ValueError(f"{path}: line {len(points) + 1} logs step {match.group(1)}, expected about {step}.")
        points.append((step, float(match.group(2)), float(match.group(3))))
    if not points:
        raise ValueError(f"No loss lines in {path}.")
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="label=path/to/training.log")
    parser.add_argument("--out", required=True, help="output path without extension")
    args = parser.parse_args()
    runs = [(label, parse(Path(path))) for label, path in (item.split("=", 1) for item in args.run)]
    if len(runs) > len(COLORS):
        raise ValueError("At most three runs per figure.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "step", "epoch", "loss"])
        for label, points in runs:
            writer.writerows((label, *p) for p in points)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    for (label, points), color in zip(runs, COLORS):
        steps = [p[0] / 1000 for p in points]
        losses = [p[2] for p in points]
        ax.plot(steps, losses, color=color, linewidth=1.5, label=label, solid_capstyle="round")
        # Direct label at the line end (text in ink, a marker in the series color carries identity).
        ax.plot(steps[-1], losses[-1], "o", color=color, markersize=4, markeredgecolor="white", markeredgewidth=1)
        ax.annotate(f"{losses[-1]:.3f}", (steps[-1], losses[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("Training step (thousands)")
    ax.set_ylabel("Training loss (L1 + KL, log scale)")
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(0, max(p[-1][0] for _, p in runs) / 1000 * 1.08)
    if len(runs) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"))
    for label, points in runs:
        print(f"{label}: {len(points)} points, final loss {points[-1][2]:.4f} at step {points[-1][0]} "
              f"(epoch {points[-1][1]:.2f}); loss at 20k {next(p[2] for p in points if p[0] == 20000):.4f}")


if __name__ == "__main__":
    main()
