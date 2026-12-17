"""Draws the README figures: python scripts/plots.py results/kl.json [a second run]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names
import numpy as np

FONTS = get_font_names()
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": [f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in FONTS], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "grid.linewidth": 1, "axes.axisbelow": True, "ytick.major.size": 0, "savefig.dpi": 200,
                     "figure.facecolor": "white", "legend.frameon": False})
RUNS = [("With KL penalty", BLUE), ("Without", ORANGE)]


def smooth(values, width=15):
    """Running mean that shortens at the ends instead of padding."""
    v = np.asarray(values, float)
    return np.array([v[max(0, i - width // 2):i + width // 2 + 1].mean() for i in range(len(v))])


def title(ax, head, sub=None):
    ax.set_title(head, loc="left", fontsize=12, fontweight="bold", color=INK, pad=24 if sub else 10)
    if sub:
        ax.text(0, 1.03, sub, transform=ax.transAxes, color=MUTED, fontsize=10)


def accuracy(logs, out):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for log, (name, color) in zip(logs, RUNS):
        steps, acc = [e["step"] for e in log["eval"]], [100 * e["accuracy"] for e in log["eval"]]
        error = [100 * (e["accuracy"] * (1 - e["accuracy"]) / e["questions"]) ** 0.5 for e in log["eval"]]
        ax.fill_between(steps, np.subtract(acc, error), np.add(acc, error), color=color, alpha=0.12, linewidth=0)
        ax.plot(steps, acc, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, label=name, clip_on=False, zorder=3)
    ax.set(xlabel="Training step", ylabel="Correct answers (%)", xlim=(0, None))
    ax.yaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
    if len(logs) > 1:
        ax.legend(loc="lower right")
    title(ax, "Accuracy on held-out problems",
          f"{logs[0]['eval'][0]['questions']} training questions kept aside. Band: one standard error either way")
    fig.savefig(out / "accuracy.png", bbox_inches="tight")


def training(logs, out):
    panels = [("reward", "Reward", "Share of sampled answers that are right", 1),
              ("length", "Answer length", "Mean tokens per answer", 1),
              ("kl", "Distance from the start model", "Mean KL per token, estimated", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"wspace": 0.28})
    for ax, (key, head, sub, scale) in zip(axes, panels):
        for log, (name, color) in zip(logs, RUNS):
            steps, values = [r["step"] for r in log["train"]], [r[key] * scale for r in log["train"]]
            ax.plot(steps, values, color=color, linewidth=1, alpha=0.2)
            ax.plot(steps, smooth(values), color=color, linewidth=2, label=name)
        ax.set(xlabel="Training step", ylim=(0, None), xlim=(0, None))
        title(ax, head, sub)
    if len(logs) > 1:
        axes[0].legend(loc="lower right")
    fig.savefig(out / "training.png", bbox_inches="tight")


if __name__ == "__main__":
    logs = [json.loads(Path(p).read_text()) for p in sys.argv[1:3]]
    folder = Path(sys.argv[1]).parent
    accuracy(logs, folder)
    training(logs, folder)
