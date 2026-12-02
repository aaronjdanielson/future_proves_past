"""README figure: how much of the model's accuracy survives in the hand rule it teaches (the paper's Equation 5.1 fitted to the model's forecasts).

    python3 replication/readme/make_readme_numbers.py && python3 replication/readme/plot_what_travels.py   # -> assets/what_travels.png

Reads replication/readme/rule_forecast_errors.csv (from conference_paper/data/teacher_rules_validation_matched (all seven
seasons).csv): mean absolute error per 40 minutes on the 115 entrant seasons of 2018–19 to 2024–25, for reading the rate abroad
as the college rate, the rule taught by the model, and the model itself. Each row runs from the raw rate (0% of the model's gain)
to the model (100%); the hexagon is the taught rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "conference_paper/scripts"))
import figures_gd as G      # noqa: E402

LABEL = {"Points per 40": "Points", "Rebounds per 40": "Rebounds", "Assists per 40": "Assists", "Three-point attempts per 40": "Three-point attempts"}


def main():
    d = pd.read_csv(HERE / "rule_forecast_errors.csv")
    W, H = 7.0, 3.9; horizon = 0.55 / H
    fig = plt.figure(figsize=(W, H)); G.stage(fig, horizon)
    top, bottom = 1 - 1.05 / H, horizon + 0.35 / H
    ax = fig.add_axes([0.25, bottom, 0.42, top - bottom]); ax.patch.set_alpha(0)
    ax.set_xlim(-0.06, 1.06); ax.set_ylim(len(d) - 0.4, -0.7); ax.set_yticks([])
    for t in (0, 0.25, 0.5, 0.75, 1):
        ax.axvline(t, color=G.BONE, alpha=0.20 if t in (0, 1) else 0.07, linewidth=0.8, zorder=0)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["raw rate\nabroad", "50%", "the model"], color=G.BONE, fontsize=7.4); ax.tick_params(length=0, pad=3)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    for i, r in d.iterrows():
        sh = float(r.share_retained)
        ax.plot([0, 1], [i, i], color=G.BONE, alpha=0.12, linewidth=3.0, solid_capstyle="round", zorder=1)
        ax.plot([0, sh], [i, i], color=G.HEAT(np.clip(sh, 0.1, 1)), alpha=0.75, linewidth=3.0, solid_capstyle="round", zorder=2)
        ax.scatter([0], [i], marker="|", s=60, color=G.MUTED, zorder=3)
        ax.scatter([1], [i], marker="h", s=34, facecolor="none", edgecolor=G.BONE, linewidth=0.9, zorder=3)
        ax.scatter([sh], [i], marker="h", s=90, facecolor=G.HEAT(np.clip(sh, 0.1, 1)), edgecolor=G.BONE, linewidth=0.6, zorder=4)
        y = bottom + (top - bottom) * (len(d) - 0.4 - i) / (len(d) - 0.4 + 0.7)
        fig.text(0.03, y, LABEL.get(r.statistic, r.statistic), color=G.BONE, fontsize=8.8, va="center")
        fig.text(0.71, y, f"keeps {100 * sh:.0f}%", color=G.BONE, fontsize=9.0, fontweight="bold", va="center")
        fig.text(0.985, y, f"{r.raw_rate:.2f} → {r.taught_rule:.2f} → {r.model:.2f}", color=G.MUTED, fontsize=7.4, va="center", ha="right")
    fig.text(0.985, top + 0.20 / H, "mean error per 40: raw → rule → model", color=G.MUTED, fontsize=7.0, va="center", ha="right")
    pts = d[d.statistic == "Points per 40"].iloc[0]
    fig.text(0.03, 1 - 0.30 / H, f"A hand rule keeps {100 * pts.share_retained:.0f}% of the model's gain in scoring", color=G.BONE, fontsize=14.0, fontweight="bold", va="center")
    fig.text(0.03, 1 - 0.55 / H, f"The rule the model teaches (the paper's Equation 5.1 fitted to its forecasts), tested forward on {int(pts.n)} entrant seasons, 2018–19 to 2024–25",
             color=G.MUTED, fontsize=7.4, va="center")
    g = fig.add_axes([0, 0, 1, horizon]); g.set_axis_off(); g.set_xlim(0, W); g.set_ylim(0, 0.55); g.patch.set_alpha(0)
    g.scatter([0.40], [0.27], marker="h", s=90, facecolor=G.HEAT(0.75), edgecolor=G.BONE, linewidth=0.6); g.text(0.55, 0.27, "the hand rule taught by the model", color=G.BONE, fontsize=7.4, va="center")
    g.scatter([3.30], [0.27], marker="h", s=34, facecolor="none", edgecolor=G.BONE, linewidth=0.9); g.text(3.45, 0.27, "the model itself", color=G.BONE, fontsize=7.4, va="center")
    g.scatter([4.85], [0.27], marker="|", s=60, color=G.MUTED); g.text(4.98, 0.27, "reading the rate abroad as is", color=G.BONE, fontsize=7.4, va="center")
    out = ROOT / "assets/what_travels.png"; fig.savefig(out, dpi=300); plt.close(fig); print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
