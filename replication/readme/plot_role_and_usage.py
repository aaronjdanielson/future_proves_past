"""README figure: for every named international recruit of 2026–27, how later-career training changes his chance of 400
minutes and his projected usage (final model, November 29, 2026 issue).

    python3 replication/readme/make_readme_numbers.py && python3 replication/readme/plot_role_and_usage.py   # -> assets/role_and_usage.png

Reads replication/readme/role_and_usage_2027.csv: the 18 group-C players of data/forecast_2027_players.csv, chosen before any
forecast as the best-known international arrivals; every one of them is drawn and labelled.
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

# label positions in data coordinates (change in chance of 400 minutes, pp; change in usage, points), with a leader line to
# the mark; set by hand for this issue's values — a player not listed is labelled beside his mark
LABEL_AT = {"Juwan Ekanga-Ehawa": (14.0, 2.38, "center"), "Gunars Grinvalds": (4.6, 3.80, "left"), "Kaan Onat": (0.6, 4.35, "left"),
            "Stefan Plisnic": (-3.2, 3.45, "right"), "Luigi Suigo": (0.6, 1.62, "left"), "Milos Sojic": (-6.6, 3.15, "center"),
            "Ilia Frolov": (-16.8, 2.85, "right"), "Arturas Butajevas": (-9.0, 2.72, "right"), "Marcus Moller": (-12.2, 1.35, "right"),
            "Nolan Adekunle": (-4.4, 1.05, "left"), "Mark Morano Mahmutovic": (-23.3, -0.45, "center"), "Martin Tonejc": (-12.8, 0.45, "left"),
            "Joaquim Boumtje-Boumtje": (-6.6, -0.50, "right"), "Vuk Lazarevic": (-2.9, -0.45, "left"), "Miikka Muurinen": (3.2, 1.15, "left"),
            "Lazar Stojkovic": (8.6, -0.30, "left"), "Nikola Kusturica": (-4.3, -1.40, "left"), "Lukas Bojovic": (-14.2, -2.40, "left")}


def main():
    d = pd.read_csv(HERE / "role_and_usage_2027.csv")
    x, y = 100 * d.p400_change.to_numpy(), d.usg_change.to_numpy()
    n = len(d); down = int((x < 0).sum()); usage_up = int((y > 0).sum()); both = int(((x < 0) & (y > 0)).sum())
    W, H = 7.0, 5.4; horizon = 0.55 / H
    fig = plt.figure(figsize=(W, H)); G.stage(fig, horizon)
    ax = fig.add_axes([0.11, horizon + 0.10, 0.84, 0.62]); ax.patch.set_alpha(0)
    xl, yl = (min(-22.0, float(np.floor(x.min() / 2) * 2 - 6)), max(20.0, float(np.ceil(x.max() / 2) * 2 + 4))), (min(-3.0, float(np.floor(y.min()) - 0.6)), max(4.6, float(np.ceil(y.max()) + 1.2)))
    ax.axvspan(xl[0], 0, ymin=(0 - yl[0]) / (yl[1] - yl[0]), ymax=1, color=G.HEAT(0.6), alpha=0.07, linewidth=0, zorder=0)
    ax.axhline(0, color=G.BONE, alpha=0.30, linewidth=0.9, zorder=1); ax.axvline(0, color=G.BONE, alpha=0.30, linewidth=0.9, zorder=1)
    for v in range(int(xl[0]) // 10 * 10, int(xl[1]) + 1, 10):
        ax.axvline(v, color=G.BONE, alpha=0.06, linewidth=0.6, zorder=0)
    for v in range(int(yl[0]), int(yl[1]) + 1):
        ax.axhline(v, color=G.BONE, alpha=0.06, linewidth=0.6, zorder=0)
    lead = d.name.isin(["Luigi Suigo", "Miikka Muurinen"]).to_numpy()
    ax.scatter(x[~lead], y[~lead], marker="h", s=70, facecolor=G.HEAT(0.55), edgecolor=G.BONE, linewidth=0.6, zorder=3)
    ax.scatter(x[lead], y[lead], marker="h", s=110, facecolor=G.HEAT(0.95), edgecolor=G.BONE, linewidth=0.8, zorder=4)
    for i, r in d.iterrows():
        lx, ly, ha = LABEL_AT.get(r["name"], (x[i] + 0.8, y[i] + 0.25, "left")); last = r["name"].split()[-1]
        ax.plot([x[i], lx], [y[i], ly], color=G.MUTED, alpha=0.45, linewidth=0.5, zorder=2)
        ax.text(lx, ly, f"{last} ({r.team})", fontsize=6.6, color=G.BONE if lead[i] else G.MUTED, fontweight="bold" if lead[i] else "normal", ha=ha, va="center", zorder=5)
    xt = list(range(int(np.ceil(xl[0] / 10)) * 10, int(xl[1]) + 1, 10)); yt = list(range(int(np.ceil(yl[0])), int(yl[1]) + 1))
    ax.set_xticks(xt); ax.set_xticklabels([f"{v:+d}" if v else "0" for v in xt], color=G.BONE, fontsize=7.6)
    ax.set_yticks(yt); ax.set_yticklabels([f"{v:+d}" if v else "0" for v in yt], color=G.BONE, fontsize=7.6)
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax.tick_params(length=0, pad=3)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xlabel("change in the chance of 400 minutes, percentage points", color=G.BONE, fontsize=7.8, labelpad=4)
    ax.set_ylabel("change in projected usage, points", color=G.BONE, fontsize=7.8, labelpad=4)
    ax.text(xl[0] + 0.5, yl[1] - 0.3, f"plays less, bigger role when on the floor: {both}", color=G.GOLD, fontsize=7.6, fontweight="bold", va="top")
    fig.text(0.03, 1 - 0.30 / H, f"Later careers raise projected usage for {usage_up} of {n}", color=G.BONE, fontsize=14.5, fontweight="bold", va="center")
    fig.text(0.03, 1 - 0.55 / H, "Every named international freshman of 2026–27: the final model with later careers in training, minus its forward-only version", color=G.MUTED, fontsize=7.6, va="center")
    fig.text(0.03, 1 - 0.71 / H, f"{down} of {n} become less likely to play 400 minutes, and {both} of those take a larger offensive role when they do", color=G.MUTED, fontsize=7.6, va="center")
    g = fig.add_axes([0, 0, 1, horizon]); g.set_axis_off(); g.set_xlim(0, W); g.set_ylim(0, 0.55); g.patch.set_alpha(0)
    g.scatter([0.40], [0.27], marker="h", s=110, facecolor=G.HEAT(0.95), edgecolor=G.BONE, linewidth=0.8); g.text(0.55, 0.27, "Suigo and Muurinen, the lead example", color=G.BONE, fontsize=7.4, va="center")
    g.scatter([3.55], [0.27], marker="h", s=70, facecolor=G.HEAT(0.55), edgecolor=G.BONE, linewidth=0.6); g.text(3.70, 0.27, "the other named international freshmen", color=G.BONE, fontsize=7.4, va="center")
    out = ROOT / "assets/role_and_usage.png"; fig.savefig(out, dpi=300); plt.close(fig); print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
