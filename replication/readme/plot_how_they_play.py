"""README lead figure: Suigo and Muurinen under the final model, with and without later careers in training.

    python3 replication/readme/make_readme_numbers.py && python3 replication/readme/plot_how_they_play.py   # -> assets/how_they_play.png

Reads replication/readme/suigo_muurinen.csv (written from the 24 November 2026 issue). House style of the paper's results
figures (conference_paper/scripts/figures_gd.py): dusk background, a headline that states the finding, hexagon marks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "conference_paper/scripts"))
import figures_gd as G      # noqa: E402

METRICS = [("p400", "Chance of 400 minutes", "{:.0f}%", 100), ("pts40", "Points per 40", "{:.1f}", 1), ("usg", "Usage", "{:.1f}%", 1),
           ("three_share", "Shots taken from three", "{:.0f}%", 1), ("reb40", "Rebounds per 40", "{:.1f}", 1), ("ast40", "Assists per 40", "{:.1f}", 1)]


def main():
    d = pd.read_csv(HERE / "suigo_muurinen.csv").set_index("name")
    names = list(d.index)
    W, H = 7.0, 4.9; horizon = 0.55 / H
    fig = plt.figure(figsize=(W, H)); G.stage(fig, horizon)
    top, bottom = 1 - 1.20 / H, 0.80 / H
    rowh = (top - bottom) / len(METRICS)
    cols = [(0.30, 0.18), (0.635, 0.18)]                                   # (track start, track width) per player
    for c, name in enumerate(names):
        x0, w = cols[c]
        fig.text(x0, top + 0.18 / H, name.split()[-1], color=G.BONE, fontsize=11, fontweight="bold", va="center")
        fig.text(x0, top + 0.03 / H, d.loc[name, "team"], color=G.MUTED, fontsize=7.6, va="center")
    for i, (key, label, fmt, scale) in enumerate(METRICS):
        y = top - (i + 0.55) * rowh
        fig.text(0.03, y, label, color=G.BONE, fontsize=8.6, va="center")
        vals = np.array([[d.loc[n, f"{key}_without"], d.loc[n, f"{key}_with"]] for n in names], float) * scale
        lo, hi = vals.min(), vals.max(); pad = 0.25 * (hi - lo) + 1e-9; lo, hi = lo - pad, hi + pad
        for c, name in enumerate(names):
            x0, w = cols[c]
            a = fig.add_axes([x0, y - 0.32 * rowh, w, 0.64 * rowh]); a.set_axis_off(); a.set_xlim(lo, hi); a.set_ylim(-1, 1); a.patch.set_alpha(0)
            fo, bi = vals[c]
            a.plot([lo, hi], [0, 0], color=G.BONE, alpha=0.10, linewidth=1.0, zorder=0)
            rel = abs(bi - fo) / max(abs(fo), 1e-9)
            col = G.HEAT(np.clip(rel / 0.30, 0.08, 1))
            a.add_patch(Polygon([(fo, 0), (bi, 0.42), (bi, -0.42)], closed=True, facecolor=col, edgecolor="none", alpha=0.55, zorder=1))
            a.scatter([fo], [0], marker="h", s=26, facecolor="none", edgecolor=G.MUTED, linewidth=0.9, zorder=2)
            a.scatter([bi], [0], marker="h", s=80, facecolor=col, edgecolor=G.BONE, linewidth=0.6, zorder=3)
            txt = f"{fmt.format(fo)} → {fmt.format(bi)}"
            fig.text(x0 + w + 0.012, y, txt, color=G.BONE if rel >= 0.08 else G.MUTED, fontsize=8.2, fontweight="bold" if rel >= 0.08 else "normal", va="center")
    fig.text(0.03, 1 - 0.30 / H, "Whether they play barely moves. How they play does.", color=G.BONE, fontsize=14.5, fontweight="bold", va="center")
    fig.text(0.03, 1 - 0.55 / H, "Two international freshmen of 2026–27: the final model's forecasts without and with former players' later careers in training", color=G.MUTED, fontsize=7.6, va="center")
    fig.text(0.03, 1 - 0.71 / H, "Inputs frozen 1 October 2026 · issued 24 November 2026 · values: forward-only → bidirectional", color=G.MUTED, fontsize=7.6, va="center")
    g = fig.add_axes([0, 0, 1, horizon]); g.set_axis_off(); g.set_xlim(0, W); g.set_ylim(0, 0.55); g.patch.set_alpha(0)
    g.scatter([0.40], [0.27], marker="h", s=26, facecolor="none", edgecolor=G.MUTED, linewidth=0.9); g.text(0.55, 0.27, "forward-only version", color=G.BONE, fontsize=7.4, va="center")
    g.scatter([2.35], [0.27], marker="h", s=80, facecolor=G.HEAT(0.7), edgecolor=G.BONE, linewidth=0.6); g.text(2.50, 0.27, "trained with later careers (the model)", color=G.BONE, fontsize=7.4, va="center")
    g.text(5.05, 0.27, "deeper colour = larger change", color=G.MUTED, fontsize=7.2, va="center")
    out = ROOT / "assets/how_they_play.png"; fig.savefig(out, dpi=300); plt.close(fig); print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
