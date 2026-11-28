"""Draw the two tasks that share the FPP model. Run with Python and Matplotlib."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PAPER = "#FCFCF9"
NAVY = "#102D39"
TEAL = "#09675F"
HAIRLINE = "#CDD8D5"


def draw(path: Path) -> None:
    fig = plt.figure(figsize=(9, 4.65), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    font = "DejaVu Sans"

    def label(x, y, value, size, color=NAVY, weight="normal", align="left"):
        ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                family=font, ha=align, va="center", linespacing=1.19)

    def arrow(start, end, y):
        ax.add_patch(FancyArrowPatch((start, y), (end, y), arrowstyle="-|>",
                                     mutation_scale=13, color=TEAL, lw=1.8))

    label(.046, .91, "How the model learns from later careers", 24, weight="bold")
    ax.plot([.047, .95], [.817, .817], lw=1.0, color=HAIRLINE)

    # The rows run chronologically from left to right. Arrows show the direction
    # of the prediction within each row, so the reconstruction arrows point left.
    for y, heading in ((.725, "Training · Former players"),
                       (.375, "Forecast · Incoming recruit")):
        label(.047, y, heading, 13.5, TEAL, "bold")

    left, right = .047, .70
    label(left, .575, "Reconstruct the\nknown NCAA season", 15.5, weight="bold")
    label(right, .575, "Later international\ngame logs", 15.5)
    label(left, .215, "Pre-college\ninternational games", 15.5)
    label(right, .215, "Range of possible\nfreshman seasons", 15.5, weight="bold")

    x0, x1 = .445, .615
    box = FancyBboxPatch((x0, .139), x1 - x0, .52, boxstyle="round,pad=0.006,rounding_size=0.012",
                         fc=TEAL, ec="none")
    ax.add_patch(box)
    label((x0+x1)/2, .397, "Shared\nmodel", 17.5, "white", "bold", "center")
    arrow(x0-.012, .343, .575)
    arrow(right-.018, x1+.012, .575)
    arrow(.343, x0-.012, .215)
    arrow(x1+.012, right-.018, .215)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=185, facecolor=PAPER, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[2] / "assets" / "learning_from_later_careers.png"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default)
    draw(parser.parse_args().output)
