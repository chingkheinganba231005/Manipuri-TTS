"""Draw the paper's figures from the numbers measured in docs/ARCHITECTURE.md.

    python paper/make_figures.py      # writes paper/figs/*.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "figs"
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})


def frame(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def tone_contours():
    # Section 5: mean rhyme contours of the two classes, semitones from the
    # speaker's mean after the phrase's declination, voiced neutral syllables.
    x = [1, 2, 3, 4]
    level = [-0.2, -0.5, -0.8, -1.2]
    fall = [1.0, 1.0, 0.9, 0.5]
    fig, ax = plt.subplots(figsize=(3.4, 1.85))
    ax.plot(x, fall, color=ORANGE, lw=2, marker="s", ms=5, ls="--",
            markeredgecolor="white", markeredgewidth=0.8)
    ax.plot(x, level, color=BLUE, lw=2, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=0.8)
    ax.annotate("FALL (44 %)", (4, fall[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT)
    ax.annotate("LEVEL (56 %)", (4, level[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT)
    ax.axhline(0, color=MUTED, lw=0.6, ls=":")
    ax.set_xticks(x, ["start", "", "", "end"])
    ax.set_xlim(0.8, 5.1)
    ax.set_ylim(-1.6, 1.5)
    ax.set_xlabel("point in the rhyme")
    ax.set_ylabel("log-F0 (semitones)")
    frame(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "tone_contours.pdf")


def training_curves():
    # Section 7: validation losses of the 150k-step run, each divided by its
    # value at step 10k (one axis for measures of different scale).
    steps = [10, 20, 30, 50, 90, 150]
    series = [
        ("pause head", [0.648, 0.655, 0.691, 0.789, 0.939, 1.101], ORANGE, "s", "--"),
        ("pitch-contour flow", [0.652, 0.649, 0.689, 0.738, 0.849, 0.952], YELLOW, "^", "-."),
        ("mel decoder", [0.266, 0.249, 0.242, 0.235, 0.230, 0.229], BLUE, "o", "-"),
        ("durations", [0.420, 0.363, 0.347, 0.325, 0.322, 0.325], AQUA, "D", ":"),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=":")
    nudge = {"mel decoder": 3, "durations": -3}
    for name, vals, color, marker, ls in series:
        rel = [v / vals[0] for v in vals]
        ax.plot(steps, rel, color=color, lw=2, ls=ls, marker=marker, ms=4.5,
                markeredgecolor="white", markeredgewidth=0.7)
        ax.annotate(name, (steps[-1], rel[-1]), xytext=(6, nudge.get(name, 0)),
                    textcoords="offset points", va="center", color=TEXT)
    ax.set_xticks([10, 50, 90, 150], ["10k", "50k", "90k", "150k"])
    ax.set_xlim(5, 215)
    ax.set_ylim(0.7, 1.8)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss / loss at 10k")
    frame(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "training_curves.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tone_contours()
    training_curves()
