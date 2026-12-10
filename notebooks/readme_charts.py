"""Draw the two data exploration charts in the README.

Run from the main project folder: pip install matplotlib, then
python notebooks/readme_charts.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline.program0 import MEASURE_ALL  # noqa: E402
from src.data_io import load_input, load_sas_output  # noqa: E402

OUT = ROOT / "docs" / "images"
BLUE, GRAY, INK, MUTED = "#2a78d6", "#a8a7a2", "#0b0b0b", "#52514e"


def new_chart(title):
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150, facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=14)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def measures_per_hospital():
    data = load_input()
    names = {c.upper(): c for c in data.columns}
    counts = data[[names[m] for m in MEASURE_ALL]].notna().sum(axis=1)
    median = counts.median()

    fig, ax = new_chart(f"How many of the {len(MEASURE_ALL)} measures each hospital reports")
    ax.hist(counts, bins=range(1, len(MEASURE_ALL) + 2), color=BLUE, rwidth=0.8)
    ax.axvline(median + 0.5, color=INK, linewidth=1, linestyle="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    ax.annotate(f"Median: {median:.0f} measures", (median + 1.2, ax.get_ylim()[1] * 0.92), color=INK)
    ax.set_xlabel("Measures reported", color=MUTED)
    ax.set_ylabel("Hospitals", color=MUTED)
    save(fig, "measures-per-hospital.png")


def star_ratings():
    star = load_sas_output("star_2025jul")["star"]
    labels = ["1 star", "2 stars", "3 stars", "4 stars", "5 stars", "No rating"]
    values = [int((star == n).sum()) for n in range(1, 6)] + [int(star.isna().sum())]

    fig, ax = new_chart(f"Star ratings for {len(star):,} hospitals (SAS results)")
    bars = ax.bar(labels, values, color=[BLUE] * 5 + [GRAY], width=0.6)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], color=INK, padding=2)
    ax.set_ylim(0, max(values) * 1.35)
    ax.annotate("Not enough measure\ngroups to be rated", (5, max(values) * 1.12),
                ha="center", color=MUTED, fontsize=9)
    ax.set_ylabel("Hospitals", color=MUTED)
    save(fig, "star-ratings.png")


if __name__ == "__main__":
    measures_per_hospital()
    star_ratings()
