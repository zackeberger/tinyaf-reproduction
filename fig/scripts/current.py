#!/usr/bin/env python3
"""Compare baseline current with current after adding TinyAF.

Values are supplied measurements in microamperes. The bracket above the bars
shows the absolute increase. No external data is required.

Writes ``current.png`` and ``current.pdf`` to ``fig/outputs`` by default.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


CONDITIONS = ("Baseline", "+ TinyAF")
CURRENT_UA = (642.1, 670.9)
TINYAF_COLOR = "#5BA3D6"
GREY = "#B6BCC6"
TEXT_COLOR = "#202020"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
FONT_PATH = Path(__file__).resolve().parents[1] / "fonts" / "eb-garamond" / "EBGaramond.ttf"


def configure_style() -> None:
    """Use the bundled EB Garamond font for the TinyAF figures."""
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams.update(
        {
            "font.family": "EB Garamond",
            "axes.labelsize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 16,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_figure() -> tuple[plt.Figure, plt.Axes]:
    """Build the current comparison with a zero baseline and delta bracket."""
    configure_style()
    fig, axis = plt.subplots(figsize=(5.4, 5.0))
    positions = (0, 1)
    colors = (GREY, TINYAF_COLOR)
    bars = axis.bar(
        positions,
        CURRENT_UA,
        width=0.58,
        color=colors,
        edgecolor=colors,
        linewidth=0.8,
        zorder=2,
    )

    for bar, value in zip(bars, CURRENT_UA):
        axis.annotate(
            f"{value:.1f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=16,
            color=TEXT_COLOR,
        )

    bracket_y = max(CURRENT_UA) + 100
    axis.plot(
        [positions[0], positions[0], positions[1], positions[1]],
        [bracket_y - 15, bracket_y, bracket_y, bracket_y - 15],
        color=TINYAF_COLOR,
        linewidth=1.2,
    )
    increase = CURRENT_UA[1] - CURRENT_UA[0]
    axis.annotate(
        f"+{increase:.1f} μA",
        (0.5, bracket_y),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=16,
        color=TINYAF_COLOR,
    )

    axis.set_ylabel("Current (μA)", labelpad=8)
    axis.set_xticks(positions, CONDITIONS)
    axis.set_xlim(-0.6, 1.6)
    axis.set_ylim(0, bracket_y + 75)
    axis.set_yticks(range(0, 801, 200))
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="x", length=0, pad=8)
    fig.tight_layout()
    return fig, axis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, _ = make_figure()
    for extension in ("pdf", "png"):
        fig.savefig(
            args.output_dir / f"current.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
