#!/usr/bin/env python3
"""Plot mock feature-performance bars, not measured results.

Writes grouped AUROC and AUPRC bars to ``fig/outputs/inputs_and_outputs`` as
``feature_performance.png`` and ``feature_performance.pdf``. All values are
illustrative and marked with a watermark.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

if __package__:
    from .performance_layout import (
        CATEGORY_LABEL_PAD, HEADER_Y, make_performance_figure, panel_y,
        save_performance_figure,
    )
else:
    from performance_layout import (
        CATEGORY_LABEL_PAD, HEADER_Y, make_performance_figure, panel_y,
        save_performance_figure,
    )


FEATURES = (
    {"name": "RR Intervals", "auroc": 0.8, "auprc": 0.8},
    {"name": "Normalized\nECG", "auroc": 0.8, "auprc": 0.8},
    {"name": "Normalized\nECG + RR Intervals", "auroc": 0.9, "auprc": 0.9},
)

AUROC_COLOR = "#5BA3D6"
AUPRC_COLOR = "#DF965A"
GRID_COLOR = "#D8D8D8"
METRIC_ORDER = ("auroc", "auprc")
METRIC_COLORS = {"auroc": AUROC_COLOR, "auprc": AUPRC_COLOR}
# Illustrative CI half-widths only; these are not estimated from measured data.
MOCK_CI_HALF_WIDTHS = {"auroc": (0.025, 0.025, 0.02), "auprc": (0.04, 0.04, 0.03)}
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "inputs_and_outputs"
FONT_PATH = Path(__file__).resolve().parents[1] / "fonts" / "eb-garamond" / "EBGaramond.ttf"


def configure_style() -> None:
    """Match the typography and styling of the model-performance figure."""
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams.update(
        {
            "font.family": "EB Garamond",
            "font.size": 20,
            "axes.labelsize": 20,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_figure(*, figure=None, origin=(0.0, 0.0)) -> tuple[plt.Figure, plt.Axes]:
    """Build grouped metric bars on a shared 0–1 performance axis."""
    configure_style()
    fig, (axis,) = make_performance_figure(left_margin=0.5, figure=figure, origin=origin)
    center = (axis.get_position().x0 + axis.get_position().x1) / 2
    method_positions = tuple(index * 0.85 for index in range(len(FEATURES)))
    bar_width = 0.23
    bar_spacing = 0.27

    for metric_index, metric in enumerate(METRIC_ORDER):
        offset = (metric_index - (len(METRIC_ORDER) - 1) / 2) * bar_spacing
        positions = [position + offset for position in method_positions]
        values = [feature[metric] for feature in FEATURES]
        axis.bar(
            positions, values, width=bar_width, color=METRIC_COLORS[metric],
            label=metric.upper(), zorder=3,
        )
        axis.errorbar(
            positions, values, yerr=MOCK_CI_HALF_WIDTHS[metric],
            fmt="o", color="#000000", ecolor="#000000", markersize=5,
            elinewidth=1.4, capsize=4, capthick=1.4, zorder=4,
        )

    axis.text(
        0.5, 0.5, "MOCKUP", transform=axis.transAxes,
        ha="center", va="center", fontsize=46, color="#CF737B",
        rotation=30, alpha=0.20, zorder=10, gid="feature-watermark",
    )
    axis.set_ylim(0.0, 1.0)
    axis.set_yticks((0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
    axis.set_xticks(
        method_positions, [feature["name"] for feature in FEATURES], va="center",
    )
    axis.set_xlim(method_positions[0] - 0.5, method_positions[-1] + 0.5)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.75, alpha=0.65)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_zorder(5)
    axis.tick_params(axis="x", length=0, pad=CATEGORY_LABEL_PAD)
    axis.tick_params(axis="y", direction="out", pad=6)
    axis.legend(
        loc="center", bbox_to_anchor=(center, panel_y(fig, HEADER_Y, origin)),
        bbox_transform=fig.transFigure, ncol=2, borderpad=0, borderaxespad=0,
        frameon=False, fontsize=20, handlelength=1.0, handletextpad=0.5,
    )

    return fig, axis


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, _ = make_figure()
    for extension in ("png", "pdf"):
        save_performance_figure(
            fig,
            OUTPUT_DIR / f"feature_performance.{extension}",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
