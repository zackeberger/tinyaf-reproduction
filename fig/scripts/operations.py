#!/usr/bin/env python3
"""Plot total operations with solid minima and hatched min-to-max extensions.

Totals include shared prep, specific prep, and inference. Ranges are over
the evaluated 4-, 9-, and 20-RR-interval cases in operation_counts.json;
they are not worst-case bounds over arbitrary ECGs. TinyAF denotes TinyAF-S.
Solid bars end at the minimum; pale, diagonally hatched extensions end
at a solid maximum line. Variable counts have two-line max-to-min labels;
fixed counts use a single scientific-notation label. Count annotations are
16-point text so the full values fit within the compact panel.

Running this script writes ``operations.png`` and ``operations.pdf`` to
``fig/outputs/core_results``.
"""

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator


if __package__:
    from .composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        LIGHT_BLUE,
        configure_style, make_single_panel, save_figure,
    )
else:
    from composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        LIGHT_BLUE,
        configure_style, make_single_panel, save_figure,
    )


METHODS = ("HR+HRV", "TinyAF", "SmallNN", "LargeNN")
MIN_OPERATIONS = (59_350, 72_179, 1_247_994, 436_398_742)
MAX_OPERATIONS = (62_540, 102_905, 1_247_994, 436_398_742)
LABELS = (
    r"$6.25 \times 10^{4}$ -" + "\n" + r"$5.94 \times 10^{4}$",
    r"$1.03 \times 10^{5}$ -" + "\n" + r"$7.22 \times 10^{4}$",
    r"$1.25 \times 10^{6}$",
    r"$4.36 \times 10^{8}$",
)
COUNT_LABEL_FONTSIZE = 16

TINYAF_COLOR = LIGHT_BLUE
GREY = "#B6BCC6"


def make_figure(*, figure=None, origin=(0.0, 0.0)) -> tuple[plt.Figure, plt.Axes]:
    """Build and return the operations bar plot."""
    configure_style()
    fig, axis = make_single_panel("operations", figure=figure, origin=origin)

    colors = [GREY, TINYAF_COLOR, GREY, GREY]
    bars = axis.bar(
        METHODS,
        MIN_OPERATIONS,
        width=0.68,
        color=colors,
        edgecolor=colors,
        linewidth=0.8,
        zorder=2,
    )

    for bar, minimum, maximum, color in zip(
        bars, MIN_OPERATIONS, MAX_OPERATIONS, colors
    ):
        if maximum > minimum:
            left, width = bar.get_x(), bar.get_width()
            # Blend with white explicitly: opaque patterns avoid PDF viewers
            # applying the pale fill's alpha to the hatch strokes as well.
            rgb = to_rgb(color)
            fill_color = tuple(1 - 0.18 * (1 - channel) for channel in rgb)
            hatch_color = tuple(1 - 0.80 * (1 - channel) for channel in rgb)
            axis.add_patch(Rectangle(
                (left, minimum), width, maximum - minimum,
                facecolor=fill_color, edgecolor=hatch_color,
                hatch="///", linewidth=bar.get_linewidth(), zorder=3,
            ))
            axis.hlines(
                maximum, left, left + width,
                color=color, linewidth=1.2, capstyle="butt", zorder=4,
            )

    axis.set_yscale("log")
    axis.set_ylim(5.0e3, 1.2e9)
    axis.set_ylabel("Operations per 10s ECG", labelpad=8)
    axis.yaxis.set_minor_locator(NullLocator())
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="x", length=0, pad=8)

    for bar, label, value in zip(bars, LABELS, MAX_OPERATIONS):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.22,
            label,
            ha="center",
            multialignment="left",
            va="bottom",
            fontsize=COUNT_LABEL_FONTSIZE,
            gid="operation-count",
        )

    return fig, axis


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, _ = make_figure()
    for extension in ("pdf", "png"):
        save_figure(
            fig,
            OUTPUT_DIR / f"operations.{extension}",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
