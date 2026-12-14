#!/usr/bin/env python3
"""Plot TinyAF/AFL specificity against sensitivity on the external datasets.

One panel, one curve per external validation dataset (Icentia11k, IRIDIA-AF,
SHDB-AF, CPSC2021), with patient-level bootstrap 95% bands. The figure carries
no title; the legend identifies the datasets. A diagonal MOCKUP watermark
marks the figure as a preview.

The curves are redrawn from the bootstrap results saved in
``logs/reversed-roc/reversed_roc_data.pkl``, copied from
tinyaf-research's ``tinyaf/generate_figures/output/spec_sens/``. No inference
or bootstrap is performed here. Each dataset entry holds ``sensitivities``,
``spec_mean``, ``spec_low`` and ``spec_high`` arrays.

The model is ``F_HR+HRV_ALIGNED_CAT_TWO_CNN_60_40_16_3_1_8`` (TinyAF/AFL),
trained on BWH with the AF/AFL endpoint. Icentia11k used 10 bootstrap draws and
the others 1000, so the Icentia11k band is close to that sample's min and max
rather than a 95% interval.

Writes reversed_roc.png and reversed_roc.pdf to fig/outputs/core_results.

    python fig/scripts/reversed_roc.py
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        GRID_STYLE, LIGHT_BLUE,
        FONT_SIZE, configure_style, make_single_panel, save_figure,
    )
else:
    from composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        GRID_STYLE, LIGHT_BLUE,
        FONT_SIZE, configure_style, make_single_panel, save_figure,
    )


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "logs/reversed-roc/reversed_roc_data.pkl"
FIGURE_NAME = "reversed_roc"

AXIS_LABEL_PAD = 12
ORIGIN_LABEL_OFFSET = -26

X_TICKS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
Y_TICKS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# Legend order. The key is the dataset's key in the pickle.
DATASETS = [
    ("ICENTIA", "Icentia11k"),
    ("IRIDIA", "IRIDIA-AF"),
    ("SHDB", "SHDB-AF"),
    ("CPSC", "CPSC2021"),
]

# Muted palette shared with the other TinyAF figures.
COLOR_MAP = {
    "ICENTIA": LIGHT_BLUE,
    "IRIDIA": "#E7C65B",
    "SHDB": "#8ABFB9",
    "CPSC": "#CF737B",
}

BAND_ALPHA = 0.22
LINE_WIDTH = 2.5
WATERMARK_FONT_SIZE = 40


def make_figure(model_data: dict, *, figure=None, origin=(0.0, 0.0)):
    """Build the ROC panel at the shared physical size and font scale."""
    configure_style()
    fig, ax = make_single_panel("reversed_roc", figure=figure, origin=origin)

    for data, label in DATASETS:
        res = model_data.get(data)
        if res is None:
            print(f"No result for {data}; it is left out of the figure.")
            continue

        sens = res["sensitivities"]
        color = COLOR_MAP[data]
        ax.plot(sens, res["spec_mean"], label=label, linewidth=LINE_WIDTH, color=color)
        ax.fill_between(
            sens,
            res["spec_low"],
            res["spec_high"],
            color=color,
            alpha=BAND_ALPHA,
            linewidth=0,
        )

    ax.set_xlabel("Sensitivity", labelpad=AXIS_LABEL_PAD)
    ax.set_ylabel("Specificity", labelpad=AXIS_LABEL_PAD)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, **GRID_STYLE)
    ax.legend(loc="lower left", frameon=False)

    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", pad=8)
    ax.set_xticks(X_TICKS)
    ax.set_yticks(Y_TICKS)

    # Blank the colliding 0.0 on each axis and place one shared label on the
    # diagonal, so a single "0.0" reads as the origin of both axes.
    ax.set_xticklabels(["" if t == 0 else f"{t:.1f}" for t in X_TICKS])
    ax.set_yticklabels(["" if t == 0 else f"{t:.1f}" for t in Y_TICKS])
    ax.annotate(
        "0.0",
        xy=(0.0, 0.0),
        xytext=(ORIGIN_LABEL_OFFSET, ORIGIN_LABEL_OFFSET),
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=FONT_SIZE,
        annotation_clip=False,
    )

    ax.text(
        0.5, 0.58, "MOCKUP", transform=ax.transAxes,
        ha="center", va="center", rotation=25,
        fontsize=WATERMARK_FONT_SIZE, color="#CF737B", alpha=0.20, zorder=100,
        gid="roc-watermark",
    )
    return fig, ax


def plot(model_data: dict, output_dir: Path) -> None:
    fig, _ = make_figure(model_data)
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = output_dir / f"{FIGURE_NAME}.{extension}"
        save_figure(fig, path)
        print(f"Wrote {path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    with open(args.data, "rb") as f:
        model_data = pickle.load(f)
    if not model_data:
        raise RuntimeError(f"No bootstrap results in {args.data}; nothing to plot.")
    plot(model_data, args.output_dir)


if __name__ == "__main__":
    main()
