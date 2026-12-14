#!/usr/bin/env python3
"""Render the inputs-and-outputs composite and its standalone figures.

Endpoint alignment (a) and feature performance (b) occupy the top row;
the two panels of pareto_main_bwh span the bottom row (c). All axes retain
their standalone physical dimensions and 20-point text. Bold panel letters
use the same drawing helper and bundled EB Garamond face as core_results.
The feature and Pareto mockup watermarks remain visible.

    python fig/scripts/inputs_and_outputs.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
import numpy as np

if __package__:
    from . import endpoint_alignment, feature_performance_v_ops, pareto_frontiers
    from .composite_layout import (
        BOLD_FONT_PATH, FONT_SIZE, add_panel_label, configure_style, save_figure,
    )
    from .performance_layout import (
        AXES_BOTTOM, AXES_HEIGHT, AXES_WIDTH, FIGURE_HEIGHT, PANEL_GAP,
        save_performance_figure,
    )
else:
    import endpoint_alignment
    import feature_performance_v_ops
    import pareto_frontiers
    from composite_layout import (
        BOLD_FONT_PATH, FONT_SIZE, add_panel_label, configure_style, save_figure,
    )
    from performance_layout import (
        AXES_BOTTOM, AXES_HEIGHT, AXES_WIDTH, FIGURE_HEIGHT, PANEL_GAP,
        save_performance_figure,
    )


OUTPUT_DIR = pareto_frontiers.OUTPUT_DIR
AXES_LEFT = 1.4
RIGHT_MARGIN = 0.3
ROW_AXES_GAP = 1.45
TOP_ORIGIN_Y = AXES_HEIGHT + ROW_AXES_GAP
COMPOSITE_WIDTH = AXES_LEFT + 2 * AXES_WIDTH + PANEL_GAP + RIGHT_MARGIN
COMPOSITE_HEIGHT = TOP_ORIGIN_Y + FIGURE_HEIGHT


def validate_figure(fig, letters):
    """Check physical scale, column alignment, typography, and canvas bounds."""
    fig.canvas.draw()
    width, height = fig.get_size_inches()
    bounds = np.array([axis.get_position().bounds for axis in fig.axes])
    bounds *= [width, height, width, height]
    right_axes = AXES_LEFT + AXES_WIDTH + PANEL_GAP
    if not np.allclose(bounds[:, 2:], [AXES_WIDTH, AXES_HEIGHT]):
        raise ValueError("Composite axes must retain their standalone dimensions")
    if not np.allclose(bounds[:, 0], [AXES_LEFT, right_axes] * 2):
        raise ValueError("Both rows must share the same column alignment")
    if not np.allclose(
        bounds[:, 1], [TOP_ORIGIN_Y + AXES_BOTTOM] * 2 + [AXES_BOTTOM] * 2,
    ):
        raise ValueError("Axes must align within each row")

    overrides = {"feature-watermark": 46, "pareto-watermark": 64}
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text().strip():
            expected = overrides.get(text.get_gid(), FONT_SIZE)
            if text.get_fontsize() != expected:
                raise ValueError(f"Unexpected text size for {text.get_text()!r}")
    for letter in letters:
        font = Path(font_manager.findfont(letter.get_fontproperties())).resolve()
        if font != BOLD_FONT_PATH.resolve():
            raise ValueError("Panel letters must use the bundled bold EB Garamond face")

    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    if tight.x0 < 0 or tight.y0 < 0 or tight.x1 > width or tight.y1 > height:
        raise ValueError(f"Composite content extends beyond the canvas: {tight.bounds}")
    upper_bounds = [axis.get_tightbbox(renderer) for axis in fig.axes[:2]]
    upper_bounds += [legend.get_window_extent(renderer) for legend in fig.legends]
    lower_bounds = [axis.get_tightbbox(renderer) for axis in fig.axes[2:]]
    if min(box.y0 for box in upper_bounds) <= max(box.y1 for box in lower_bounds):
        raise ValueError("Composite rows overlap")


def make_composite(frame, operations):
    configure_style()
    fig = plt.figure(figsize=(COMPOSITE_WIDTH, COMPOSITE_HEIGHT))
    right_axes = AXES_LEFT + AXES_WIDTH + PANEL_GAP
    _, endpoint_axis = endpoint_alignment.make_figure(
        figure=fig, origin=(AXES_LEFT - 1.3, TOP_ORIGIN_Y),
    )
    _, feature_axis = feature_performance_v_ops.make_figure(
        figure=fig, origin=(right_axes - 0.5, TOP_ORIGIN_Y),
    )
    _, pareto_axes = pareto_frontiers.make_figure(
        frame, operations, figure=fig, origin=(AXES_LEFT - 0.9, 0.0),
    )
    letters = [
        add_panel_label(fig, label, (x, 0.0), align_y=axis.get_position().y1)
        for label, x, axis in (
            ("a", 0.0, endpoint_axis),
            ("b", right_axes - 0.9, feature_axis),
            ("c", 0.0, pareto_axes[0]),
        )
    ]
    validate_figure(fig, letters)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible mockup points")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for stem, builder in (
        ("endpoint_alignment", endpoint_alignment.make_figure),
        ("feature_performance", feature_performance_v_ops.make_figure),
    ):
        fig, _ = builder()
        for extension in ("png", "pdf"):
            save_performance_figure(fig, args.output_dir / f"{stem}.{extension}")
        plt.close(fig)
        print(f"Wrote {stem}.png / .pdf", flush=True)

    frame, operations = pareto_frontiers.mockup_data(args.seed)
    pareto_frontiers.all_models_bwh(frame, operations, args.output_dir)
    print("Wrote the main, operations, and RAM-labeled Pareto figures", flush=True)
    fig = make_composite(frame, operations)
    for extension in ("png", "pdf"):
        save_figure(fig, args.output_dir / f"inputs-and-outputs.{extension}")
    plt.close(fig)
    print("Wrote inputs-and-outputs.png / .pdf; verified layout and typography", flush=True)


if __name__ == "__main__":
    main()
