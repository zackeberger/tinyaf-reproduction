#!/usr/bin/env python3
"""Render the six results plots individually and as a three-row composite.

Every panel is drawn at its standalone physical scale, with 20-point text,
16-point operation-count annotations, and a 40-point ROC watermark.
The middle row places the ROC in the left column and predictive value across
the two right columns, with e)'s letter aligned to the SHDB axes below and
its right axes edge aligned to IRIDIA. The ROC axes are square and match the
width of a) and the burden panels; predictive value shares the taller middle
row's axes height. Rows share the available blank margins to reduce whitespace.
The core-results PNG and vector PDF use AUROC for the external-validation panel.
All outputs are written to fig/outputs/core_results by default.
The standalone AUPRC variant is regenerated with the same layout as AUROC.
Composite-only labels a)–f) identify the six plots, with f) spanning the
three burden panels. Top-row spacing includes tick labels, axis labels,
and panel letters so the visible gaps match. The outer axes widths balance
the label space to align b) with the middle burden panel in f).

    python fig/scripts/core_results.py
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np

if __package__:
    from . import (
        external_validation, microaf_burden_scatter, model_performance_v_ops,
        operations, predictive_value, reversed_roc,
    )
    from .composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        AXES_BOTTOM, AXES_HEIGHT, BURDEN_GAP, BURDEN_HEIGHT,
        BURDEN_PANEL_WIDTH, BURDEN_WIDTH,
        COMPOSITE_HEIGHT, COMPOSITE_WIDTH, FONT_SIZE,
        MIDDLE_AXES_HEIGHT, MIDDLE_AXES_STARTS, PANEL_LABEL_INSET, PANEL_LAYOUTS,
        PREDICTIVE_AXES_WIDTH, ROW_AXES_GAPS,
        TOP_AXES_STARTS, TOP_AXES_WIDTHS,
        add_panel_label, configure_style, save_figure,
    )
else:
    import external_validation
    import microaf_burden_scatter
    import model_performance_v_ops
    import operations
    import predictive_value
    import reversed_roc
    from composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        AXES_BOTTOM, AXES_HEIGHT, BURDEN_GAP, BURDEN_HEIGHT,
        BURDEN_PANEL_WIDTH, BURDEN_WIDTH,
        COMPOSITE_HEIGHT, COMPOSITE_WIDTH, FONT_SIZE,
        MIDDLE_AXES_HEIGHT, MIDDLE_AXES_STARTS, PANEL_LABEL_INSET, PANEL_LAYOUTS,
        PREDICTIVE_AXES_WIDTH, ROW_AXES_GAPS,
        TOP_AXES_STARTS, TOP_AXES_WIDTHS,
        add_panel_label, configure_style, save_figure,
    )


def external_panel(metric="AUROC", **kwargs):
    return external_validation.make_panel(
        external_validation.AUROC if metric == "AUROC" else external_validation.AUPRC,
        ylabel=metric, limits=(0.5, 1.0) if metric == "AUROC" else (0.0, 1.0),
        tick_step=0.1 if metric == "AUROC" else 0.2, **kwargs,
    )


def validate_figure(fig):
    """Check typography and clipping without writing a separate layout report."""
    fig.canvas.draw()
    texts = [
        text for text in fig.findobj(Text)
        if text.get_visible() and text.get_text().strip()
    ]
    font_overrides = {
        "operation-count": operations.COUNT_LABEL_FONTSIZE,
        "roc-watermark": reversed_roc.WATERMARK_FONT_SIZE,
    }
    for text in texts:
        expected_size = font_overrides.get(text.get_gid(), FONT_SIZE)
        if text.get_fontsize() != expected_size:
            raise ValueError(f"Expected {expected_size}-point text for {text.get_text()!r}, "
                             f"got {text.get_fontsize()}")
    width, height = fig.get_size_inches()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    if tight.x0 < -0.01 or tight.y0 < -0.01 or tight.x1 > width + 0.01 or tight.y1 > height + 0.01:
        raise ValueError(f"Figure content extends beyond its {width} x {height} inch canvas: {tight.bounds}")


def visible_panel_bounds(fig, axes, letter):
    """Measure a full panel in figure coordinates, including both y axes."""
    renderer = fig.canvas.get_renderer()
    bounds = [axis.get_tightbbox(renderer) for axis in axes]
    bounds.append(letter.get_window_extent(renderer))
    return Bbox.union(bounds).transformed(fig.transFigure.inverted())


def make_composite(roc_data, burden_results):
    configure_style()
    fig = plt.figure(figsize=(COMPOSITE_WIDTH, COMPOSITE_HEIGHT))
    row2_y = AXES_HEIGHT + ROW_AXES_GAPS[1]
    row1_y = row2_y + MIDDLE_AXES_HEIGHT + ROW_AXES_GAPS[0]
    top_axes = []
    top_groups = []
    top_letters = []
    for label, name, builder, axes_left in zip(
        "abc",
        ("operations", "model_performance_v_ops", "external_validation"),
        (operations.make_figure, model_performance_v_ops.make_figure, external_panel),
        TOP_AXES_STARTS,
    ):
        x = axes_left - PANEL_LAYOUTS[name][1]
        result = builder(figure=fig, origin=(x, row1_y))
        letter = add_panel_label(fig, label, (x, row1_y), align_y=result[1].get_position().y1)
        top_axes.append(result[1])
        top_groups.append(result[1:])
        top_letters.append(letter)

    # Center the complete b) panel between a) and c), including its twin-axis
    # labels and the long dataset names on c). Keep the outer panels anchored.
    fig.canvas.draw()
    visible_bounds = [
        visible_panel_bounds(fig, axes, letter)
        for axes, letter in zip(top_groups, top_letters)
    ]
    shift = (
        visible_bounds[0].x1 + visible_bounds[2].x0
        - visible_bounds[1].x0 - visible_bounds[1].x1
    ) / 2
    # Capture both positions first: setting one twin's position also moves the other.
    middle_positions = [axis.get_position().frozen() for axis in top_groups[1]]
    for axis, bounds in zip(top_groups[1], middle_positions):
        axis.set_position(bounds.translated(shift, 0))
    label_x, label_y = top_letters[1].get_position()
    top_letters[1].set_position((label_x + shift, label_y))

    roc_origin = (MIDDLE_AXES_STARTS[0] - PANEL_LAYOUTS["reversed_roc"][1], row2_y)
    _, roc_axis = reversed_roc.make_figure(roc_data, figure=fig, origin=roc_origin)
    # Align both middle-row letters with the ROC's top labeled tick (1.0).
    middle_label_y = fig.transFigure.inverted().transform(
        roc_axis.transData.transform((0.0, 1.0))
    )[1]
    add_panel_label(fig, "d", roc_origin, align_y=middle_label_y)
    predictive_origin = (
        MIDDLE_AXES_STARTS[1] - PANEL_LAYOUTS["predictive_value"][1], row2_y,
    )
    _, predictive_axis = predictive_value.make_figure(
        figure=fig,
        origin=predictive_origin,
    )
    predictive_letter = add_panel_label(fig, "e", predictive_origin, align_y=middle_label_y)
    burden_x = (COMPOSITE_WIDTH - BURDEN_WIDTH) / 2
    _, burden_axes = microaf_burden_scatter.make_figure(
        burden_results, figure=fig, origin=(burden_x, 0.0),
    )
    add_panel_label(fig, "f", (burden_x, 0.0), height=BURDEN_HEIGHT)
    fig.canvas.draw()
    for row_axes, origin_y, axes_height in (
        (top_axes, row1_y, AXES_HEIGHT),
        ((roc_axis, predictive_axis), row2_y, MIDDLE_AXES_HEIGHT),
        (burden_axes, 0.0, AXES_HEIGHT),
    ):
        for axis in row_axes:
            bounds = axis.get_position()
            if not np.allclose(
                [bounds.y0 * COMPOSITE_HEIGHT, bounds.height * COMPOSITE_HEIGHT],
                [origin_y + AXES_BOTTOM, axes_height],
            ):
                raise ValueError("Composite axes do not match the shared row geometry")
    top_bounds = np.array([axis.get_position().bounds for axis in top_axes])
    top_bounds *= [COMPOSITE_WIDTH, COMPOSITE_HEIGHT, COMPOSITE_WIDTH, COMPOSITE_HEIGHT]
    if not np.allclose(top_bounds[:, 2], TOP_AXES_WIDTHS):
        raise ValueError("Top-row axes must match the requested widths")
    visible_bounds = [
        visible_panel_bounds(fig, axes, letter)
        for axes, letter in zip(top_groups, top_letters)
    ]
    visible_gaps = np.array([
        right.x0 - left.x1 for left, right in zip(visible_bounds, visible_bounds[1:])
    ]) * COMPOSITE_WIDTH
    if np.any(visible_gaps <= 0) or not np.isclose(*visible_gaps, atol=0.001):
        raise ValueError(f"Top-row visible gaps must match without overlap: {visible_gaps}")
    bounds = roc_axis.get_position()
    if not np.isclose(bounds.width * COMPOSITE_WIDTH, bounds.height * COMPOSITE_HEIGHT):
        raise ValueError("ROC axes must be square")
    burden_bounds = np.array([axis.get_position().bounds for axis in burden_axes])
    burden_bounds *= [COMPOSITE_WIDTH, COMPOSITE_HEIGHT, COMPOSITE_WIDTH, COMPOSITE_HEIGHT]
    if not np.allclose(burden_bounds[:, 2:], [BURDEN_PANEL_WIDTH, AXES_HEIGHT]):
        raise ValueError("Burden panels must share the requested width and height")
    if not np.allclose(
        [top_bounds[0, 2], roc_axis.get_position().width * COMPOSITE_WIDTH],
        burden_bounds[0, 2],
    ):
        raise ValueError("Panels a), d), and Icentia11K in f) must have the same axes width")
    if not np.allclose(np.diff(burden_bounds[:, 0]), BURDEN_PANEL_WIDTH + BURDEN_GAP):
        raise ValueError("Burden panels must be evenly spaced")
    roc_left = roc_axis.get_position().x0 * COMPOSITE_WIDTH
    predictive_bounds = predictive_axis.get_position()
    if not np.allclose(
        [roc_left, predictive_letter.get_position()[0] * COMPOSITE_WIDTH,
         predictive_bounds.x1 * COMPOSITE_WIDTH],
        [burden_bounds[0, 0], burden_bounds[1, 0],
         burden_bounds[2, 0] + burden_bounds[2, 2]],
    ):
        raise ValueError("Panel d) must align with Icentia; e)'s letter with SHDB and right edge with IRIDIA")
    performance_center = top_bounds[1, 0] + top_bounds[1, 2] / 2
    burden_center = burden_bounds[1, 0] + burden_bounds[1, 2] / 2
    # One thousandth of an inch is less than one output pixel at 300 dpi.
    if not np.isclose(performance_center, burden_center, rtol=0, atol=0.001):
        raise ValueError("Panel b) must align with the middle burden panel in f)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--roc-data", type=Path, default=reversed_roc.DATA_PATH)
    parser.add_argument("--burden-input-dir", type=Path, default=microaf_burden_scatter.INPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.roc_data.open("rb") as source:
        roc_data = pickle.load(source)
    if not roc_data:
        raise RuntimeError(f"No bootstrap results in {args.roc_data}")
    threshold = microaf_burden_scatter.operating_threshold(args.burden_input_dir)
    burden_results = {
        cohort: microaf_burden_scatter.load_scores(cohort, args.burden_input_dir, threshold)
        for cohort in microaf_burden_scatter.DATASETS
    }

    builders = {
        "operations": operations.make_figure,
        "model_performance_v_ops": model_performance_v_ops.make_figure,
        "external_validation_auroc": external_panel,
        "external_validation_auprc": lambda: external_panel("AUPRC"),
        "reversed_roc": lambda: reversed_roc.make_figure(roc_data),
        "predictive_value": predictive_value.make_figure,
        microaf_burden_scatter.OUT_NAME: lambda: microaf_burden_scatter.make_figure(burden_results),
        "core-results": lambda: (make_composite(roc_data, burden_results),),
    }
    for stem, builder in builders.items():
        fig = builder()[0]
        validate_figure(fig)
        for extension in ("png", "pdf"):
            save_figure(fig, args.output_dir / f"{stem}.{extension}")
        plt.close(fig)
        print(f"Wrote {stem}.png / .pdf", flush=True)
    print(f"Verified: text {FONT_SIZE} pt, operation counts {operations.COUNT_LABEL_FONTSIZE} pt; "
          f"ROC watermark {reversed_roc.WATERMARK_FONT_SIZE} pt; "
          f"top/bottom axes {AXES_HEIGHT:.2f} inches high; "
          f"middle axes {MIDDLE_AXES_HEIGHT:.2f} inches high; "
          f"a)/c) axes {TOP_AXES_WIDTHS[0]:.2f}/{TOP_AXES_WIDTHS[2]:.2f} inches wide; "
          f"top-row visible gaps equal and b) aligned with the middle of f); "
          f"ROC axes square, matching a) and burden axes widths, and aligned with Icentia; "
          f"e) axes {PREDICTIVE_AXES_WIDTH:.2f} inches wide, letter aligned with SHDB "
          f"and right edge with IRIDIA; "
          f"burden axes {BURDEN_PANEL_WIDTH:.2f} inches wide; "
          f"composite {COMPOSITE_WIDTH:.2f} inches wide.")


if __name__ == "__main__":
    main()
