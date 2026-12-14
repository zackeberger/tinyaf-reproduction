"""Shared physical axes dimensions for the performance figures.

The axes size matches the endpoint-alignment reference, rounded to 0.001 inch.
Titles and top legends share one center line; category labels, bottom legends,
and resource labels share another. Endpoint and feature exports share a height;
plots without a header trim the unused top row. Bottom alignment at the same
physical scale preserves the axes and footer positions across all figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


FIGURE_HEIGHT = 5.1
AXES_WIDTH = 6.264
AXES_HEIGHT = 3.470
AXES_BOTTOM = 1.05
PANEL_GAP = 1.05
HEADER_Y = (AXES_BOTTOM + AXES_HEIGHT + 0.32) / FIGURE_HEIGHT
FOOTER_Y = 0.40 / FIGURE_HEIGHT
CATEGORY_LABEL_PAD = (AXES_BOTTOM - 0.40) * 72


def make_performance_figure(
    ncols: int = 1, *, left_margin: float, right_margin: float = 0.2,
    figure=None, origin=(0.0, 0.0),
) -> tuple[plt.Figure, tuple[plt.Axes, ...]]:
    """Draw fixed-size axes standalone or at an inch origin in a composite."""
    figure_width = (
        left_margin + ncols * AXES_WIDTH + (ncols - 1) * PANEL_GAP + right_margin
    )
    fig = figure if figure is not None else plt.figure(
        figsize=(figure_width, FIGURE_HEIGHT)
    )
    width, height = fig.get_size_inches()
    x, y = origin
    axes = tuple(
        fig.add_axes([
            (x + left_margin + index * (AXES_WIDTH + PANEL_GAP)) / width,
            (y + AXES_BOTTOM) / height,
            AXES_WIDTH / width, AXES_HEIGHT / height,
        ])
        for index in range(ncols)
    )
    return fig, axes


def panel_y(fig: plt.Figure, y: float, origin=(0.0, 0.0)) -> float:
    """Map a standalone header/footer position onto the containing figure."""
    return (origin[1] + y * FIGURE_HEIGHT) / fig.get_figheight()


def save_performance_figure(
    fig: plt.Figure, path: Path, *, has_header: bool = True,
) -> None:
    """Keep aligned bottom rows, trimming the top when no header is present."""
    fig.canvas.draw()
    content = fig.get_tightbbox(fig.canvas.get_renderer())
    top = FIGURE_HEIGHT if has_header else content.y1 + 0.1
    bounds = Bbox.from_extents(content.x0 - 0.1, 0, content.x1 + 0.1, top)
    fig.savefig(path, dpi=300, bbox_inches=bounds, facecolor="white")
