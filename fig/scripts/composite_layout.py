"""Shared composite typography and physical dimensions for core results.

All dimensions are inches. Fixed export bounds preserve axes alignment and
text sizes when the standalone figures are assembled without rescaling.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.transforms import Bbox


FONT_SIZE = 20
PANEL_LABEL_INSET = 0.12
CORE_RESULTS_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/core_results"
FONT_PATH = Path(__file__).resolve().parents[1] / "fonts/eb-garamond/EBGaramond.ttf"
BOLD_FONT_PATH = FONT_PATH.with_name("EBGaramond-Bold.ttf")
LIGHT_BLUE = "#5BA3D6"
BLACK = "#000000"
GRID_COLOR = "#D8D8D8"
GRID_STYLE = {"color": GRID_COLOR, "linestyle": "-", "linewidth": 0.75, "alpha": 0.75}
AXES_HEIGHT = 4.2
AXES_BOTTOM = 1.0
TOP_MARGIN = 0.5
FIGURE_HEIGHT = AXES_BOTTOM + AXES_HEIGHT + TOP_MARGIN
# Clearances between axes boxes, from the top row down. The standalone
# canvases' blank outer margins can overlap when assembling the composite.
ROW_AXES_GAPS = (1.15, 1.5)
# The outer panels trade 0.63 inches of axes width to balance c)'s longer
# dataset labels while aligning b) with the middle burden panel.
TOP_AXES_WIDTHS = (5.83, 4.2, 4.57)
TOP_LEFT = 0.95
TOP_RIGHT = 0.1
COMPOSITE_WIDTH = 20.15
# Anchor a) and c); b)'s initial position is refined after rendering its labels.
TOP_AXES_STARTS = (
    TOP_LEFT,
    (TOP_LEFT + COMPOSITE_WIDTH - TOP_RIGHT - TOP_AXES_WIDTHS[1]) / 2,
    COMPOSITE_WIDTH - TOP_RIGHT - TOP_AXES_WIDTHS[2],
)
BURDEN_PANEL_HEIGHT = AXES_HEIGHT
BURDEN_LEFT = 1.05
BURDEN_RIGHT = 0.25
BURDEN_WIDTH = COMPOSITE_WIDTH
# Match a), d), and the burden axes widths; absorb the difference in the gaps.
BURDEN_PANEL_WIDTH = TOP_AXES_WIDTHS[0]
BURDEN_GAP = (BURDEN_WIDTH - BURDEN_LEFT - BURDEN_RIGHT - 3 * BURDEN_PANEL_WIDTH) / 2
BURDEN_HEIGHT = AXES_BOTTOM + BURDEN_PANEL_HEIGHT + TOP_MARGIN
MIDDLE_AXES_HEIGHT = BURDEN_PANEL_WIDTH
# Align the full predictive-value panel, including its letter and dataset
# labels, with the SHDB column; keep its right axes edge over IRIDIA.
PREDICTIVE_LEFT = 1.8
MIDDLE_AXES_STARTS = (
    BURDEN_LEFT,
    BURDEN_LEFT + BURDEN_PANEL_WIDTH + BURDEN_GAP + PREDICTIVE_LEFT - PANEL_LABEL_INSET,
)
PREDICTIVE_AXES_WIDTH = COMPOSITE_WIDTH - BURDEN_RIGHT - MIDDLE_AXES_STARTS[1]
PREDICTIVE_WIDTH = PREDICTIVE_LEFT + PREDICTIVE_AXES_WIDTH + 0.4

# Width, left margin, right margin. Middle-row axes are taller to keep d) square.
PANEL_LAYOUTS = {
    "operations": (TOP_LEFT + TOP_AXES_WIDTHS[0] + TOP_RIGHT, TOP_LEFT, TOP_RIGHT),
    "model_performance_v_ops": (1.0 + TOP_AXES_WIDTHS[1] + 1.05, 1.0, 1.05),
    "external_validation": (1.45 + TOP_AXES_WIDTHS[2] + TOP_RIGHT, 1.45, TOP_RIGHT),
    "reversed_roc": (MIDDLE_AXES_HEIGHT + 1.05 + 0.25, 1.05, 0.25),
    "predictive_value": (PREDICTIVE_WIDTH, PREDICTIVE_LEFT, 0.4),
}
COMPOSITE_HEIGHT = (
    AXES_BOTTOM + 2 * AXES_HEIGHT + MIDDLE_AXES_HEIGHT + sum(ROW_AXES_GAPS) + TOP_MARGIN
)


def configure_style() -> None:
    """Default to 20-point text; counts and the ROC watermark override this."""
    font_manager.fontManager.addfont(FONT_PATH)
    font_manager.fontManager.addfont(BOLD_FONT_PATH)
    plt.rcParams.update({
        "font.family": "EB Garamond",
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "legend.title_fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE,
        "figure.labelsize": FONT_SIZE,
        "mathtext.fontset": "custom",
        "mathtext.rm": "EB Garamond",
        "mathtext.it": "EB Garamond:italic",
        "mathtext.bf": "EB Garamond:bold",
        "mathtext.cal": "EB Garamond",
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "axes.titlecolor": BLACK,
        "axes.edgecolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "legend.labelcolor": BLACK,
        **{f"grid.{key}": value for key, value in GRID_STYLE.items()},
        "axes.linewidth": 0.9,
        "hatch.linewidth": 1.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_single_panel(name: str, *, figure=None, origin=(0.0, 0.0)):
    """Create an axes box, either standalone or at an origin in the composite."""
    width, left, right = PANEL_LAYOUTS[name]
    axes_height = MIDDLE_AXES_HEIGHT if name in {"reversed_roc", "predictive_value"} else AXES_HEIGHT
    fig = figure if figure is not None else plt.figure(
        figsize=(width, AXES_BOTTOM + axes_height + TOP_MARGIN)
    )
    fw, fh = fig.get_size_inches()
    x, y = origin
    axis = fig.add_axes([
        (x + left) / fw, (y + AXES_BOTTOM) / fh,
        (width - left - right) / fw, axes_height / fh,
    ])
    return fig, axis


def make_burden_panels(*, figure=None, origin=(0.0, 0.0)):
    """Create three wider panels with compact gaps and the shared axes height."""
    fig = figure if figure is not None else plt.figure(
        figsize=(BURDEN_WIDTH, BURDEN_HEIGHT)
    )
    fw, fh = fig.get_size_inches()
    x, y = origin
    axes = []
    for index in range(3):
        shared = {"sharex": axes[0], "sharey": axes[0]} if axes else {}
        axis = fig.add_axes([
            (x + BURDEN_LEFT + index * (BURDEN_PANEL_WIDTH + BURDEN_GAP)) / fw,
            (y + AXES_BOTTOM) / fh,
            BURDEN_PANEL_WIDTH / fw, BURDEN_PANEL_HEIGHT / fh,
        ], **shared)
        if index:
            axis.tick_params(labelleft=False)
        axes.append(axis)
    return fig, tuple(axes)


def add_panel_label(fig, label, origin, *, height=FIGURE_HEIGHT, align_y=None):
    """Place a bold letter at the panel margin; align_y is a figure coordinate."""
    width, figure_height = fig.get_size_inches()
    x, y = origin
    label_y = (y + height - 0.12) / figure_height if align_y is None else align_y
    return fig.text(
        (x + PANEL_LABEL_INSET) / width, label_y,
        f"{label})", fontfamily="EB Garamond", fontsize=FONT_SIZE,
        fontweight="bold", color=BLACK, ha="left",
        va="top" if align_y is None else "center_baseline",
    )


def save_figure(fig: plt.Figure, path: Path, *, dpi: int = 300) -> None:
    """Save the complete canvas without independently cropping each panel."""
    width, height = fig.get_size_inches()
    fig.savefig(path, dpi=dpi, bbox_inches=Bbox.from_bounds(0, 0, width, height),
                facecolor="white")
