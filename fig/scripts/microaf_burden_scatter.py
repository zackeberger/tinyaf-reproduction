#!/usr/bin/env python3
"""Plot true versus MicroAF-S predicted AF/AFL burden for each patient.

One panel per cohort (Icentia11K, SHDB-AF, then IRIDIA-AF). Predicted burden is on x and
true burden on y, both as a percentage of the patient's analysed 10 s windows,
with every patient drawn against y = x. The annotation is the mean across
patients of |predicted - true| in percentage points. The median and IQR are
printed to the console only. Icentia11K has no MicroAF scores, so its panel is empty.

Inputs, copied from tinyaf-research:

* ``logs/microaf-s-burden/npz_{shdb,iridia}/models_d3_S_s2.npz``: the
  ``score_val --save`` output for the shipping MicroAF-S checkpoint, holding
  per-window ``y``, ``logit`` and ``patient_id`` (from ``logs/d3/``).
* ``logs/microaf-s-burden/operating_point.json``: the per-checkpoint
  thresholds at 85% sensitivity on BWH-validation (from
  ``tinyaf/operating_point.json``).

Windows are classed positive when sigmoid(logit) >= the threshold. No
inference is performed.

Writes microaf_S_burden_scatter.png and microaf_S_burden_scatter.pdf to
fig/outputs/core_results.

    python fig/scripts/microaf_burden_scatter.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory

if __package__:
    from .composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        BLACK, GRID_STYLE, LIGHT_BLUE,
        AXES_BOTTOM, BURDEN_PANEL_HEIGHT, BURDEN_WIDTH,
        FONT_SIZE, configure_style, make_burden_panels, save_figure,
    )
else:
    from composite_layout import (
        CORE_RESULTS_OUTPUT_DIR as OUTPUT_DIR,
        BLACK, GRID_STYLE, LIGHT_BLUE,
        AXES_BOTTOM, BURDEN_PANEL_HEIGHT, BURDEN_WIDTH,
        FONT_SIZE, configure_style, make_burden_panels, save_figure,
    )


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "logs/microaf-s-burden"

# The shipping MicroAF-S checkpoint (tinyaf-research ``frozen.SHIPPING["S"]``).
RUNG = "S"
CHECKPOINT = "models_d3_S_s2"
LABEL = f"MicroAF-{RUNG}"
OUT_NAME = f"microaf_{RUNG}_burden_scatter"

DATASETS = ["SHDB", "IRIDIA"]
PANEL_ORDER = ["ICENTIA", *DATASETS]
LOGITS_SUBDIR = {"SHDB": "npz_shdb", "IRIDIA": "npz_iridia"}
DISPLAY_NAME = {"ICENTIA": "Icentia11K", "SHDB": "SHDB-AF", "IRIDIA": "IRIDIA-AF"}

XLABEL = "Predicted burden (%)"
YLABEL = "True burden (%)"

MARKER_COLOR = LIGHT_BLUE
SMALL_COHORT_MARKER = dict(s=60, alpha=0.65, edgecolors="white", linewidths=0.6)
LARGE_COHORT_MARKER = dict(s=24, alpha=0.25, edgecolors="none")
LARGE_COHORT_THRESHOLD = 2000

AXIS_PAD_FRAC = 0.025

FULL_PCT = 100.0
BURDEN_TICKS = [0, 25, 50, 75, 100]
MAE_X_FRAC = 0.95
# 4 minutes per hour above zero, expressed in percent.
MAE_Y_PCT = 4.0 / 60.0 * 100.0


def operating_threshold(input_dir: Path) -> float:
    path = input_dir / "operating_point.json"
    thresholds = json.loads(path.read_text())["thresholds"]
    if CHECKPOINT not in thresholds:
        raise KeyError(f"{path} has no threshold for {CHECKPOINT}; known: {sorted(thresholds)}")
    return float(thresholds[CHECKPOINT])


def patient_burden(y_true, y_hat, patient_ids) -> dict:
    """Per-patient true and predicted burden, in percent of that patient's windows."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_hat = np.asarray(y_hat, dtype=np.float64)
    _, inv = np.unique(np.asarray(patient_ids), return_inverse=True)
    n = int(inv.max()) + 1
    windows = np.bincount(inv, minlength=n).astype(np.float64)
    return {
        "true_pct": np.bincount(inv, weights=y_true, minlength=n) / windows * 100.0,
        "pred_pct": np.bincount(inv, weights=y_hat, minlength=n) / windows * 100.0,
        "n_windows": int(len(y_true)),
    }


def load_scores(data: str, input_dir: Path, threshold: float) -> dict:
    path = input_dir / LOGITS_SUBDIR[data] / f"{CHECKPOINT}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}: no saved scores for {LABEL} on {data}")
    z = np.load(path)
    # Saves from 2026-10-15 on carry the operating threshold as ``threshold`` and
    # the training-time one as ``training_threshold``; only that layout can be
    # checked against operating_point.json.
    if "training_threshold" in z.files:
        saved = float(z["threshold"])
        if abs(saved - threshold) > 1e-6:
            raise RuntimeError(
                f"{path} was saved at threshold {saved:.6f} but operating_point.json "
                f"gives {threshold:.6f} for {CHECKPOINT}"
            )
    y = z["y"].astype(np.float64)
    p = 1.0 / (1.0 + np.exp(-z["logit"].astype(np.float64)))
    res = patient_burden(y, p >= threshold, z["patient_id"])
    res.update(threshold=threshold, source=str(path))
    return res


def error_summary(true_pct, pred_pct) -> dict:
    """Mean, median and IQR across patients of |predicted - true|, in percentage points."""
    err = np.abs(np.asarray(pred_pct, dtype=np.float64) - np.asarray(true_pct, dtype=np.float64))
    return {"mae": float(err.mean()), "median": float(np.median(err)),
            "p25": float(np.percentile(err, 25)), "p75": float(np.percentile(err, 75))}


def draw_panel(ax, res: dict | None, data: str) -> None:
    lim = FULL_PCT
    ax.set_title(DISPLAY_NAME[data], fontsize=FONT_SIZE, pad=15)
    pad = lim * AXIS_PAD_FRAC
    ax.set_xlim(-pad, lim + pad)
    ax.set_ylim(-pad, lim + pad)
    ax.set_xticks(BURDEN_TICKS)
    ax.set_yticks(BURDEN_TICKS)
    ax.set_aspect("auto")
    ax.set_axisbelow(True)
    ax.grid(True, **GRID_STYLE)
    ax.tick_params(axis="both", labelsize=FONT_SIZE, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if res is None:
        return

    x, y = res["pred_pct"], res["true_pct"]
    marker = LARGE_COHORT_MARKER if len(x) > LARGE_COHORT_THRESHOLD else SMALL_COHORT_MARKER
    ax.plot([0, lim], [0, lim], color=BLACK, linestyle="--", linewidth=2, zorder=1)
    ax.scatter(x, y, color=MARKER_COLOR, zorder=2, **marker)

    s = error_summary(y, x)
    ax.text(
        MAE_X_FRAC, MAE_Y_PCT,
        f"MAE {s['mae']:.1f}%",
        transform=blended_transform_factory(ax.transAxes, ax.transData),
        ha="right", va="bottom", linespacing=1.4,
        fontsize=FONT_SIZE,
    )


def make_figure(results: dict, *, figure=None, origin=(0.0, 0.0)):
    """Build three wider panels matching the top row's axes height."""
    configure_style()
    fig, axes = make_burden_panels(figure=figure, origin=origin)
    for ax, data in zip(axes, PANEL_ORDER):
        draw_panel(ax, results.get(data), data)

    fw, fh = fig.get_size_inches()
    x, y = origin
    fig.text((x + BURDEN_WIDTH / 2) / fw, (y + 0.12) / fh,
             XLABEL, fontsize=FONT_SIZE, ha="center", va="bottom")
    fig.text((x + 0.12) / fw, (y + AXES_BOTTOM + BURDEN_PANEL_HEIGHT / 2) / fh,
             YLABEL, fontsize=FONT_SIZE, ha="left", va="center", rotation=90)
    return fig, axes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    threshold = operating_threshold(args.input_dir)
    results = {d: load_scores(d, args.input_dir, threshold) for d in DATASETS}

    fig, _ = make_figure(results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / OUT_NAME
    save_figure(fig, base.with_suffix(".png"))
    save_figure(fig, base.with_suffix(".pdf"))
    plt.close(fig)

    for data in DATASETS:
        res = results[data]
        s = error_summary(res["true_pct"], res["pred_pct"])
        print(f"  {DISPLAY_NAME[data]}, {LABEL}: {len(res['true_pct'])} patients, "
              f"threshold {res['threshold']:.4f} | |predicted - true| MAE {s['mae']:.2f}, "
              f"median {s['median']:.2f} [{s['p25']:.2f}-{s['p75']:.2f}] pct points")
    print(f"-> {base}.png / .pdf")


if __name__ == "__main__":
    main()
