#!/usr/bin/env python3
"""Generate BWH Pareto-frontier mockups for operations and peak consumed RAM.

All points and confidence intervals are synthetic, not measured model results.
A fixed random seed makes the previews reproducible. Every exported figure is
watermarked MOCKUP. Writes pareto_main_bwh, pareto_operations_bwh, and
pareto_parameters_bwh as PDF and PNG files under fig/outputs/inputs_and_outputs
by default. The RAM-labeled mockup retains synthetic parameter-count coordinates.
No W&B account or network access is required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pandas as pd

if __package__:
    from .performance_layout import (
        AXES_WIDTH, FOOTER_Y, PANEL_GAP, make_performance_figure, panel_y,
        save_performance_figure,
    )
else:
    from performance_layout import (
        AXES_WIDTH, FOOTER_Y, PANEL_GAP, make_performance_figure, panel_y,
        save_performance_figure,
    )


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "inputs_and_outputs"
FONT_PATH = Path(__file__).resolve().parents[1] / "fonts" / "eb-garamond" / "EBGaramond.ttf"
NORMALIZED_LABEL = "Normalized ECG + RR Intervals"
COLORS = {NORMALIZED_LABEL: "#5BA3D6", "Raw ECG": "#CF737B"}


def mockup_data(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build frontier candidates and nearby illustrative trial models.

    At each compute budget, one strong candidate anchors the upper envelope.
    Twelve weaker candidates are spread across each interval in log compute,
    following the curve just below the envelope. The two frontiers meet at the logarithmic midpoint between
    10,000 and 100,000 operations. All values and CIs are synthetic.
    """
    rng = np.random.default_rng(seed)
    rows, complexity = [], []
    meeting_budget = np.sqrt(1e4 * 1e5)
    budgets = np.sort(np.append(np.geomspace(620, 1e6, 17), meeting_budget))
    for budget_index, macs in enumerate(budgets):
        for architecture in ("HR+HRV_ALIGNED", "CAT_TWO_CNN"):
            aligned = architecture == "HR+HRV_ALIGNED"
            progress = max(0.0, np.log10(macs / 500))
            best_roc = 0.70 + 0.28 * (1 - np.exp(-progress * 1.35))
            best_pr = 0.25 + 0.69 * (1 - np.exp(-progress * 0.95))
            if not aligned:
                distance = np.log10(macs / meeting_budget)
                # Raw ECG catches up at the meeting budget, then stays close.
                best_roc += 0.065 * min(distance, 0) + 0.006 * np.tanh(max(distance, 0))
                best_pr += 0.11 * min(distance, 0) + 0.012 * np.tanh(max(distance, 0))
            if budget_index + 1 < len(budgets):
                # Stratify x positions in log space. Weaker models cost more
                # than their anchor, so they cannot change the frontier.
                strata = (np.arange(12) + rng.uniform(0.05, 0.95, 12)) / 12
                scattered_macs = macs * (budgets[budget_index + 1] / macs) ** strata
                candidate_macs = np.concatenate(([macs], scattered_macs))
                deficits = np.concatenate(([0.0], rng.beta(1.4, 3.0, 12)))
            else:
                candidate_macs, deficits = [macs], [0.0]
            for variant, (cost, deficit) in enumerate(zip(candidate_macs, deficits)):
                model = f"B{budget_index}_{architecture}_MOCKUP_{variant}"
                roc = best_roc - deficit * min(0.24, best_roc - 0.51)
                pr = best_pr - deficit * min(0.40, best_pr - 0.02)
                complexity.append(dict(model=model, label="BOTH",
                                       model_macs=cost, model_params=max(32, round(cost / 8))))
                rows.append(dict(
                    model=model, label="BOTH", fname=f"model_{model}_cal",
                    data="BWH", roc_auc_boot_mean=roc,
                    roc_auc_ci_low=max(0.0, roc - 0.009),
                    roc_auc_ci_high=min(1.0, roc + 0.009),
                    pr_auc_boot_mean=pr,
                    pr_auc_ci_low=max(0.0, pr - 0.025),
                    pr_auc_ci_high=min(1.0, pr + 0.025),
                ))
    return pd.DataFrame(rows), pd.DataFrame(complexity)


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame[frame["model"].str.startswith("B", na=False)].copy()
    extracted = data["fname"].str.extract(r"model_(.*?)_cal", expand=False)
    data["model_name"] = extracted.fillna(data["model"])
    data["bucket"] = pd.to_numeric(data["model_name"].str.extract(r"B(\d+)_", expand=False), errors="coerce")
    data["group"] = np.select(
        [data["model_name"].str.contains(r"HR\+HRV_ALIGNED", na=False),
         data["model_name"].str.contains("CAT_TWO_CNN", na=False)],
        [NORMALIZED_LABEL, "Raw ECG"], default=None,
    )
    return data.dropna(subset=["bucket", "group"]).assign(bucket=lambda d: d["bucket"].astype(int))


def style() -> None:
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams.update({"font.family": "EB Garamond",
                         "mathtext.fontset": "custom",
                         "mathtext.rm": "EB Garamond",
                         "mathtext.it": "EB Garamond:italic",
                         "mathtext.bf": "EB Garamond:bold",
                         "mathtext.cal": "EB Garamond",
                         "font.size": 20, "axes.labelsize": 20,
                         "xtick.labelsize": 20, "ytick.labelsize": 20,
                         "axes.linewidth": 1.0,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig: plt.Figure, stem: str, output_dir: Path) -> None:
    """Export a watermarked Pareto figure in both formats."""
    for extension in ("pdf", "png"):
        save_performance_figure(fig, output_dir / f"{stem}.{extension}", has_header=False)
    plt.close(fig)


def _budget_frontier(
    frame: pd.DataFrame, metric: str, resource_column: str
) -> pd.DataFrame:
    """Return improving models, extended through the largest resource budget."""
    ordered = frame.sort_values([resource_column, metric], ascending=[True, False])
    ordered = ordered.drop_duplicates(resource_column, keep="first").copy()
    previous_best = ordered[metric].cummax().shift(fill_value=-np.inf)
    frontier = ordered[ordered[metric].gt(previous_best)].copy()
    frontier["observed_frontier"] = True

    maximum_budget = ordered[resource_column].max()
    if frontier[resource_column].iloc[-1] < maximum_budget:
        terminal = frontier.iloc[[-1]].copy()
        terminal[resource_column] = maximum_budget
        terminal["observed_frontier"] = False
        frontier = pd.concat([frontier, terminal], ignore_index=True)
    return frontier


def make_figure(
    frame: pd.DataFrame, operations: pd.DataFrame, *,
    resource_column: str = "total_operations",
    xlabel: str = "Model Complexity (# of Operations)",
    figure=None, origin=(0.0, 0.0),
) -> tuple[plt.Figure, tuple[plt.Axes, ...]]:
    """Draw one two-metric Pareto figure standalone or within a composite."""
    candidates = prepare(frame[frame["data"].eq("BWH")]).merge(
        operations,
        on=["model", "label"],
        how="left",
        validate="many_to_one",
    )
    missing = candidates[
        candidates[["model_macs", "model_params"]].isna().any(axis=1)
    ]["model"].unique()
    if len(missing):
        preview = ", ".join(map(str, missing[:5]))
        raise RuntimeError(
            f"Missing complexity counts for {len(missing)} BWH models: {preview}"
        )
    candidates["total_operations"] = candidates["model_macs"]

    style()
    fig, axes = make_performance_figure(
        ncols=2, left_margin=0.9, figure=figure, origin=origin,
    )
    metrics = (
        ("roc_auc_boot_mean", "roc_auc_ci_low", "roc_auc_ci_high", "AUROC"),
        ("pr_auc_boot_mean", "pr_auc_ci_low", "pr_auc_ci_high", "AUPRC"),
    )
    for panel_index, (metric, low, high, name) in enumerate(metrics):
        ax = axes[panel_index]
        for group_name, group in candidates.groupby("group"):
            color = COLORS[group_name]
            ax.scatter(
                group[resource_column], group[metric],
                s=24, color=color, alpha=0.35, edgecolors="none", zorder=1,
            )

            frontier = _budget_frontier(group, metric, resource_column)
            ax.fill_between(
                frontier[resource_column], frontier[low], frontier[high],
                color=color, alpha=0.15, edgecolor="none", zorder=3,
            )
            ax.plot(
                frontier[resource_column], frontier[metric], "-o",
                color=color, linewidth=3.5, markersize=9,
                markeredgecolor="white", markeredgewidth=0.7,
                markevery=np.flatnonzero(frontier["observed_frontier"]).tolist(),
                label=group_name, zorder=5,
            )

        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=3)
        ax.tick_params(axis="both", labelsize=20)
        ax.set_ylabel(name, fontsize=20)
        ax.set_ylim(0.5 if name == "AUROC" else 0.0, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="both", which="major", color="#D8D8D8",
                linestyle="--", linewidth=0.6)
        ax.grid(axis="x", which="minor", color="#D8D8D8",
                linestyle="--", linewidth=0.5, alpha=0.65)

    handles = [Patch(facecolor=color, edgecolor="none", label=label.replace(" + ", "\n+ "))
               for label, color in COLORS.items()]
    center = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.supxlabel(
        xlabel, x=center, y=panel_y(fig, FOOTER_Y, origin), va="center", fontsize=20,
    )
    legend = axes[0].legend(
        handles=handles, loc="lower right", frameon=True,
        facecolor="white", framealpha=1.0, edgecolor="#D8D8D8",
        fontsize=20, handlelength=0.7, handleheight=0.7, handletextpad=0.5,
    )
    # Align the blue marker with the first line of its two-line label.
    blue_marker = legend.legend_handles[0]
    blue_marker.set_y(blue_marker.get_y() + 15)
    panel_width = 0.9 + 2 * AXES_WIDTH + PANEL_GAP + 0.2
    fig.text(
        (origin[0] + panel_width / 2) / fig.get_figwidth(),
        panel_y(fig, 0.5, origin), "MOCKUP",
        ha="center", va="center", rotation=25, fontsize=64,
        color="#CF737B", alpha=0.20, zorder=100, gid="pareto-watermark",
    )
    return fig, axes


def all_models_bwh(
    frame: pd.DataFrame, operations: pd.DataFrame, output_dir: Path
) -> None:
    """Export the main, operations, and RAM-labeled mockup variants."""
    for resource_column, xlabel, stem in (
        ("total_operations", "Model Complexity (# of Operations)", "pareto_main_bwh"),
        ("total_operations", "Operations", "pareto_operations_bwh"),
        ("model_params", "Peak Consumed RAM", "pareto_parameters_bwh"),
    ):
        fig, _ = make_figure(frame, operations, resource_column=resource_column, xlabel=xlabel)
        save(fig, stem, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible mockup points")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame, operations = mockup_data(args.seed)
    all_models_bwh(frame, operations, args.output_dir)


if __name__ == "__main__":
    main()
