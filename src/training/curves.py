"""Draw run and model learning curves from completed histories alone."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd

from .artifacts import read
from .engine import grid

TRAIN, VAL, RETAINED, FINAL = "#B3532A", "#13689D", "#077658", "#596573"


def plot(path, name, rows, selected=None):
    n = len(rows)
    height = 1.55 + (2.05 if n > 1 else 2.55) * n
    fig, axes = plt.subplots(n, 3, figsize=(14, height), squeeze=False, sharey="col")
    fig.subplots_adjust(top=1 - 1.05 / height, bottom=0.55 / height,
                        left=0.18, right=0.98, hspace=0.36, wspace=0.23)
    fig.text(0.02, 1 - 0.29 / height, name + "   /   BWH development",
             weight="bold", fontsize=15, color="#18344B", va="center")
    entries = [Line2D([], [], color=c, label=k, ls=s, lw=2)
               for c, k, s in [(TRAIN, "Training", "-"), (VAL, "Validation", "-"),
                               (RETAINED, "Retained epoch", "--"), (FINAL, "Last epoch", ":")]]
    fig.legend(handles=entries, loc="center right", bbox_to_anchor=(0.985, 1 - 0.29 / height),
               ncol=4, frameon=False, fontsize=10)
    for ax, label in zip(axes[0], ("Binary cross-entropy", "Validation AUPRC", "Validation AUROC")):
        ax.set_title(label, loc="left", fontsize=11, color="#18344B", pad=10, weight="bold")
    for i, (record, frame) in enumerate(rows):
        params = record["run"]["config"]
        chosen = selected == params["id"]
        best, last = record["best_epoch"], record["epochs"]
        label = (("SELECTED\n" if chosen else "") +
                 f"LR   {params['lr']:g}\nL2   {params['l2']:g}\nEpoch   {best} / {last}")
        center = axes[i, 0].get_position().y0 + axes[i, 0].get_position().height / 2
        fig.text(0.02, center, label, va="center", linespacing=1.6,
                 color=RETAINED if chosen else "#34495B", weight="bold" if chosen else "normal")
        for ax, column in zip(axes[i], ("val_bce", "val_auprc", "val_auroc")):
            ax.set_facecolor("#EDF8F2" if chosen else "#F5F8FA")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors="#40566B")
            ax.grid(axis="y", color="#DCE4EB", lw=0.7)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.axvline(last, color=FINAL, ls=":", lw=1.25)
            ax.axvline(best, color=RETAINED, ls="--", lw=1.25)
            if column == "val_bce":
                ax.plot(frame.epoch, frame.train_bce, color=TRAIN, lw=1.6)
            ax.plot(frame.epoch, frame[column], color=VAL, lw=1.7)
            ax.scatter(best, frame[column].iloc[best - 1], zorder=3, color=RETAINED, s=28)
            if i == n - 1:
                ax.set_xlabel("Epoch", fontsize=10)
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    fig.savefig(temp, dpi=135, format="png")
    plt.close(fig)
    temp.replace(path)


def render(out, name, config, selected=None, run_id=None):
    rows = []
    for params in grid(config):
        directory = out / "runs" / name / params["id"]
        if (directory / "result.json").exists():
            result = read(directory / "result.json")
            frame = pd.read_csv(directory / "history.csv")
            if frame.epoch.tolist() != list(range(1, result["epochs"] + 1)):
                raise ValueError(f"Invalid history in {directory}")
            rows.append((result, frame))
            if run_id is None or run_id == params["id"]:
                plot(directory / "curves.png", name, rows[-1:])
    if rows:
        plot(out / "curves" / f"{name}.png", name, rows, selected)
