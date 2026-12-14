"""Render the aggregate experiment tables without including patient or ECG identifiers."""

from itertools import groupby
from pathlib import Path
from os.path import relpath

from .paired_bootstrap import METRICS


def label(name):
    return name.replace("RRSTATS", "RRStats")


def estimate(value, lower=None, upper=None, signed=False):
    if value is None:
        return "—"
    fmt = "+.4f" if signed else ".4f"
    text = format(value, fmt)
    if lower is not None:
        text += f" [{lower:{fmt}}, {upper:{fmt}}]"
    return text


def render(out, models, estimates, differences, settings):
    level = settings["confidence_level"]
    lines = ["# AF/AFL detection on 10-second ECGs", "",
             f"Each model uses a fixed threshold chosen on BWH validation. "
             f"Brackets show {level:.0%} percentile intervals from {settings['replicates']:,} "
             f"paired patient bootstrap draws per test cohort with seed {settings['seed']}. "
             "AUPRC is average precision. Each ECG contributes one prediction.", ""]
    if {"RRSTATS-9", "LR-RRSTATS-9-ECG", "RRSTATS"} <= models.keys():
        lines.extend(["RRStats-9 uses the mean and sample SD of the first nine RR durations "
                      "or all available durations if fewer than nine are present. It excludes "
                      "zero padding. LR-RRStats-9-ECG combines those same two standardized "
                      "features with the first eight normalized R-to-R waveforms. "
                      "Full-window RRStats is reported separately from the five-model comparison.", ""])
    lines.extend(["## Selected checkpoints", "",
             "The epoch minimizes validation loss within the run. The run maximizes validation "
             "AUPRC at that epoch. Thresholds below are rounded for display. "
             "The selection files retain their full precision.", "",
             "| Model | Learning rate | L2 | Epoch | Threshold | Validation sensitivity |",
             "|---|---:|---:|---:|---:|---:|"])
    for name, record in models.items():
        params = record["run"]["config"]
        link = relpath(Path(record["source"]) / "curves" / f"{name}.png", out)
        display = f"[{label(name)}]({link})" if (out / link).exists() else label(name)
        lines.append(f"| {display} | {params['lr']:g} | {params['l2']:g} | {record['best_epoch']} "
                     f"| {record['threshold']:.8f} | {record['validation']['sensitivity']:.5%} |")
    heading = " | AUPRC | AUROC | Sensitivity | Specificity | PPV | NPV |"
    rule = "|---|" + "---:|" * len(METRICS)
    for cohort, rows in groupby(estimates, key=lambda row: row["cohort"]):
        rows = list(rows)
        r = rows[0]
        lines.extend(["", f"## {cohort}", "",
                      f"{r['ecgs']:,} ECGs from {r['patients']:,} patients. "
                      f"{r['positives']:,} ECGs had AF or AFL ({r['positives'] / r['ecgs']:.2%}). "
                      f"All models scored {r['coverage']:.1%} of eligible ECGs.", "", "| Model" + heading, rule])
        for row in rows:
            cells = [estimate(row[k], row.get(k + "_lower"), row.get(k + "_upper")) for k in METRICS]
            lines.append("| " + label(row["model"]) + " | " + " | ".join(cells) + " |")
        pairs = [r for r in differences if r["cohort"] == cohort]
        for group, values in groupby(pairs, key=lambda row: row["group"]):
            lines.extend(["", f"### Paired differences for {group}", "", "| A − B" + heading, rule])
            for (a, b), pair in groupby(values, key=lambda row: (row["model_a"], row["model_b"])):
                cells = [estimate(r["difference"], r["lower"], r["upper"], True) for r in pair]
                lines.append(f"| {label(a)} − {label(b)} | " + " | ".join(cells) + " |")
    lines.extend(["", "See [individual estimates and counts](summary.csv), "
                  "[paired differences](paired_differences.csv) and [evaluation settings](evaluation.json).", ""])
    temp = out / "results.md.tmp"
    temp.write_text("\n".join(lines))
    temp.replace(out / "results.md")
