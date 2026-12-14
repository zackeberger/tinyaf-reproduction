"""Score frozen BWH selections and compute paired, patient-level test intervals."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from python_model.runtime import configure_reference
from src.datasets.private.common import REPO, sha256, write_json
from src.evaluation import mgb, paired_bootstrap as paired, report
from src.training import artifacts, data


def evaluate(path, device):
    out = path.parent
    config = artifacts.read(path)
    names = [entry["id"] for entry in config["models"]]
    cohorts = config["cohorts"]
    groups, settings = config["comparison_groups"], config["bootstrap"]
    paired.check_settings(settings)
    if (not names or len(set(names)) != len(names)
            or not cohorts or len(cohorts) != len(set(cohorts)) or not set(cohorts) <= set(data.TESTS)):
        raise ValueError("Expected distinct model IDs and known test cohorts")
    if not list(paired.pairs(groups, names)):
        raise ValueError("Configure a comparison group")
    root = Path(artifacts.read(REPO / "config.json")["mgb"]["output_root"])
    if out.is_relative_to(root.resolve()):
        raise ValueError("Keep experiment artifacts outside dataset storage")
    previous = out / "summary.json"
    if previous.exists() and artifacts.read(previous)["config"] != config:
        raise ValueError("Use a new evaluation directory for a changed evaluation configuration")

    audits = {"bwh": data.audit(root, "bwh")}
    val = data.metadata(root, "bwh", ["validation"], {})
    data.check_counts(val, "validation", audits["bwh"]["counts"])
    records = {e["id"]: mgb.resolve(out, e, audits["bwh"], val) for e in config["models"]}
    print("Verified validation selections, prediction hashes and thresholds", flush=True)
    summary = [dict(cohort="BWH-validation", model=k, **r["validation"]) for k, r in records.items()]
    files, arrays, differences = {}, {}, []
    for cohort in cohorts:
        hospital, _ = data.TESTS[cohort]
        if hospital not in audits:
            audits[hospital] = data.audit(root, hospital)
        patients, y, scores, points, files[cohort] = mgb.cohort_scores(
            out, root, cohort, records, audits[hospital], device)
        print(f"{cohort} verified all prediction keys, labels and patients. Starting bootstrap", flush=True)
        draws = paired.bootstrap(patients, y, scores, points, settings, device)
        rows, paired_rows = paired.summarize(cohort, points, draws, groups, settings["confidence_level"])
        summary.extend(rows)
        differences.extend(paired_rows)
        arrays[cohort] = draws
        del patients, y, scores
    # Ensure the validation rows have the same output columns, with no test intervals.
    columns = summary[-1].keys()
    artifacts.save_table(out / "summary.csv", [{k: r.get(k) for k in columns} for r in summary])
    artifacts.save_table(out / "paired_differences.csv", differences)
    temp = out / "bootstrap_draws.tmp.npz"
    np.savez_compressed(temp, models=np.array(names), metrics=np.array(paired.METRICS),
                        settings=json.dumps(settings), **arrays)
    temp.replace(out / "bootstrap_draws.npz")
    report.render(out, records, summary, differences, settings)
    code = artifacts.source_hashes([Path(__file__).resolve(), *(REPO / "src/evaluation").glob("*.py")])
    code.update(artifacts.training_sources())
    outputs = {k: sha256(out / k) for k in ("summary.csv", "paired_differences.csv", "bootstrap_draws.npz",
                                           "results.md")}
    write_json(out / "summary.json", dict(config=config, config_sha256=sha256(path), code=code,
               environment=artifacts.environment([device]), inputs=audits, models=records, predictions=files,
               estimates=summary, differences=differences, outputs=outputs))
    print(f"Completed evaluation in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Evaluation JSON in a private experiment directory")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.umask(0o077)
    configure_reference()
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_device(args.device)
    evaluate(args.evaluation.resolve(), args.device)


if __name__ == "__main__":
    main()
