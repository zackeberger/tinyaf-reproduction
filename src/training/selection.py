"""Apply the pre-specified BWH validation rule and freeze the operating point."""

from contextlib import ExitStack
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from python_model.features import RR9_MODELS, STATS_INPUTS
from python_model.runtime import load_checkpoint
from scripts.summarize import operating_metrics
from src.datasets.private.common import sha256, write_json
from .artifacts import feature_spec, read
from .data import ID_COLUMNS, TARGET
from .engine import continuous, grid, predict, probabilities


def choose(records, configs):
    if (len(records) != len(configs) or not records or
            any(r["status"] != "complete" or r["run"]["config"] != c
                for r, c in zip(records, configs))):
        raise ValueError("Require the complete grid in configuration order")
    return min(records, key=lambda r: (-r["validation"]["auprc"], r["validation"]["bce"]))


def threshold_at(y, p, target):
    positives = p[np.asarray(y, dtype=bool)]
    if not len(positives) or not 0 < target <= 1 or not np.isfinite(p).all():
        raise ValueError("A finite operating point requires positive validation ECGs and a valid target")
    rank = math.ceil(len(positives) * target)
    return float(np.partition(positives, -rank)[-rank])


def report(meta, logits, t):
    y = meta[TARGET].to_numpy(dtype=bool)
    operating = operating_metrics(y, probabilities(logits), t)
    operating["ppv"] = operating.pop("precision")
    return dict(ecgs=len(meta), patients=int(meta.empi.nunique()), positives=int(y.sum()),
                scored=len(logits), failed=0, coverage=len(logits) / len(meta),
                threshold=t, **continuous(y, logits), **operating)


def save_predictions(path, meta, logits, checkpoint_hash, t):
    """Commit only full, keyed prediction files. Restrict writes to private experiment storage."""
    if len(meta) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("Incomplete or nonfinite predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".parquet.tmp")
    with ExitStack() as stack:
        writer = None
        for start in range(0, len(meta), 65536):
            section = slice(start, start + 65536)
            frame = meta.iloc[section][ID_COLUMNS].copy()
            frame["logit"] = logits[section]
            frame["probability"] = probabilities(logits[section])
            frame["threshold"] = t
            frame["predicted"] = frame.probability >= t
            frame["checkpoint_sha256"] = checkpoint_hash
            frame["status"] = "ok"
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(temp, table.schema, compression="zstd"))
            writer.write_table(table)
    temp.replace(path)
    return sha256(path)


def select_model(out, name, config, val, device):
    configs = grid(config)
    records = [read(out / "runs" / name / params["id"] / "result.json") for params in configs]
    manifest_hash = sha256(out / "manifest.json")
    if any(r["run"]["manifest_sha256"] != manifest_hash or r["run"]["model"] != name for r in records):
        raise ValueError("Run provenance mismatch")
    winner = choose(records, configs)
    checkpoint = out / "runs" / name / winner["run"]["config"]["id"] / "best.pt"
    if sha256(checkpoint) != winner["sha256"]:
        raise ValueError("Selected checkpoint changed")
    model = load_checkpoint(name, checkpoint, device)
    logits = predict(model, val, name, device, config["batch_size"])
    target = config["target_sensitivity"]
    cutoff = threshold_at(val.target.numpy().ravel(), probabilities(logits), target)
    scores = report(val.meta, logits, cutoff)
    if any(scores[k] != v for k, v in winner["validation"].items()):
        raise ValueError("Selection does not match retained validation scores")
    path = out / "predictions" / "BWH-validation" / f"{name}.parquet"
    digest = save_predictions(path, val.meta, logits, winner["sha256"], cutoff)
    normalization = {}
    if name in STATS_INPUTS:
        normalization = dict(mean=model.hr_mean.tolist(), std=model.hr_std.tolist())
    return dict(**{k: winner[k] for k in ("run", "sha256", "best_epoch", "trainable")},
                checkpoint=str(checkpoint.relative_to(out)), features=feature_spec(name),
                normalization=normalization, threshold=cutoff, rule="probability >= threshold",
                target_sensitivity=target, validation=scores,
                predictions=str(path.relative_to(out)), prediction_sha256=digest)


def freeze(out, config, winners):
    if set(winners) != set(config["models"]):
        raise ValueError("Incomplete model selection")
    selected = {name: winners[name] for name in config["models"]}
    if all(name in selected for name in RR9_MODELS):
        a, b = (selected[name]["normalization"] for name in RR9_MODELS)
        if a != b:
            raise ValueError("The two RRStats-9 models must share their BWH training normalization")
    record = dict(manifest_sha256=sha256(out / "manifest.json"), models=selected)
    path = out / "selection.json"
    if path.exists() and read(path) != record:
        raise ValueError("Cannot overwrite a different selection")
    write_json(path, record)
    models = [dict(id=k, checkpoint=v["checkpoint"], selection="selection.json",
                   selection_sha256=sha256(path)) for k, v in selected.items()]
    evaluation = config["evaluation"].copy()
    prior = evaluation.pop("include_selection", None)
    if prior:
        prior_path = out / prior
        previous = read(prior_path)["models"]
        if set(previous) & set(selected):
            raise ValueError("Repeated model ID in prior selection")
        prior_hash = sha256(prior_path)
        models = [dict(id=k, checkpoint=str(Path(prior).parent / v["checkpoint"]),
                       selection=prior, selection_sha256=prior_hash)
                  for k, v in previous.items()] + models
    write_json(out / "evaluation.json", dict(models=models, **evaluation))
