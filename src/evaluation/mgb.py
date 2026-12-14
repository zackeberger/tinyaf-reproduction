"""Resolve selected checkpoints, check validation provenance and stream test predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from python_model.runtime import load_checkpoint
from src.datasets.private.common import sha256
from src.training import artifacts, data, engine, selection


def aligned_logits(path, meta, record):
    """Verify a complete one-to-one match, allowing different storage order."""
    frame = pd.read_parquet(path)
    if (len(meta) != len(frame) or frame.ecg_key.duplicated().any() or meta.ecg_key.duplicated().any()
            or frame.isna().any().any() or not frame.status.eq("ok").all()):
        raise ValueError(f"Incomplete, failed or duplicate ECG predictions in {path}")
    if not np.array_equal(frame.ecg_key.values, meta.ecg_key.values):
        order = pd.Index(frame.ecg_key).get_indexer(meta.ecg_key)
        if (order < 0).any():
            raise ValueError(f"Missing ECG keys in {path}")
        frame = frame.iloc[order]
    for column in data.ID_COLUMNS:
        if not np.array_equal(meta[column].values, frame[column].values):
            raise ValueError(f"Mismatched {column} in {path}")
    logits = frame.logit.to_numpy()
    prob = engine.probabilities(logits)
    if (not frame.checkpoint_sha256.eq(record["sha256"]).all()
            or not frame.threshold.eq(record["threshold"]).all()
            or not np.isfinite(logits).all() or not np.array_equal(prob, frame.probability)
            or not np.array_equal(prob >= record["threshold"], frame.predicted)):
        raise ValueError(f"Checkpoint, threshold or score mismatch in {path}")
    return logits


def resolve(out, entry, bwh_audit, val):
    """Bind each evaluation model to the exact source selection, including its cutoff."""
    name = entry["id"]
    path = (out / entry["selection"]).resolve()
    base = path.parent
    selection_hash = sha256(path)
    if entry.get("selection_sha256", selection_hash) != selection_hash:
        raise ValueError("Selection hash mismatch")
    selected = artifacts.read(path)
    manifest = artifacts.read(base / "manifest.json")
    config = manifest["config"]
    digest = sha256(base / "manifest.json")
    record = selected["models"][name]
    checkpoint = (out / entry["checkpoint"]).resolve()
    if (manifest["limits"] or manifest["input"] != bwh_audit
            or config["development"] != data.DEVELOPMENT or config["target"] != data.TARGET
            or digest != selected["manifest_sha256"] or digest != record["run"]["manifest_sha256"]
            or record["run"]["model"] != name or record["features"] != artifacts.feature_spec(name)
            or record["features"] != manifest["features"][name]
            or checkpoint != (base / record["checkpoint"]).resolve()
            or sha256(checkpoint) != record["sha256"]):
        raise ValueError(f"Selection, input or checkpoint mismatch for {name}")

    results = [artifacts.read(base / "runs" / name / p["id"] / "result.json")
               for p in engine.grid(config)]
    winner = selection.choose(results, engine.grid(config))
    if any(winner[k] != record[k] for k in ("sha256", "run", "best_epoch")):
        raise ValueError(f"{name} is not the validation winner")
    val_file = base / record["predictions"]
    if sha256(val_file) != record["prediction_sha256"]:
        raise ValueError("Validation prediction hash mismatch")
    logits = aligned_logits(val_file, val, record)
    t = selection.threshold_at(val[data.TARGET], engine.probabilities(logits), config["target_sensitivity"])
    if (record["threshold"] != t or record["target_sensitivity"] != config["target_sensitivity"]
            or record["rule"] != "probability >= threshold"
            or selection.report(val, logits, t) != record["validation"]):
        raise ValueError(f"Validation threshold mismatch for {name}")
    return dict(**record, source=str(base), checkpoint_path=str(checkpoint),
                batch_size=config["batch_size"], selection_sha256=selection_hash)


def prediction_path(out, cohort, name, record):
    """Prefer previously scored predictions, including a prior experiment's RRStats."""
    dest = out / "predictions" / cohort / f"{name}.parquet"
    source = Path(record["source"]) / "predictions" / cohort / dest.name
    if source.exists() and not dest.exists():
        return source
    return dest


def score_missing(root, hospital, meta, shapes, missing, records, paths, device):
    """Read one block at a time and share it across the models still needing scores."""
    models = {name: load_checkpoint(name, records[name]["checkpoint_path"], device) for name in missing}
    outputs = {name: np.full(len(meta), np.nan, dtype=np.float32) for name in missing}
    for positions, values in data.blocks(root, hospital, meta, shapes):
        part = meta.iloc[positions]
        y = torch.from_numpy(part[data.TARGET].to_numpy(np.float32)).view(-1, 1)
        split = data.Split(part, {k: torch.from_numpy(v) for k, v in values.items()}, y)
        for name, model in models.items():
            outputs[name][positions] = engine.predict(model, split, name, device, records[name]["batch_size"])
    for name, logits in outputs.items():
        r = records[name]
        selection.save_predictions(paths[name], meta, logits, r["sha256"], r["threshold"])


def cohort_scores(out, root, cohort, records, audit, device):
    hospital, split = data.TESTS[cohort]
    paths = {k: prediction_path(out, cohort, k, r) for k, r in records.items()}
    missing = [k for k, path in paths.items() if not path.exists()]
    shapes = data.required_shapes(missing)
    meta = data.metadata(root, hospital, [split], shapes)
    data.check_counts(meta, split, audit["counts"])
    print(f"{cohort} {len(meta):,} ECGs, scoring {missing}, reusing {len(paths)-len(missing)}", flush=True)
    if missing:
        score_missing(root, hospital, meta, shapes, missing, records, paths, device)
    points, predictions, files = {}, {}, {}
    for name, record in records.items():
        path = paths[name]
        digest = sha256(path)
        summary = path.parents[2] / "summary.json"
        if summary.exists():
            saved = artifacts.read(summary)
            previous = saved["predictions"].get(cohort, {}).get(name)
            if previous and (digest != previous["sha256"] or saved["inputs"][hospital] != audit):
                raise ValueError(f"Prediction or input release changed for {cohort} {name}")
        logits = aligned_logits(path, meta, record)
        files[name] = dict(file=str(path), sha256=digest)
        points[name] = selection.report(meta, logits, record["threshold"])
        predictions[name] = engine.probabilities(logits)
    return meta.empi.to_numpy(), meta[data.TARGET].to_numpy(dtype=bool), predictions, points, files
