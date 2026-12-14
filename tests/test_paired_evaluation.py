"""Direct resampling checks and a complete two-site synthetic evaluation."""

from itertools import combinations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from python_model.features import RR
from python_model.runtime import configure_reference
from scripts import evaluate_mgb
from src.datasets.private.common import REPO, sha256, write_json
from src.datasets.private.waveform_shards import ShardWriter
from src.evaluation import mgb, paired_bootstrap as paired
from src.training import artifacts, data, engine, selection


CONFIG = artifacts.read(REPO / "configs/experiments/mgb_logreg.json")
SETTINGS = dict(CONFIG["evaluation"]["bootstrap"], replicates=40)


def sample():
    meta = pd.DataFrame(dict(ecg_key=list("abcdefgh"), hospital="bwh", split="test",
                             empi=[4, 4, 1, 3, 3, 3, 2, 4], AF_OR_AFL=[0, 1, 0, 1, 0, 1, 0, 1]))
    return meta, np.array([1, 1, -1, -1, 0, .5, -.5, 0], np.float32)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_patient_draws_match_explicit_duplication_with_ties(device):
    configure_reference()
    meta, logits = sample()
    patients = meta.empi.to_numpy()
    y = meta.AF_OR_AFL.to_numpy()
    probs = {"a": engine.probabilities(logits), "b": engine.probabilities(logits),
             "c": engine.probabilities(-logits)}
    a = selection.report(meta, logits, .5)
    points = dict(a=a, b=a, c=selection.report(meta, -logits, .6))
    draws = paired.bootstrap(patients, y, probs, points, SETTINGS, device)
    assert np.array_equal(draws[:, 0], draws[:, 1], equal_nan=True)
    ids = np.unique(patients)
    rng = np.random.default_rng(SETTINGS["seed"])
    for i in range(len(draws)):
        sampled = ids[rng.integers(0, len(ids), size=len(ids))]
        rows = np.concatenate([np.flatnonzero(patients == patient) for patient in sampled])
        for j, (values, cutoff) in enumerate([(logits, .5), (logits, .5), (-logits, .6)]):
            stats = selection.report(meta.iloc[rows], values[rows], cutoff)
            direct = np.array([stats[k] for k in paired.METRICS], dtype=float)
            np.testing.assert_allclose(draws[i, j], direct, atol=1e-14, rtol=0, equal_nan=True)
    _, diffs = paired.summarize("test", points, draws, {"group": list(points)}, .95)
    assert len(diffs) == 18
    for j, row in enumerate(diffs[:6]):
        assert row["difference"] == row["lower"] == row["upper"] == 0
        assert row["valid_draws"] == np.isfinite(draws[:, 0, j]).sum()
    assert paired.interval(np.full(3, np.nan), .95) == dict(lower=None, upper=None, valid_draws=0)


def test_no_pairs_across_groups():
    groups = dict(representations=["LR-RR", "LR-ECG", "LR-RR-ECG"],
                  models=["RRSTATS", "TINYAF-S", "LARGENN", "SMALLNN"])
    pairs = list(paired.pairs(groups, groups["representations"] + groups["models"]))
    assert pairs == [(key, a, b) for key, names in groups.items() for a, b in combinations(names, 2)]
    assert len(pairs) == 9


@pytest.mark.parametrize("column", ["ecg_key", "empi", "AF_OR_AFL", "status", "logit", "probability",
                                      "threshold", "checkpoint_sha256", "predicted"])
def test_predictions_must_match_manifest_and_selection(tmp_path, column):
    meta, logits = sample()
    path = tmp_path / "predictions.parquet"
    record = dict(sha256="hash", threshold=.5)
    selection.save_predictions(path, meta, logits, "hash", .5)
    frame = pd.read_parquet(path).iloc[::-1].reset_index(drop=True)
    frame.to_parquet(path, index=False)
    np.testing.assert_array_equal(mgb.aligned_logits(path, meta, record), logits)
    value = frame.at[0, column]
    frame.at[0, column] = ("changed" if isinstance(value, str) else
                           not value if isinstance(value, (bool, np.bool_)) else value + 1)
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        mgb.aligned_logits(path, meta, record)


def synthesize(root):
    report = dict(status="passed", archive_complete=True, bwh_split_empi_overlap=0,
                  retained_hospital_empi_overlap=0, artifact_sha256={},
                  pipeline_version="sha256:" + sha256(REPO / "python_model/pipeline.py"))
    counts, exports = {}, {}
    for hospital, splits in [("bwh", ["train", "validation", "test"]), ("mgh", ["external_test"])]:
        directory = root / hospital
        directory.mkdir(parents=True)
        writer = ShardWriter(directory, max_rows=13)
        rows = []
        for i in range(24 * len(splits)):
            split = splits[i % len(splits)]
            key = f"{hospital}-{i}"
            rr = np.full(20, .7 + i / 100, np.float32)
            rr[8] += (i % 5) / 10
            locations = writer.add(key, {RR: rr,
                                         "beats": np.full((20, 100), i % 4, np.float32),
                                         "trace": np.zeros(1000, np.float32)})
            rows.append(dict(ecg_key=key, hospital=hospital, split=split, AF_OR_AFL=i % 2 == 0,
                             empi=f"{split}-{i // (2 * len(splits))}", n_beats=20, waveform_locations=locations,
                             mean_rr_ms=700 + 10 * i, sdnn_ms=15 + i % 5))
        writer.close()
        rel = f"{hospital}/07_final_cohort.parquet"
        pq.write_table(pa.Table.from_pylist(rows), root / rel)
        counts[hospital] = dict(split_recordings=dict.fromkeys(splits, 24),
                                split_patients=dict.fromkeys(splits, 12))
        report["artifact_sha256"][rel] = sha256(root / rel)
        exports[hospital] = dict(export=dict(checksums_sha256=sha256(directory / "waveforms/checksums.json")))
    write_json(root / "validation.json", report)
    write_json(root / "summary.json", {"stages": {"6": {"hospitals": exports}, "7": {"hospitals": counts}}})


def fit_grid(root, out, config):
    audit = data.audit(root, "bwh")
    digest = artifacts.prepare(out, config, audit, ["cpu"], None, False)
    train, val = data.development(root, config["models"], counts=audit["counts"])
    winners = {}
    for name in config["models"]:
        for params in engine.grid(config):
            engine.fit(out / "runs" / name / params["id"], name, params, config,
                       train, val, "cpu", digest)
        winners[name] = selection.select_model(out, name, config, val, "cpu")
    selection.freeze(out, config, winners)
    return winners


def test_synthetic_grid_freeze_score_and_reuse(tmp_path, monkeypatch):
    configure_reference()
    root, out = tmp_path / "data", tmp_path / "experiment"
    synthesize(root)
    config = dict(CONFIG, batch_size=10, max_epochs=1, evaluation=dict(CONFIG["evaluation"], bootstrap=SETTINGS))
    winners = fit_grid(root, out, config)
    read = artifacts.read
    def fixture_read(file):
        return {"mgb": {"output_root": str(root)}} if file == REPO / "config.json" else read(file)
    monkeypatch.setattr(artifacts, "read", fixture_read)
    evaluate_mgb.evaluate(out / "evaluation.json", "cpu")
    summary = pd.read_csv(out / "summary.csv")
    assert len(summary) == 12 and summary.coverage.eq(1).all()
    assert summary.groupby("model").threshold.nunique().eq(1).all()
    assert "Paired differences for representations" in (out / "results.md").read_text()
    assert len(pd.read_csv(out / "paired_differences.csv")) == 36
    with np.load(out / "bootstrap_draws.npz") as saved:
        assert saved["BWH-Test"].shape == (40, 4, 6)
    extension = tmp_path / "expanded"
    extra = read(REPO / "configs/experiments/mgb_rrstats9.json")
    assert {k: v for k, v in extra.items() if k not in ("models", "evaluation")} == {
        k: v for k, v in CONFIG.items() if k not in ("models", "evaluation")}
    extra.update(batch_size=10, max_epochs=1)
    extra["evaluation"].update(bootstrap=SETTINGS, include_selection="../experiment/selection.json")
    new = fit_grid(root, extension, extra)
    assert new["RRSTATS-9"]["normalization"] == new["LR-RRSTATS-9-ECG"]["normalization"]
    evaluate_mgb.evaluate(extension / "evaluation.json", "cpu")
    assert len(pd.read_csv(extension / "summary.csv")) == 18
    report = (extension / "results.md").read_text()
    assert "RRStats-9 uses the mean and sample SD" in report
    assert "LR-RR − LR-RRStats-9-ECG" in report
    differences = pd.read_csv(extension / "paired_differences.csv")
    assert len(differences) == 120
    assert "RRSTATS" not in set(differences.model_a) | set(differences.model_b)
    for site in ["BWH-Test", "MGH"]:
        assert {f.stem for f in (extension / "predictions" / site).glob("*.parquet")} == set(new)
        with np.load(out / "bootstrap_draws.npz") as old, np.load(extension / "bootstrap_draws.npz") as all_six:
            np.testing.assert_array_equal(old[site], all_six[site][:, :4])
    def forbidden(*args):
        pytest.fail("Validated predictions should be reused")
    monkeypatch.setattr(mgb, "score_missing", forbidden)
    evaluate_mgb.evaluate(out / "evaluation.json", "cpu")
    second = tmp_path / "second"
    second.mkdir()
    evaluation = read(out / "evaluation.json")
    for entry in evaluation["models"]:
        entry["selection"] = str(out / entry["selection"])
        entry["checkpoint"] = str(out / entry["checkpoint"])
    write_json(second / "evaluation.json", evaluation)
    evaluate_mgb.evaluate(second / "evaluation.json", "cpu")
    assert (out / "summary.csv").read_bytes() == (second / "summary.csv").read_bytes()
    assert not (second / "predictions").exists()
    checkpoint = out / winners["LR-RR"]["checkpoint"]
    checkpoint.write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        evaluate_mgb.evaluate(out / "evaluation.json", "cpu")
