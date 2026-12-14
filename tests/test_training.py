"""Checks for the development boundary, shared model inputs, and optimizer replay."""

import inspect

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from python_model.features import RR, RR9_MODELS, RR9_STATS, representation, rrstats9
from python_model.runtime import build_model, configure_reference, load_checkpoint, load_model
from src.datasets.private.common import REPO
from src.datasets.private.waveform_shards import ShardWriter
from src.training import data, engine, selection
from src.training.artifacts import read


CONFIG = read(REPO / "configs/experiments/mgb_logreg.json")
NAMES = CONFIG["models"]


def toy(n=17):
    rng = np.random.default_rng(123)
    meta = pd.DataFrame(dict(ecg_key=[f"key{i}" for i in range(n)], empi=np.arange(n) // 2,
                             hospital="bwh", split="train", AF_OR_AFL=np.arange(n) % 3 == 0))
    split = data.Split.create(meta, data.required_shapes([*NAMES, *RR9_MODELS]))
    for array in split.features.values():
        array.copy_(torch.tensor(rng.normal(size=array.shape), dtype=torch.float32))
    return split


@pytest.mark.parametrize("name,count", zip(NAMES, [10, 801, 810, 3]))
def test_representations(name, count):
    model = build_model(name)
    assert sum(p.numel() for p in model.parameters()) == count
    if name == "RRSTATS":
        assert model.state_dict().keys() == load_model("HRHRV").state_dict().keys()
        return
    beats = torch.arange(4000).reshape(2, 20, 100).float()
    rr = torch.arange(40).reshape(2, 20).float()
    beats[0, 3:], rr[0, 3:] = 0, 0
    x = representation(name, beats, rr)
    combined = representation("LR-RR-ECG", beats, rr)
    assert torch.equal(combined[:, :9], rr[:, :9])
    assert torch.equal(combined[:, 9:], beats[:, :8].flatten(1))
    assert torch.equal(x, {"LR-RR": combined[:, :9], "LR-ECG": combined[:, 9:],
                           "LR-RR-ECG": combined}[name])
    assert torch.equal(model(x), model(beats, rr))


def test_rrstats9_matches_raw_prefix_and_combined_features():
    rr = torch.tensor([[.6, .8] + [0.] * 18, [.8] * 8 + [.4] + [2.] * 11,
                       [.75] * 9 + [0.] * 11])
    beats = torch.arange(6000, dtype=torch.float32).reshape(3, 20, 100)
    beats[0, 2:] = 0
    prefix = representation("LR-RR", beats, rr).numpy().astype(float)
    valid = [row[row > 0] * 1000 for row in prefix]
    expected = torch.tensor([[v.mean(), v.std(ddof=1)] for v in valid], dtype=torch.float32)
    assert torch.equal(rrstats9(rr), expected)
    with pytest.raises(ValueError, match="at least two"):
        rrstats9(torch.tensor([[.6, 0., 0.]]))
    split = toy(3)
    split.features[RR9_STATS] = expected
    split.features["beats"] = beats[:, :8]
    for name, size in zip(RR9_MODELS, [2, 802]):
        model, _ = engine.initialize(name, split, 42, "cpu")
        assert sum(p.numel() for p in model.parameters()) == size + 1
        assert torch.allclose(model.hr_mean, expected.mean(0))
        assert torch.allclose(model.hr_std, expected.std(0))
        (inputs,), _ = split.batch(name, slice(None), "cpu")
        assert torch.equal(inputs, representation(name, beats, rr))
        x = (expected - model.hr_mean) / (model.hr_std + 1e-8)
        if size == 802:
            x = torch.cat((x, representation("LR-ECG", beats, rr)), dim=1)
        assert torch.equal(model.fc(x), model(inputs))
        assert torch.equal(model(inputs), model(beats, rr))


def test_shared_shards_splits_and_order(tmp_path):
    configure_reference()
    root = tmp_path / "bwh"
    root.mkdir()
    writer = ShardWriter(root, max_rows=5)
    rows = []
    for i in range(1, 23):
        key = f"ecg-{i}"
        beats = np.zeros((20, 100), np.float32)
        beats[:i] = i
        rr = np.zeros(20, np.float32)
        rr[:i] = i / 10
        loc = writer.add(key, {"trace": np.full(1000, i, np.float32), "beats": beats, RR: rr})
        split = ["train", "validation", "test"][i % 3]
        rows.append(dict(ecg_key=key, hospital="bwh", empi=i, AF_OR_AFL=bool(i % 2), split=split,
                         n_beats=min(i, 20), waveform_locations=loc, mean_rr_ms=100 * i, sdnn_ms=i))
    writer.close()
    pq.write_table(pa.Table.from_pylist(rows), root / "07_final_cohort.parquet")
    names = [*NAMES, "TINYAF-S", "LARGENN", "SMALLNN"]
    assert not {"hospital", "split", "splits"} & set(inspect.signature(data.development).parameters)
    train, val = data.development(tmp_path, names)
    assert set(train.meta.split) == {"train"} and set(val.meta.split) == {"validation"}
    assert len(train) == 7 and len(val) == 8
    model, _ = engine.initialize("RRSTATS", train, 42, "cpu")
    assert torch.equal(model.hr_mean, train.features["rrstats"].mean(0))
    assert torch.allclose(model.hr_std, train.features["rrstats"].std(0))
    shuffled = torch.randperm(len(train))
    for ids in shuffled.split(3):
        (b, r), y = train.batch("TINYAF-S", ids, "cpu")
        (x,), _ = train.batch("LR-RR-ECG", ids, "cpu")
        assert torch.equal(x, representation("LR-RR-ECG", b, r))
        assert torch.equal(y.flatten(), b[:, 0, 0] % 2)
        assert torch.equal(b[:, 0, 0], train.features["trace"][ids, 0])
        for name in names:
            inputs, _ = train.batch(name, ids, "cpu")
            assert build_model(name).eval()(*inputs).numel() == len(ids)
    assert set(torch.cat(shuffled.split(3)).tolist()) == set(range(len(train)))


def test_threshold_and_selection_ties():
    y = np.array([1] * 20 + [0, 0])
    p = np.array([.9] * 16 + [.6] * 3 + [.3, .7, .9])
    t = selection.threshold_at(y, p, .85)
    assert t == .6 and sum(p[y == 1] >= t) == 19 and sum(p[y == 1] > t) == 16
    with pytest.raises(ValueError):
        selection.threshold_at(y * 0, p, .85)
    configs = engine.grid(CONFIG)
    results = [dict(run={"config": c}, status="complete", validation=dict(auprc=a, bce=b))
               for c, (a, b) in zip(configs, [(.3, .1), (.6, .4), (.6, .3), (.6, .3), (.5, .1), (.2, .1)])]
    assert selection.choose(results, configs) is results[2]
    with pytest.raises(ValueError):
        selection.choose(results[:-1], configs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_resume_and_replay(tmp_path, monkeypatch, device):
    configure_reference()
    train, val = toy(), toy(11)
    config = dict(CONFIG, max_epochs=4, patience=3, batch_size=4)
    params = engine.grid(config)[2]
    def run(folder):
        return engine.fit(tmp_path / folder, "RRSTATS", params, config, train, val, device, "hash")
    expected = run("full")
    real_epoch = engine.epoch
    def interrupt(step, *args):
        if step.optimizer.state:
            raise InterruptedError()
        return real_epoch(step, *args)
    with monkeypatch.context() as m:
        m.setattr(engine, "epoch", interrupt)
        with pytest.raises(InterruptedError):
            run("resume")
    assert not (tmp_path / "resume/result.json").exists()
    actual = run("resume")
    assert expected["validation"] == actual["validation"]
    for filename in ["best.pt", "last.pt"]:
        def load(folder):
            obj = torch.load(tmp_path / folder / filename, weights_only=True)
            return obj.get("model", obj)
        full, restored = load("full"), load("resume")
        assert all(torch.equal(v, restored[k]) for k, v in full.items())
    for folder in ["full", "resume"]:
        history = pd.read_csv(tmp_path / folder / "history.csv")
        assert list(history.epoch) == [1, 2, 3, 4]
        assert history.val_bce.idxmin() + 1 == actual["best_epoch"]
        assert not any(c in history for c in ("train_auroc", "train_auprc"))


def test_early_stop_keeps_first_minimum_and_weights_partial_batch(tmp_path):
    train = toy(13)
    config = dict(CONFIG, max_epochs=10, patience=2, batch_size=4)
    params = dict(id="zero", lr=0, l2=0)
    record = engine.fit(tmp_path, "LR-RR", params, config, train, train, "cpu", "hash")
    assert record["epochs"] == 3 and record["best_epoch"] == 1
    model = load_checkpoint("LR-RR", tmp_path / "best.pt")
    y = train.target
    expected = torch.nn.functional.binary_cross_entropy_with_logits(model(train.features[RR]), y)
    assert np.allclose(pd.read_csv(tmp_path / "history.csv").train_bce, expected.item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("name", [*NAMES, *RR9_MODELS])
def test_cuda_steps_match_eager(name):
    configure_reference()
    split = toy(77)
    def run(capture):
        model, sampler = engine.initialize(name, split, 42, "cuda:0")
        opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001, fused=True, capturable=True)
        step = engine.TrainStep(model, opt, "cuda:0", 8, capture)
        losses = [engine.epoch(step, split, name, sampler) for _ in range(3)]
        assert next(iter(opt.state.values()))["step"].item() == 30
        return losses, model.state_dict()
    reference, a = run(False)
    captured, b = run(True)
    assert reference == captured and all(torch.equal(a[k], b[k]) for k in a)
