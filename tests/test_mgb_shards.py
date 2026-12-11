"""Integrity and identity failures must be detectable without reopening HD5."""
from src.datasets.private import common as c
from src.datasets.private.waveform_shards import ShardWriter, ShardStore, SHAPES, ROW_BYTES, validate_eligible_export
from src.datasets.private.determine_eligibility import SCHEMA
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def arrays(value):
    return {name: np.full(shape, value, dtype=np.float32) for name, shape in SHAPES.items()}


def export(root, count=7, max_rows=3):
    writer = ShardWriter(root, max_rows=max_rows, max_bytes=ROW_BYTES * 3)
    refs = [writer.add(f"ecg-{i}", arrays(i)) for i in range(count)]
    writer.close()
    return refs


def test_shared_dense_rows_byte_cap_and_cached_read_survives_eviction(tmp_path):
    refs = export(tmp_path, max_rows=50000)
    with ShardStore(tmp_path, max_open=1, verify_checksums=True) as store:
        assert store.validate() == 7
        assert [v["rows"] for v in store.manifest["shards"].values()] == [3, 3, 1]
        first = store.read("ecg-0", refs[0])
        for i, loc in enumerate(refs):
            result = store.read(f"ecg-{i}", loc)
            assert all(np.array_equal(result[name], arrays(i)[name]) for name in SHAPES)
            assert len({entry["shard_row"] for entry in loc}) == 1
        assert len(store.cache) == 1
    assert np.array_equal(first["trace"], arrays(0)["trace"])


@pytest.mark.parametrize("problem", ["wrong_key", "wrong_row", "mixed_row", "missing_rep", "wrong_path"])
def test_loader_rejects_invalid_identity_and_locations(tmp_path, problem):
    refs = export(tmp_path, count=2)
    loc = [dict(item) for item in refs[0]]
    key = "ecg-0"
    if problem == "wrong_key":
        key = "ecg-1"
    elif problem == "wrong_row":
        for item in loc:
            item["shard_row"] = 1
    elif problem == "mixed_row":
        loc[0]["shard_row"] = 1
    elif problem == "missing_rep":
        loc.pop()
    else:
        loc[0]["shard_path"] = "../other/trace.npy"
    with ShardStore(tmp_path) as store, pytest.raises(ValueError):
        store.read(key, loc)


@pytest.mark.parametrize("problem", ["array_shift", "swapped_file", "index_shift", "missing_file", "wrong_shape"])
def test_integrity_checks_detect_corruption(tmp_path, problem):
    refs = export(tmp_path, count=4, max_rows=2)
    directory = tmp_path / "waveforms" / "000000"
    if problem == "array_shift":
        a = np.load(directory / "trace.npy", mmap_mode="r+")
        a[:] = a[::-1].copy()
        a.flush()
        a._mmap.close()
    elif problem == "swapped_file":
        shutil.copyfile(tmp_path / "waveforms" / "000001" / "trace.npy", directory / "trace.npy")
    elif problem == "index_shift":
        table = pq.read_table(directory / "index.parquet")
        d = table.to_pydict()
        d["ecg_key"].reverse()
        pq.write_table(pa.Table.from_pydict(d, schema=table.schema), directory / "index.parquet")
    elif problem == "missing_file":
        (directory / "beats.npy").unlink()
    else:
        np.save(directory / "trace.npy", np.zeros((2, 999), dtype=np.float32))
    with ShardStore(tmp_path, verify_checksums=True) as store, pytest.raises(ValueError):
        store.read("ecg-0", refs[0])


def test_key_index_checked_without_checksum_and_hashes_not_per_lookup(tmp_path, monkeypatch):
    refs = export(tmp_path, count=4, max_rows=2)
    calls = []
    original = c.sha256
    def digest(path):
        calls.append(str(path))
        return original(path)
    monkeypatch.setattr(c, "sha256", digest)
    with ShardStore(tmp_path, max_open=1, verify_checksums=True) as store:
        for i in [0, 1, 2, 3, 0, 1]:
            store.read(f"ecg-{i}", refs[i])
    assert len(calls) == 8  # Four files per shard, once per store lifetime.
    with ShardStore(tmp_path) as store, pytest.raises(ValueError, match="ECG key"):
        store.read("different-ecg", refs[0])
    assert len(calls) == 8


def test_empty_export_and_reject_duplicate_or_incomplete_input(tmp_path):
    writer = ShardWriter(tmp_path)
    writer.add("a", arrays(0))
    with pytest.raises(ValueError, match="duplicate"):
        writer.add("a", arrays(1))
    with pytest.raises(ValueError, match="incomplete"):
        writer.add("b", {"trace": arrays(0)["trace"]})
    writer.close()
    empty = tmp_path / "empty"
    export(empty, count=0)
    with ShardStore(empty, verify_checksums=True) as store:
        assert store.validate() == 0


@pytest.mark.parametrize("problem", ["excluded_reference", "orphan", "duplicate"])
def test_export_rejects_excluded_or_unreferenced_rows(tmp_path, problem):
    refs = export(tmp_path, count=2)
    records = [dict(ecg_key=f"ecg-{i}", eligible=True, waveform_locations=loc) for i, loc in enumerate(refs)]
    if problem == "excluded_reference":
        records[0]["eligible"] = False
    elif problem == "orphan":
        records.pop()
    else:
        records.append(records[0])
    file = tmp_path / "eligibility.parquet"
    pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), file)
    with pytest.raises(ValueError):
        validate_eligible_export(tmp_path, file)
