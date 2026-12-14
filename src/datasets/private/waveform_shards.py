"""Aligned model-input shards, keyed reads, and explicit integrity verification."""
from . import common as c
from collections import OrderedDict
from pathlib import Path
import json
import re
import sqlite3
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SHAPES = {"trace": (1000,), "beats": (20, 100), "beat_rr_seconds": (20,)}
INDEX_SCHEMA = pa.schema([("shard_row", pa.int64()), ("ecg_key", pa.string())])
ROW_BYTES = sum(int(np.prod(shape)) * 4 for shape in SHAPES.values())


def locations(prefix, shard, row):
    return [dict(representation=name, shard_path=(Path(prefix) / shard / (name + ".npy")).as_posix(),
                 shard_row=row) for name in SHAPES]


class ShardWriter:
    """Write complete ECG tuples in one shared order, using bounded buffers."""
    def __init__(self, root, max_rows=50000, max_bytes=64 * 1024**2, prefix="waveforms"):
        if not 1 <= max_rows <= 50000 or max_bytes < 1:
            raise ValueError("invalid shard bounds")
        self.root, self.prefix = Path(root), prefix
        self.base = self.root / prefix
        self.base.mkdir(parents=True, exist_ok=False)
        self.limit = min(max_rows, max(1, max_bytes // ROW_BYTES))
        self.keys, self.key_set = [], set()
        self.arrays = {name: [] for name in SHAPES}
        self.shards, self.rows = {}, 0
        self.closed = False

    def add(self, ecg_key, arrays):
        if self.closed:
            raise ValueError("shard writer is closed")
        if not isinstance(ecg_key, str) or not ecg_key or ecg_key in self.key_set:
            raise ValueError("missing or duplicate ECG key")
        if set(arrays) != set(SHAPES):
            raise ValueError("incomplete processed array set")
        for name, shape in SHAPES.items():
            value = arrays[name]
            if value.shape != shape or value.dtype != np.dtype("float32") or not np.isfinite(value).all():
                raise ValueError("invalid processed array shape, dtype, or values")
        result = locations(self.prefix, f"{len(self.shards):06d}", len(self.keys))
        self.keys.append(ecg_key)
        self.key_set.add(ecg_key)
        for name in SHAPES:
            self.arrays[name].append(np.array(arrays[name], copy=True))
        if len(self.keys) == self.limit:
            self.flush()
        return result

    def flush(self):
        if not self.keys:
            return
        shard = f"{len(self.shards):06d}"
        temporary = self.base / ("." + shard + ".partial")
        temporary.mkdir()
        for name, values in self.arrays.items():
            with (temporary / (name + ".npy")).open("xb") as handle:
                np.save(handle, np.stack(values), allow_pickle=False)
        pq.write_table(pa.Table.from_pydict({"shard_row": range(len(self.keys)), "ecg_key": self.keys},
                                           schema=INDEX_SCHEMA), temporary / "index.parquet", compression="zstd")
        files = {p.name: c.sha256(p) for p in sorted(temporary.iterdir())}
        self.shards[shard] = dict(rows=len(self.keys), files=files)
        temporary.rename(self.base / shard)
        self.rows += len(self.keys)
        self.keys.clear()
        self.key_set.clear()
        for values in self.arrays.values():
            values.clear()

    def close(self):
        if self.closed:
            return
        self.flush()
        c.write_json(self.base / "checksums.json", dict(format_version=1, rows=self.rows, shards=self.shards))
        self.closed = True


class ShardStore:
    """Check ECG identity on every read; cache bounded, read-only memory maps.

    Returned arrays are copies, so eviction cannot invalidate a caller's data.
    Checksum verification is opt-in for audits, not performed per training row.
    Each training worker should create its own store.
    """
    def __init__(self, root, prefix="waveforms", max_open=4, verify_checksums=False):
        if max_open < 1:
            raise ValueError("max_open must be positive")
        self.root, self.prefix = Path(root).resolve(), prefix
        self.base = (self.root / prefix).resolve()
        self.max_open, self.verify_checksums = max_open, verify_checksums
        self.manifest = json.loads((self.base / "checksums.json").read_text())
        if self.manifest.get("format_version") != 1:
            raise ValueError("unsupported shard format")
        if any(re.fullmatch(r"[0-9]{6}", key) is None for key in self.manifest["shards"]):
            raise ValueError("invalid shard name")
        self.cache = OrderedDict()
        self.verified = set()

    @staticmethod
    def _close_entry(entry):
        for array in entry[1].values():
            array._mmap.close()

    def _open(self, shard):
        if shard in self.cache:
            self.cache.move_to_end(shard)
            return self.cache[shard]
        if shard not in self.manifest["shards"]:
            raise ValueError("unknown shard")
        directory = self.base / shard
        info = self.manifest["shards"][shard]
        expected = {"index.parquet", *(name + ".npy" for name in SHAPES)}
        if set(info["files"]) != expected or {p.name for p in directory.iterdir()} != expected:
            raise ValueError("missing or extra shard file")
        if self.verify_checksums and shard not in self.verified:
            for name, digest in info["files"].items():
                if c.sha256(directory / name) != digest:
                    raise ValueError(f"checksum mismatch: {shard}/{name}")
            self.verified.add(shard)
        table = pq.read_table(directory / "index.parquet")
        if not table.schema.equals(INDEX_SCHEMA, check_metadata=False):
            raise ValueError("index schema mismatch")
        index = table.to_pydict()
        keys = index["ecg_key"]
        n = len(keys)
        if (not 1 <= n <= 50000 or n != info["rows"] or index["shard_row"] != list(range(n))
                or any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != n):
            raise ValueError("invalid shard index or row count")
        arrays = {}
        try:
            for name, shape in SHAPES.items():
                arrays[name] = np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                if arrays[name].shape != (n, *shape) or arrays[name].dtype != np.dtype("float32"):
                    raise ValueError("shard array shape/dtype mismatch")
        except Exception:
            self._close_entry((keys, arrays))
            raise
        while len(self.cache) >= self.max_open:
            self._close_entry(self.cache.popitem(last=False)[1])
        self.cache[shard] = keys, arrays
        return keys, arrays

    def check_locations(self, ecg_key, entries):
        if len(entries) != len(SHAPES) or {entry["representation"] for entry in entries} != set(SHAPES):
            raise ValueError("incomplete or duplicate waveform locations")
        positions = set()
        for entry in entries:
            file = (self.root / entry["shard_path"]).resolve()
            if (file.parent.parent != self.base or file.name != entry["representation"] + ".npy"
                    or not isinstance(entry["shard_row"], int)):
                raise ValueError("invalid waveform location")
            positions.add((file.parent.name, entry["shard_row"]))
        if len(positions) != 1:
            raise ValueError("representations do not share a shard and row")
        shard, row = positions.pop()
        keys, _ = self._open(shard)
        if not 0 <= row < len(keys):
            raise ValueError("shard row out of bounds")
        if keys[row] != ecg_key:
            raise ValueError("ECG key does not match indexed shard row")
        return shard, row

    def read(self, ecg_key, entries, representations=None):
        shard, row = self.check_locations(ecg_key, entries)
        names = tuple(SHAPES) if representations is None else tuple(representations)
        if not set(names) <= set(SHAPES):
            raise ValueError("unknown waveform representation")
        return {name: np.array(self.cache[shard][1][name][row], copy=True) for name in names}

    def read_rows(self, shard, rows, ecg_keys, shapes):
        """Gather aligned prefixes for one shard after checking every requested key."""
        keys, arrays = self._open(shard)
        rows = np.asarray(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or
                np.any(rows < 0) or np.any(rows >= len(keys))):
            raise ValueError("invalid shard rows")
        if not np.array_equal(np.asarray(keys, dtype=object)[rows], ecg_keys):
            raise ValueError("ECG key does not match indexed shard row")
        batch = {}
        for name, shape in shapes.items():
            if (name not in SHAPES or shape[1:] != SHAPES[name][1:] or
                    not 0 < shape[0] <= SHAPES[name][0]):
                raise ValueError("invalid requested waveform shape")
            # Advanced indexing copies only the selected rows and slots.
            batch[name] = arrays[name][rows, :shape[0]]
        return batch

    def validate(self):
        expected = {*self.manifest["shards"], "checksums.json"}
        if {p.name for p in self.base.iterdir()} != expected:
            raise ValueError("unreferenced shard or incomplete export")
        rows = 0
        for shard in self.manifest["shards"]:
            keys, _ = self._open(shard)
            rows += len(keys)
        if rows != self.manifest["rows"]:
            raise ValueError("total shard count mismatch")
        return rows

    def close(self):
        for entry in self.cache.values():
            self._close_entry(entry)
        self.cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ScratchIndex:
    """Disk-backed key lookup for the disposable stage-5 cache."""
    def __init__(self, root):
        self.scratch = tempfile.TemporaryDirectory(prefix=".lookup-", dir=Path(root).parent)
        self.db = sqlite3.connect(str(Path(self.scratch.name) / "keys.sqlite"))
        self.db.execute("PRAGMA cache_size=-16384")
        self.db.execute("CREATE TABLE keys (ecg_key TEXT PRIMARY KEY, shard TEXT, row INTEGER)")
        self.store = ShardStore(root, prefix="", verify_checksums=True)
        try:
            self.store.validate()
            for shard in self.store.manifest["shards"]:
                keys, _ = self.store._open(shard)
                self.db.executemany("INSERT INTO keys VALUES (?, ?, ?)", ((key, shard, i) for i, key in enumerate(keys)))
            self.db.commit()
        except Exception:
            self.close()
            raise

    def read(self, key):
        match = self.db.execute("SELECT shard, row FROM keys WHERE ecg_key=?", (key,)).fetchone()
        if match is None:
            raise ValueError("eligible ECG missing from stage-5 cache")
        return self.store.read(key, locations("", *match))

    def close(self):
        self.store.close()
        self.db.close()
        self.scratch.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def validate_eligible_export(hospital_root, eligibility_file):
    """Check every reference and ensure permanent rows exactly cover eligibility."""
    with ShardStore(hospital_root, verify_checksums=True) as store:
        store.validate()
        referenced = {shard: np.zeros(info["rows"], dtype=bool)
                      for shard, info in store.manifest["shards"].items()}
        count = 0
        for row in c.rows(eligibility_file, ["ecg_key", "eligible", "waveform_locations"]):
            if not row["eligible"]:
                if row["waveform_locations"]:
                    raise ValueError("excluded ECG has permanent waveform locations")
                continue
            shard, offset = store.check_locations(row["ecg_key"], row["waveform_locations"])
            if referenced[shard][offset]:
                raise ValueError("duplicate waveform reference")
            referenced[shard][offset] = True
            count += 1
        if any(not mask.all() for mask in referenced.values()) or count != store.manifest["rows"]:
            raise ValueError("unreferenced waveform rows")
        return dict(rows=count, shards=len(referenced), checksums_sha256=c.sha256(store.base / "checksums.json"))
