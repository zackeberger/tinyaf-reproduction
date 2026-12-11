"""Small shared I/O helpers for the contract's independently runnable stages."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / f"tinyaf-mpl-{os.getuid()}"))

import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
REPO = Path(__file__).resolve().parents[3]
HOSPITALS = ("bwh", "mgh")
LOCATION_TYPE = pa.list_(pa.struct([("representation", pa.string()), ("shard_path", pa.string()), ("shard_row", pa.int64())]))
NAMES = {
    1: "01_scraped_ecg_metadata.parquet", 2: "02_patient_metadata.parquet",
    3: "03_ecg_identity_and_demographics.parquet", 4: "04_ecg_labels.parquet",
    5: "05_ecg_features_and_qc.parquet", 6: "06_ecg_eligibility.parquet",
    7: "07_final_cohort.parquet", 8: "08_cohort_statistics.csv",
}


def path(root, stage, hospital=None):
    return Path(root) / hospital / NAMES[stage] if hospital else Path(root) / NAMES[stage]


def rows(file, columns=None):
    for batch in pq.ParquetFile(file).iter_batches(batch_size=10000, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def sha256(file):
    digest = hashlib.sha256()
    with Path(file).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(file, value):
    file = Path(file)
    temp = file.with_suffix(file.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(file)


def write_rows(file, schema, records):
    """Stream an explicitly typed table; leave no completed filename on failure."""
    file = Path(file)
    if file.exists():
        raise FileExistsError(file)
    temp = file.with_suffix(file.suffix + ".partial")
    count, batch = 0, []
    with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
        for row in records:
            batch.append(row)
            count += 1
            if len(batch) == 10000:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    temp.replace(file)
    return count


def _encode(value):
    if isinstance(value, (date, datetime)):
        return {"__temporal__": type(value).__name__, "value": value.isoformat()}
    raise TypeError(type(value).__name__)


def _decode(value):
    if "__temporal__" in value:
        cls = datetime if value["__temporal__"] == "datetime" else date
        return cls.fromisoformat(value["value"])
    return value


def joined_rows(root, hospital, stages, columns=None, subsets=()):
    """Join by ECG key, rejecting duplicates and unequal key sets.

    Temporary SQLite indexes keep memory bounded and also accept shuffled input
    tables. The first table's order is preserved; joins never multiply rows.
    """
    with tempfile.TemporaryDirectory(prefix=".join-", dir=root) as scratch:
        with sqlite3.connect(str(Path(scratch) / "keys.sqlite")) as db:
            db.execute("PRAGMA cache_size=-16384")
            db.execute("PRAGMA temp_store=FILE")
            for stage in stages:
                db.execute(f"CREATE TABLE s{stage} (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                selected = columns.get(stage) if columns else None
                def records():
                    for row in rows(path(root, stage, hospital), selected):
                        key = row["ecg_key"]
                        if key is None:
                            raise ValueError("null ECG key")
                        yield key, json.dumps(row, default=_encode, ensure_ascii=False)
                try:
                    db.executemany(f"INSERT INTO s{stage} VALUES (?, ?)", records())
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"duplicate ECG key in stage {stage}") from exc
            first = stages[0]
            for stage in stages[1:]:
                for left, right in [(first, stage), (stage, first)]:
                    if right in subsets:
                        continue
                    if db.execute(f"SELECT key FROM s{left} EXCEPT SELECT key FROM s{right} LIMIT 1").fetchone():
                        raise ValueError(f"stage {first}/{stage} ECG key sets differ")
            select = ",".join(f"s{s}.payload" for s in stages)
            joins = " ".join(f"{'LEFT JOIN' if s in subsets else 'JOIN'} s{s} ON s{s}.key=s{first}.key" for s in stages[1:])
            for payloads in db.execute(f"SELECT {select} FROM s{first} {joins} ORDER BY s{first}.rowid"):
                yield tuple(json.loads(p, object_hook=_decode) if p is not None else None for p in payloads)


def cli(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--root", required=True, help="existing stage-1 run directory")
    return parser.parse_args()


@contextmanager
def stage_run(root, config_path, stage, requires):
    root = Path(root).resolve()
    effective = json.loads(Path(config_path).read_text())
    config = effective["mgb"]
    config["waveforms"]["pipeline_version"] = "sha256:" + sha256(REPO / "python_model/pipeline.py")
    summary = json.loads((root / "summary.json").read_text())
    if not set(requires) <= set(summary["completed_stages"]):
        raise ValueError(f"stage {stage} requires completed stages {requires}")
    outputs = [path(root, stage)] if stage == 2 else [path(root, stage, h) for h in HOSPITALS]
    if any(p.exists() for p in outputs):
        raise FileExistsError("stage outputs exist; use a fresh run or explicitly remove failed-stage artifacts")
    snapshot = json.loads((root / "config.snapshot.json").read_text())
    for key in ("sources", "ecg_timezone", "label_rule_version"):
        if snapshot["mgb"][key] != config[key]:
            raise ValueError(f"stage-1 configuration mismatch: {key}")
    effective["mgb"]["production_output_root"] = config["output_root"]
    effective["mgb"]["output_root"] = str(root)
    effective["mgb"]["run"] = snapshot["mgb"]["run"]
    if not (root / "stage1.config.snapshot.json").exists():
        write_json(root / "stage1.config.snapshot.json", snapshot)
    write_json(root / "config.snapshot.json", effective)
    write_json(root / f"stage{stage}.config.snapshot.json", effective)
    source_files = sorted((REPO / "src/datasets/private").glob("*.py")) + [REPO / "python_model/pipeline.py", REPO / "requirements.txt", REPO / "docs/mgb-data-contract.md"]
    info = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "working_tree": subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True).splitlines(),
        "code_sha256": {str(p.relative_to(REPO)): sha256(p) for p in source_files},
        "config_sha256": sha256(root / "config.snapshot.json"),
        "dependency_versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "h5py", "hdf5plugin", "pyarrow", "neurokit2")},
    }
    summary.setdefault("stages", {})[str(stage)] = info
    write_json(root / "summary.json", summary)
    try:
        yield config, info
        info["status"] = "completed"
        summary["completed_stages"] = sorted(set(summary["completed_stages"]) | {stage})
        if stage == 8:
            summary["patient_counts"] = {h: sum(row["participants_n"] for row in values) for h, values in info["hospitals"].items()}
            summary["patient_counts_status"] = "final_cohort_distinct_empis"
    except Exception as exc:
        info["status"] = "failed"
        log_error(root, stage, None, None, None, "stage_failed", exc)
        raise
    finally:
        info["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(root / "summary.json", summary)


def log_error(root, stage, hospital, file, group, code, exc):
    with (Path(root) / "errors.jsonl").open("a") as handle:
        handle.write(json.dumps({"stage": stage, "hospital": hospital, "file": file,
                                "ecg_group": group, "code": code,
                                "error_type": type(exc).__name__, "details": str(exc)}) + "\n")


def count_reasons(records, field):
    return dict(Counter(reason for row in records for reason in row[field]))
