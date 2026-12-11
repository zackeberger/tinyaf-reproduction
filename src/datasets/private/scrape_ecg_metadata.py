"""Inventory HD5 ECG metadata using docs/mgb-data-contract.md, stage 1.

Pilot example (from the repository root)::

    python -m src.datasets.private.scrape_ecg_metadata \
        --max-files-per-hospital 100 --output-root logs/mgb-pilots/stage1-100

The default is a bounded pilot; only --full-archive enables a full inventory.
Each selected file contributes every child of /ecg, including unreadable groups.
Raw scalar headers are decoded to strings without stripping or normalizing.
Local timestamps are timezone-naive wall times, with America/New_York recorded
in the configuration and Arrow schema (no DST localization or UTC conversion).
"""

from __future__ import annotations

import os

# Set before importing h5py/NumPy/Arrow; never multiply worker threads by BLAS.
for _name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial
import multiprocessing
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import subprocess
import time

import h5py
import hdf5plugin  # Registers archive compression filters, including Zstandard.
import pyarrow as pa
import pyarrow.parquet as pq

from .extract_labels import RULE_VERSION

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

REPO_ROOT = Path(__file__).resolve().parents[3]
TABLE_NAME = "01_scraped_ecg_metadata.parquet"
RAW_FIELDS = {
    "patientid_raw": "patientid",
    "patientid_clean_raw": "patientid_clean",
    "dob_ecg_raw": "dateofbirth",
    "sex_ecg_raw": "gender",
    "diagnosis_md": "diagnosis_md",
    "diagnosis_pc": "diagnosis_pc",
    "voltageunits_raw": "voltageunits",
    "waveform_samplebase_raw": "waveform_samplebase",
    "waveform_sampleexponent_raw": "waveform_sampleexponent",
}
SCHEMA = pa.schema([
    ("ecg_key", pa.string()),
    ("hospital", pa.string()),
    ("relative_path", pa.string()),
    ("ecg_group", pa.string()),
    ("filename_stem_raw", pa.string()),
    ("patientid_raw", pa.string()),
    ("patientid_clean_raw", pa.string()),
    ("mrn_from_filename", pa.string()),
    ("mrn_from_patientid", pa.string()),
    ("mrn_from_patientid_clean", pa.string()),
    ("mrn", pa.string()),
    ("mrn_status", pa.string()),
    ("ecg_datetime_raw", pa.string()),
    ("ecg_datetime_local", pa.timestamp("us")),
    ("ecg_datetime_status", pa.string()),
    ("dob_ecg_raw", pa.string()),
    ("dob_ecg", pa.date32()),
    ("dob_ecg_status", pa.string()),
    ("sex_ecg_raw", pa.string()),
    ("sex_ecg", pa.string()),
    ("sex_ecg_status", pa.string()),
    ("diagnosis_md", pa.string()),
    ("diagnosis_pc", pa.string()),
    ("available_leads", pa.list_(pa.string())),
    ("lead_i_samples", pa.int64()),
    ("voltageunits_raw", pa.string()),
    ("waveform_samplebase_raw", pa.string()),
    ("waveform_sampleexponent_raw", pa.string()),
    ("metadata_read_status", pa.string()),
    ("metadata_read_errors", pa.list_(pa.string())),
], metadata={b"ecg_timezone": b"America/New_York", b"stage": b"1"})


def normalize_mrn(raw):
    """Accept decimal digits only; retain zero, reject signs/floats/exponents."""
    if raw is None or not raw.strip():
        return None
    value = raw.strip()
    if re.fullmatch(r"[0-9]+", value) is None:
        return None
    return value.lstrip("0") or "0"


def filename_mrn(stem, offset):
    value = normalize_mrn(stem)
    if value is None:
        return None
    number = int(value) - offset
    return str(number) if number >= 0 else None


def resolve_mrn(*candidates):
    parsed = {value for value in candidates if value is not None}
    if len(parsed) > 1:
        return None, "conflict"
    if any(value is None for value in candidates):
        return None, "unresolved"
    return candidates[0], "matched"


def parse_date(raw, *, timestamp=False):
    if raw is None or not raw.strip():
        return None, "missing"
    value = raw.strip()
    # strptime alone also accepts unpadded components; the contract does not.
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}" if timestamp else r"[0-9]{2}-[0-9]{2}-[0-9]{4}"
    fmt = "%Y-%m-%dT%H:%M:%S" if timestamp else "%m-%d-%Y"
    if re.fullmatch(pattern, value) is None:
        return None, "parsing_failure"
    try:
        parsed = datetime.strptime(value, fmt)
    except ValueError:
        return None, "parsing_failure"
    return (parsed if timestamp else parsed.date()), "parsed"


def normalize_sex(raw):
    if raw is None or not raw.strip():
        return None, "missing"
    value = raw.strip().casefold()
    if value in {"male", "m", "male-m"}:
        return "male", "recognized"
    if value in {"female", "f", "female-f"}:
        return "female", "recognized"
    if value in {"unknown", "unknown-u", "u", "x", "x (non-binary)", "nonbinary", "non-binary"}:
        return None, "unknown"
    return None, "unrecognized"


def read_scalar(group, field):
    """Read a scalar or singleton dataset, preserving text and numeric spelling.

    Absent fields are missing, not read failures. Unreadable, non-scalar, or
    non-UTF-8 fields are errors; never replace invalid bytes silently.
    """
    if field not in group:
        return None
    dataset = group[field]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError("expected a dataset")
    if dataset.shape is None or dataset.size != 1:
        raise ValueError(f"expected scalar or singleton, got shape {dataset.shape}")
    value = dataset[()]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"invalid UTF-8; raw_bytes_hex={value.hex()}") from exc
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value)
    raise ValueError(f"unsupported scalar type {type(value).__name__}: {value!r}")


def error_record(hospital, relative_path, code, exc, *, group=None, field=None):
    error = {
        "stage": 1, "hospital": hospital, "file": relative_path,
        "code": code, "error_type": type(exc).__name__, "details": str(exc),
    }
    if group is not None:
        error["ecg_group"] = group
    if field is not None:
        error["field"] = field
    return error


def base_row(hospital, relative_path, group_name, offset):
    row = dict.fromkeys(SCHEMA.names)
    row.update(
        ecg_key=json.dumps([hospital, relative_path, group_name], ensure_ascii=False, separators=(",", ":")),
        hospital=hospital, relative_path=relative_path, ecg_group=group_name,
        filename_stem_raw=Path(relative_path).stem,
        ecg_datetime_raw=group_name.removeprefix("/ecg/"),
        metadata_read_errors=[],
    )
    row["mrn_from_filename"] = filename_mrn(row["filename_stem_raw"], offset)
    row["ecg_datetime_local"], row["ecg_datetime_status"] = parse_date(row["ecg_datetime_raw"], timestamp=True)
    return row


def finish_row(row):
    row["mrn_from_patientid"] = normalize_mrn(row["patientid_raw"])
    row["mrn_from_patientid_clean"] = normalize_mrn(row["patientid_clean_raw"])
    row["mrn"], row["mrn_status"] = resolve_mrn(
        row["mrn_from_filename"], row["mrn_from_patientid"], row["mrn_from_patientid_clean"],
    )
    row["dob_ecg"], row["dob_ecg_status"] = parse_date(row["dob_ecg_raw"])
    row["sex_ecg"], row["sex_ecg_status"] = normalize_sex(row["sex_ecg_raw"])
    return row


def scrape_file(root, hospital, relative_path, offset, leads):
    """Return rows, errors, and file accounting; read source archives only in r mode."""
    rows, errors = [], []
    counts = {"files_attempted": 1, "files_opened": 0, "files_enumerated": 0,
              "files_failed": 0, "files_ecg_count_unknown": 0, "files_without_ecgs": 0}
    try:
        handle = h5py.File(root / relative_path, "r")
    except Exception as exc:
        counts.update(files_failed=1, files_ecg_count_unknown=1)
        errors.append(error_record(hospital, relative_path, "file_open_failed", exc))
        return rows, errors, counts
    with handle:
        counts["files_opened"] = 1
        try:
            ecg = handle["ecg"]
            if not isinstance(ecg, h5py.Group):
                raise ValueError("/ecg is not a group")
            names = sorted(ecg.keys())
        except Exception as exc:
            counts.update(files_failed=1, files_ecg_count_unknown=1)
            errors.append(error_record(hospital, relative_path, "file_enumeration_failed", exc))
            return rows, errors, counts
        counts["files_enumerated"] = 1
        counts["files_without_ecgs"] = int(not names)
        for name in names:
            group_name = f"/ecg/{name}"
            row = base_row(hospital, relative_path, group_name, offset)

            def failed(field, exc):
                row["metadata_read_errors"].append(f"{field}:read_failed")
                errors.append(error_record(hospital, relative_path, "metadata_read_failed", exc, group=group_name, field=field))

            try:
                group = ecg[name]
                if not isinstance(group, h5py.Group):
                    raise ValueError("ECG entry is not a group")
            except Exception as exc:
                failed("ecg_group", exc)
                row["metadata_read_status"] = "failed"
                rows.append(finish_row(row))
                continue
            for output, field in RAW_FIELDS.items():
                try:
                    row[output] = read_scalar(group, field)
                except Exception as exc:
                    failed(field, exc)
            available = []
            for lead in leads:
                try:
                    if lead not in group:
                        continue
                    dataset = group[lead]
                    if not isinstance(dataset, h5py.Dataset):
                        raise ValueError("lead is not a dataset")
                    available.append(lead)
                    if lead == "I":
                        if dataset.shape is None or len(dataset.shape) != 1:
                            raise ValueError(f"expected one-dimensional lead I, got shape {dataset.shape}")
                        row["lead_i_samples"] = dataset.shape[0]
                except Exception as exc:
                    failed(lead, exc)
            row["available_leads"] = available
            row["metadata_read_status"] = "partial" if row["metadata_read_errors"] else "ok"
            rows.append(finish_row(row))
    return rows, errors, counts


def discover_files(root, suffix):
    """Deterministic sorted depth-first traversal, without following symlink dirs."""
    def failed(exc):
        raise exc

    for directory, subdirs, files in os.walk(root, onerror=failed, followlinks=False):
        subdirs.sort()
        for name in sorted(files):
            if name.endswith(suffix):
                yield (Path(directory) / name).relative_to(root).as_posix()


def bounded_map(executor, function, items, max_in_flight):
    """Keep only a bounded number of file jobs/results; emit in discovery order."""
    iterator = iter(items)
    pending = deque()
    for item in islice(iterator, max_in_flight):
        pending.append((item, executor.submit(function, item)))
    while pending:
        item, future = pending.popleft()
        yield item, future.result()
        for next_item in islice(iterator, 1):
            pending.append((next_item, executor.submit(function, next_item)))


def code_provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()

    paths = ["config.json", "docs/mgb-data-contract.md", "src/datasets/private/scrape_ecg_metadata.py", "src/datasets/private/extract_labels.py"]
    return {
        "revision": git("rev-parse", "HEAD"),
        "working_tree": git("status", "--short").splitlines(),
        "sha256": {path: hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest() for path in paths},
        "versions": {"h5py": h5py.__version__, "pyarrow": pa.__version__},
    }


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def scrape_hospital(hospital, config, output, limit, error_log):
    source = config["sources"][hospital]
    settings = config["stage1"]
    root = Path(source["root"])
    directory = output / hospital
    directory.mkdir()
    counts = Counter(files_discovered=0, files_attempted=0, files_opened=0, files_enumerated=0,
                     files_failed=0, files_ecg_count_unknown=0, files_without_ecgs=0, ecg_rows=0)
    status_fields = ["mrn_status", "dob_ecg_status", "sex_ecg_status", "ecg_datetime_status", "metadata_read_status"]
    statuses = {field: Counter() for field in status_fields}
    null_counts = Counter({field: 0 for field in SCHEMA.names})
    identifier_issues = Counter()
    disagreements = Counter()
    selected = [] if limit is not None else None
    paths_hash = hashlib.sha256()
    batch = []
    started = time.monotonic()
    paths = discover_files(root, settings["file_suffix"])
    if limit is not None:
        paths = islice(paths, limit)

    read_file = partial(scrape_file, root, hospital, offset=source["filename_mrn_offset"], leads=settings["recognized_leads"])
    pool_type = settings.get("executor", "thread")
    pool = (ProcessPoolExecutor(max_workers=settings["workers"], mp_context=multiprocessing.get_context("spawn"))
            if pool_type == "process" else ThreadPoolExecutor(max_workers=settings["workers"]))

    temp_table = directory / (TABLE_NAME + ".partial")
    with pq.ParquetWriter(temp_table, SCHEMA, compression="zstd") as writer:
        with pool as executor:
            for relative_path, (rows, errors, file_counts) in bounded_map(executor, read_file, paths, settings["max_in_flight"]):
                counts["files_discovered"] += 1
                counts.update(file_counts)
                paths_hash.update((json.dumps(relative_path, ensure_ascii=False) + "\n").encode("utf-8"))
                if selected is not None:
                    selected.append(relative_path)
                # Discovery emits each path once; HDF5 group names are unique per
                # file. Check each file's tuples/keys without an archive-size set.
                keys, tuples = set(), set()
                for row in rows:
                    key_tuple = (row["hospital"], row["relative_path"], row["ecg_group"])
                    expected_key = json.dumps(key_tuple, ensure_ascii=False, separators=(",", ":"))
                    if row["ecg_key"] != expected_key or row["ecg_key"] in keys or key_tuple in tuples:
                        raise ValueError("invalid or duplicate ECG key")
                    keys.add(row["ecg_key"])
                    tuples.add(key_tuple)
                    counts["ecg_rows"] += 1
                    for field in status_fields:
                        statuses[field][row[field]] += 1
                    for field in SCHEMA.names:
                        null_counts[field] += row[field] is None
                    candidates = [row[f"mrn_from_{field}"] for field in ("filename", "patientid", "patientid_clean")]
                    raws = [row[field] for field in ("filename_stem_raw", "patientid_raw", "patientid_clean_raw")]
                    for field, value, raw in zip(("filename", "patientid", "patientid_clean"), candidates, raws):
                        if value is None:
                            kind = "missing" if raw is None or not raw.strip() else "invalid"
                            identifier_issues[f"{field}:{kind}"] += 1
                    for a, b, code in [(0, 1, "filename_vs_patientid"), (0, 2, "filename_vs_patientid_clean"), (1, 2, "patientid_vs_patientid_clean")]:
                        if candidates[a] is not None and candidates[b] is not None and candidates[a] != candidates[b]:
                            disagreements[code] += 1
                    batch.append(row)
                    if len(batch) >= settings["parquet_batch_rows"]:
                        writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                        batch.clear()
                for error in errors:
                    error_log.write(json.dumps(error, ensure_ascii=False) + "\n")
                error_log.flush()
                if counts["files_attempted"] % (25 if limit is not None else 1000) == 0:
                    print(f"{hospital}: {counts['files_attempted']} files, {counts['ecg_rows']} ECGs", flush=True)
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    temp_table.replace(directory / TABLE_NAME)
    return {
        **dict(counts), "source_root": str(root), "source_files_total": counts["files_discovered"] if limit is None else None,
        "archive_complete": limit is None and counts["files_failed"] == 0,
        "selected_files": selected, "selected_paths_sha256": paths_hash.hexdigest(),
        "statuses": statuses, "null_counts": null_counts,
        "identifier_parsing_issues": identifier_issues, "identifier_disagreements": disagreements,
        "unique_ecg_keys_validated": True,
        "elapsed_seconds": time.monotonic() - started,
    }


def run(config_path, output_root=None, hospitals=("bwh", "mgh"), limit=None, workers=None, full_archive=False):
    effective = json.loads(Path(config_path).read_text())
    config = effective["mgb"]
    settings = config["stage1"]
    if workers is not None:
        settings.update(workers=workers, max_in_flight=2 * workers)
    if not 1 <= settings["workers"] <= 64:
        raise ValueError("workers must be between 1 and 64")
    if settings.get("executor", "thread") not in {"thread", "process"}:
        raise ValueError("stage-1 executor must be thread or process")
    if settings["max_in_flight"] < settings["workers"] or settings["max_in_flight"] > 128:
        raise ValueError("max_in_flight must be between workers and 128")
    if settings["parquet_batch_rows"] < 1 or settings["numerical_threads"] != 1:
        raise ValueError("positive batch size and one numerical thread are required")
    if config["ecg_timezone"] != "America/New_York" or config["label_rule_version"] != RULE_VERSION:
        raise ValueError("configuration timezone or label rule version differs from contract/code")
    for hospital in hospitals:
        if config["sources"][hospital]["filename_mrn_offset"] != (100000000 if hospital == "bwh" else 0):
            raise ValueError("filename MRN offset differs from contract")
        if not Path(config["sources"][hospital]["root"]).is_dir():
            raise FileNotFoundError(config["sources"][hospital]["root"])
    if full_archive and limit is not None:
        raise ValueError("full_archive and a file limit are mutually exclusive")
    limit = None if full_archive else (limit if limit is not None else settings["pilot_files_per_hospital"])
    if limit is not None and limit < 1:
        raise ValueError("file limit must be positive")
    if not full_archive and output_root is None:
        raise ValueError("a pilot requires an explicit --output-root separate from production")
    production = Path(config["output_root"]).resolve()
    output = Path(output_root).resolve() if output_root is not None else production
    if not full_archive and (output == production or output in production.parents):
        raise ValueError("pilot destination must differ from production and its ancestors")
    for source in config["sources"].values():
        if output.is_relative_to(Path(source["root"]).resolve()):
            raise ValueError("output cannot be inside a source archive")
    # Refuse existing destinations, as public manifest preparation does.
    output.mkdir(parents=True, exist_ok=False)
    config["production_output_root"] = config["output_root"]
    config["output_root"] = str(output)
    config["run"] = {"mode": "full_archive" if full_archive else "pilot", "hospitals": list(hospitals),
                     "max_files_per_hospital": limit, "selection_order": settings["selection_order"]}
    write_json(output / "config.snapshot.json", effective)
    summary = {
        "stage": 1, "status": "running", "completed_stages": [],
        "mode": config["run"]["mode"], "archive_complete": False,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_roots": {h: source["root"] for h, source in config["sources"].items()},
        "code": code_provenance(), "label_rule_version": RULE_VERSION,
        "workers": settings["workers"], "max_in_flight": settings["max_in_flight"],
        "numerical_threads": 1, "ecg_timezone": config["ecg_timezone"],
        "patient_counts": None, "patient_counts_status": "not_resolved_in_stage_1",
        "hospitals": {},
    }
    write_json(output / "summary.json", summary)
    with (output / "errors.jsonl").open("w", encoding="utf-8") as error_log:
        try:
            for hospital in hospitals:
                summary["hospitals"][hospital] = scrape_hospital(hospital, config, output, limit, error_log)
                write_json(output / "summary.json", summary)
            summary["completed_stages"] = [1]
            summary["status"] = "completed"
            summary["archive_complete"] = full_archive and set(hospitals) == {"bwh", "mgh"} and all(h["archive_complete"] for h in summary["hospitals"].values())
        except Exception as exc:
            summary["status"] = "failed"
            error_log.write(json.dumps(error_record(hospital, None, "stage_failed", exc)) + "\n")
            raise
        finally:
            summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--output-root", help="fresh pilot directory; required unless --full-archive")
    parser.add_argument("--hospitals", nargs="+", choices=["bwh", "mgh"], default=["bwh", "mgh"])
    parser.add_argument("--workers", type=int, help="bounded thread pool, 1–64 (default from config)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--max-files-per-hospital", type=int, help="default from config (100)")
    scope.add_argument("--full-archive", action="store_true", help="explicitly opt in to an unbounded archive inventory")
    args = parser.parse_args()
    summary = run(args.config, args.output_root, args.hospitals, args.max_files_per_hospital, args.workers, args.full_archive)
    print(json.dumps({"mode": summary["mode"], "status": summary["status"],
                      "ecg_rows": {h: result["ecg_rows"] for h, result in summary["hospitals"].items()}}, indent=2))


if __name__ == "__main__":
    main()
