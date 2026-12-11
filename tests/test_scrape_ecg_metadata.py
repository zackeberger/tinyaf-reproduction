"""Synthetic HD5 fixtures for the stage-1 contract; no patient data."""

from datetime import date, datetime
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.datasets.private import scrape_ecg_metadata as scrape


@pytest.mark.parametrize("raw, expected", [
    (None, None), ("", None), (" \n", None), (" 00042 ", "42"),
    ("000", "0"), ("12345678901234567890", "12345678901234567890"),
    ("+42", None), ("-42", None), ("42.0", None), ("4.2e1", None),
    ("4 2", None), ("42A", None), ("４２", None),
])
def test_decimal_identifiers(raw, expected):
    assert scrape.normalize_mrn(raw) == expected


@pytest.mark.parametrize("stem, offset, expected", [
    ("100000042", 100000000, "42"), ("00100000042", 100000000, "42"),
    ("42", 100000000, None), ("100000000", 100000000, "0"),
    ("00042", 0, "42"), ("42.0", 0, None),
])
def test_filename_offset(stem, offset, expected):
    assert scrape.filename_mrn(stem, offset) == expected


@pytest.mark.parametrize("values, expected", [
    (("42", "42", "42"), ("42", "matched")),
    (("42", None, "42"), (None, "unresolved")),
    (("42", "43", None), (None, "conflict")),
    ((None, "42", "43"), (None, "conflict")),
    ((None, None, None), (None, "unresolved")),
])
def test_strict_three_way_agreement(values, expected):
    assert scrape.resolve_mrn(*values) == expected


@pytest.mark.parametrize("raw, timestamp, expected, status", [
    (" 02-29-2000 ", False, date(2000, 2, 29), "parsed"),
    ("02-29-1900", False, None, "parsing_failure"),
    ("1-02-2000", False, None, "parsing_failure"),
    ("2000-01-02", False, None, "parsing_failure"),
    ("01/02/2000", False, None, "parsing_failure"),
    ("", False, None, "missing"),
    (None, True, None, "missing"),
    ("2020-11-01T01:30:00", True, datetime(2020, 11, 1, 1, 30), "parsed"),
    ("2020-03-08T02:30:00", True, datetime(2020, 3, 8, 2, 30), "parsed"),
    ("2020-01-01T24:00:00", True, None, "parsing_failure"),
    ("2020-01-01T01:00:00Z", True, None, "parsing_failure"),
    ("2020-1-01T01:00:00", True, None, "parsing_failure"),
])
def test_exact_dates_and_local_wall_clock(raw, timestamp, expected, status):
    assert scrape.parse_date(raw, timestamp=timestamp) == (expected, status)


@pytest.mark.parametrize("raw, value, status", [
    *[(s, "male", "recognized") for s in [" Male ", "m", "Male-M"]],
    *[(s, "female", "recognized") for s in ["FEMALE", " F ", "female-f"]],
    *[(s, None, "unknown") for s in ["Unknown", "Unknown-U", "U", "X", "X (Non-Binary)", "Nonbinary", "Non-binary"]],
    (None, None, "missing"), (" \n", None, "missing"), ("other", None, "unrecognized"),
])
def test_sex_mapping(raw, value, status):
    assert scrape.normalize_sex(raw) == (value, status)


def add_group(handle, name="2020-01-02T03:04:05", **overrides):
    group = handle.create_group(f"ecg/{name}")
    fields = dict(patientid=" 00042 ", patientid_clean="42", dateofbirth=" 02-29-2000 ",
                  gender=" Female-F ", diagnosis_md=" Raw diagnosis.\n  signed ",
                  diagnosis_pc="", voltageunits=" MICROVOLTS ",
                  waveform_samplebase="250", waveform_sampleexponent="0")
    fields.update(overrides)
    for key, value in fields.items():
        if value is not None:
            group[key] = value
    group["I"] = np.zeros(3001, dtype="int16")
    group["II"] = np.zeros(7, dtype="int16")
    group["voltagelength"] = "9999"  # Shape must win over this misleading header.
    return group


def test_group_fields_and_roundtrip(tmp_path):
    path = tmp_path / "100000042.hd5"
    with h5py.File(path, "w") as handle:
        add_group(handle)
    rows, errors, counts = scrape.scrape_file(tmp_path, "bwh", path.name, 100000000, ["I", "II", "V1"])
    assert not errors
    assert counts["files_enumerated"] == 1
    row, = rows
    assert set(row) == set(scrape.SCHEMA.names)
    assert row["mrn"] == "42"
    assert row["patientid_raw"] == " 00042 "
    assert row["dob_ecg"] == date(2000, 2, 29)
    assert row["sex_ecg_raw"] == " Female-F "
    assert row["sex_ecg"] == "female"
    assert row["diagnosis_md"] == " Raw diagnosis.\n  signed "
    assert row["diagnosis_pc"] == ""
    assert row["voltageunits_raw"] == " MICROVOLTS "
    assert row["waveform_samplebase_raw"] == "250"
    assert row["waveform_sampleexponent_raw"] == "0"
    assert row["lead_i_samples"] == 3001
    assert row["available_leads"] == ["I", "II"]
    assert row["metadata_read_status"] == "ok"
    assert row["metadata_read_errors"] == []
    assert row["ecg_key"] == '["bwh","100000042.hd5","/ecg/2020-01-02T03:04:05"]'
    table_path = tmp_path / "test.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=scrape.SCHEMA), table_path)
    actual = pq.read_table(table_path)
    assert actual.to_pylist() == rows
    assert actual.schema.field("dob_ecg").type == pa.date32()
    assert actual.schema.field("ecg_datetime_local").type == pa.timestamp("us")
    assert actual.schema.metadata[b"ecg_timezone"] == b"America/New_York"


def test_missing_and_malformed_headers_keep_rows(tmp_path):
    path = tmp_path / "42.hd5"
    with h5py.File(path, "w") as handle:
        add_group(handle, patientid_clean=None, dateofbirth="02-30-2000", gender="X")
        bad = add_group(handle, "bad timestamp", patientid="43", patientid_clean=None)
        bad["patientid_clean"] = np.array([b"42", b"43"])
        del bad["diagnosis_md"]
        bad["diagnosis_md"] = np.bytes_(b"\xff")
        handle["ecg"].create_dataset("not-a-group", data=1)
    rows, errors, counts = scrape.scrape_file(tmp_path, "mgh", path.name, 0, ["I"])
    assert counts["files_failed"] == 0
    assert len(rows) == 3
    row, bad, failed = rows
    assert row["mrn"] is None and row["mrn_status"] == "unresolved"
    assert row["metadata_read_status"] == "ok"
    assert row["dob_ecg_status"] == "parsing_failure"
    assert row["sex_ecg_status"] == "unknown"
    assert bad["mrn_status"] == "conflict"  # Disagreement takes priority over missing.
    assert bad["ecg_datetime_status"] == "parsing_failure"
    assert bad["metadata_read_status"] == "partial"
    assert set(bad["metadata_read_errors"]) == {"patientid_clean:read_failed", "diagnosis_md:read_failed"}
    assert failed["metadata_read_status"] == "failed"
    assert failed["lead_i_samples"] is None
    assert failed["available_leads"] is None
    assert len(errors) == 3
    assert any("raw_bytes_hex=ff" in e["details"] for e in errors)


def test_file_failures_have_unknown_ecg_counts(tmp_path):
    (tmp_path / "corrupt.hd5").write_text("not HDF5")
    with h5py.File(tmp_path / "missing.hd5", "w"):
        pass
    for name, code in [("corrupt.hd5", "file_open_failed"), ("missing.hd5", "file_enumeration_failed")]:
        rows, errors, counts = scrape.scrape_file(tmp_path, "mgh", name, 0, ["I"])
        assert not rows
        assert counts["files_ecg_count_unknown"] == 1
        assert counts["files_failed"] == 1
        assert errors[0]["code"] == code


def test_shape_only_and_partially_readable_leads(tmp_path, monkeypatch):
    path = tmp_path / "42.hd5"
    with h5py.File(path, "w") as handle:
        group = add_group(handle)
        del group["I"]
        group["I"] = np.zeros((2, 100))
        group["V1"] = h5py.SoftLink("/absent")
    original_getitem = h5py.Dataset.__getitem__
    def no_waveform_read(dataset, key):
        assert dataset.name.rsplit("/", 1)[-1] not in {"I", "II", "V1"}
        return original_getitem(dataset, key)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", no_waveform_read)
    rows, errors, _ = scrape.scrape_file(tmp_path, "mgh", path.name, 0, ["I", "II", "V1"])
    row, = rows
    assert row["available_leads"] == ["I", "II"]
    assert row["lead_i_samples"] is None
    assert row["metadata_read_status"] == "partial"
    assert {e["field"] for e in errors} == {"I", "V1"}


def test_numeric_and_singleton_headers_preserve_values(tmp_path):
    path = tmp_path / "42.hd5"
    with h5py.File(path, "w") as handle:
        add_group(handle, patientid=42.0, patientid_clean=np.array([b"00042"]),
                  waveform_samplebase=250, waveform_sampleexponent=0.0)
    rows, errors, _ = scrape.scrape_file(tmp_path, "mgh", path.name, 0, ["I"])
    row, = rows
    assert not errors
    assert row["patientid_raw"] == "42.0" and row["mrn_from_patientid"] is None
    assert row["patientid_clean_raw"] == "00042" and row["mrn_from_patientid_clean"] == "42"
    assert row["mrn"] is None and row["mrn_status"] == "unresolved"
    assert row["waveform_samplebase_raw"] == "250"
    assert row["waveform_sampleexponent_raw"] == "0.0"


def test_deterministic_bounded_pilot_and_accounting(tmp_path):
    config = json.loads((scrape.REPO_ROOT / "config.json").read_text())
    for hospital, offset in [("bwh", 100000000), ("mgh", 0)]:
        root = tmp_path / hospital
        root.mkdir()
        for value in [44, 42, 43]:
            with h5py.File(root / f"{offset + value}.hd5", "w") as handle:
                add_group(handle, patientid=str(value), patientid_clean=str(value))
                add_group(handle, "2021-01-02T03:04:05", patientid=str(value), patientid_clean=str(value))
        config["mgb"]["sources"][hospital]["root"] = str(root)
    config["mgb"]["output_root"] = str(tmp_path / "production")
    config["mgb"]["stage1"]["parquet_batch_rows"] = 3
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    for workers in [1, 3]:
        output = tmp_path / f"pilot-{workers}"
        summary = scrape.run(config_path, output, limit=2, workers=workers)
        assert summary["completed_stages"] == [1]
        assert summary["mode"] == "pilot" and summary["archive_complete"] is False
        assert summary["patient_counts"] is None
        assert (output / "errors.jsonl").read_text() == ""
        for hospital in ["bwh", "mgh"]:
            result = summary["hospitals"][hospital]
            assert result["files_attempted"] == result["files_discovered"] == 2
            assert result["ecg_rows"] == 4
            assert result["statuses"]["mrn_status"] == {"matched": 4}
            table = pq.read_table(output / hospital / scrape.TABLE_NAME)
            assert table.num_rows == 4
            assert len(set(table["ecg_key"].to_pylist())) == 4
            if workers == 3:
                assert table.equals(pq.read_table(tmp_path / "pilot-1" / hospital / scrape.TABLE_NAME))
    with pytest.raises(FileExistsError):
        scrape.run(config_path, tmp_path / "pilot-1", limit=2)
    with pytest.raises(ValueError, match="pilot"):
        scrape.run(config_path)
    with pytest.raises(ValueError, match="pilot"):
        scrape.run(config_path, tmp_path / "production")
    with pytest.raises(ValueError, match="source archive"):
        scrape.run(config_path, tmp_path / "mgh" / "output")
    assert not (tmp_path / "production").exists()


def test_bounded_map_does_not_submit_all_files():
    from concurrent.futures import ThreadPoolExecutor

    consumed = []
    def items():
        for i in range(100):
            consumed.append(i)
            yield i
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = scrape.bounded_map(executor, lambda x: x * 2, items(), 4)
        assert next(results) == (0, 0)
        assert len(consumed) == 4
        assert list(results)[-1] == (99, 198)


def test_key_json_preserves_unicode_and_escapes():
    row = scrape.base_row("mgh", 'süb/quote"42.hd5', "/ecg/2020-01-01T00:00:00", 0)
    assert "süb" in row["ecg_key"]
    assert json.loads(row["ecg_key"]) == [row[k] for k in ("hospital", "relative_path", "ecg_group")]
