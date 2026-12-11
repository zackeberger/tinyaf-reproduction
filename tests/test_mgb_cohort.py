"""Stage 4–8 boundary, provenance, join, waveform and cohort tests."""
from src.datasets.private import common as c
from src.datasets.private.extract_labels import label_row
from src.datasets.private.process_waveforms import analyze_native, calibration, has_flatline, process_ecg
from src.datasets.private.determine_eligibility import eligibility_row
from src.datasets.private.assign_splits import split_patients
from src.datasets.private.report_cohort_statistics import statistics
from python_model import pipeline
from pathlib import Path
from datetime import date
import json

import numpy as np
import h5py
import hdf5plugin
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SETTINGS = json.loads((c.REPO / "config.json").read_text())["mgb"]["waveforms"]


def headers(**changes):
    row = dict(ecg_key="key", voltageunits_raw="MICROVOLTS", waveform_samplebase_raw="250", waveform_sampleexponent_raw="0")
    row.update(changes)
    return row


def signal(n=2500):
    return (500 * np.sin(np.arange(n) * 2 * np.pi * 1.3 / 250)).astype(np.int16)


@pytest.mark.parametrize("md,pc,eligible,source,status,af", [
    ("Confirmed by TEST", "AF", True, "diagnosis_pc", "successful", True),
    ("Possible AF", "Sinus rhythm", True, "diagnosis_md", "partial_ambiguous", None),
    ("Undetermined rhythm", "AF", True, "diagnosis_md", "partial_ambiguous", None),
    (None, " ", True, None, "missing_interpretation", None),
    ("AF", "AF", False, None, "skipped", None),
])
def test_label_adapter(md, pc, eligible, source, status, af):
    row = label_row(dict(ecg_key="x", diagnosis_md=md, diagnosis_pc=pc), {"patient_metadata_eligible": eligible})
    assert row["diagnosis_source"] == source
    assert row["label_extraction_status"] == status
    assert row["AF_OR_AFL"] is af


@pytest.mark.parametrize("base,exponent,units,fs,scale", [
    ("240", "0", " MICROVOLTS ", 240, .001),
    ("500", "0.0", "millivolts", 500, 1),
    ("80", "0", "MICROVOLTS", None, .001),
    ("250", "1", "MICROVOLTS", None, .001),
    ("nan", "0", "MICROVOLTS", None, .001),
    ("250", None, "volts", None, None),
    (None, "0", None, None, None),
])
def test_calibration_requires_native_headers(base, exponent, units, fs, scale):
    assert calibration(headers(waveform_samplebase_raw=base, waveform_sampleexponent_raw=exponent, voltageunits_raw=units), SETTINGS) == (fs, scale)


@pytest.mark.parametrize("start", [0, 57, 2000])
def test_exact_two_second_flatline_including_boundaries(start):
    native = signal().astype(float)
    native[start:start + 500] = 0
    assert has_flatline(native, 500, 1e-6)
    native[start:start + 500] = np.linspace(0, 2e-6, 500)
    assert not has_flatline(native, 500, 1e-6)


@pytest.fixture
def known_peaks(monkeypatch):
    peaks = np.arange(100, 1000, 100, dtype=np.int64)
    monkeypatch.setattr(pipeline, "detect_r_peaks", lambda *args, **kwargs: peaks)
    return peaks


def test_native_not_exported_pipeline_parity_rr_units_and_zero_sdnn(known_peaks):
    native = signal(3001)
    row, arrays, errors = analyze_native(native, headers(), SETTINGS)
    assert not errors and row["qc_pass"]
    assert "native_waveform" not in arrays
    assert np.array_equal(native, signal(3001))
    expected = pipeline.condition(native[:2500].astype(float) * .001, 250)
    assert np.array_equal(arrays["trace"], expected)
    beats, rr, n = pipeline.stack_beats(expected, peaks=known_peaks)
    assert np.array_equal(arrays["beats"], beats)
    assert np.array_equal(arrays["beat_rr_seconds"], rr / 100)
    assert row["r_peak_indices"] == known_peaks.tolist()
    assert row["rr_intervals_ms"] == [1000.] * 8
    assert row["n_beats"] == n == 8
    assert row["mean_rr_ms"] == 1000 and row["sdnn_ms"] == 0
    assert row["window_start_sample"] == 0 and row["window_end_sample"] == 2500


def test_conditioning_and_peak_detection_once(monkeypatch):
    calls = {"condition": 0, "peaks": 0}
    original = pipeline.condition
    def condition(*args, **kwargs):
        calls["condition"] += 1
        return original(*args, **kwargs)
    def peaks(*args, **kwargs):
        calls["peaks"] += 1
        return np.array([100, 205, 300], dtype=np.int64)
    monkeypatch.setattr(pipeline, "condition", condition)
    monkeypatch.setattr(pipeline, "detect_r_peaks", peaks)
    row, _, _ = analyze_native(signal(), headers(), SETTINGS)
    assert row["qc_pass"] and calls == {"condition": 1, "peaks": 1}


@pytest.mark.parametrize("amplitude,passed", [(10000, True), (10001, False), (-10000, True), (-10001, False)])
def test_absolute_amplitude_boundary_before_conditioning(amplitude, passed, known_peaks):
    native = signal()
    native[123] = amplitude
    row, arrays, _ = analyze_native(native, headers(), SETTINGS)
    assert row["qc_pass"] is passed
    assert ("max_abs_mv_exceeded" in row["qc_reasons"]) is (not passed)
    assert native[123] == amplitude and "native_waveform" not in arrays


def test_240hz_and_arbitrary_native_length(known_peaks):
    row, arrays, _ = analyze_native(signal(2500), headers(waveform_samplebase_raw="240"), SETTINGS)
    assert row["qc_pass"] and row["window_end_sample"] == 2400
    assert row["duration_seconds"] == 2500 / 240
    assert row["native_n_samples"] == 2500 and "native_waveform" not in arrays


def test_short_nonfinite_flat_and_invalid_shape():
    for native, reason in [(signal(2499), "recording_too_short"), (np.full(2500, np.nan), "nonfinite_native_window"),
                           (np.zeros(2500), "flatline_detected"), (np.zeros((1, 2500)), "invalid_waveform_shape_or_dtype")]:
        row, _, _ = analyze_native(native, headers(), SETTINGS)
        assert row["qc_pass"] is False and reason in row["qc_reasons"]
    native = signal(3000).astype(float)
    native[2600] = np.nan
    assert np.isfinite(native[:2500]).all()  # Outside the model window is retained, not repaired.


@pytest.mark.parametrize("peaks", [[], [100], [100, 200]])
def test_insufficient_peaks_leave_undefined_statistics_null(monkeypatch, peaks):
    monkeypatch.setattr(pipeline, "detect_r_peaks", lambda *args, **kwargs: np.array(peaks, dtype=np.int64))
    row, _, _ = analyze_native(signal(), headers(), SETTINGS)
    assert row["qc_pass"] is False and row["sdnn_ms"] is None
    assert row["mean_rr_ms"] == (1000 if len(peaks) == 2 else None)
    assert row["n_r_peaks"] == len(peaks)
    assert row["r_peak_indices"] == peaks


@pytest.mark.parametrize("peaks", [[100, 100, 200], [200, 100], [-1, 100, 200], [100, 200, 1000]])
def test_invalid_peaks_are_failed_not_repaired(monkeypatch, peaks):
    monkeypatch.setattr(pipeline, "detect_r_peaks", lambda *args, **kwargs: np.array(peaks, dtype=np.int64))
    row, arrays, errors = analyze_native(signal(), headers(), SETTINGS)
    assert row["peak_detection_status"] == "failed" and row["qc_pass"] is False
    assert row["r_peak_indices"] is None and row["rr_intervals_ms"] is None
    assert "trace" in arrays and errors


def test_skipped_waveform_does_not_read_or_invent_qc():
    row, arrays, errors = process_ecg((headers(), {"patient_metadata_eligible": False}, {"AF_OR_AFL": False}), sources={}, settings=SETTINGS)
    assert row["qc_pass"] is None and row["qc_reasons"] == []
    assert row["r_peak_indices"] is None and not arrays and not errors


def test_archive_zstandard_read(tmp_path, known_peaks):
    native = signal()
    with h5py.File(tmp_path / "1.hd5", "w") as handle:
        handle.create_dataset("ecg/test/I", data=native, **hdf5plugin.Zstd())
    ecg = headers(hospital="bwh", relative_path="1.hd5", ecg_group="/ecg/test")
    row, arrays, errors = process_ecg((ecg, {"patient_metadata_eligible": True}, {"AF_OR_AFL": False}),
                                     sources={"bwh": {"root": str(tmp_path)}}, settings=SETTINGS)
    assert row["qc_pass"] and not errors
    assert np.array_equal(arrays["trace"], pipeline.condition(native.astype(float) * .001, 250))


def test_read_failure_preserves_known_calibration(tmp_path):
    ecg = headers(hospital="bwh", relative_path="absent.hd5", ecg_group="/ecg/test")
    row, arrays, errors = process_ecg((ecg, {"patient_metadata_eligible": True}, {"AF_OR_AFL": False}),
                                     sources={"bwh": {"root": str(tmp_path)}}, settings=SETTINGS)
    assert row["native_fs_hz"] == 250 and row["voltage_scale_to_mv"] == .001
    assert row["qc_pass"] is False and row["qc_reasons"] == ["waveform_read_failed"]
    assert not arrays and errors


def test_overlap_uses_retained_bwh_patients_and_nullable_endpoint():
    identity = dict(ecg_key="x", empi="10", patient_metadata_eligible=True, exclusion_reasons=[])
    labels = dict(AF_OR_AFL=False, AF=None, AFL=False, label_extraction_status="partial_ambiguous")
    good = dict(qc_pass=True, qc_reasons=[])
    assert eligibility_row(identity, labels, good, "mgh", set())["eligible"]
    row = eligibility_row(identity, labels, good, "mgh", {"10"})
    assert row["eligible_before_hospital_dedup"] and not row["eligible"] and row["excluded_bwh_overlap"]
    skipped = dict(qc_pass=None, qc_reasons=[])
    bad_identity = {**identity, "patient_metadata_eligible": False, "exclusion_reasons": ["empi_missing"]}
    row = eligibility_row(bad_identity, {**labels, "AF_OR_AFL": None, "label_extraction_status": "skipped"}, skipped, "bwh", set())
    assert row["exclusion_reasons"] == ["empi_missing"]


def test_patient_splits_numeric_order_seed_and_floor_counts():
    assignments = split_patients([str(i) for i in range(10, 0, -1)] * 2)
    assert {p for p, s in assignments.items() if s == "train"} == {"9", "2", "6", "1", "8", "3", "10"}
    assert assignments["5"] == "validation" and assignments["4"] == assignments["7"] == "test"
    assert split_patients(["1"]) == {"1": "test"}
    assert split_patients([]) == {}


def test_patient_weighted_statistics_and_missing_labels():
    rows = [dict(empi=p, age_at_ecg_years=age, sex=sex, AF=None, AFL=True, AF_OR_AFL=True, SINUS=False)
            for p, age, sex in [("1", 20, "female"), ("1", 40, "female"), ("1", 60, "female"), ("2", 80, "male")]]
    result = statistics(rows, "test")
    assert result["participants_n"] == 2 and result["recordings_n"] == 4
    assert result["age_mean_years"] == 60 and result["age_std_years"] == pytest.approx(np.sqrt(800))
    assert result["female_n"] == 1 and result["female_pct"] == 50
    assert result["AF_missing_n"] == 4 and result["AFL_pct"] == 100
    with pytest.raises(ValueError, match="inconsistent sex"):
        statistics(rows + [{**rows[0], "sex": "male"}], "test")
    assert statistics([], "empty")["age_mean_years"] is None


def test_disk_join_reorders_and_rejects_duplicates_and_missing_keys(tmp_path):
    (tmp_path / "bwh").mkdir()
    schema = pa.schema([("ecg_key", pa.string()), ("dob", pa.date32())])
    records = [{"ecg_key": "a", "dob": date(1950, 1, 1)}, {"ecg_key": "b", "dob": None}]
    for stage, values in [(1, records), (3, list(reversed(records)))]:
        pq.write_table(pa.Table.from_pylist(values, schema=schema), c.path(tmp_path, stage, "bwh"))
    assert list(c.joined_rows(tmp_path, "bwh", [1, 3])) == [(r, r) for r in records]
    pq.write_table(pa.Table.from_pylist(records + [records[0]], schema=schema), c.path(tmp_path, 3, "bwh"))
    with pytest.raises(ValueError, match="duplicate"):
        list(c.joined_rows(tmp_path, "bwh", [1, 3]))
    pq.write_table(pa.Table.from_pylist(records[:1], schema=schema), c.path(tmp_path, 3, "bwh"))
    with pytest.raises(ValueError, match="key sets differ"):
        list(c.joined_rows(tmp_path, "bwh", [1, 3]))
