"""Audit completed stage artifacts, source preservation, and shared-pipeline parity.

This reads only the inventoried files, even for a pilot. It never expands the
archive selection and never runs missing pipeline stages.
"""
from . import common as c
from . import scrape_ecg_metadata, resolve_identity_and_demographics, process_waveforms, determine_eligibility, assign_splits
from .extract_labels import classify, select_interpretation
from .waveform_shards import ShardStore, SHAPES, validate_eligible_export
from collections import Counter, defaultdict
import hashlib
import heapq
from pathlib import Path
import csv
import json

import h5py
import hdf5plugin
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from python_model import pipeline


def check(condition, message):
    if not condition:
        raise ValueError(message)



def audit_source(ecg, waveform, saved, config, counts):
    """Re-open an original ECG and independently compare raw fields and model inputs."""
    counts["source_ecgs_selected"] += 1
    try:
        handle = h5py.File(Path(config["sources"][ecg["hospital"]]["root"]) / ecg["relative_path"], "r")
    except Exception:
        if ecg["metadata_read_errors"] or "waveform_read_failed" in waveform["qc_reasons"]:
            counts["source_reads_failed_as_recorded"] += 1
            return
        raise
    with handle:
        try:
            group = handle[ecg["ecg_group"]]
        except Exception:
            check(bool(ecg["metadata_read_errors"]), "unexpected missing source group")
            counts["source_reads_failed_as_recorded"] += 1
            return
        for output, field in scrape_ecg_metadata.RAW_FIELDS.items():
            if f"{field}:read_failed" in ecg["metadata_read_errors"]:
                continue
            raw = scrape_ecg_metadata.read_scalar(group, field)
            check(raw == ecg[output], "raw scalar changed")
            counts["raw_scalar_comparisons"] += 1
        if waveform["waveform_processing_status"] == "skipped":
            check(waveform["qc_pass"] is None and waveform["qc_reasons"] == [] and not saved,
                  "skipped work invented QC or arrays")
            return
        try:
            native = group["I"][()]
        except Exception:
            check("waveform_read_failed" in waveform["qc_reasons"], "unexpected source waveform read failure")
            counts["source_reads_failed_as_recorded"] += 1
            return
    counts["native_source_waveforms_checked"] += 1
    if waveform["native_n_samples"] is not None:
        check(native.ndim == 1 and len(native) == waveform["native_n_samples"], "native sample count mismatch")
    if waveform["window_end_sample"] is None:
        return
    fs, scale = waveform["native_fs_hz"], waveform["voltage_scale_to_mv"]
    check((fs, scale) == process_waveforms.calibration(ecg, config["waveforms"]), "calibration mismatch")
    check(waveform["window_start_sample"] == 0 and waveform["window_end_sample"] == round(10 * fs), "window mismatch")
    check(waveform["duration_seconds"] == len(native) / fs, "duration mismatch")
    window = native[:round(10 * fs)].astype(np.float64) * scale
    finite = bool(np.isfinite(window).all())
    check(waveform["had_nonfinite"] == (not finite), "nonfinite QC mismatch")
    if finite:
        check(waveform["max_abs_mv"] == np.max(np.abs(window)), "amplitude QC mismatch")
        width = int(np.ceil(2 * fs))
        span = maximum_filter1d(window, width) - minimum_filter1d(window, width)
        flat = bool(np.any(span[width // 2:len(window) - (width - 1) // 2] <= 1e-6))
        check(waveform["flatline_detected"] == flat, "flatline QC mismatch")
    if waveform["waveform_processing_status"] != "completed":
        check(not saved, "failed waveform has permanent arrays")
        return
    expected = pipeline.prepare_window(window, fs, {"trace", "beats", "hrhrv"})
    check(expected.status == 0, "source conditioning failed")
    if saved:
        check(np.array_equal(saved["trace"], expected.trace), "conditioned trace differs from source pipeline")
        check(np.array_equal(saved["beats"], expected.beats) and np.array_equal(saved["beat_rr_seconds"], expected.rr / 100),
              "beat or RR inputs differ from source pipeline")
        counts["conditioned_arrays_checked"] += 1
    if waveform["peak_detection_status"] == "completed":
        check(not expected.peak_error and waveform["r_peak_indices"] == expected.peaks.tolist(), "peaks differ from source pipeline")
        check(np.array_equal(np.diff(expected.peaks) / 100 * 1000, waveform["rr_intervals_ms"]), "RR sequence mismatch")
        for field, value in zip(("mean_rr_ms", "sdnn_ms"), expected.hrhrv):
            check(waveform[field] == (float(value) if np.isfinite(value) else None), "RR statistics mismatch")
        if waveform["beat_extraction_status"] == "completed":
            check(waveform["n_beats"] == expected.n_beats, "beat count mismatch")


def _validate(root):
    root = Path(root).resolve()
    summary = json.loads((root / "summary.json").read_text())
    check(summary["completed_stages"] == list(range(1, 9)), "all eight stages must be complete")
    config = json.loads((root / "config.snapshot.json").read_text())["mgb"]
    schemas = {1: scrape_ecg_metadata.SCHEMA, 3: resolve_identity_and_demographics.SCHEMA,
               5: process_waveforms.SCHEMA, 6: determine_eligibility.SCHEMA, 7: assign_splits.SCHEMA}
    report = dict(status="passed", archive_complete=summary["archive_complete"], mode=summary["mode"], hospitals={})
    retained, splits = {}, defaultdict(set)

    check(not (root / ".stage5_arrays").exists(), "temporary arrays were not removed")
    limit = config["validation"]["full_run_source_ecgs_per_hospital"] if summary["mode"] == "full_archive" else None
    check(limit is None or isinstance(limit, int) and limit > 0, "invalid source audit sample size")
    report["source_audit_limit_per_hospital"] = limit
    report["source_audit_selection"] = "all" if limit is None else "lowest_sha256_ecg_key"

    for hospital in c.HOSPITALS:
        for stage, schema in schemas.items():
            check(pq.read_schema(c.path(root, stage, hospital)).equals(schema, check_metadata=False), f"stage {stage} schema mismatch")
        counts = Counter()
        retained[hospital] = set()
        patient_stats = defaultdict(dict)
        label_counts = defaultdict(Counter)
        exported = validate_eligible_export(root / hospital, c.path(root, 6, hospital))
        recorded = summary["stages"]["6"]["hospitals"][hospital]["export"]
        check(exported == recorded, "stage-6 export manifest changed")
        store = ShardStore(root / hospital)
        selected = None if limit is None else set(heapq.nsmallest(limit,
            (row["ecg_key"] for row in c.rows(c.path(root, 1, hospital), ["ecg_key"])),
            key=lambda key: hashlib.sha256(key.encode()).digest()))
        for ecg, identity, labels, waveform, eligibility, final in c.joined_rows(root, hospital, [1, 3, 4, 5, 6, 7], subsets=(7,)):
            counts["inventoried_ecgs"] += 1
            check(ecg["ecg_key"] == json.dumps([hospital, ecg["relative_path"], ecg["ecg_group"]], ensure_ascii=False, separators=(",", ":")), "ECG key encoding mismatch")
            for field in ("hospital", "relative_path", "ecg_group", "mrn"):
                check(ecg[field] == identity[field], "stage 3 changed retained source field")
            if identity["patient_metadata_eligible"]:
                text, source = select_interpretation(ecg["diagnosis_md"], ecg["diagnosis_pc"])
                result = classify(text)
                check(labels["diagnosis_source"] == source, "interpretation source mismatch")
                for label in ("AF", "AFL", "AF_OR_AFL", "SINUS"):
                    check(labels[label] == result[label], "label mismatch")
            else:
                check(labels["label_extraction_status"] == "skipped", "metadata-ineligible label extraction was not skipped")
            before = identity["patient_metadata_eligible"] and labels["AF_OR_AFL"] is not None and waveform["qc_pass"] is True
            check(eligibility["eligible_before_hospital_dedup"] == before, "eligibility conjunction mismatch")
            overlap = hospital == "mgh" and identity["empi"] in retained["bwh"]
            check(eligibility["excluded_bwh_overlap"] == overlap and eligibility["eligible"] == (before and not overlap), "hospital overlap mismatch")
            check(bool(eligibility["exclusion_reasons"]) == (not eligibility["eligible"]), "failed/excluded record lacks reason accounting")
            check((final is not None) == eligibility["eligible"], "final cohort differs from eligibility")
            saved = store.read(ecg["ecg_key"], eligibility["waveform_locations"]) if eligibility["eligible"] else {}
            if selected is None or ecg["ecg_key"] in selected:
                audit_source(ecg, waveform, saved, config, counts)
            if counts["inventoried_ecgs"] % 10000 == 0:
                print(f"audit {hospital}: {counts['inventoried_ecgs']} table rows", flush=True)
            if final is not None:
                combined = {**ecg, **identity, **labels, **waveform, "waveform_locations": eligibility["waveform_locations"]}
                check(all(final[name] == combined[name] for name in final if name != "split"), "final cohort changed upstream values")
                check(waveform["qc_pass"] and set(saved) == set(SHAPES), "retained waveform incomplete")
                for representation in ("trace", "beats", "beat_rr_seconds"):
                    check(saved[representation].dtype == np.float32 and np.isfinite(saved[representation]).all(), "processed array dtype/finiteness mismatch")
                retained[hospital].add(final["empi"])
                splits[final["split"]].add(final["empi"])
                counts["retained_ecgs"] += 1
                cohort = "MGH" if hospital == "mgh" else "BWH-Test" if final["split"] == "test" else "BWH-Dev"
                patient = patient_stats[cohort].setdefault(final["empi"], {"age_sum": 0.0, "n": 0, "sex": final["sex"]})
                check(patient["sex"] == final["sex"], "inconsistent retained sex")
                patient["age_sum"] += final["age_at_ecg_years"]
                patient["n"] += 1
                label_counts[cohort]["recordings_n"] += 1
                for label in ("AF", "AFL", "AF_OR_AFL", "SINUS"):
                    label_counts[cohort][label + "_n"] += final[label] is True
                    label_counts[cohort][label + "_missing_n"] += final[label] is None
        store.close()
        with c.path(root, 8, hospital).open() as handle:
            for stat in csv.DictReader(handle):
                cohort = stat["cohort"]
                patients = patient_stats[cohort]
                n = label_counts[cohort]["recordings_n"]
                check(int(stat["participants_n"]) == len(patients) and int(stat["recordings_n"]) == int(stat["segments_10s_n"]) == n, "cohort counts mismatch")
                ages = [p["age_sum"] / p["n"] for p in patients.values()]
                for field, expected in [("age_mean_years", float(np.mean(ages)) if ages else None),
                                        ("age_std_years", float(np.std(ages, ddof=1)) if len(ages) > 1 else None)]:
                    check(stat[field] == "" if expected is None else np.isclose(float(stat[field]), expected, rtol=1e-12), "patient-weighted age mismatch")
                female = sum(p["sex"] == "female" for p in patients.values())
                check(int(stat["female_n"]) == female, "patient-weighted sex mismatch")
                check(stat["female_pct"] == "" if not patients else np.isclose(float(stat["female_pct"]), 100 * female / len(patients)), "female percentage mismatch")
                for label in ("AF", "AFL", "AF_OR_AFL", "SINUS"):
                    check(int(stat[label + "_n"]) == label_counts[cohort][label + "_n"], "label counts mismatch")
                    check(stat[label + "_pct"] == "" if not n else np.isclose(float(stat[label + "_pct"]), 100 * label_counts[cohort][label + "_n"] / n), "label percentage mismatch")
                    if label != "AF_OR_AFL":
                        check(int(stat[label + "_missing_n"]) == label_counts[cohort][label + "_missing_n"], "missing label counts mismatch")
        report["hospitals"][hospital] = dict(counts, retained_patients=len(retained[hospital]), referenced_shards=exported["shards"], exported_rows=exported["rows"],
                                            source_selection_sha256=None if selected is None else hashlib.sha256("\n".join(sorted(selected)).encode()).hexdigest())
        print(f"validated {hospital}: {report['hospitals'][hospital]}", flush=True)
    check(not retained["bwh"] & retained["mgh"], "retained hospital overlap")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        check(not splits[a] & splits[b], "BWH split overlap")
    expected = assign_splits.split_patients(retained["bwh"])
    check(all(expected[p] == split for split in ("train", "validation", "test") for p in splits[split]), "patient split assignment mismatch")
    report.update(retained_hospital_empi_overlap=0, bwh_split_empi_overlap=0,
                  pipeline_version="sha256:" + c.sha256(c.REPO / "python_model/pipeline.py"),
                  artifact_sha256={str(file.relative_to(root)): c.sha256(file) for file in sorted(root.rglob("*"))
                                   if file.suffix in {".parquet", ".csv"}})
    c.write_json(root / "validation.json", report)
    return report


def run(root):
    c.write_json(Path(root) / "validation.json", {"status": "running"})
    try:
        return _validate(root)
    except Exception as exc:
        c.write_json(Path(root) / "validation.json", {"status": "failed", "error": str(exc)})
        raise


if __name__ == "__main__":
    args = c.cli(__doc__)
    run(args.root)
