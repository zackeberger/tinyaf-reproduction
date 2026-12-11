"""Run all eight stages on compressed synthetic archives, including overlap/QC."""
from src.datasets.private import common as c
from src.datasets.private import scrape_ecg_metadata, load_patient_metadata, resolve_identity_and_demographics
from src.datasets.private import extract_labels, process_waveforms, determine_eligibility, assign_splits, report_cohort_statistics, validate_rebuild
from pathlib import Path
from src.datasets.private.waveform_shards import ShardStore
from src.datasets.private import run_rebuild
import csv
import json

import h5py
import hdf5plugin
import numpy as np


def test_eight_stage_pipeline_compressed_sources_and_retained_overlap(tmp_path):
    config = json.loads((c.REPO / "config.json").read_text())
    settings = config["mgb"]
    settings["output_root"] = str(tmp_path / "unused-production")
    settings["waveforms"].update(workers=1, max_in_flight=2, shard_rows=2, shard_buffer_bytes=100000)
    settings["stage1"].update(workers=2, max_in_flight=4)
    mapping = []
    demographics = []
    samples = np.arange(2500) / 250
    trace = sum(np.exp(-((samples - t) / .025) ** 2) for t in np.arange(.5, 10, 1))
    native = (trace * 1000).astype(np.int16)
    for hospital, n in [("bwh", 2), ("mgh", 3)]:
        source = tmp_path / hospital
        source.mkdir()
        settings["sources"][hospital]["root"] = str(source)
        for mrn in range(1, n + 1):
            filename = str(mrn + (100000000 if hospital == "bwh" else 0)) + ".hd5"
            with h5py.File(source / filename, "w") as handle:
                group = handle.create_group("ecg/2020-01-01T12:00:00")
                for name, value in dict(patientid=str(mrn), patientid_clean=f"{mrn:05}", dateofbirth="01-01-1950",
                                        gender="Male", diagnosis_md="Normal sinus rhythm", diagnosis_pc="",
                                        voltageunits="MICROVOLTS", waveform_samplebase="250", waveform_sampleexponent="0").items():
                    group[name] = value
                group.create_dataset("I", data=np.zeros_like(native) if hospital == "bwh" and mrn == 2 else native, **hdf5plugin.Zstd())
            mapping.append(dict(PatientID=f"{hospital}{mrn}", EMPI=str(100 + mrn), hospital=hospital.upper(), MRN=str(mrn)))
            demographics.append(dict(PatientID=f"{hospital}{mrn}", DOB="1950-01-01", sex="Male"))
    for filename, records in [("map.csv", mapping), ("dem.csv", demographics)]:
        with (tmp_path / filename).open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    rpdr = tmp_path / "rpdr"
    rpdr.mkdir()
    (rpdr / "empty_Mrn.txt").write_text("MGH_MRN|Enterprise_Master_Patient_Index|IncomingId|IncomingSite\n")
    (rpdr / "empty_Dem.txt").write_text("EMPI|Date_of_Birth|Gender_Legal_Sex\n")
    settings["patient_metadata"].update(edw_mrn_map=str(tmp_path / "map.csv"), edw_demographics=str(tmp_path / "dem.csv"),
                                       mgh_rpdr_root=str(rpdr), csv_chunk_rows=2)
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    root = tmp_path / "pilot"
    scrape_ecg_metadata.run(config_file, root, limit=100)
    for module in (load_patient_metadata, resolve_identity_and_demographics, extract_labels, process_waveforms,
                   determine_eligibility, assign_splits, report_cohort_statistics):
        module.run(root, config_file)
        if module is process_waveforms:
            assert (root / ".stage5_arrays").exists()
            assert not (root / "bwh" / "waveforms").exists()
            assert not (root / "mgh" / "waveforms").exists()
    report = validate_rebuild.run(root)
    assert report["status"] == "passed"
    assert report["hospitals"]["bwh"]["retained_ecgs"] == 1
    assert report["hospitals"]["mgh"]["retained_ecgs"] == 2
    bwh = list(c.rows(c.path(root, 7, "bwh")))
    mgh = list(c.rows(c.path(root, 7, "mgh")))
    assert bwh[0]["empi"] == "101" and bwh[0]["split"] == "test"
    assert {row["empi"] for row in mgh} == {"102", "103"}
    assert all(row["AF_OR_AFL"] is False for row in bwh + mgh)
    assert (root / "errors.jsonl").read_text() == ""
    summary = json.loads((root / "summary.json").read_text())
    assert summary["completed_stages"] == list(range(1, 9))
    assert summary["patient_counts"] == {"bwh": 1, "mgh": 2}
    assert not summary["archive_complete"]
    assert not (tmp_path / "unused-production").exists()

    assert not (root / ".stage5_arrays").exists()
    assert not list(root.rglob("*native_waveform*"))
    for hospital, final in [("bwh", bwh), ("mgh", mgh)]:
        with ShardStore(root / hospital, verify_checksums=True) as store:
            assert store.validate() == len(final)
            actual = set()
            for shard in store.manifest["shards"]:
                actual.update(store._open(shard)[0])
            assert actual == {row["ecg_key"] for row in final}
            for row in final:
                arrays = store.read(row["ecg_key"], row["waveform_locations"])
                assert set(arrays) == {"trace", "beats", "beat_rr_seconds"}
        assert "waveform_locations" not in next(c.rows(c.path(root, 5, hospital)))
        assert all(row["eligible"] or not row["waveform_locations"] for row in c.rows(c.path(root, 6, hospital)))
    settings["output_root"] = str(root)
    config_file.write_text(json.dumps(config))
    run_rebuild.run(config_file, tmp_path / "run-log", tmp_path / "report.md", resume=True)
    run_status = json.loads((tmp_path / "run-log" / "run_status.json").read_text())
    assert run_status["status"] == "completed_with_recorded_issues"  # Bounded pilot, not a complete archive.
    assert run_status["steps"][-1]["status"] == "completed"
    assert "Final audit status: **passed**" in (tmp_path / "report.md").read_text()
