"""Synthetic source ingestion and patient-wide resolution contract checks."""
from datetime import date, datetime
import json

import pytest

from src.datasets.private import common as c
from src.datasets.private.load_patient_metadata import candidate, load_candidates, parse_dob, rpdr_aliases
from src.datasets.private.resolve_identity_and_demographics import Resolver

PRIORITIES = json.loads((c.REPO / "config.json").read_text())["mgb"]["source_priority"]


def ecg(key="one", hospital="bwh", mrn="1", **changes):
    row = dict(ecg_key=key, hospital=hospital, relative_path=(mrn or "unknown") + ".hd5", ecg_group="/ecg/2020-01-01T00:00:00",
               mrn=mrn, mrn_status="matched", dob_ecg=date(1950, 1, 1), dob_ecg_status="parsed",
               sex_ecg="male", sex_ecg_status="recognized", ecg_datetime_local=datetime(2020, 1, 1),
               ecg_datetime_status="parsed", metadata_read_errors=[])
    row.update(changes)
    return row


def meta(h="bwh", mrn="1", empi="10", source="edw", dob="1950-01-01", sex="Male"):
    return candidate(h, mrn, source, "MRN" if source == "edw" else "MGH_MRN", empi, dob, sex)


def resolve(metadata, ecgs):
    resolver = Resolver(lambda: iter(metadata), lambda: iter(ecgs), PRIORITIES)
    return [resolver.resolve(row) for row in ecgs]


@pytest.mark.parametrize("raw,source,expected,status", [
    (" 2000-02-29 ", "edw", date(2000, 2, 29), "parsed"),
    ("2000-2-29", "edw", None, "parsing_failure"),
    ("2000-02-30", "edw", None, "parsing_failure"),
    ("02/29/2000", "mgh_rpdr", date(2000, 2, 29), "parsed"),
    ("02-29-2000", "mgh_rpdr", None, "parsing_failure"),
    ("2/29/2000", "mgh_rpdr", None, "parsing_failure"),
    ("", "mgh_rpdr", None, "missing"),
])
def test_source_dates(raw, source, expected, status):
    assert parse_dob(raw, source) == (expected, status)


@pytest.mark.parametrize("main,incoming,site,expected", [
    ("0001", "1", "MGH", [("MGH_MRN", "0001")]),
    ("1", "2", "MGH", [("MGH_MRN", "1"), ("IncomingId", "2")]),
    ("bad", "2", "MGH", [("MGH_MRN", "bad"), ("IncomingId", "2")]),
    ("", "2", "EMP", [("MGH_MRN", "")]),
    ("1", "2.0", "MGH", [("MGH_MRN", "1")]),
])
def test_institution_checked_aliases(main, incoming, site, expected):
    assert list(rpdr_aliases(dict(MGH_MRN=main, IncomingId=incoming, IncomingSite=site))) == expected


def test_ingestion_preserves_candidates_and_missing_demographics(tmp_path):
    mapping = tmp_path / "map.csv"
    mapping.write_text("PatientID,EMPI,hospital,MRN\na,0010,BWH,0001\nb,11,MGH,2\nc,12,MGH,2\nd,99,BWH,9\n")
    dem = tmp_path / "dem.csv"
    dem.write_text("PatientID,DOB,sex\na,1950-01-01,Male\na,1951-01-01,Unknown\n")
    (tmp_path / "x_Mrn.txt").write_text("MGH_MRN|Enterprise_Master_Patient_Index|IncomingId|IncomingSite\n2|11|3|MGH\n|999|2|EMP\n")
    (tmp_path / "x_Dem.txt").write_text("EMPI|Date_of_Birth|Gender_Legal_Sex\n0011|01/02/1952|Female-F\n11|01/02/1953|X\n")
    config = dict(edw_mrn_map=str(mapping), edw_demographics=str(dem), mgh_rpdr_root=str(tmp_path), csv_chunk_rows=2)
    info = {}
    output = list(load_candidates({"bwh": {"1"}, "mgh": {"2", "3"}}, config, info))
    assert len(output) == 8
    assert {r["empi"] for r in output} == {"10", "11", "12"}
    assert len([r for r in output if r["mrn_source"] == "edw" and r["dob"] is None]) == 2
    assert any(r["mrn_raw"] == "0001" and r["empi_raw"] == "0010" for r in output)
    assert len([r for r in output if r["mrn_source_field"] == "IncomingId"]) == 2
    assert len(info["source_files"]) == 4
    assert all(len(r["sha256"]) == 64 for r in info["source_files"])


def test_independent_priorities_and_unknown_fallback():
    metadata = [meta("mgh", "1", "10", dob="1960-01-01", sex="Female"),
                meta("mgh", "1", "10", "mgh_rpdr", "01/01/1950", "X")]
    row, = resolve(metadata, [ecg(hospital="mgh")])
    assert row["empi_source"] == "edw"
    assert row["dob_source"] == "mgh_rpdr" and row["dob"] == date(1950, 1, 1)
    assert row["sex_source"] == "edw" and row["sex"] == "female"
    assert row["patient_metadata_eligible"]
    assert "lower_priority_dob_disagreement:edw" in row["conflict_flags"]


def test_identity_conflicts_propagate_across_mrns_and_hospitals():
    metadata = [meta(empi="10"), meta(empi="20"), meta(mrn="2", empi="10"), meta("mgh", "3", "20")]
    output = resolve(metadata, [ecg(), ecg("two", mrn="2"), ecg("three", "mgh", "3")])
    assert all(r["empi"] is None and r["empi_status"] == "conflict" for r in output)
    assert all(not r["patient_metadata_eligible"] for r in output)


def test_cross_source_identity_disagreement_cannot_use_priority():
    metadata = [meta("mgh", "1", "10"), meta("mgh", "1", "20", "mgh_rpdr", "01/01/1950")]
    row, = resolve(metadata, [ecg(hospital="mgh")])
    assert row["empi"] is None and row["empi_status"] == "conflict"


def test_selected_demographic_conflict_propagates_but_not_identity_null():
    metadata = [meta(dob="1950-01-01"), meta(dob="1951-01-01"), meta("mgh", "2", "10")]
    a, b = resolve(metadata, [ecg(), ecg("two", "mgh", "2")])
    assert a["dob"] is None and a["dob_status"] == "conflict"
    assert b["dob"] == date(1950, 1, 1)
    assert a["empi"] == b["empi"] == "10"
    assert all("patient_demographic_conflict" in r["exclusion_reasons"] for r in (a, b))


def test_lower_priority_internal_conflicts_do_not_exclude():
    metadata = [meta("mgh", "1", "10", "mgh_rpdr", "01/01/1950"),
                meta("mgh", "1", "10", dob="1960-01-01"), meta("mgh", "1", "10", dob="1970-01-01")]
    row, = resolve(metadata, [ecg(hospital="mgh")])
    assert row["patient_metadata_eligible"]
    assert row["dob"] == date(1950, 1, 1)
    assert "lower_priority_dob_disagreement:edw" in row["conflict_flags"]


def test_ecg_fill_is_patient_and_hospital_scoped():
    metadata = [meta(dob=None, sex=None), meta(mrn="2", dob=None, sex=None), meta("mgh", "3", "10", dob=None, sex=None)]
    a, b, other = resolve(metadata, [ecg(), ecg("two", mrn="2", dob_ecg=None, sex_ecg=None),
                                    ecg("other", "mgh", "3", dob_ecg=None, sex_ecg=None)])
    assert a["patient_metadata_eligible"] and b["patient_metadata_eligible"]
    assert b["dob_source"] == "ecg" and b["sex_source"] == "ecg"
    assert not other["patient_metadata_eligible"]


def test_bad_mrn_is_local_and_cannot_contaminate_demographics():
    good, bad = resolve([meta(dob=None)], [ecg(), ecg("bad", mrn=None, mrn_status="unresolved", dob_ecg=date(1999, 1, 1))])
    assert good["patient_metadata_eligible"]
    assert bad["empi"] is None and "mrn_unresolved" in bad["exclusion_reasons"]


def test_chronology_is_ecg_local_without_age_cutoffs():
    metadata = [meta(dob="1900-01-01")]
    rows = resolve(metadata, [ecg(), ecg("old", ecg_datetime_local=datetime(1899, 1, 1)),
                              ecg("invalid", ecg_datetime_local=None, ecg_datetime_status="parsing_failure")])
    assert rows[0]["patient_metadata_eligible"]
    assert rows[0]["age_at_ecg_years"] == (date(2020, 1, 1) - date(1900, 1, 1)).days / 365.25
    assert rows[1]["chronology_valid"] is False
    assert "dob_after_ecg" in rows[1]["exclusion_reasons"]
    assert rows[2]["chronology_valid"] is None


def test_missing_edw_identity_uses_rpdr_and_metadata_read_does_not_block_filling():
    metadata = [meta("mgh", empi=None), meta("mgh", source="mgh_rpdr", dob="01/01/1950")]
    row, = resolve(metadata, [ecg(hospital="mgh", dob_ecg=None, metadata_read_errors=["dateofbirth:read_failed"])])
    assert row["empi_source"] == "mgh_rpdr"
    assert row["patient_metadata_eligible"]


def test_demographics_can_come_from_source_without_its_own_empi():
    metadata = [meta("mgh", empi=None, dob="1960-01-01", sex="Female"),
                meta("mgh", source="mgh_rpdr", dob=None, sex="Unknown")]
    row, = resolve(metadata, [ecg(hospital="mgh")])
    assert row["empi_source"] == "mgh_rpdr" and row["patient_metadata_eligible"]
    assert row["dob"] == date(1960, 1, 1) and row["dob_source"] == "edw"
    assert row["sex"] == "female" and row["sex_source"] == "edw"


def test_unavailable_identity_preserves_local_demographics_without_patient_filling():
    missing, absent, bad_mrn = resolve([], [ecg(), ecg("absent", dob_ecg=None, sex_ecg=None),
                                          ecg("bad", mrn=None, mrn_status="unresolved")])
    assert missing["exclusion_reasons"] == ["empi_missing"]
    assert missing["dob_source"] == "ecg" and missing["sex"] == "male"
    assert absent["dob"] is None and absent["sex"] is None
    assert bad_mrn["dob_source"] == "ecg" and bad_mrn["empi"] is None
