"""Stage 2: retain EDW and MGH RPDR candidates for inventoried MRNs."""
from . import common as c
from .scrape_ecg_metadata import normalize_mrn, normalize_sex
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
import re

import pandas as pd
import pyarrow as pa

SCHEMA = pa.schema([(name, pa.date32() if name == "dob" else pa.string()) for name in (
    "hospital", "mrn_raw", "mrn", "mrn_source", "mrn_source_field", "mrn_status",
    "empi_raw", "empi", "empi_status", "dob_raw", "dob", "dob_status", "dob_source",
    "sex_raw", "sex", "sex_status", "sex_source")])


def parse_identifier(raw):
    value = normalize_mrn(raw)
    return value, "parsed" if value is not None else "missing" if raw is None or not raw.strip() else "invalid"


def parse_dob(raw, source):
    if raw is None or not raw.strip():
        return None, "missing"
    fmt, pattern = ("%Y-%m-%d", r"[0-9]{4}-[0-9]{2}-[0-9]{2}") if source == "edw" else ("%m/%d/%Y", r"[0-9]{2}/[0-9]{2}/[0-9]{4}")
    try:
        if re.fullmatch(pattern, raw.strip()) is None:
            raise ValueError("invalid format")
        return datetime.strptime(raw.strip(), fmt).date(), "parsed"
    except ValueError:
        return None, "parsing_failure"


def candidate(hospital, mrn_raw, source, field, empi_raw, dob_raw=None, sex_raw=None):
    mrn, mrn_status = parse_identifier(mrn_raw)
    empi, empi_status = parse_identifier(empi_raw)
    dob, dob_status = parse_dob(dob_raw, source)
    sex, sex_status = normalize_sex(sex_raw)
    return dict(hospital=hospital, mrn_raw=mrn_raw, mrn=mrn, mrn_source=source,
                mrn_source_field=field, mrn_status=mrn_status, empi_raw=empi_raw, empi=empi,
                empi_status=empi_status, dob_raw=dob_raw, dob=dob, dob_status=dob_status,
                dob_source=source if dob_raw and dob_raw.strip() else None,
                sex_raw=sex_raw, sex=sex, sex_status=sex_status,
                sex_source=source if sex_raw and sex_raw.strip() else None)


def rpdr_aliases(row):
    """IncomingId is an MRN only for MGH, and only adds a distinct usable alias."""
    yield "MGH_MRN", row["MGH_MRN"]
    incoming = normalize_mrn(row["IncomingId"])
    if (row["IncomingSite"].strip().upper() == "MGH" and incoming is not None
            and incoming != normalize_mrn(row["MGH_MRN"])):
        yield "IncomingId", row["IncomingId"]


def chunks(file, columns, config, info):
    file = Path(file)
    info.setdefault("source_files", []).append({"path": str(file), "bytes": file.stat().st_size, "sha256": c.sha256(file)})
    delimiter = "|" if file.suffix == ".txt" else ","
    yield from pd.read_csv(file, sep=delimiter, usecols=columns, dtype=str,
                          keep_default_na=False, na_filter=False, encoding="utf-8-sig",
                          chunksize=config["csv_chunk_rows"], on_bad_lines="error")


def normalized_column(values):
    trimmed = values.str.strip()
    return trimmed.str.lstrip("0").replace("", "0").where(trimmed.str.fullmatch(r"[0-9]+"))


def load_candidates(targets, config, info):
    mappings, demographics = set(), defaultdict(set)
    scanned = Counter()
    for frame in chunks(config["edw_mrn_map"], ["hospital", "MRN", "EMPI", "PatientID"], config, info):
        scanned["edw_mrn_rows"] += len(frame)
        hospital = frame["hospital"].str.strip().str.lower()
        mrns = normalized_column(frame["MRN"])
        mask = ((hospital == "bwh") & mrns.isin(targets["bwh"])) | ((hospital == "mgh") & mrns.isin(targets["mgh"]))
        for row in frame[mask].to_dict("records"):
            mappings.add((row["hospital"].strip().lower(), row["MRN"], row["EMPI"], row["PatientID"].strip()))
    patient_ids = {m[3] for m in mappings if m[3]}
    print(f"stage 2: {len(mappings)} EDW identity candidates selected", flush=True)
    for frame in chunks(config["edw_demographics"], ["PatientID", "DOB", "sex"], config, info):
        scanned["edw_demographic_rows"] += len(frame)
        for row in frame[frame["PatientID"].str.strip().isin(patient_ids)].to_dict("records"):
            demographics[row["PatientID"].strip()].add((row["DOB"], row["sex"]))
    for hospital, mrn, empi, patient_id in sorted(mappings):
        for dob, sex in sorted(demographics.get(patient_id, {(None, None)})):
            yield candidate(hospital, mrn, "edw", "MRN", empi, dob, sex)

    mappings, demographics = set(), defaultdict(set)
    root = Path(config["mgh_rpdr_root"])
    mrn_files, dem_files = sorted(root.rglob("*_Mrn.txt")), sorted(root.rglob("*_Dem.txt"))
    if not mrn_files or not dem_files:
        raise FileNotFoundError("MGH RPDR MRN and demographic pulls are required")
    for file in mrn_files:
        for frame in chunks(file, ["MGH_MRN", "Enterprise_Master_Patient_Index", "IncomingId", "IncomingSite"], config, info):
            scanned["rpdr_mrn_rows"] += len(frame)
            for row in frame.to_dict("records"):
                for field, raw in rpdr_aliases(row):
                    if normalize_mrn(raw) in targets["mgh"]:
                        mappings.add((raw, field, row["Enterprise_Master_Patient_Index"]))
    empis = {normalize_mrn(m[2]) for m in mappings} - {None}
    print(f"stage 2: {len(mappings)} RPDR identity candidates selected", flush=True)
    for file in dem_files:
        for frame in chunks(file, ["EMPI", "Date_of_Birth", "Gender_Legal_Sex"], config, info):
            scanned["rpdr_demographic_rows"] += len(frame)
            normalized = normalized_column(frame["EMPI"])
            for row in frame[normalized.isin(empis)].to_dict("records"):
                demographics[normalize_mrn(row["EMPI"])].add((row["Date_of_Birth"], row["Gender_Legal_Sex"]))
    for raw, field, empi in sorted(mappings):
        for dob, sex in sorted(demographics.get(normalize_mrn(empi), {(None, None)})):
            yield candidate("mgh", raw, "mgh_rpdr", field, empi, dob, sex)
    info["source_rows_scanned"] = dict(scanned)


def run(root, config_path="config.json"):
    with c.stage_run(root, config_path, 2, [1]) as (config, info):
        targets = {h: set() for h in c.HOSPITALS}
        fields = ["mrn", "mrn_from_filename", "mrn_from_patientid", "mrn_from_patientid_clean"]
        for hospital in c.HOSPITALS:
            for row in c.rows(c.path(root, 1, hospital), fields):
                targets[hospital].update(v for v in row.values() if v is not None)
        info["target_mrns"] = {h: len(values) for h, values in targets.items()}
        counts, statuses = Counter(), Counter()
        def records():
            for row in load_candidates(targets, config["patient_metadata"], info):
                counts[f"{row['hospital']}:{row['mrn_source']}"] += 1
                for field in ("mrn_status", "empi_status", "dob_status", "sex_status"):
                    statuses[f"{field}:{row[field]}"] += 1
                yield row
        info["rows"] = c.write_rows(c.path(root, 2), SCHEMA, records())
        info.update(candidate_counts=dict(counts), statuses=dict(statuses))


if __name__ == "__main__":
    args = c.cli(__doc__)
    run(args.root, args.config)
