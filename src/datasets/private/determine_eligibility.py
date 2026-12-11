"""Stage 6: finalize eligibility and publish dense, aligned model-input shards."""
from . import common as c
from .waveform_shards import ShardWriter, ScratchIndex, validate_eligible_export
from collections import Counter
from pathlib import Path
import shutil
import pyarrow as pa

SCHEMA = pa.schema([("ecg_key", pa.string()), ("empi", pa.string()),
    *((name, pa.bool_()) for name in ("patient_metadata_eligible", "label_eligible", "waveform_eligible",
                                    "eligible_before_hospital_dedup", "excluded_bwh_overlap", "eligible")),
    ("exclusion_reasons", pa.list_(pa.string())), ("waveform_locations", c.LOCATION_TYPE)])


def eligibility_row(identity, labels, waveform, hospital, retained_bwh):
    metadata_ok = identity["patient_metadata_eligible"] is True
    label_ok = labels["AF_OR_AFL"] is not None
    waveform_ok = waveform["qc_pass"] is True
    before = metadata_ok and label_ok and waveform_ok
    overlap = hospital == "mgh" and identity["empi"] in retained_bwh
    reasons = list(identity["exclusion_reasons"])
    if not label_ok and labels["label_extraction_status"] != "skipped":
        reasons.append("label_" + labels["label_extraction_status"])
    reasons.extend(waveform["qc_reasons"])
    if metadata_ok and label_ok and waveform["qc_pass"] is None:
        reasons.append("waveform_not_evaluated")
    if overlap:
        reasons.append("bwh_patient_overlap")
    if before and identity["empi"] is None:
        raise ValueError("eligible ECG has no EMPI")
    return dict(ecg_key=identity["ecg_key"], empi=identity["empi"], patient_metadata_eligible=metadata_ok,
                label_eligible=label_ok, waveform_eligible=waveform_ok, eligible_before_hospital_dedup=before,
                excluded_bwh_overlap=overlap, eligible=before and not overlap,
                exclusion_reasons=sorted(set(reasons)), waveform_locations=[])


def run(root, config_path="config.json"):
    with c.stage_run(root, config_path, 6, [1, 3, 4, 5]) as (config, info):
        bwh_patients = set()
        info["hospitals"] = {}
        for hospital in c.HOSPITALS:
            counts, reasons, patients = Counter(), Counter(), set()
            settings = config["waveforms"]
            writer = ShardWriter(Path(root) / hospital, settings["shard_rows"], settings["shard_buffer_bytes"])
            def records():
                columns = {1: ["ecg_key"], 3: ["ecg_key", "empi", "patient_metadata_eligible", "exclusion_reasons"],
                           4: ["ecg_key", "AF_OR_AFL", "label_extraction_status"],
                           5: ["ecg_key", "qc_pass", "qc_reasons"]}
                with ScratchIndex(Path(root) / ".stage5_arrays" / hospital) as cache:
                    for _, identity, labels, waveform in c.joined_rows(root, hospital, [1, 3, 4, 5], columns):
                        row = eligibility_row(identity, labels, waveform, hospital, bwh_patients)
                        counts["eligible" if row["eligible"] else "excluded"] += 1
                        counts["eligible_before_hospital_dedup"] += row["eligible_before_hospital_dedup"]
                        counts["excluded_bwh_overlap"] += row["excluded_bwh_overlap"]
                        reasons.update(row["exclusion_reasons"])
                        if row["eligible"]:
                            patients.add(row["empi"])
                            row["waveform_locations"] = writer.add(row["ecg_key"], cache.read(row["ecg_key"]))
                        if sum(counts[k] for k in ("eligible", "excluded")) % 10000 == 0:
                            print(f"stage 6 {hospital}: {dict(counts)}", flush=True)
                        yield row
                writer.close()
            count = c.write_rows(c.path(root, 6, hospital), SCHEMA, records())
            if hospital == "bwh":
                bwh_patients = patients
            elif patients & bwh_patients:
                raise ValueError("retained hospital EMPI overlap")
            info["hospitals"][hospital] = dict(rows=count, counts=dict(counts), patients=len(patients), exclusions=dict(reasons),
                                              export=validate_eligible_export(Path(root) / hospital, c.path(root, 6, hospital)))
        info["retained_hospital_empi_overlap"] = 0
        # Both tables and all permanent indexes/arrays are verified before cleanup.
        shutil.rmtree(Path(root) / ".stage5_arrays")
        info["temporary_arrays_removed"] = True


if __name__ == "__main__":
    args = c.cli(__doc__)
    run(args.root, args.config)
