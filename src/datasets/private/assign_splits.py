"""Stage 7: assign patient-level splits and assemble the model-facing manifest."""
from . import common as c
from .waveform_shards import ShardStore
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa

SCHEMA = pa.schema([
    *((name, pa.string()) for name in ("ecg_key", "hospital", "relative_path", "ecg_group", "mrn", "empi")),
    ("ecg_datetime_local", pa.timestamp("us")), ("dob", pa.date32()),
    *((name, pa.string()) for name in ("dob_source", "sex", "sex_source", "empi_source")),
    ("age_at_ecg_years", pa.float64()),
    *((name, pa.bool_()) for name in ("AF", "AFL", "AF_OR_AFL", "SINUS")),
    ("diagnosis_source", pa.string()), ("lead", pa.string()), ("native_n_samples", pa.int64()),
    ("native_fs_hz", pa.float64()), ("voltage_scale_to_mv", pa.float64()),
    *((name, pa.int64()) for name in ("window_start_sample", "window_end_sample", "n_r_peaks", "n_beats")),
    ("mean_rr_ms", pa.float64()), ("sdnn_ms", pa.float64()), ("waveform_locations", c.LOCATION_TYPE),
    ("split", pa.string()),
], metadata={b"ecg_timezone": b"America/New_York"})


def split_patients(empis, seed=42):
    patients = sorted(set(empis), key=int)
    np.random.RandomState(seed).shuffle(patients)
    train_end, val_end = 7 * len(patients) // 10, 7 * len(patients) // 10 + len(patients) // 10
    return {empi: "train" if i < train_end else "validation" if i < val_end else "test" for i, empi in enumerate(patients)}


def run(root, config_path="config.json"):
    with c.stage_run(root, config_path, 7, [1, 3, 4, 5, 6]) as (config, info):
        rules = config["splits"]
        if rules != dict(rng="numpy.random.RandomState", seed=42, sort="numeric_empi", train="7*N//10", validation="N//10", test="remainder", mgh="external_test"):
            raise ValueError("split configuration differs from contract")
        assignments = split_patients(row["empi"] for row in c.rows(c.path(root, 6, "bwh"), ["empi", "eligible"]) if row["eligible"])
        info["hospitals"] = {}
        bwh = set(assignments)
        for hospital in c.HOSPITALS:
            counts, patients = Counter(), defaultdict(set)
            def records():
                for ecg, identity, labels, waveform, eligibility in c.joined_rows(root, hospital, [1, 3, 4, 5, 6], {
                    1: ["ecg_key", "hospital", "relative_path", "ecg_group", "ecg_datetime_local"],
                    3: [name for name in SCHEMA.names if name in ("ecg_key", "mrn", "empi", "dob", "dob_source", "sex", "sex_source", "empi_source", "age_at_ecg_years")],
                    4: ["ecg_key", "AF", "AFL", "AF_OR_AFL", "SINUS", "diagnosis_source"],
                    5: ["ecg_key", "lead", "native_n_samples", "native_fs_hz", "voltage_scale_to_mv", "window_start_sample", "window_end_sample", "n_r_peaks", "n_beats", "mean_rr_ms", "sdnn_ms"],
                    6: ["ecg_key", "eligible", "waveform_locations"],
                }):
                    if not eligibility["eligible"]:
                        continue
                    row = {**ecg, **identity, **labels, **waveform}
                    row["waveform_locations"] = eligibility["waveform_locations"]
                    row["split"] = assignments[row["empi"]] if hospital == "bwh" else "external_test"
                    if hospital == "mgh" and row["empi"] in bwh:
                        raise ValueError("retained hospital overlap")
                    store.check_locations(row["ecg_key"], row["waveform_locations"])
                    counts[row["split"]] += 1
                    patients[row["split"]].add(row["empi"])
                    yield row
            with ShardStore(Path(root) / hospital) as store:
                count = c.write_rows(c.path(root, 7, hospital), SCHEMA, records())
            info["hospitals"][hospital] = dict(rows=count, split_recordings=dict(counts), split_patients={k: len(v) for k, v in patients.items()})
        info.update(retained_hospital_empi_overlap=0, bwh_split_empi_overlap=0)


if __name__ == "__main__":
    args = c.cli(__doc__)
    run(args.root, args.config)
