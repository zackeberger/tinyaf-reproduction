"""Stage 8: manuscript statistics, with equal patient weight for age and sex."""
from . import common as c
from collections import Counter
import csv
import math
import numpy as np


def statistics(records, cohort):
    patients, counts = {}, Counter()
    for row in records:
        if row["AF_OR_AFL"] is None:
            raise ValueError("final cohort has unknown AF_OR_AFL")
        if row["sex"] not in {"male", "female"} or not math.isfinite(row["age_at_ecg_years"]):
            raise ValueError("final cohort has unavailable demographics")
        empi = row["empi"]
        entry = patients.setdefault(empi, [0.0, 0, row["sex"]])
        if entry[2] != row["sex"]:
            raise ValueError("participant has inconsistent sex")
        entry[0] += row["age_at_ecg_years"]
        entry[1] += 1
        counts["recordings"] += 1
        for label in ("AF", "AFL", "AF_OR_AFL", "SINUS"):
            counts[label] += row[label] is True
            counts[label + "_missing"] += row[label] is None
    ages = np.array([total / n for total, n, _ in patients.values()], dtype=np.float64)
    female = sum(sex == "female" for _, _, sex in patients.values())
    total = counts["recordings"]
    result = dict(cohort=cohort, participants_n=len(patients), recordings_n=total, segments_10s_n=total,
                  age_mean_years=float(ages.mean()) if len(ages) else None,
                  age_std_years=float(ages.std(ddof=1)) if len(ages) > 1 else None,
                  female_n=female, female_pct=100 * female / len(patients) if patients else None)
    for label in ("AF", "AFL", "AF_OR_AFL", "SINUS"):
        result[label + "_n"] = counts[label]
        result[label + "_pct"] = 100 * counts[label] / total if total else None
        if label != "AF_OR_AFL":
            result[label + "_missing_n"] = counts[label + "_missing"]
    return result


def run(root, config_path="config.json"):
    with c.stage_run(root, config_path, 8, [7]) as (_, info):
        info["hospitals"] = {}
        for hospital in c.HOSPITALS:
            groups = {"BWH-Dev": {"train", "validation"}, "BWH-Test": {"test"}} if hospital == "bwh" else {"MGH": {"external_test"}}
            output = []
            for cohort, splits in groups.items():
                columns = ["empi", "split", "sex", "age_at_ecg_years", "AF", "AFL", "AF_OR_AFL", "SINUS"]
                result = statistics((row for row in c.rows(c.path(root, 7, hospital), columns) if row["split"] in splits), cohort)
                output.append(result)
                print(result, flush=True)
            with c.path(root, 8, hospital).open("x", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(output[0]))
                writer.writeheader()
                writer.writerows(output)
            info["hospitals"][hospital] = output


if __name__ == "__main__":
    args = c.cli(__doc__)
    run(args.root, args.config)
