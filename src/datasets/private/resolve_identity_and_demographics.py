"""Stage 3: resolve patient identity and demographics with global conflict exclusions."""
from . import common as c
from collections import defaultdict, Counter
import pyarrow as pa

SCHEMA = pa.schema([
    *((name, pa.string()) for name in ("ecg_key", "hospital", "relative_path", "ecg_group", "mrn", "empi", "empi_source")),
    ("dob", pa.date32()), ("dob_source", pa.string()), ("sex", pa.string()), ("sex_source", pa.string()),
    *((name, pa.string()) for name in ("empi_status", "dob_status", "sex_status")),
    ("conflict_flags", pa.list_(pa.string())), ("age_at_ecg_years", pa.float64()),
    ("chronology_valid", pa.bool_()), ("patient_metadata_eligible", pa.bool_()),
    ("exclusion_reasons", pa.list_(pa.string())),
])
ECG_COLUMNS = ["ecg_key", "hospital", "relative_path", "ecg_group", "mrn", "mrn_status",
               "dob_ecg", "dob_ecg_status", "sex_ecg", "sex_ecg_status",
               "ecg_datetime_local", "ecg_datetime_status", "metadata_read_errors"]


class Resolver:
    def __init__(self, metadata_factory, ecg_factory, priorities):
        self.priorities = priorities
        self.identities = defaultdict(lambda: defaultdict(set))
        self.identity_statuses = defaultdict(set)
        for row in metadata_factory():
            key = row["hospital"], row["mrn"]
            if row["mrn_source"] not in priorities[row["hospital"]]["empi"]:
                continue
            self.identity_statuses[key].add(row["empi_status"])
            if row["empi"] is not None:
                self.identities[key][row["mrn_source"]].add(row["empi"])
        self.bad_identity_empis = set()
        self.conflicted_mrns = set()
        for key, sources in self.identities.items():
            candidates = set().union(*sources.values())
            if len(candidates) > 1:
                self.bad_identity_empis.update(candidates)
                self.conflicted_mrns.add(key)

        self.values = defaultdict(set)
        self.statuses = defaultdict(set)
        self.local_values = defaultdict(set)
        self.local_statuses = defaultdict(set)
        for row in metadata_factory():
            h, mrn, empi = row["hospital"], row["mrn"], row["empi"]
            resolved, _, _ = self.identity(h, mrn)
            for field in ("dob", "sex"):
                # An allowed source can establish identity while another source
                # supplies demographics for the same MRN without its own EMPI.
                if resolved is None:
                    local_key = h, mrn, field, row["mrn_source"]
                    self.local_statuses[local_key].add(row[field + "_status"])
                    if row[field] is not None:
                        self.local_values[local_key].add(row[field])
                    continue
                key = h, resolved, field, row["mrn_source"]
                self.statuses[key].add(row[field + "_status"])
                if row[field] is not None:
                    self.values[key].add(row[field])
        for row in ecg_factory():
            if row["mrn_status"] != "matched":
                continue
            empi, _, _ = self.identity(row["hospital"], row["mrn"])
            if empi is None:
                continue
            for field in ("dob", "sex"):
                key = row["hospital"], empi, field, "ecg"
                self.statuses[key].add(row[field + "_ecg_status"])
                if row[field + "_ecg"] is not None:
                    self.values[key].add(row[field + "_ecg"])
        self.bad_demographic_empis = set()
        for hospital, empi in {(h, e) for h, e, _, _ in self.values}:
            for field in ("dob", "sex"):
                if self.demographic(hospital, empi, field)[2] == "conflict":
                    self.bad_demographic_empis.add(empi)

    def identity(self, hospital, mrn):
        key = hospital, mrn
        sources = self.identities.get(key, {})
        candidates = set().union(*sources.values()) if sources else set()
        if len(candidates) > 1 or candidates & self.bad_identity_empis:
            return None, None, "conflict"
        if candidates:
            source = next(s for s in self.priorities[hospital]["empi"] if sources.get(s))
            return next(iter(candidates)), source, "selected"
        status = "invalid" if "invalid" in self.identity_statuses.get(key, set()) else "missing"
        return None, None, status

    def demographic(self, hospital, empi, field, ecg=None):
        priorities = self.priorities[hospital][field]
        values_by_source, statuses_by_source = {}, {}
        for source in priorities:
            if empi is not None:
                key = hospital, empi, field, source
                values_by_source[source] = self.values.get(key, set())
                statuses_by_source[source] = self.statuses.get(key, set())
            elif ecg is not None and source == "ecg":
                value = ecg[field + "_ecg"]
                values_by_source[source] = {value} if value is not None else set()
                statuses_by_source[source] = {ecg[field + "_ecg_status"]}
            elif ecg is not None and ecg["mrn_status"] == "matched":
                key = hospital, ecg["mrn"], field, source
                values_by_source[source] = self.local_values.get(key, set())
                statuses_by_source[source] = self.local_statuses.get(key, set())
            else:
                values_by_source[source], statuses_by_source[source] = set(), set()
        invalid = False
        for index, source in enumerate(priorities):
            values = values_by_source[source]
            invalid |= bool(statuses_by_source[source] & {"invalid", "parsing_failure", "unrecognized"})
            if len(values) > 1:
                return None, source, "conflict", [f"selected_{field}_conflict:{source}"]
            if values:
                value = next(iter(values))
                flags = []
                for lower in priorities[index + 1:]:
                    if any(other != value for other in values_by_source[lower]):
                        flags.append(f"lower_priority_{field}_disagreement:{lower}")
                return value, source, "selected", flags
        return None, None, "invalid" if invalid else "missing", []

    def resolve(self, ecg):
        row = {name: ecg[name] for name in ("ecg_key", "hospital", "relative_path", "ecg_group", "mrn")}
        flags, reasons = [], []
        if ecg["mrn_status"] != "matched":
            reasons.append("mrn_" + ecg["mrn_status"])
            empi, source, status = None, None, "missing"
        else:
            empi, source, status = self.identity(ecg["hospital"], ecg["mrn"])
        row.update(empi=empi, empi_source=source, empi_status=status)
        if status != "selected":
            reasons.append("empi_" + status)
            if status == "conflict":
                flags.append("identity_conflict" if (ecg["hospital"], ecg["mrn"]) in self.conflicted_mrns else "identity_conflict_elsewhere")
        for field in ("dob", "sex"):
            value, source, status, field_flags = self.demographic(ecg["hospital"], empi, field, ecg)
            row.update({field: value, field + "_source": source, field + "_status": status})
            flags.extend(field_flags)
            if status != "selected":
                reasons.append(field + "_" + status)
        if empi in self.bad_demographic_empis:
            reasons.append("patient_demographic_conflict")
            flags.append("selected_demographic_conflict_patient")
        moment = ecg["ecg_datetime_local"]
        if ecg["ecg_datetime_status"] != "parsed":
            reasons.append("ecg_datetime_" + ecg["ecg_datetime_status"])
        chronology = None if moment is None or row["dob"] is None else row["dob"] <= moment.date()
        if chronology is False:
            reasons.append("dob_after_ecg")
        # Read failures remain visible even when a permitted demographic fallback
        # satisfies the five checks; they alone do not invent an extra criterion.
        for error in ecg["metadata_read_errors"]:
            flags.append("metadata_read_failure:" + error)
        if reasons and ecg["metadata_read_errors"]:
            reasons.append("metadata_read_failed")
        row.update(conflict_flags=sorted(set(flags)), chronology_valid=chronology,
                   age_at_ecg_years=None if chronology is None else (moment.date() - row["dob"]).days / 365.25,
                   patient_metadata_eligible=not reasons, exclusion_reasons=sorted(set(reasons)))
        return row


def run(root, config_path="config.json"):
    with c.stage_run(root, config_path, 3, [1, 2]) as (config, info):
        def all_ecgs():
            for hospital in c.HOSPITALS:
                yield from c.rows(c.path(root, 1, hospital), ECG_COLUMNS)
        resolver = Resolver(lambda: c.rows(c.path(root, 2)), all_ecgs, config["source_priority"])
        info.update(identity_conflict_empis=len(resolver.bad_identity_empis),
                    selected_demographic_conflict_empis=len(resolver.bad_demographic_empis), hospitals={})
        for hospital in c.HOSPITALS:
            stats, reasons, flags, patients = Counter(), Counter(), Counter(), set()
            def records():
                for ecg in c.rows(c.path(root, 1, hospital), ECG_COLUMNS):
                    row = resolver.resolve(ecg)
                    stats["eligible" if row["patient_metadata_eligible"] else "excluded"] += 1
                    for field in ("empi", "dob", "sex"):
                        stats[f"{field}_source:{row[field + '_source']}"] += 1
                    if row["empi"]:
                        patients.add(row["empi"])
                    reasons.update(row["exclusion_reasons"])
                    flags.update(row["conflict_flags"])
                    yield row
            count = c.write_rows(c.path(root, 3, hospital), SCHEMA, records())
            info["hospitals"][hospital] = dict(rows=count, counts=dict(stats), patients=len(patients),
                                               exclusions=dict(reasons), conflict_flags=dict(flags))


if __name__ == "__main__":
    args = c.cli(__doc__)
    run(args.root, args.config)
