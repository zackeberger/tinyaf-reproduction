"""Durable sequential rebuild driver with stage logs and an automatically updated report."""
from . import common as c
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse
import json
import os
import subprocess
import sys
import time

MODULES = ["scrape_ecg_metadata", "load_patient_metadata", "resolve_identity_and_demographics",
           "extract_labels", "process_waveforms", "determine_eligibility", "assign_splits",
           "report_cohort_statistics", "validate_rebuild"]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_report(root, run_dir, report_file, state):
    summary = read_json(root / "summary.json")
    validation = read_json(root / "validation.json")
    lines = ["# MGB rebuild report", "", f"Status: **{state['status']}**.", "",
             f"Updated (UTC): {state['updated_at_utc']}", "",
             f"Production artifacts: `{root}`", f"Execution logs and frozen code: `{run_dir}`", "",
             "Permanent shards contain only eligible trace/beat/RR inputs and one shared",
             "ECG-key index. Native arrays are not saved. Stage 6 verifies exports before",
             "removing stage-5 scratch data. No model training is part of this run.", "",
             "## Execution", "", "| Step | Status | Elapsed seconds |", "|---|---|---:|"]
    for step in state["steps"]:
        lines.append(f"| {step['module']} | {step['status']} | {step.get('elapsed_seconds', 0):.1f} |")
    lines.extend(["", "## Cohort accounting", "",
                  "| Measure | BWH | MGH |", "|---|---:|---:|"])
    metrics = {}
    for hospital in c.HOSPITALS:
        inventory = summary.get("hospitals", {}).get(hospital, {})
        stages = summary.get("stages", {})
        stage3 = stages.get("3", {}).get("hospitals", {}).get(hospital, {})
        stage5 = stages.get("5", {}).get("hospitals", {}).get(hospital, {})
        stage6 = stages.get("6", {}).get("hospitals", {}).get(hospital, {})
        metrics[hospital] = {
            "Inventoried files": inventory.get("files_attempted"), "Inventoried ECGs": inventory.get("ecg_rows"),
            "Unreadable/unenumerated files": inventory.get("files_failed"),
            "Unresolved MRNs": inventory.get("statuses", {}).get("mrn_status", {}).get("unresolved", 0) if inventory else None,
            "Conflicting MRNs": inventory.get("statuses", {}).get("mrn_status", {}).get("conflict", 0) if inventory else None,
            "Metadata eligible": stage3.get("counts", {}).get("eligible"),
            "Waveform QC passed": stage5.get("counts", {}).get("passed"),
            "Waveform QC failed": stage5.get("counts", {}).get("failed"),
            "Eligible ECGs before hospital removal": stage6.get("counts", {}).get("eligible_before_hospital_dedup"),
            "Retained ECGs": stage6.get("counts", {}).get("eligible"),
            "Retained EMPIs": stage6.get("patients"),
            "Final shard folders": stage6.get("export", {}).get("shards"),
        }
    for metric in metrics["bwh"]:
        values = [metrics[h][metric] for h in c.HOSPITALS]
        lines.append("| " + metric + " | " + " | ".join("pending" if v is None else f"{v:,}" for v in values) + " |")
    lines.extend(["", "## Validation and exclusions", "",
                  f"Final audit status: **{validation.get('status', 'pending')}**.",
                  f"Archive completeness flag: `{summary.get('archive_complete', 'pending')}`.", "",
                  "The full-run audit checks all table rows, final shard references, key indexes,",
                  "and file checksums. HD5/preprocessing replay uses 1,000 deterministically",
                  "selected ECGs per hospital; actual coverage is recorded in `validation.json`.", ""])
    for hospital in c.HOSPITALS:
        result = summary.get("stages", {}).get("6", {}).get("hospitals", {}).get(hospital, {})
        if result:
            lines.extend([f"{hospital.upper()} exclusion reason counts (reasons may overlap):", "",
                          "```json", json.dumps(result["exclusions"], indent=2), "```", ""])
    if state.get("error_counts") is not None:
        lines.extend(["Recorded processing/read errors by stage and code:", "", "```json",
                      json.dumps(state["error_counts"], indent=2), "```", ""])
    if state.get("error"):
        lines.extend(["The run stopped at a failed stage. Later stages were not launched.",
                      f"Failure: `{state['error']}`. Inspect the corresponding stage log.", ""])
    for hospital in c.HOSPITALS:
        stats = root / hospital / c.NAMES[8]
        if stats.exists():
            lines.extend([f"{hospital.upper()} manuscript statistics: `{stats}`.", ""])
    lines.extend(["Full provenance, source-reference checksums, software versions, and exclusions",
                  "are recorded in `summary.json`; error details are in `errors.jsonl`.", ""])
    report_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_file.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(report_file)


def run(config_path, run_dir, report_file, resume=False):
    config_path, run_dir, report_file = Path(config_path).resolve(), Path(run_dir).resolve(), Path(report_file).resolve()
    root = Path(read_json(config_path)["mgb"]["output_root"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "run_status.json"
    if root.exists() and not resume:
        raise FileExistsError("production destination exists; refusing to overwrite")
    state = dict(status="running", pid=os.getpid(), root=str(root), started_at_utc=now(), steps=[])
    def checkpoint():
        state["updated_at_utc"] = now()
        c.write_json(state_path, state)
        write_report(root, run_dir, report_file, state)
    checkpoint()
    try:
        completed = set(read_json(root / "summary.json").get("completed_stages", [])) if resume else set()
        for number, module in enumerate(MODULES, 1):
            if number in completed:
                state["steps"].append(dict(module=module, status="previously_completed", elapsed_seconds=0))
                continue
            command = [sys.executable, "-u", "-m", "src.datasets.private." + module, "--config", str(config_path)]
            command += ["--full-archive"] if number == 1 else ["--root", str(root)]
            logfile = run_dir / f"{number:02d}_{module}.log"
            started = time.monotonic()
            step = dict(module=module, status="running", log=str(logfile), started_at_utc=now())
            state["steps"].append(step)
            with logfile.open("ab") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=c.REPO)
                step["pid"] = child.pid
                while True:
                    step["elapsed_seconds"] = time.monotonic() - started
                    checkpoint()
                    try:
                        code = child.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            step.update(elapsed_seconds=time.monotonic() - started, finished_at_utc=now(), returncode=code,
                        status="completed" if code == 0 else "failed")
            checkpoint()
            if code:
                raise RuntimeError(f"{module} exited with code {code}")
        validation = read_json(root / "validation.json")
        if validation.get("status") != "passed":
            raise RuntimeError("final validation did not pass")
        state["status"] = "completed"
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        errors = Counter()
        error_file = root / "errors.jsonl"
        if error_file.exists():
            with error_file.open() as handle:
                for line in handle:
                    record = json.loads(line)
                    errors[f"stage{record.get('stage', 1)}:{record.get('code', 'unknown')}"] += 1
        state["error_counts"] = dict(errors)
        if state["status"] == "completed" and (errors or not read_json(root / "summary.json").get("archive_complete")):
            state["status"] = "completed_with_recorded_issues"
        state["finished_at_utc"] = now()
        checkpoint()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.config, args.run_dir, args.report, args.resume)
