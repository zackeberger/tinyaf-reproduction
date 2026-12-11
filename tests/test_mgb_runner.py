"""The unattended driver must report failure and never launch downstream stages."""
from src.datasets.private import run_rebuild
import json
import pytest


def test_failure_stops_and_writes_report(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"mgb": {"output_root": str(tmp_path / "production")}}))
    calls = []
    class FailedProcess:
        pid = 123
        def __init__(self, command, **kwargs):
            calls.append(command)
        def wait(self, timeout):
            return 1
    monkeypatch.setattr(run_rebuild.subprocess, "Popen", FailedProcess)
    with pytest.raises(RuntimeError, match="scrape_ecg_metadata"):
        run_rebuild.run(config, tmp_path / "logs", tmp_path / "report.md")
    status = json.loads((tmp_path / "logs" / "run_status.json").read_text())
    assert len(calls) == 1 and "--full-archive" in calls[0]
    assert status["status"] == "failed" and status["steps"][0]["status"] == "failed"
    assert "Later stages were not launched" in (tmp_path / "report.md").read_text()


def test_existing_production_requires_explicit_resume(tmp_path):
    config = tmp_path / "config.json"
    output = tmp_path / "production"
    output.mkdir()
    config.write_text(json.dumps({"mgb": {"output_root": str(output)}}))
    with pytest.raises(FileExistsError):
        run_rebuild.run(config, tmp_path / "logs", tmp_path / "report.md")
