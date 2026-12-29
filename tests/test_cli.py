from __future__ import annotations

import json
from pathlib import Path

from structural_observability.cli import main


def test_cli_run_suite_writes_expected_files(tmp_path: Path) -> None:
    exit_code = main(["run-suite", "--n-trials", "1", "--base-seed", "202", "--n-services", "10", "--out", str(tmp_path)])
    assert exit_code == 0
    report_path = tmp_path / "suite_report.json"
    jsonl_path = tmp_path / "trials.jsonl"
    csv_path = tmp_path / "trials.csv"
    assert report_path.exists()
    assert jsonl_path.exists()
    assert csv_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["aggregate"]["n_trials"] == 12
    assert "warnings" in report
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 12
    assert csv_path.read_text(encoding="utf-8").splitlines()[0].startswith("trial_id,")


def test_cli_run_suite_json_stdout(capsys) -> None:
    exit_code = main(["run-suite", "--n-trials", "1", "--base-seed", "202", "--n-services", "10", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["aggregate"]["n_trials"] == 12


def test_cli_run_suite_jsonl_stdout(capsys) -> None:
    exit_code = main(["run-suite", "--n-trials", "1", "--base-seed", "202", "--n-services", "10", "--jsonl"])
    assert exit_code == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 12
    assert rows[0]["trial_id"] == 0


def test_cli_rejects_invalid_trial_count() -> None:
    try:
        main(["run-suite", "--n-trials", "0"])
    except SystemExit as exc:
        assert str(exc) == "--n-trials must be at least 1"
    else:
        raise AssertionError("expected SystemExit")


def test_cli_writes_independent_provenance_pilot(tmp_path: Path) -> None:
    output = tmp_path / "paired-shadow-pilot.v0.1.json"

    exit_code = main(
        ["run-independent-provenance-v0.1", "--out", str(output)]
    )
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["schema_version"] == "paired-shadow-pilot.v0.1"
    assert len(payload["inputs"]) == 2
    assert len(payload["cases"]) == 8
