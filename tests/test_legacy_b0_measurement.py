from __future__ import annotations

import json
import shutil
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from structural_observability.baseline_measurement import (
    B0_RECEIPT_SCHEMA_VERSION,
    B0_REPRODUCIBILITY_SCHEMA_VERSION,
    B0_SAMPLE_SCHEMA_VERSION,
    compare_legacy_b0_receipts,
    load_legacy_b0_receipt,
    snapshot_public_api,
)
from structural_observability.cli import main


PROJECT_ROOT = Path(__file__).parents[1]
GOLDEN_BASELINE = PROJECT_ROOT / "tests" / "vectors" / "legacy-baseline-v0.1"


def _schema(name: str) -> dict[str, object]:
    schema_root = files("structural_observability") / "schemas"
    return json.loads((schema_root / name).read_text(encoding="utf-8"))


def _errors(schema_name: str, payload: object) -> list[tuple[list[object], str]]:
    validator = Draft202012Validator(
        _schema(schema_name),
        format_checker=FormatChecker(),
    )
    return [
        (list(error.path), error.message)
        for error in validator.iter_errors(payload)
    ]


def test_public_api_snapshot_is_explicit_and_stable_within_process() -> None:
    first = snapshot_public_api()
    second = snapshot_public_api()

    assert first == second
    assert first["module"] == "structural_observability"
    assert first["exports"]["run_soa"]["kind"] == "callable"
    assert "MeshRecord" in first["exports"]["run_soa"]["signature"]


def test_cli_writes_schema_valid_no_overwrite_b0_receipt(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "b0-a"
    exit_code = main(
        [
            "benchmark-legacy-b0-v0.1",
            "--expected",
            str(GOLDEN_BASELINE),
            "--out",
            str(output),
            "--project-root",
            str(PROJECT_ROOT),
            "--samples",
            "1",
            "--warmups",
            "0",
            "--workload",
            "tiny-so-result.json",
            "--json",
        ]
    )
    stdout_receipt = json.loads(capsys.readouterr().out)
    receipt, samples = load_legacy_b0_receipt(output)

    assert exit_code == 0
    assert stdout_receipt == receipt
    assert receipt["schema_version"] == B0_RECEIPT_SCHEMA_VERSION
    assert receipt["preflight_compatibility"] == {
        "mode": "exact",
        "passed": True,
        "total_differences": 0,
    }
    assert receipt["qualification"]["baseline_revision_is_ancestor"] is True
    assert receipt["qualification"]["legacy_runtime_matches_baseline"] is True
    assert receipt["benchmark_configuration"]["samples_per_workload"] == 1
    assert receipt["benchmark_summary"]["tiny-so-result.json"]["sample_count"] == 1
    invalid_trial = receipt["cli_contract"]["cases"]["invalid_trial_count"]
    assert invalid_trial["expected_exit_code"] == 1
    assert invalid_trial["exit_code"] == 1
    assert invalid_trial["stdout_bytes"] == 0
    assert invalid_trial["stderr_bytes"] > 0
    assert len(samples) == 1
    assert samples[0]["schema_version"] == B0_SAMPLE_SCHEMA_VERSION
    assert samples[0]["output_sha256"] == samples[0]["expected_output_sha256"]
    assert not _errors("legacy_b0_receipt_v0_1.schema.json", receipt)
    assert not _errors("legacy_b0_sample_v0_1.schema.json", samples[0])

    with pytest.raises(SystemExit, match="B0 output already exists"):
        main(
            [
                "benchmark-legacy-b0-v0.1",
                "--expected",
                str(GOLDEN_BASELINE),
                "--out",
                str(output),
                "--project-root",
                str(PROJECT_ROOT),
                "--samples",
                "1",
            ]
        )

    duplicate = compare_legacy_b0_receipts(output, output)
    assert duplicate["passed"] is False
    assert duplicate["reported_differences"][0]["kind"] == (
        "duplicate_receipt_identity"
    )

    copied = tmp_path / "b0-b"
    assert (
        main(
            [
                "benchmark-legacy-b0-v0.1",
                "--expected",
                str(GOLDEN_BASELINE),
                "--out",
                str(copied),
                "--project-root",
                str(PROJECT_ROOT),
                "--samples",
                "1",
                "--warmups",
                "0",
                "--workload",
                "tiny-so-result.json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    comparison = compare_legacy_b0_receipts(output, copied)
    assert comparison["schema_version"] == B0_REPRODUCIBILITY_SCHEMA_VERSION
    assert comparison["passed"] is True
    assert comparison["qualified"] is False
    assert comparison["qualification_status"] == (
        "semantic_reproduction_passed_but_unqualified"
    )
    assert comparison["total_differences"] == 0
    assert not _errors(
        "legacy_b0_reproducibility_v0_1.schema.json",
        comparison,
    )

    tampered = tmp_path / "b0-tampered"
    shutil.copytree(output, tampered)
    with (tampered / "raw-samples.jsonl").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="raw-samples digest mismatch"):
        load_legacy_b0_receipt(tampered)
