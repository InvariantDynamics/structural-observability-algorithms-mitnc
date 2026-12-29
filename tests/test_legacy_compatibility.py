from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from structural_observability.cli import main
from structural_observability.compatibility import (
    ARTIFACT_TYPES,
    BASELINE_SCHEMA_VERSION,
    COMPARISON_SCHEMA_VERSION,
    LEGACY_SCHEMA_NAMES,
    ComparisonPolicy,
    build_legacy_baseline,
    compare_json_documents,
    compare_to_legacy_baseline,
    load_legacy_baseline,
    write_legacy_baseline,
)


GOLDEN_BASELINE = Path(__file__).parent / "vectors" / "legacy-baseline-v0.1"


def _schema(name: str) -> dict[str, object]:
    schema_root = files("structural_observability") / "schemas"
    return json.loads((schema_root / name).read_text(encoding="utf-8"))


def _canonical_bytes(value: object, *, newline: bool = False) -> bytes:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return payload + (b"\n" if newline else b"")


def test_legacy_baseline_is_deterministic_and_schema_valid() -> None:
    first = build_legacy_baseline()
    second = build_legacy_baseline()

    assert first == second
    assert first.manifest["schema_version"] == BASELINE_SCHEMA_VERSION
    assert set(first.artifacts) == set(ARTIFACT_TYPES)
    assert set(first.manifest["schemas"]) == set(LEGACY_SCHEMA_NAMES)
    errors = list(
        Draft202012Validator(
            _schema("legacy_compatibility_baseline_v0_1.schema.json")
        ).iter_errors(first.manifest)
    )
    assert not errors, [(list(error.path), error.message) for error in errors]


def test_baseline_writer_is_no_overwrite_and_integrity_checked(tmp_path: Path) -> None:
    output = tmp_path / "baseline"
    manifest_path = write_legacy_baseline(output)
    loaded = load_legacy_baseline(output)

    assert manifest_path == output / "manifest.json"
    assert loaded == build_legacy_baseline()
    with pytest.raises(FileExistsError, match="baseline output already exists"):
        write_legacy_baseline(output)

    artifact = output / "tiny-so-result.json"
    artifact.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact digest mismatch"):
        load_legacy_baseline(output)


def test_portable_comparison_tolerates_only_bounded_float_drift() -> None:
    expected = {
        "score": 0.25,
        "rank": 1,
        "nodes": ["a", "b"],
    }
    float_drift = {
        "score": 0.25000000005,
        "rank": 1,
        "nodes": ["a", "b"],
    }

    exact_differences, exact_count = compare_json_documents(
        expected,
        float_drift,
        policy=ComparisonPolicy(mode="exact"),
    )
    portable_differences, portable_count = compare_json_documents(
        expected,
        float_drift,
        policy=ComparisonPolicy(mode="portable", abs_tol=1e-9, rel_tol=0.0),
    )

    assert exact_count == 1
    assert exact_differences[0]["path"] == "/score"
    assert portable_count == 0
    assert portable_differences == []

    structural_differences, structural_count = compare_json_documents(
        expected,
        {"score": 0.25000000005, "rank": 2, "nodes": ["b", "a"]},
        policy=ComparisonPolicy(mode="portable", abs_tol=1e-9, rel_tol=0.0),
    )
    assert structural_count == 3
    assert {item["path"] for item in structural_differences} == {
        "/rank",
        "/nodes/0",
        "/nodes/1",
    }


@pytest.mark.parametrize("mode", ["exact", "portable"])
def test_checked_in_golden_baseline_matches_current_producers(mode: str) -> None:
    result = compare_to_legacy_baseline(
        GOLDEN_BASELINE,
        policy=ComparisonPolicy(mode=mode),
    )

    assert result["passed"] is True
    assert result["total_differences"] == 0
    assert result["schema_version"] == COMPARISON_SCHEMA_VERSION
    errors = list(
        Draft202012Validator(
            _schema("legacy_compatibility_comparison_v0_1.schema.json")
        ).iter_errors(result)
    )
    assert not errors, [(list(error.path), error.message) for error in errors]


def test_cli_freezes_and_compares_legacy_baseline(tmp_path: Path, capsys) -> None:
    output = tmp_path / "baseline"

    assert main(["freeze-legacy-baseline-v0.1", "--out", str(output)]) == 0
    assert (output / "manifest.json").is_file()
    capsys.readouterr()

    assert (
        main(
            [
                "compare-legacy-baseline-v0.1",
                "--expected",
                str(output),
                "--mode",
                "exact",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is True
    assert result["mode"] == "exact"

    with pytest.raises(SystemExit, match="baseline output already exists"):
        main(["freeze-legacy-baseline-v0.1", "--out", str(output)])


def test_cli_returns_failure_for_integrity_valid_semantic_drift(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "baseline"
    write_legacy_baseline(output)
    artifact_path = output / "tiny-so-result.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    artifact["ranking_record"]["candidate_ranks"]["root"] = 2
    artifact_bytes = _canonical_bytes(artifact, newline=True)
    artifact_path.write_bytes(artifact_bytes)

    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][artifact_path.name]["sha256"] = hashlib.sha256(
        artifact_bytes
    ).hexdigest()
    manifest["artifacts"][artifact_path.name]["bytes"] = len(artifact_bytes)
    manifest["artifacts"][artifact_path.name]["semantic_type"] = "changed_contract"
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    manifest_path.write_bytes(_canonical_bytes(manifest, newline=True))

    exit_code = main(
        [
            "compare-legacy-baseline-v0.1",
            "--expected",
            str(output),
            "--mode",
            "portable",
            "--json",
        ]
    )
    result = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert result["passed"] is False
    assert result["total_differences"] > 0
    assert any(
        item["path"].endswith("/ranking_record/candidate_ranks/root")
        for item in result["reported_differences"]
    )
    assert any(
        item["path"].endswith("/tiny-so-result.json/semantic_type")
        for item in result["reported_differences"]
    )
