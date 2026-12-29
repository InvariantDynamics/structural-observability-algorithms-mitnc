from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from structural_observability.baseline_measurement import (
    B0_RECEIPT_SCHEMA_VERSION,
    B0_SAMPLE_SCHEMA_VERSION,
    _git_source_state,
    compare_legacy_b0_receipts,
    write_json_no_overwrite,
)
from structural_observability.cli import main
from structural_observability.compatibility import load_legacy_baseline
from structural_observability.contract_surface import (
    API_CONTRACT_FILENAME,
    CLI_CONTRACT_FILENAME,
    load_legacy_contract_surface,
)
from structural_observability.m0_completion import (
    M0_COMPLETION_SCHEMA_VERSION,
    build_m0_completion_receipt,
    load_m0_completion_receipt,
    write_m0_completion_receipt,
)


PROJECT_ROOT = Path(__file__).parents[1]
BASELINE = PROJECT_ROOT / "tests" / "vectors" / "legacy-baseline-v0.1"
CONTRACT = PROJECT_ROOT / "tests" / "vectors" / "legacy-contract-surface-v0.1"


@pytest.fixture(autouse=True)
def _force_candidate_worktree(monkeypatch: pytest.MonkeyPatch) -> None:
    def dirty_source_state(project_root: Path) -> dict[str, object]:
        state = _git_source_state(project_root)
        state["worktree_clean"] = False
        state["dirty_entries"] = ["synthetic test worktree"]
        return state

    monkeypatch.setattr(
        "structural_observability.m0_completion._git_source_state",
        dirty_source_state,
    )


def _canonical_bytes(value: object, *, newline: bool = False) -> bytes:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return payload + (b"\n" if newline else b"")


def _file_receipt(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "path": path.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }


def _write_synthetic_qualified_b0(
    output: Path,
    *,
    receipt_id: str,
) -> None:
    baseline = load_legacy_baseline(BASELINE)
    contract = load_legacy_contract_surface(CONTRACT)
    source_state = _git_source_state(PROJECT_ROOT)
    raw_sample = {
        "schema_version": B0_SAMPLE_SCHEMA_VERSION,
        "fixture": "synthetic-m0-receipt-conformance-only",
    }
    raw_bytes = _canonical_bytes(raw_sample, newline=True)
    workload = "tiny-so-result.json"
    unsigned = {
        "schema_version": B0_RECEIPT_SCHEMA_VERSION,
        "receipt_id": receipt_id,
        "measured_at_utc": "2026-08-12T00:00:00Z",
        "baseline": {
            "baseline_id": baseline.manifest["baseline_id"],
            "source_revision": baseline.manifest["source_revision"],
            "manifest_sha256": baseline.manifest["manifest_sha256"],
        },
        "source_state": source_state,
        "dependency_locks": {
            "pyproject.toml": _file_receipt(PROJECT_ROOT / "pyproject.toml"),
            "uv.lock": _file_receipt(PROJECT_ROOT / "uv.lock"),
        },
        "environment": {"fixture": "synthetic-identical-environment"},
        "api_contract": {
            key: value
            for key, value in contract.artifacts[API_CONTRACT_FILENAME].items()
            if key != "schema_version"
        },
        "cli_contract": {
            key: value
            for key, value in contract.artifacts[CLI_CONTRACT_FILENAME].items()
            if key != "schema_version"
        },
        "benchmark_configuration": {
            "samples_per_workload": 1,
            "warmups_per_process": 0,
            "workloads": {workload: {"iterations": 1}},
            "child_environment_overrides": {"PYTHONHASHSEED": "0"},
        },
        "benchmark_summary": {
            workload: {
                "sample_count": 1,
                "warmups": 0,
                "iterations": 1,
                "output_sha256": baseline.manifest["artifacts"][workload]["sha256"],
                "workload_metadata": {"fixture": True},
                "timing_ns": {
                    "hot_per_iteration_ns": {"median": 1.0},
                    "parent_process_elapsed_ns": {"median": 1.0},
                },
                "process_peak_rss_bytes": {"median": 1.0},
            }
        },
        "raw_samples_artifact": {
            "path": "raw-samples.jsonl",
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
            "records": 1,
            "schema_version": B0_SAMPLE_SCHEMA_VERSION,
        },
        "preflight_compatibility": {
            "mode": "exact",
            "passed": True,
            "total_differences": 0,
        },
        "qualification": {
            "status": "qualified_reference_candidate",
            "baseline_revision_is_ancestor": True,
            "legacy_runtime_matches_baseline": True,
            "worktree_clean": True,
            "environment_kind": "isolated_locked",
            "isolated_locked_environment": True,
            "fresh_environment_count": 1,
        },
        "limitations": [
            "Synthetic unit-test receipt; not B0 evidence or performance evidence."
        ],
        "claim_boundary": "Synthetic schema and gate conformance only.",
    }
    receipt = dict(unsigned)
    receipt["receipt_sha256"] = hashlib.sha256(
        _canonical_bytes(unsigned)
    ).hexdigest()
    output.mkdir()
    (output / "raw-samples.jsonl").write_bytes(raw_bytes)
    (output / "receipt.json").write_bytes(
        _canonical_bytes(receipt, newline=True)
    )


def _synthetic_evidence(tmp_path: Path) -> tuple[Path, Path, Path]:
    left = tmp_path / "b0-left"
    right = tmp_path / "b0-right"
    comparison = tmp_path / "b0-comparison.json"
    _write_synthetic_qualified_b0(left, receipt_id="synthetic-left")
    _write_synthetic_qualified_b0(right, receipt_id="synthetic-right")
    write_json_no_overwrite(
        comparison,
        compare_legacy_b0_receipts(left, right),
    )
    return left, right, comparison


def _build(tmp_path: Path) -> dict[str, object]:
    left, right, comparison = _synthetic_evidence(tmp_path)
    return build_m0_completion_receipt(
        expected_baseline_dir=BASELINE,
        expected_contract_dir=CONTRACT,
        left_b0_dir=left,
        right_b0_dir=right,
        b0_comparison_path=comparison,
        project_root=PROJECT_ROOT,
    )


def test_m0_candidate_binds_all_evidence_and_is_schema_valid(
    tmp_path: Path,
) -> None:
    receipt = _build(tmp_path)
    schema_root = files("structural_observability") / "schemas"
    schema = json.loads(
        (schema_root / "m0_completion_receipt_v0_1.schema.json").read_text()
    )
    errors = list(Draft202012Validator(schema).iter_errors(receipt))

    assert receipt["schema_version"] == M0_COMPLETION_SCHEMA_VERSION
    assert receipt["qualification"]["required_evidence_passed"] is True
    assert receipt["qualification"]["qualified"] is False
    assert receipt["qualification"]["status"] == "candidate_dirty_worktree"
    assert receipt["qualification"]["failed_gates"] == ["worktree_clean"]
    assert receipt["gates"]["baseline_exact"] is True
    assert receipt["gates"]["contract_surface_exact"] is True
    assert receipt["gates"]["b0_reproducibility_qualified"] is True
    assert receipt["euclidean_assumptions"]["observed_ids"] == [
        "EUC-001",
        "EUC-002",
        "EUC-003",
        "EUC-004",
        "EUC-005",
        "EUC-006",
    ]
    assert not errors, [(list(error.path), error.message) for error in errors]


def test_clean_source_state_qualifies_m0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def clean_source_state(project_root: Path) -> dict[str, object]:
        state = _git_source_state(project_root)
        state["worktree_clean"] = True
        state["dirty_entries"] = []
        return state

    monkeypatch.setattr(
        "structural_observability.m0_completion._git_source_state",
        clean_source_state,
    )

    receipt = _build(tmp_path)

    assert receipt["qualification"] == {
        "status": "qualified_m0_complete",
        "qualified": True,
        "required_evidence_passed": True,
        "failed_gates": [],
    }
    assert all(receipt["gates"].values())


def test_m0_writer_is_no_overwrite_and_self_digest_checked(
    tmp_path: Path,
) -> None:
    left, right, comparison = _synthetic_evidence(tmp_path)
    output = tmp_path / "m0.json"
    kwargs = {
        "expected_baseline_dir": BASELINE,
        "expected_contract_dir": CONTRACT,
        "left_b0_dir": left,
        "right_b0_dir": right,
        "b0_comparison_path": comparison,
        "project_root": PROJECT_ROOT,
    }

    assert write_m0_completion_receipt(output, **kwargs) == output
    receipt = load_m0_completion_receipt(output)
    assert receipt["qualification"]["status"] == "candidate_dirty_worktree"
    with pytest.raises(FileExistsError, match="M0 completion output already exists"):
        write_m0_completion_receipt(output, **kwargs)

    payload = json.loads(output.read_text())
    payload["qualification"]["qualified"] = True
    output.write_bytes(_canonical_bytes(payload, newline=True))
    with pytest.raises(ValueError, match="self-digest mismatch"):
        load_m0_completion_receipt(output)


def test_m0_receipt_preserves_comparison_failure(tmp_path: Path) -> None:
    left, right, comparison = _synthetic_evidence(tmp_path)
    changed = json.loads(comparison.read_text())
    changed["qualified"] = False
    comparison.write_bytes(_canonical_bytes(changed, newline=True))

    receipt = build_m0_completion_receipt(
        expected_baseline_dir=BASELINE,
        expected_contract_dir=CONTRACT,
        left_b0_dir=left,
        right_b0_dir=right,
        b0_comparison_path=comparison,
        project_root=PROJECT_ROOT,
    )

    assert receipt["qualification"]["status"] == (
        "not_qualified_evidence_failure"
    )
    assert receipt["qualification"]["required_evidence_passed"] is False
    assert receipt["gates"]["b0_comparison_matches_recomputed"] is False
    assert receipt["b0_evidence"]["comparison_differences"]


def test_m0_rejects_internally_inconsistent_b0_qualification(
    tmp_path: Path,
) -> None:
    left, right, comparison = _synthetic_evidence(tmp_path)
    for directory in (left, right):
        path = directory / "receipt.json"
        receipt = json.loads(path.read_text())
        receipt["qualification"]["worktree_clean"] = False
        receipt.pop("receipt_sha256")
        receipt["receipt_sha256"] = hashlib.sha256(
            _canonical_bytes(receipt)
        ).hexdigest()
        path.write_bytes(_canonical_bytes(receipt, newline=True))
    comparison.write_bytes(
        _canonical_bytes(
            compare_legacy_b0_receipts(left, right),
            newline=True,
        )
    )

    receipt = build_m0_completion_receipt(
        expected_baseline_dir=BASELINE,
        expected_contract_dir=CONTRACT,
        left_b0_dir=left,
        right_b0_dir=right,
        b0_comparison_path=comparison,
        project_root=PROJECT_ROOT,
    )

    assert receipt["b0_evidence"]["qualified"] is True
    assert receipt["gates"]["b0_receipts_internally_qualified"] is False
    assert receipt["qualification"]["status"] == (
        "not_qualified_evidence_failure"
    )


def test_cli_emits_candidate_and_require_qualified_fails_closed(
    tmp_path: Path,
    capsys,
) -> None:
    left, right, comparison = _synthetic_evidence(tmp_path)
    output = tmp_path / "m0.json"
    exit_code = main(
        [
            "emit-m0-completion-receipt-v0.1",
            "--baseline",
            str(BASELINE),
            "--contract",
            str(CONTRACT),
            "--left-b0",
            str(left),
            "--right-b0",
            str(right),
            "--b0-comparison",
            str(comparison),
            "--project-root",
            str(PROJECT_ROOT),
            "--out",
            str(output),
            "--require-qualified",
            "--json",
        ]
    )
    stdout_receipt = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert stdout_receipt == load_m0_completion_receipt(output)
    assert stdout_receipt["qualification"]["status"] == (
        "candidate_dirty_worktree"
    )
