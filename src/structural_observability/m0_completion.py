from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from .baseline_measurement import (
    _git_source_state,
    compare_legacy_b0_receipts,
    load_legacy_b0_receipt,
)
from .compatibility import (
    ComparisonPolicy,
    compare_json_documents,
    compare_to_legacy_baseline,
    load_legacy_baseline,
)
from .contract_surface import (
    API_CONTRACT_FILENAME,
    CLI_CONTRACT_FILENAME,
    compare_to_legacy_contract_surface,
    load_legacy_contract_surface,
)


M0_COMPLETION_SCHEMA_VERSION = "soa-v1-m0-completion-receipt.v0.1"
EXPECTED_EUCLIDEAN_ASSUMPTION_IDS = (
    "EUC-001",
    "EUC-002",
    "EUC-003",
    "EUC-004",
    "EUC-005",
    "EUC-006",
)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _artifact_bytes(value: Any) -> bytes:
    return _canonical_bytes(value) + b"\n"


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_receipt(path: Path, *, label: str | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required artifact must be a non-symlink file: {path}")
    payload = path.read_bytes()
    return {
        "path": label or path.name,
        "sha256": _sha256(payload),
        "bytes": len(payload),
    }


def _load_json_artifact(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    receipt = _file_receipt(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON artifact must be an object: {path}")
    return payload, receipt


def _git_tree(project_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD^{tree}"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return completed.stdout.strip()


def _euclidean_inventory(project_root: Path) -> tuple[dict[str, Any], bool]:
    path = project_root / "docs" / "legacy_euclidean_assumptions.md"
    receipt = _file_receipt(
        path,
        label="docs/legacy_euclidean_assumptions.md",
    )
    observed_ids = sorted(set(re.findall(r"`(EUC-[0-9]{3})`", path.read_text())))
    expected_ids = list(EXPECTED_EUCLIDEAN_ASSUMPTION_IDS)
    return (
        {
            **receipt,
            "expected_ids": expected_ids,
            "observed_ids": observed_ids,
        },
        observed_ids == expected_ids,
    )


def _without_schema_version(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.pop("schema_version", None)
    return result


def build_m0_completion_receipt(
    *,
    expected_baseline_dir: str | Path,
    expected_contract_dir: str | Path,
    left_b0_dir: str | Path,
    right_b0_dir: str | Path,
    b0_comparison_path: str | Path,
    project_root: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    baseline = load_legacy_baseline(expected_baseline_dir)
    contract = load_legacy_contract_surface(expected_contract_dir)
    left, _ = load_legacy_b0_receipt(left_b0_dir)
    right, _ = load_legacy_b0_receipt(right_b0_dir)
    comparison_path = Path(b0_comparison_path).resolve()
    provided_comparison, comparison_artifact = _load_json_artifact(comparison_path)
    recomputed_comparison = compare_legacy_b0_receipts(left_b0_dir, right_b0_dir)

    baseline_comparison = compare_to_legacy_baseline(
        expected_baseline_dir,
        policy=ComparisonPolicy(mode="exact"),
    )
    contract_comparison = compare_to_legacy_contract_surface(
        expected_contract_dir,
        expected_baseline_dir=expected_baseline_dir,
        project_root=root,
    )
    source_state = _git_source_state(root)
    locks = {
        "pyproject.toml": _file_receipt(root / "pyproject.toml"),
        "uv.lock": _file_receipt(root / "uv.lock"),
    }
    euclidean_inventory, euclidean_complete = _euclidean_inventory(root)

    comparison_differences, comparison_difference_count = compare_json_documents(
        provided_comparison,
        recomputed_comparison,
        policy=ComparisonPolicy(mode="exact"),
    )
    frozen_api = _without_schema_version(
        contract.artifacts[API_CONTRACT_FILENAME]
    )
    frozen_cli = _without_schema_version(
        contract.artifacts[CLI_CONTRACT_FILENAME]
    )
    b0_baseline = {
        "baseline_id": baseline.manifest["baseline_id"],
        "source_revision": baseline.manifest["source_revision"],
        "manifest_sha256": baseline.manifest["manifest_sha256"],
    }

    gates = {
        "baseline_exact": bool(baseline_comparison["passed"]),
        "contract_surface_exact": bool(contract_comparison["passed"]),
        "b0_distinct_receipt_identities": left["receipt_id"]
        != right["receipt_id"],
        "b0_baseline_matches_frozen": all(
            receipt["baseline"] == b0_baseline for receipt in (left, right)
        ),
        "b0_contracts_match_frozen": all(
            receipt["api_contract"] == frozen_api
            and receipt["cli_contract"] == frozen_cli
            for receipt in (left, right)
        ),
        "b0_locks_match_current": all(
            receipt["dependency_locks"] == locks for receipt in (left, right)
        ),
        "b0_receipts_internally_qualified": all(
            receipt["preflight_compatibility"]
            == {"mode": "exact", "passed": True, "total_differences": 0}
            and receipt["qualification"]["status"]
            == "qualified_reference_candidate"
            and receipt["qualification"]["baseline_revision_is_ancestor"]
            is True
            and receipt["qualification"]["legacy_runtime_matches_baseline"]
            is True
            and receipt["qualification"]["worktree_clean"] is True
            and receipt["qualification"]["environment_kind"]
            == "isolated_locked"
            and receipt["qualification"]["isolated_locked_environment"]
            is True
            and receipt["qualification"]["fresh_environment_count"] == 1
            for receipt in (left, right)
        ),
        "b0_comparison_matches_recomputed": comparison_difference_count == 0,
        "b0_reproducibility_qualified": bool(
            recomputed_comparison["passed"]
            and recomputed_comparison["qualified"]
            and recomputed_comparison["qualification_status"]
            == "qualified_reproducible_reference"
            and recomputed_comparison["total_differences"] == 0
        ),
        "legacy_runtime_matches_baseline": bool(
            source_state["baseline_revision_is_ancestor"]
            and source_state["legacy_runtime_matches_baseline"]
        ),
        "legacy_runtime_matches_b0": all(
            receipt["source_state"]["observed_legacy_runtime_sha256"]
            == source_state["observed_legacy_runtime_sha256"]
            for receipt in (left, right)
        ),
        "euclidean_inventory_complete": euclidean_complete,
        "worktree_clean": bool(source_state["worktree_clean"]),
    }
    evidence_gate_names = sorted(set(gates) - {"worktree_clean"})
    evidence_passed = all(gates[name] for name in evidence_gate_names)
    qualified = evidence_passed and gates["worktree_clean"]
    if qualified:
        status = "qualified_m0_complete"
    elif evidence_passed:
        status = "candidate_dirty_worktree"
    else:
        status = "not_qualified_evidence_failure"
    failed_gates = sorted(name for name, passed in gates.items() if not passed)

    unsigned: dict[str, Any] = {
        "schema_version": M0_COMPLETION_SCHEMA_VERSION,
        "baseline": {
            **b0_baseline,
            "exact_comparison": {
                "passed": baseline_comparison["passed"],
                "total_differences": baseline_comparison["total_differences"],
                "actual_manifest_sha256": baseline_comparison[
                    "actual_manifest_sha256"
                ],
            },
        },
        "contract_surface": {
            "contract_surface_id": contract.manifest["contract_surface_id"],
            "source_revision": contract.manifest["source_revision"],
            "manifest_sha256": contract.manifest["manifest_sha256"],
            "exact_comparison": {
                "passed": contract_comparison["passed"],
                "total_differences": contract_comparison["total_differences"],
                "actual_manifest_sha256": contract_comparison[
                    "actual_manifest_sha256"
                ],
            },
        },
        "source_state": {
            "git_head": source_state["git_head"],
            "git_tree": _git_tree(root),
            "baseline_revision_is_ancestor": source_state[
                "baseline_revision_is_ancestor"
            ],
            "legacy_runtime_matches_baseline": source_state[
                "legacy_runtime_matches_baseline"
            ],
            "observed_legacy_runtime_sha256": source_state[
                "observed_legacy_runtime_sha256"
            ],
            "runtime_source_tree_sha256": source_state[
                "runtime_source_tree_sha256"
            ],
            "runtime_source_file_count": source_state[
                "runtime_source_file_count"
            ],
            "worktree_clean": source_state["worktree_clean"],
            "dirty_entries": source_state["dirty_entries"],
        },
        "dependency_locks": locks,
        "b0_evidence": {
            "left": {
                "receipt_id": left["receipt_id"],
                "receipt_sha256": left["receipt_sha256"],
                "raw_samples_sha256": left["raw_samples_artifact"]["sha256"],
                "source_revision": left["source_state"]["git_head"],
                "qualification_status": left["qualification"]["status"],
            },
            "right": {
                "receipt_id": right["receipt_id"],
                "receipt_sha256": right["receipt_sha256"],
                "raw_samples_sha256": right["raw_samples_artifact"]["sha256"],
                "source_revision": right["source_state"]["git_head"],
                "qualification_status": right["qualification"]["status"],
            },
            "comparison_artifact": comparison_artifact,
            "comparison_artifact_matches_recomputed": (
                comparison_difference_count == 0
            ),
            "comparison_differences": comparison_differences,
            "recomputed_comparison_sha256": _sha256(
                _canonical_bytes(recomputed_comparison)
            ),
            "qualification_status": recomputed_comparison[
                "qualification_status"
            ],
            "passed": recomputed_comparison["passed"],
            "qualified": recomputed_comparison["qualified"],
            "total_differences": recomputed_comparison["total_differences"],
        },
        "euclidean_assumptions": euclidean_inventory,
        "gates": gates,
        "qualification": {
            "status": status,
            "qualified": qualified,
            "required_evidence_passed": evidence_passed,
            "failed_gates": failed_gates,
        },
        "limitations": [
            "M0 completion is a compatibility and reproducibility gate, not scientific validation.",
            "B0 timing and memory values remain machine-specific and non-gating.",
            "The receipt does not authorize backend extraction, deployment, or action.",
            "A dirty worktree is retained as a candidate receipt and cannot qualify M0.",
        ],
        "claim_boundary": (
            "SOA v1.0 Phase-0 engineering completion only; no scientific, "
            "production, geometry, deployment, or authority claim."
        ),
    }
    evidence_digest = _sha256(_canonical_bytes(unsigned))
    receipt = {
        **unsigned,
        "receipt_id": f"soa-v1-m0-{evidence_digest[:20]}",
    }
    receipt["receipt_sha256"] = _sha256(_canonical_bytes(receipt))
    return receipt


def write_m0_completion_receipt(
    output_path: str | Path,
    **kwargs: Any,
) -> Path:
    destination = Path(output_path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"M0 completion output already exists: {destination}")
    receipt = build_m0_completion_receipt(**kwargs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(_artifact_bytes(receipt))
    return destination


def load_m0_completion_receipt(input_path: str | Path) -> dict[str, Any]:
    path = Path(input_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(
            f"M0 completion input must be a non-symlink file: {path}"
        )
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema_version") != M0_COMPLETION_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported M0 completion schema: {receipt.get('schema_version')!r}"
        )
    observed = receipt.get("receipt_sha256")
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256", None)
    expected = _sha256(_canonical_bytes(unsigned))
    if observed != expected:
        raise ValueError("M0 completion receipt self-digest mismatch")
    return receipt
