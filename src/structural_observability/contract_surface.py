from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from .baseline_measurement import snapshot_cli_contract, snapshot_public_api
from .compatibility import (
    BASELINE_ID,
    PACKAGE_VERSION,
    ComparisonPolicy,
    compare_json_documents,
    load_legacy_baseline,
)


API_CONTRACT_SCHEMA_VERSION = "soa-legacy-api-contract.v0.1"
CLI_CONTRACT_SCHEMA_VERSION = "soa-legacy-cli-contract.v0.1"
CONTRACT_SURFACE_SCHEMA_VERSION = "soa-legacy-contract-surface.v0.1"
CONTRACT_COMPARISON_SCHEMA_VERSION = (
    "soa-legacy-contract-surface-comparison.v0.1"
)
CONTRACT_SURFACE_ID = "soa-legacy-contract-surface-c28549f-v0.1"
CONTRACT_SOURCE_REVISION = "def22191b523066cf47955af5586b990c695396a"
API_CONTRACT_FILENAME = "api-signatures.json"
CLI_CONTRACT_FILENAME = "cli-golden.json"
MANIFEST_FILENAME = "manifest.json"
CONTRACT_SCHEMA_NAMES = (
    "legacy_api_contract_v0_1.schema.json",
    "legacy_cli_contract_v0_1.schema.json",
    "legacy_contract_surface_v0_1.schema.json",
    "legacy_contract_surface_comparison_v0_1.schema.json",
)
CONTRACT_ARTIFACT_TYPES = {
    API_CONTRACT_FILENAME: "legacy_public_api_signature_snapshot",
    CLI_CONTRACT_FILENAME: "legacy_cli_behavior_golden",
}
CONTRACT_MANIFEST_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "contract_surface_id",
        "source_revision",
        "package_version",
        "baseline",
        "canonical_json",
        "comparison_default",
        "schemas",
        "artifacts",
        "limitations",
        "claim_boundary",
        "manifest_sha256",
    }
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


def _schema_digests() -> dict[str, str]:
    schema_root = files("structural_observability") / "schemas"
    return {
        name: _sha256((schema_root / name).read_bytes())
        for name in CONTRACT_SCHEMA_NAMES
    }


def _path_key(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


@dataclass(frozen=True, slots=True)
class LegacyContractSurface:
    manifest: dict[str, Any]
    artifacts: dict[str, dict[str, Any]]


def build_legacy_contract_surface(
    expected_baseline_dir: str | Path,
    *,
    project_root: str | Path,
) -> LegacyContractSurface:
    baseline = load_legacy_baseline(expected_baseline_dir)
    if baseline.manifest["baseline_id"] != BASELINE_ID:
        raise ValueError(
            "contract surface must bind the canonical legacy baseline ID"
        )
    api_contract = {
        "schema_version": API_CONTRACT_SCHEMA_VERSION,
        **snapshot_public_api(),
    }
    cli_contract = {
        "schema_version": CLI_CONTRACT_SCHEMA_VERSION,
        **snapshot_cli_contract(
            Path(expected_baseline_dir).resolve(),
            project_root=Path(project_root).resolve(),
        ),
    }
    artifacts = {
        API_CONTRACT_FILENAME: api_contract,
        CLI_CONTRACT_FILENAME: cli_contract,
    }
    artifact_entries = {
        name: {
            "path": name,
            "semantic_type": CONTRACT_ARTIFACT_TYPES[name],
            "schema_version": payload["schema_version"],
            "sha256": _sha256(_artifact_bytes(payload)),
            "bytes": len(_artifact_bytes(payload)),
        }
        for name, payload in sorted(artifacts.items())
    }
    unsigned_manifest: dict[str, Any] = {
        "schema_version": CONTRACT_SURFACE_SCHEMA_VERSION,
        "contract_surface_id": CONTRACT_SURFACE_ID,
        "source_revision": CONTRACT_SOURCE_REVISION,
        "package_version": PACKAGE_VERSION,
        "baseline": {
            "baseline_id": baseline.manifest["baseline_id"],
            "source_revision": baseline.manifest["source_revision"],
            "manifest_sha256": baseline.manifest["manifest_sha256"],
        },
        "canonical_json": (
            "sort_keys=true,separators=comma-colon,allow_nan=false,"
            "newline_terminated"
        ),
        "comparison_default": "exact",
        "schemas": _schema_digests(),
        "artifacts": artifact_entries,
        "limitations": [
            "This bundle freezes selected public API and CLI behavior only.",
            "It is a compatibility contract, not scientific or production validation.",
            "It does not authorize geometry backend extraction or action authority.",
        ],
        "claim_boundary": (
            "Legacy API/CLI compatibility only; no scientific, production, "
            "geometry, or authority claim."
        ),
    }
    manifest = dict(unsigned_manifest)
    manifest["manifest_sha256"] = _sha256(_canonical_bytes(unsigned_manifest))
    return LegacyContractSurface(manifest=manifest, artifacts=artifacts)


def _validate_manifest_digest(manifest: dict[str, Any]) -> None:
    observed = manifest.get("manifest_sha256")
    if not isinstance(observed, str):
        raise ValueError("contract manifest is missing manifest_sha256")
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    expected = _sha256(_canonical_bytes(unsigned))
    if observed != expected:
        raise ValueError(
            "contract manifest digest mismatch: "
            f"expected {expected}, observed {observed}"
        )


def write_legacy_contract_surface(
    expected_baseline_dir: str | Path,
    output_dir: str | Path,
    *,
    project_root: str | Path,
) -> Path:
    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"contract surface output already exists: {destination}"
        )
    surface = build_legacy_contract_surface(
        expected_baseline_dir,
        project_root=project_root,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    for name, payload in surface.artifacts.items():
        (destination / name).write_bytes(_artifact_bytes(payload))
    manifest_path = destination / MANIFEST_FILENAME
    manifest_path.write_bytes(_artifact_bytes(surface.manifest))
    return manifest_path


def load_legacy_contract_surface(
    input_dir: str | Path,
) -> LegacyContractSurface:
    source = Path(input_dir)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(
            f"contract surface input must be a non-symlink directory: {source}"
        )
    manifest_path = source / MANIFEST_FILENAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(
            f"contract manifest must be a non-symlink file: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("contract manifest must be a JSON object")
    missing = sorted(CONTRACT_MANIFEST_REQUIRED_FIELDS - set(manifest))
    if missing:
        raise ValueError(f"contract manifest is missing required fields: {missing}")
    _validate_manifest_digest(manifest)
    if manifest.get("schema_version") != CONTRACT_SURFACE_SCHEMA_VERSION:
        raise ValueError(
            "unsupported contract surface schema version: "
            f"{manifest.get('schema_version')!r}"
        )
    entries = manifest.get("artifacts")
    if not isinstance(entries, dict) or set(entries) != set(CONTRACT_ARTIFACT_TYPES):
        raise ValueError("contract manifest artifact roster is invalid")
    artifacts: dict[str, dict[str, Any]] = {}
    for name, entry in sorted(entries.items()):
        if not isinstance(entry, dict):
            raise ValueError(f"contract artifact entry is malformed: {name!r}")
        if (
            entry.get("path") != name
            or re.fullmatch(r"[A-Za-z0-9._-]+\.json", name) is None
        ):
            raise ValueError(
                f"contract artifact path is not a local filename: {name!r}"
            )
        artifact_path = source / name
        if artifact_path.is_symlink() or not artifact_path.is_file():
            raise ValueError(
                f"contract artifact must be a non-symlink file: {artifact_path}"
            )
        observed_bytes = artifact_path.read_bytes()
        observed_digest = _sha256(observed_bytes)
        if observed_digest != entry.get("sha256"):
            raise ValueError(
                f"contract artifact digest mismatch for {name}: "
                f"expected {entry.get('sha256')}, observed {observed_digest}"
            )
        if len(observed_bytes) != entry.get("bytes"):
            raise ValueError(f"contract artifact byte count mismatch for {name}")
        payload = json.loads(observed_bytes)
        if payload.get("schema_version") != entry.get("schema_version"):
            raise ValueError(f"contract artifact schema mismatch for {name}")
        artifacts[name] = payload
    return LegacyContractSurface(manifest=manifest, artifacts=artifacts)


def compare_to_legacy_contract_surface(
    expected_dir: str | Path,
    *,
    expected_baseline_dir: str | Path,
    project_root: str | Path,
) -> dict[str, Any]:
    expected = load_legacy_contract_surface(expected_dir)
    actual = build_legacy_contract_surface(
        expected_baseline_dir,
        project_root=project_root,
    )
    policy = ComparisonPolicy(mode="exact")
    differences: list[dict[str, Any]] = []
    total_differences = 0

    def merge(items: list[dict[str, Any]], count: int) -> None:
        nonlocal total_differences
        remaining = policy.max_reported_differences - len(differences)
        if remaining > 0:
            differences.extend(items[:remaining])
        total_differences += count

    items, count = compare_json_documents(
        expected.manifest,
        actual.manifest,
        policy=policy,
        root="/manifest",
    )
    merge(items, count)
    for name in sorted(set(expected.artifacts) & set(actual.artifacts)):
        items, count = compare_json_documents(
            expected.artifacts[name],
            actual.artifacts[name],
            policy=policy,
            root=f"/artifacts/{_path_key(name)}",
        )
        merge(items, count)
    return {
        "schema_version": CONTRACT_COMPARISON_SCHEMA_VERSION,
        "contract_surface_id": expected.manifest["contract_surface_id"],
        "mode": "exact",
        "passed": total_differences == 0,
        "total_differences": total_differences,
        "reported_differences": differences,
        "differences_truncated": total_differences > len(differences),
        "expected_manifest_sha256": expected.manifest["manifest_sha256"],
        "actual_manifest_sha256": actual.manifest["manifest_sha256"],
        "claim_boundary": (
            "Legacy API/CLI compatibility conformance only; no scientific, "
            "production, geometry, or authority claim."
        ),
    }
