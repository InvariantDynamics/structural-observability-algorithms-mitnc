from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from .fixtures import (
    shuffled_anomaly_negative_control,
    telemetry_reference_beats_random,
    telemetry_reference_not_above_random,
    time_permuted_telemetry_negative_control,
    zero_row_affinity_fixture,
)
from .independent_provenance import paired_frame_independent_provenance_pilot
from .mesh import tiny_directed_root_mesh
from .paired_generalization import paired_frame_generalization_suite
from .reporting import suite_report
from .soa import run_soa
from .suite import run_suite


BASELINE_SCHEMA_VERSION = "soa-legacy-compatibility-baseline.v0.1"
COMPARISON_SCHEMA_VERSION = "soa-legacy-compatibility-comparison.v0.1"
BASELINE_ID = "soa-legacy-reference-mitnc-v0.1"
SOURCE_REVISION = "def22191b523066cf47955af5586b990c695396a"
PACKAGE_VERSION = "0.1.0"
MANIFEST_FILENAME = "manifest.json"
BASELINE_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "baseline_id",
        "source_revision",
        "package_version",
        "contracts",
        "schemas",
        "artifacts",
        "limitations",
        "manifest_sha256",
    }
)
LEGACY_SCHEMA_NAMES = (
    "frame_record_v0_2.schema.json",
    "legacy_compatibility_baseline_v0_1.schema.json",
    "legacy_compatibility_comparison_v0_1.schema.json",
    "mof_record_v0_2.schema.json",
    "paired_shadow_pilot_v0_1.schema.json",
    "paired_shadow_suite_v0_1.schema.json",
    "shadow_record_v0_1.schema.json",
    "shadow_record_v0_2.schema.json",
)
ARTIFACT_TYPES = {
    "calibration-fixtures.json": "legacy_calibration_and_fallback_fixtures",
    "independent-provenance.json": "paired_frame_independent_provenance_pilot",
    "paired-generalization.json": "paired_frame_generalization_suite",
    "synthetic-suite.json": "deterministic_synthetic_suite",
    "tiny-so-result.json": "canonical_soa_result",
}


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _artifact_bytes(value: Any) -> bytes:
    return _canonical_bytes(value) + b"\n"


def _json_value(value: Any) -> Any:
    """Normalize producer values to the public JSON contract before comparison."""
    return json.loads(_canonical_bytes(value))


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _schema_digests() -> dict[str, str]:
    schema_root = files("structural_observability") / "schemas"
    return {
        name: _sha256((schema_root / name).read_bytes())
        for name in LEGACY_SCHEMA_NAMES
    }


def _calibration_fixture_artifact() -> dict[str, Any]:
    return {
        "schema_version": "soa-legacy-calibration-fixtures.v0.1",
        "fixtures": {
            "shuffled_anomaly_negative_control": shuffled_anomaly_negative_control().to_dict(),
            "telemetry_reference_beats_random": telemetry_reference_beats_random().to_dict(),
            "telemetry_reference_not_above_random": telemetry_reference_not_above_random().to_dict(),
            "time_permuted_telemetry_negative_control": time_permuted_telemetry_negative_control().to_dict(),
            "zero_row_affinity": zero_row_affinity_fixture(),
        },
    }


def _synthetic_suite_artifact() -> dict[str, Any]:
    suite = run_suite(n_trials=1, base_seed=202, n_services=10)
    return {
        "schema_version": "soa-legacy-synthetic-suite.v0.1",
        "configuration": {
            "n_trials": 1,
            "base_seed": 202,
            "n_services": 10,
            "ci_seed": 0,
        },
        "report": suite_report(suite, ci_seed=0),
        "trials": [trial.to_dict() for trial in suite.trials],
    }


def build_legacy_artifact(name: str) -> dict[str, Any]:
    """Build one named legacy artifact through its canonical producer path."""
    if name == "calibration-fixtures.json":
        payload = _calibration_fixture_artifact()
    elif name == "independent-provenance.json":
        payload = paired_frame_independent_provenance_pilot()
    elif name == "paired-generalization.json":
        payload = paired_frame_generalization_suite()
    elif name == "synthetic-suite.json":
        payload = _synthetic_suite_artifact()
    elif name == "tiny-so-result.json":
        payload = run_soa(tiny_directed_root_mesh()).to_dict()
    else:
        raise ValueError(f"unknown legacy artifact: {name!r}")
    return _json_value(payload)


def build_legacy_artifacts() -> dict[str, Any]:
    """Build the deterministic artifact family frozen before SOA v1 refactors."""
    artifacts = {
        name: build_legacy_artifact(name)
        for name in sorted(ARTIFACT_TYPES)
    }
    if set(artifacts) != set(ARTIFACT_TYPES):
        raise AssertionError("legacy artifact registry and producer set diverged")
    return artifacts


@dataclass(frozen=True, slots=True)
class LegacyBaseline:
    manifest: dict[str, Any]
    artifacts: dict[str, Any]


def build_legacy_baseline() -> LegacyBaseline:
    artifacts = build_legacy_artifacts()
    artifact_entries = {
        name: {
            "path": name,
            "semantic_type": ARTIFACT_TYPES[name],
            "sha256": _sha256(_artifact_bytes(payload)),
            "bytes": len(_artifact_bytes(payload)),
        }
        for name, payload in artifacts.items()
    }
    unsigned_manifest: dict[str, Any] = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "baseline_id": BASELINE_ID,
        "source_revision": SOURCE_REVISION,
        "package_version": PACKAGE_VERSION,
        "contracts": {
            "public_entrypoint": "run_soa(mesh: MeshRecord, config: SOAConfig | None = None) -> SOAResult",
            "record_families": [
                "MOFRecord",
                "RankingRecord",
                "CalibrationRecord",
                "ShadowRecord",
            ],
            "canonical_json": "sort_keys=true,separators=comma-colon,allow_nan=false,newline_terminated",
            "comparison_default": "exact",
        },
        "schemas": _schema_digests(),
        "artifacts": artifact_entries,
        "limitations": [
            "This is a compatibility and regression baseline, not scientific validation.",
            "The synthetic artifacts do not establish real-incident, neural, manifold, or production validity.",
            "The baseline originates no action authority.",
        ],
    }
    manifest = dict(unsigned_manifest)
    manifest["manifest_sha256"] = _sha256(_canonical_bytes(unsigned_manifest))
    return LegacyBaseline(manifest=manifest, artifacts=artifacts)


def _validate_manifest_digest(manifest: dict[str, Any]) -> None:
    observed = manifest.get("manifest_sha256")
    if not isinstance(observed, str):
        raise ValueError("baseline manifest is missing manifest_sha256")
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    expected = _sha256(_canonical_bytes(unsigned))
    if observed != expected:
        raise ValueError(
            f"baseline manifest digest mismatch: expected {expected}, observed {observed}"
        )


def write_legacy_baseline(output_dir: str | Path) -> Path:
    """Write a baseline to a new directory and refuse every overwrite."""
    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"baseline output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    baseline = build_legacy_baseline()
    for name, payload in baseline.artifacts.items():
        (destination / name).write_bytes(_artifact_bytes(payload))
    (destination / MANIFEST_FILENAME).write_bytes(
        _artifact_bytes(baseline.manifest)
    )
    return destination / MANIFEST_FILENAME


def load_legacy_baseline(input_dir: str | Path) -> LegacyBaseline:
    source = Path(input_dir)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"baseline input must be a non-symlink directory: {source}")
    manifest_path = source / MANIFEST_FILENAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(
            f"baseline manifest must be a non-symlink file: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("baseline manifest must be a JSON object")
    missing_fields = sorted(BASELINE_REQUIRED_FIELDS - set(manifest))
    if missing_fields:
        raise ValueError(
            f"baseline manifest is missing required fields: {missing_fields}"
        )
    _validate_manifest_digest(manifest)
    if manifest.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported baseline schema version: {manifest.get('schema_version')!r}"
        )
    artifact_entries = manifest.get("artifacts")
    if not isinstance(artifact_entries, dict):
        raise ValueError("baseline manifest artifacts must be an object")
    artifacts: dict[str, Any] = {}
    for name, entry in sorted(artifact_entries.items()):
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ValueError("baseline artifact entry is malformed")
        if (
            entry.get("path") != name
            or re.fullmatch(r"[A-Za-z0-9._-]+\.json", name) is None
        ):
            raise ValueError(f"baseline artifact path is not a local filename: {name!r}")
        artifact_path = source / name
        if artifact_path.is_symlink() or not artifact_path.is_file():
            raise ValueError(
                f"baseline artifact must be a non-symlink file: {artifact_path}"
            )
        observed_bytes = artifact_path.read_bytes()
        observed_digest = _sha256(observed_bytes)
        if observed_digest != entry.get("sha256"):
            raise ValueError(
                f"baseline artifact digest mismatch for {name}: "
                f"expected {entry.get('sha256')}, observed {observed_digest}"
            )
        if len(observed_bytes) != entry.get("bytes"):
            raise ValueError(f"baseline artifact byte count mismatch for {name}")
        artifacts[name] = json.loads(observed_bytes)
    return LegacyBaseline(manifest=manifest, artifacts=artifacts)


@dataclass(frozen=True, slots=True)
class ComparisonPolicy:
    mode: str = "exact"
    abs_tol: float = 1e-10
    rel_tol: float = 1e-9
    max_reported_differences: int = 200

    def __post_init__(self) -> None:
        if self.mode not in {"exact", "portable"}:
            raise ValueError("comparison mode must be 'exact' or 'portable'")
        if not math.isfinite(self.abs_tol) or self.abs_tol < 0.0:
            raise ValueError("abs_tol must be finite and nonnegative")
        if not math.isfinite(self.rel_tol) or self.rel_tol < 0.0:
            raise ValueError("rel_tol must be finite and nonnegative")
        if self.max_reported_differences < 1:
            raise ValueError("max_reported_differences must be positive")


def _path_key(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _summary(value: Any) -> Any:
    if isinstance(value, dict):
        return {"type": "object", "keys": len(value)}
    if isinstance(value, list):
        return {"type": "array", "items": len(value)}
    return value


def compare_json_documents(
    expected: Any,
    actual: Any,
    *,
    policy: ComparisonPolicy,
    root: str = "",
) -> tuple[list[dict[str, Any]], int]:
    """Compare JSON-compatible values while keeping structural fields exact."""
    differences: list[dict[str, Any]] = []
    total_differences = 0

    def record(path: str, kind: str, left: Any, right: Any, **extra: Any) -> None:
        nonlocal total_differences
        total_differences += 1
        if len(differences) < policy.max_reported_differences:
            item = {
                "path": path or "/",
                "kind": kind,
                "expected": _summary(left),
                "actual": _summary(right),
            }
            item.update(extra)
            differences.append(item)

    def visit(left: Any, right: Any, path: str) -> None:
        if type(left) is not type(right):
            record(path, "type_mismatch", left, right)
            return
        if isinstance(left, dict):
            left_keys = set(left)
            right_keys = set(right)
            for key in sorted(left_keys - right_keys):
                record(f"{path}/{_path_key(str(key))}", "missing_key", left[key], None)
            for key in sorted(right_keys - left_keys):
                record(f"{path}/{_path_key(str(key))}", "unexpected_key", None, right[key])
            for key in sorted(left_keys & right_keys):
                visit(left[key], right[key], f"{path}/{_path_key(str(key))}")
            return
        if isinstance(left, list):
            if len(left) != len(right):
                record(path, "length_mismatch", left, right)
            for index, (left_item, right_item) in enumerate(zip(left, right)):
                visit(left_item, right_item, f"{path}/{index}")
            return
        if isinstance(left, float):
            if policy.mode == "exact":
                equal = left.hex() == right.hex()
            else:
                equal = math.isclose(
                    left,
                    right,
                    abs_tol=policy.abs_tol,
                    rel_tol=policy.rel_tol,
                )
            if not equal:
                record(
                    path,
                    "float_mismatch",
                    left,
                    right,
                    abs_error=abs(right - left),
                )
            return
        if left != right:
            record(path, "value_mismatch", left, right)

    visit(expected, actual, root)
    return differences, total_differences


def runtime_environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
    }


def compare_to_legacy_baseline(
    expected_dir: str | Path,
    *,
    policy: ComparisonPolicy | None = None,
) -> dict[str, Any]:
    policy = policy or ComparisonPolicy()
    expected = load_legacy_baseline(expected_dir)
    actual = build_legacy_baseline()
    differences: list[dict[str, Any]] = []
    total_differences = 0

    def merge(items: list[dict[str, Any]], count: int) -> None:
        nonlocal total_differences
        remaining = policy.max_reported_differences - len(differences)
        if remaining > 0:
            differences.extend(items[:remaining])
        total_differences += count

    if policy.mode == "exact":
        items, count = compare_json_documents(
            expected.manifest,
            actual.manifest,
            policy=policy,
            root="/manifest",
        )
        merge(items, count)
    else:
        items, count = compare_json_documents(
            sorted(expected.manifest),
            sorted(actual.manifest),
            policy=ComparisonPolicy(mode="exact"),
            root="/manifest/keys",
        )
        merge(items, count)
        expected_contract = {
            key: expected.manifest[key]
            for key in (
                "schema_version",
                "baseline_id",
                "source_revision",
                "package_version",
                "contracts",
                "schemas",
                "limitations",
            )
        }
        actual_contract = {
            key: actual.manifest[key]
            for key in expected_contract
        }
        items, count = compare_json_documents(
            expected_contract,
            actual_contract,
            policy=ComparisonPolicy(mode="exact"),
            root="/manifest",
        )
        merge(items, count)
        expected_names = sorted(expected.manifest["artifacts"])
        actual_names = sorted(actual.manifest["artifacts"])
        items, count = compare_json_documents(
            expected_names,
            actual_names,
            policy=ComparisonPolicy(mode="exact"),
            root="/manifest/artifact_names",
        )
        merge(items, count)
        expected_artifact_contract = {
            name: {
                "keys": sorted(entry),
                "path": entry.get("path"),
                "semantic_type": entry.get("semantic_type"),
            }
            for name, entry in expected.manifest["artifacts"].items()
        }
        actual_artifact_contract = {
            name: {
                "keys": sorted(entry),
                "path": entry.get("path"),
                "semantic_type": entry.get("semantic_type"),
            }
            for name, entry in actual.manifest["artifacts"].items()
        }
        items, count = compare_json_documents(
            expected_artifact_contract,
            actual_artifact_contract,
            policy=ComparisonPolicy(mode="exact"),
            root="/manifest/artifacts",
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
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "baseline_id": expected.manifest["baseline_id"],
        "source_revision": expected.manifest["source_revision"],
        "mode": policy.mode,
        "abs_tol": policy.abs_tol if policy.mode == "portable" else 0.0,
        "rel_tol": policy.rel_tol if policy.mode == "portable" else 0.0,
        "passed": total_differences == 0,
        "total_differences": total_differences,
        "reported_differences": differences,
        "differences_truncated": total_differences > len(differences),
        "expected_manifest_sha256": expected.manifest["manifest_sha256"],
        "actual_manifest_sha256": actual.manifest["manifest_sha256"],
        "runtime_environment": runtime_environment(),
        "claim_boundary": "Compatibility conformance only; no scientific, production, or authority claim.",
    }
