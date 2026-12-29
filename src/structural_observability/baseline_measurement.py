from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import sysconfig
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .compatibility import (
    ARTIFACT_TYPES,
    SOURCE_REVISION,
    ComparisonPolicy,
    compare_json_documents,
    compare_to_legacy_baseline,
    load_legacy_baseline,
)


B0_RECEIPT_SCHEMA_VERSION = "soa-legacy-b0-receipt.v0.1"
B0_SAMPLE_SCHEMA_VERSION = "soa-legacy-b0-sample.v0.1"
B0_REPRODUCIBILITY_SCHEMA_VERSION = "soa-legacy-b0-reproducibility.v0.1"
B0_RECEIPT_FILENAME = "receipt.json"
B0_RAW_SAMPLES_FILENAME = "raw-samples.jsonl"
B0_SCHEMA_NAMES = (
    "legacy_b0_receipt_v0_1.schema.json",
    "legacy_b0_reproducibility_v0_1.schema.json",
    "legacy_b0_sample_v0_1.schema.json",
)
BENCHMARK_WORKLOADS = {
    "tiny-so-result.json": {"iterations": 25},
    "synthetic-suite.json": {"iterations": 1},
    "paired-generalization.json": {"iterations": 2},
    "independent-provenance.json": {"iterations": 1},
}
BENCHMARK_CHILD_ENVIRONMENT = {
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
LEGACY_RUNTIME_EXCLUSIONS = frozenset(
    {
        "src/structural_observability/cli.py",
        "src/structural_observability/compatibility.py",
        "src/structural_observability/contract_surface.py",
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


def _file_receipt(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required lock file must be a non-symlink file: {path}")
    payload = path.read_bytes()
    return {
        "path": path.name,
        "sha256": _sha256(payload),
        "bytes": len(payload),
    }


def _run_text(command: list[str], *, cwd: Path) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return completed.stdout.strip()


def _git_source_state(project_root: Path) -> dict[str, Any]:
    git_head = _run_text(["git", "rev-parse", "HEAD"], cwd=project_root)
    ancestor_check = subprocess.run(
        ["git", "merge-base", "--is-ancestor", SOURCE_REVISION, git_head],
        cwd=project_root,
        capture_output=True,
        timeout=30,
    )
    if ancestor_check.returncode not in {0, 1}:
        raise RuntimeError("could not evaluate baseline revision ancestry")
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=project_root,
        check=True,
        capture_output=True,
        timeout=30,
    ).stdout
    dirty_entries = [
        item.decode("utf-8", errors="replace")
        for item in status.split(b"\0")
        if item
    ]
    source_files = sorted(
        [
            *project_root.glob("src/structural_observability/**/*.py"),
            *project_root.glob("src/structural_observability/schemas/*.json"),
            project_root / "pyproject.toml",
            project_root / "uv.lock",
        ],
        key=lambda item: str(item.relative_to(project_root)),
    )
    source_file_sha256 = {
        str(path.relative_to(project_root)): _sha256(path.read_bytes())
        for path in source_files
        if path.is_file() and not path.is_symlink()
    }
    legacy_paths_text = _run_text(
        [
            "git",
            "ls-tree",
            "-r",
            "--name-only",
            SOURCE_REVISION,
            "--",
            "src/structural_observability",
        ],
        cwd=project_root,
    )
    legacy_paths = [
        path
        for path in legacy_paths_text.splitlines()
        if path and path not in LEGACY_RUNTIME_EXCLUSIONS
    ]
    baseline_file_sha256: dict[str, str] = {}
    observed_legacy_file_sha256: dict[str, str | None] = {}
    for relative_path in legacy_paths:
        baseline_bytes = subprocess.run(
            ["git", "show", f"{SOURCE_REVISION}:{relative_path}"],
            cwd=project_root,
            check=True,
            capture_output=True,
            timeout=30,
        ).stdout
        baseline_file_sha256[relative_path] = _sha256(baseline_bytes)
        observed_path = project_root / relative_path
        if observed_path.is_file() and not observed_path.is_symlink():
            observed_legacy_file_sha256[relative_path] = _sha256(
                observed_path.read_bytes()
            )
        else:
            observed_legacy_file_sha256[relative_path] = None
    legacy_mismatches = [
        path
        for path in legacy_paths
        if observed_legacy_file_sha256[path] != baseline_file_sha256[path]
    ]
    return {
        "expected_baseline_revision": SOURCE_REVISION,
        "git_head": git_head,
        "head_equals_baseline_revision": git_head == SOURCE_REVISION,
        "baseline_revision_is_ancestor": ancestor_check.returncode == 0,
        "legacy_runtime_exclusions": sorted(LEGACY_RUNTIME_EXCLUSIONS),
        "legacy_runtime_file_count": len(legacy_paths),
        "legacy_runtime_matches_baseline": not legacy_mismatches,
        "legacy_runtime_mismatches": legacy_mismatches,
        "baseline_legacy_runtime_sha256": _sha256(
            _canonical_bytes(baseline_file_sha256)
        ),
        "observed_legacy_runtime_sha256": _sha256(
            _canonical_bytes(observed_legacy_file_sha256)
        ),
        "worktree_clean": not dirty_entries,
        "dirty_entries": dirty_entries,
        "git_status_porcelain_sha256": _sha256(status),
        "runtime_source_file_count": len(source_file_sha256),
        "runtime_source_tree_sha256": _sha256(
            _canonical_bytes(source_file_sha256)
        ),
        "runtime_source_files": source_file_sha256,
    }


def _optional_command(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    value = completed.stdout.strip()
    return value or None


def _cpu_identity() -> dict[str, Any]:
    cpu_model: str | None = None
    model_identifier: str | None = None
    if sys.platform == "darwin":
        cpu_model = _optional_command(["sysctl", "-n", "machdep.cpu.brand_string"])
        model_identifier = _optional_command(["sysctl", "-n", "hw.model"])
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[-1].strip()
                    break
    return {
        "cpu_model": cpu_model or platform.processor() or "unknown",
        "model_identifier": model_identifier,
        "logical_cpu_count": os.cpu_count(),
    }


def _numpy_build_identity() -> dict[str, Any]:
    config = getattr(np.__config__, "CONFIG", {})
    dependencies = config.get("Build Dependencies", {})

    def dependency(name: str) -> dict[str, Any]:
        value = dependencies.get(name, {})
        return {
            "name": str(value.get("name", "unknown")),
            "found": bool(value.get("found", False)),
            "version": str(value.get("version", "unknown")),
            "detection_method": str(value.get("detection method", "unknown")),
        }

    simd = config.get("SIMD Extensions", {})
    machine = config.get("Machine Information", {}).get("host", {})
    return {
        "blas": dependency("blas"),
        "lapack": dependency("lapack"),
        "machine": {
            "cpu": str(machine.get("cpu", "unknown")),
            "family": str(machine.get("family", "unknown")),
            "endian": str(machine.get("endian", sys.byteorder)),
            "system": str(machine.get("system", platform.system().lower())),
        },
        "simd": {
            "baseline": list(simd.get("baseline", [])),
            "found": list(simd.get("found", [])),
            "not_found": list(simd.get("not found", [])),
        },
    }


def collect_environment() -> dict[str, Any]:
    uv_path = shutil.which("uv")
    uv_version = _optional_command([uv_path, "--version"]) if uv_path else None
    environment = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_abi": sysconfig.get_config_var("SOABI") or "unknown",
        "numpy_version": np.__version__,
        "os_system": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "byteorder": sys.byteorder,
        "cpu": _cpu_identity(),
        "numpy_build": _numpy_build_identity(),
        "uv_version": uv_version or "unavailable",
        "thread_environment": {
            key: os.environ.get(key)
            for key in BENCHMARK_CHILD_ENVIRONMENT
        },
    }
    environment["fingerprint_sha256"] = _sha256(_canonical_bytes(environment))
    return environment


def snapshot_public_api() -> dict[str, Any]:
    import structural_observability as package

    exports: dict[str, Any] = {}
    for name in sorted(package.__all__):
        value = getattr(package, name)
        if inspect.isclass(value):
            kind = "class"
        elif callable(value):
            kind = "callable"
        else:
            kind = "value"
        try:
            signature = str(inspect.signature(value)) if callable(value) else None
        except (TypeError, ValueError):
            signature = None
        exports[name] = {
            "kind": kind,
            "signature": signature,
            "module": getattr(value, "__module__", type(value).__module__),
        }
    return {
        "module": "structural_observability",
        "exports": exports,
        "snapshot_sha256": _sha256(_canonical_bytes(exports)),
    }


def _child_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(BENCHMARK_CHILD_ENVIRONMENT)
    return environment


def _semantic_cli_summary(payload: dict[str, Any]) -> dict[str, Any]:
    summary = {
        "top_level_keys": sorted(payload),
    }
    for key in (
        "schema_version",
        "suite_id",
        "pilot_id",
        "baseline_id",
        "mode",
        "passed",
        "total_differences",
    ):
        if key in payload:
            summary[key] = payload[key]
    if isinstance(payload.get("aggregate"), dict):
        summary["aggregate_n_trials"] = payload["aggregate"].get("n_trials")
    if isinstance(payload.get("cases"), list):
        summary["case_count"] = len(payload["cases"])
    if isinstance(payload.get("inputs"), list):
        summary["input_count"] = len(payload["inputs"])
    return summary


def snapshot_cli_contract(
    expected_baseline_dir: Path,
    *,
    project_root: Path,
) -> dict[str, Any]:
    cases = {
        "run_suite": {
            "argv": [
                "run-suite",
                "--n-trials",
                "1",
                "--base-seed",
                "202",
                "--n-services",
                "10",
                "--json",
            ],
            "expected_exit_code": 0,
            "stdout_kind": "json",
        },
        "paired_generalization": {
            "argv": ["run-paired-generalization-v0.1", "--json"],
            "expected_exit_code": 0,
            "stdout_kind": "json",
        },
        "independent_provenance": {
            "argv": ["run-independent-provenance-v0.1", "--json"],
            "expected_exit_code": 0,
            "stdout_kind": "json",
        },
        "exact_legacy_comparison": {
            "argv": [
                "compare-legacy-baseline-v0.1",
                "--expected",
                str(expected_baseline_dir),
                "--mode",
                "exact",
                "--json",
            ],
            "expected_exit_code": 0,
            "stdout_kind": "json",
        },
        "invalid_trial_count": {
            "argv": ["run-suite", "--n-trials", "0"],
            "expected_exit_code": 1,
            "stdout_kind": "empty",
        },
        "invalid_service_count": {
            "argv": ["run-suite", "--n-services", "1"],
            "expected_exit_code": 1,
            "stdout_kind": "empty",
        },
    }
    records: dict[str, Any] = {}
    for case_name, case in cases.items():
        arguments = case["argv"]
        completed = subprocess.run(
            [sys.executable, "-m", "structural_observability.cli", *arguments],
            cwd=project_root,
            env=_child_environment(),
            capture_output=True,
            timeout=120,
        )
        if completed.returncode != case["expected_exit_code"]:
            raise RuntimeError(
                f"CLI contract case {case_name!r} returned exit "
                f"{completed.returncode}, expected {case['expected_exit_code']}: "
                f"{completed.stderr.decode(errors='replace')}"
            )
        if case["stdout_kind"] == "json":
            payload = json.loads(completed.stdout)
            stdout_json_sha256: str | None = _sha256(_canonical_bytes(payload))
            semantic_summary: dict[str, Any] | None = _semantic_cli_summary(payload)
        else:
            if completed.stdout:
                raise RuntimeError(
                    f"CLI contract case {case_name!r} unexpectedly wrote stdout"
                )
            stdout_json_sha256 = None
            semantic_summary = None
        recorded_arguments = list(arguments)
        if case_name == "exact_legacy_comparison":
            recorded_arguments[2] = "<expected-baseline-dir>"
        records[case_name] = {
            "argv": recorded_arguments,
            "expected_exit_code": case["expected_exit_code"],
            "exit_code": completed.returncode,
            "stdout_kind": case["stdout_kind"],
            "stdout_sha256": _sha256(completed.stdout),
            "stdout_json_sha256": stdout_json_sha256,
            "stdout_bytes": len(completed.stdout),
            "stderr_sha256": _sha256(completed.stderr),
            "stderr_bytes": len(completed.stderr),
            "semantic_summary": semantic_summary,
        }
    return {
        "cases": records,
        "snapshot_sha256": _sha256(_canonical_bytes(records)),
    }


def _run_benchmark_sample(
    workload: str,
    *,
    sample_index: int,
    warmups: int,
    iterations: int,
    expected_output_sha256: str,
    project_root: Path,
) -> dict[str, Any]:
    started_ns = time.perf_counter_ns()
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "structural_observability.benchmark_worker",
            "--workload",
            workload,
            "--warmups",
            str(warmups),
            "--iterations",
            str(iterations),
        ],
        cwd=project_root,
        env=_child_environment(),
        capture_output=True,
        timeout=300,
    )
    process_elapsed_ns = time.perf_counter_ns() - started_ns
    if completed.returncode != 0:
        raise RuntimeError(
            f"benchmark worker {workload!r} failed with exit "
            f"{completed.returncode}: {completed.stderr.decode(errors='replace')}"
        )
    worker = json.loads(completed.stdout)
    if worker["output_sha256"] != expected_output_sha256:
        raise ValueError(
            f"benchmark output drift for {workload}: expected "
            f"{expected_output_sha256}, observed {worker['output_sha256']}"
        )
    return {
        "schema_version": B0_SAMPLE_SCHEMA_VERSION,
        **worker,
        "sample_index": sample_index,
        "parent_process_elapsed_ns": process_elapsed_ns,
        "child_exit_code": completed.returncode,
        "expected_output_sha256": expected_output_sha256,
    }


def _distribution(values: list[int | float]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "min": ordered[0],
        "median": float(statistics.median(ordered)),
        "mean": float(statistics.fmean(ordered)),
        "p95_nearest_rank": ordered[p95_index],
        "max": ordered[-1],
    }


def _summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    by_workload: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        by_workload.setdefault(sample["workload"], []).append(sample)
    summary: dict[str, Any] = {}
    for workload, workload_samples in sorted(by_workload.items()):
        output_digests = sorted({item["output_sha256"] for item in workload_samples})
        metadata_values = {
            _sha256(_canonical_bytes(item["workload_metadata"]))
            for item in workload_samples
        }
        if len(output_digests) != 1 or len(metadata_values) != 1:
            raise ValueError(f"benchmark samples are internally inconsistent for {workload}")
        first = workload_samples[0]
        summary[workload] = {
            "sample_count": len(workload_samples),
            "warmups": first["warmups"],
            "iterations": first["iterations"],
            "output_sha256": output_digests[0],
            "workload_metadata": first["workload_metadata"],
            "timing_ns": {
                field: _distribution([item[field] for item in workload_samples])
                for field in (
                    "parent_process_elapsed_ns",
                    "import_elapsed_ns",
                    "warmup_elapsed_ns",
                    "hot_elapsed_ns",
                    "hot_per_iteration_ns",
                    "serialization_elapsed_ns",
                    "worker_total_elapsed_ns",
                    "user_cpu_ns",
                    "system_cpu_ns",
                )
            },
            "process_peak_rss_bytes": _distribution(
                [item["process_peak_rss_bytes"] for item in workload_samples]
            ),
        }
    return summary


def _b0_schema_digests() -> dict[str, str]:
    schema_root = Path(__file__).parent / "schemas"
    return {
        name: _sha256((schema_root / name).read_bytes())
        for name in B0_SCHEMA_NAMES
    }


def _qualification(
    source_state: dict[str, Any],
    *,
    environment_kind: str,
) -> dict[str, Any]:
    if not source_state["baseline_revision_is_ancestor"]:
        status = "unqualified_revision_mismatch"
    elif not source_state["legacy_runtime_matches_baseline"]:
        status = "unqualified_legacy_source_mismatch"
    elif not source_state["worktree_clean"]:
        status = "unqualified_dirty_worktree"
    else:
        status = "qualified_reference_candidate"
    return {
        "status": status,
        "baseline_revision_is_ancestor": source_state[
            "baseline_revision_is_ancestor"
        ],
        "legacy_runtime_matches_baseline": source_state[
            "legacy_runtime_matches_baseline"
        ],
        "worktree_clean": source_state["worktree_clean"],
        "environment_kind": environment_kind,
        "isolated_locked_environment": environment_kind == "isolated_locked",
        "fresh_environment_count": 1,
    }


def build_legacy_b0_receipt(
    expected_baseline_dir: str | Path,
    *,
    project_root: str | Path,
    samples_per_workload: int = 7,
    warmups_per_process: int = 1,
    workloads: tuple[str, ...] | None = None,
    environment_kind: str = "ambient",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if samples_per_workload < 1:
        raise ValueError("samples_per_workload must be positive")
    if warmups_per_process < 0:
        raise ValueError("warmups_per_process must be nonnegative")
    if environment_kind not in {"ambient", "isolated_locked"}:
        raise ValueError("environment_kind must be 'ambient' or 'isolated_locked'")
    root = Path(project_root).resolve()
    baseline_dir = Path(expected_baseline_dir).resolve()
    selected_workloads = workloads or tuple(BENCHMARK_WORKLOADS)
    unknown = sorted(set(selected_workloads) - set(BENCHMARK_WORKLOADS))
    if unknown:
        raise ValueError(f"unknown benchmark workloads: {unknown}")
    if not selected_workloads:
        raise ValueError("at least one benchmark workload is required")

    baseline = load_legacy_baseline(baseline_dir)
    preflight = compare_to_legacy_baseline(
        baseline_dir,
        policy=ComparisonPolicy(mode="exact"),
    )
    if not preflight["passed"]:
        raise ValueError("exact legacy compatibility preflight failed")
    source_state = _git_source_state(root)
    expected_output_sha256 = {
        workload: _sha256(_canonical_bytes(baseline.artifacts[workload]))
        for workload in selected_workloads
    }

    raw_samples: list[dict[str, Any]] = []
    for workload in selected_workloads:
        iterations = BENCHMARK_WORKLOADS[workload]["iterations"]
        for sample_index in range(samples_per_workload):
            raw_samples.append(
                _run_benchmark_sample(
                    workload,
                    sample_index=sample_index,
                    warmups=warmups_per_process,
                    iterations=iterations,
                    expected_output_sha256=expected_output_sha256[workload],
                    project_root=root,
                )
            )

    raw_bytes = b"".join(_artifact_bytes(sample) for sample in raw_samples)
    benchmark_configuration = {
        "samples_per_workload": samples_per_workload,
        "warmups_per_process": warmups_per_process,
        "workloads": {
            workload: {
                **BENCHMARK_WORKLOADS[workload],
                "semantic_type": ARTIFACT_TYPES[workload],
                "expected_output_sha256": expected_output_sha256[workload],
            }
            for workload in selected_workloads
        },
        "child_environment_overrides": dict(BENCHMARK_CHILD_ENVIRONMENT),
    }
    unsigned_receipt: dict[str, Any] = {
        "schema_version": B0_RECEIPT_SCHEMA_VERSION,
        "receipt_id": f"soa-b0-{uuid.uuid4()}",
        "measured_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "baseline": {
            "baseline_id": baseline.manifest["baseline_id"],
            "source_revision": baseline.manifest["source_revision"],
            "manifest_sha256": baseline.manifest["manifest_sha256"],
        },
        "source_state": source_state,
        "dependency_locks": {
            "pyproject.toml": _file_receipt(root / "pyproject.toml"),
            "uv.lock": _file_receipt(root / "uv.lock"),
        },
        "environment": collect_environment(),
        "api_contract": snapshot_public_api(),
        "cli_contract": snapshot_cli_contract(
            baseline_dir,
            project_root=root,
        ),
        "benchmark_configuration": benchmark_configuration,
        "benchmark_summary": _summarize_samples(raw_samples),
        "raw_samples_artifact": {
            "path": B0_RAW_SAMPLES_FILENAME,
            "sha256": _sha256(raw_bytes),
            "bytes": len(raw_bytes),
            "records": len(raw_samples),
            "schema_version": B0_SAMPLE_SCHEMA_VERSION,
        },
        "preflight_compatibility": {
            "mode": preflight["mode"],
            "passed": preflight["passed"],
            "total_differences": preflight["total_differences"],
        },
        "qualification": _qualification(
            source_state,
            environment_kind=environment_kind,
        ),
        "limitations": [
            "This receipt is descriptive compatibility and performance measurement, not production qualification.",
            "Process peak RSS includes interpreter, imports, warmup, execution, and serialization.",
            "Timing distributions are machine- and environment-specific and are not scientific evidence.",
            "A dirty worktree or revision mismatch prevents reference B0 qualification.",
        ],
        "claim_boundary": "B0 engineering measurement only; no manifold, scientific, production, or authority claim.",
    }
    unsigned_receipt["source_state"]["b0_schema_sha256"] = _b0_schema_digests()
    receipt = dict(unsigned_receipt)
    receipt["receipt_sha256"] = _sha256(_canonical_bytes(unsigned_receipt))
    return receipt, raw_samples


def write_legacy_b0_receipt(
    expected_baseline_dir: str | Path,
    output_dir: str | Path,
    *,
    project_root: str | Path,
    samples_per_workload: int = 7,
    warmups_per_process: int = 1,
    workloads: tuple[str, ...] | None = None,
    environment_kind: str = "ambient",
) -> Path:
    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"B0 output already exists: {destination}")
    receipt, raw_samples = build_legacy_b0_receipt(
        expected_baseline_dir,
        project_root=project_root,
        samples_per_workload=samples_per_workload,
        warmups_per_process=warmups_per_process,
        workloads=workloads,
        environment_kind=environment_kind,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    raw_bytes = b"".join(_artifact_bytes(sample) for sample in raw_samples)
    (destination / B0_RAW_SAMPLES_FILENAME).write_bytes(raw_bytes)
    (destination / B0_RECEIPT_FILENAME).write_bytes(_artifact_bytes(receipt))
    return destination / B0_RECEIPT_FILENAME


def load_legacy_b0_receipt(
    input_dir: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = Path(input_dir)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"B0 input must be a non-symlink directory: {source}")
    receipt_path = source / B0_RECEIPT_FILENAME
    raw_path = source / B0_RAW_SAMPLES_FILENAME
    for path in (receipt_path, raw_path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"B0 artifact must be a non-symlink file: {path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema_version") != B0_RECEIPT_SCHEMA_VERSION:
        raise ValueError(f"unsupported B0 receipt schema: {receipt.get('schema_version')!r}")
    observed_receipt_digest = receipt.get("receipt_sha256")
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256", None)
    expected_receipt_digest = _sha256(_canonical_bytes(unsigned))
    if observed_receipt_digest != expected_receipt_digest:
        raise ValueError("B0 receipt self-digest mismatch")
    raw_bytes = raw_path.read_bytes()
    artifact = receipt["raw_samples_artifact"]
    if artifact.get("sha256") != _sha256(raw_bytes):
        raise ValueError("B0 raw-samples digest mismatch")
    if artifact.get("bytes") != len(raw_bytes):
        raise ValueError("B0 raw-samples byte count mismatch")
    samples = [json.loads(line) for line in raw_bytes.splitlines() if line]
    if artifact.get("records") != len(samples):
        raise ValueError("B0 raw-samples record count mismatch")
    return receipt, samples


def _benchmark_contract(receipt: dict[str, Any]) -> dict[str, Any]:
    return {
        workload: {
            "sample_count": summary["sample_count"],
            "warmups": summary["warmups"],
            "iterations": summary["iterations"],
            "output_sha256": summary["output_sha256"],
            "workload_metadata": summary["workload_metadata"],
        }
        for workload, summary in receipt["benchmark_summary"].items()
    }


def compare_legacy_b0_receipts(
    left_dir: str | Path,
    right_dir: str | Path,
) -> dict[str, Any]:
    left, _ = load_legacy_b0_receipt(left_dir)
    right, _ = load_legacy_b0_receipt(right_dir)
    left_invariants = {
        "baseline": left["baseline"],
        "source_state": left["source_state"],
        "dependency_locks": left["dependency_locks"],
        "environment": left["environment"],
        "api_contract": left["api_contract"],
        "cli_contract": left["cli_contract"],
        "benchmark_configuration": left["benchmark_configuration"],
        "benchmark_contract": _benchmark_contract(left),
    }
    right_invariants = {
        "baseline": right["baseline"],
        "source_state": right["source_state"],
        "dependency_locks": right["dependency_locks"],
        "environment": right["environment"],
        "api_contract": right["api_contract"],
        "cli_contract": right["cli_contract"],
        "benchmark_configuration": right["benchmark_configuration"],
        "benchmark_contract": _benchmark_contract(right),
    }
    differences, total_differences = compare_json_documents(
        left_invariants,
        right_invariants,
        policy=ComparisonPolicy(mode="exact"),
    )
    if left["receipt_id"] == right["receipt_id"]:
        total_differences += 1
        differences.append(
            {
                "path": "/receipt_id",
                "kind": "duplicate_receipt_identity",
                "expected": "distinct independently generated receipt",
                "actual": left["receipt_id"],
            }
        )
    performance_ratios: dict[str, Any] = {}
    for workload in sorted(
        set(left["benchmark_summary"]) & set(right["benchmark_summary"])
    ):
        left_summary = left["benchmark_summary"][workload]
        right_summary = right["benchmark_summary"][workload]

        def ratio(right_value: float, left_value: float) -> float | None:
            return right_value / left_value if left_value > 0.0 else None

        performance_ratios[workload] = {
            "hot_per_iteration_median_ratio": ratio(
                right_summary["timing_ns"]["hot_per_iteration_ns"]["median"],
                left_summary["timing_ns"]["hot_per_iteration_ns"]["median"],
            ),
            "process_elapsed_median_ratio": ratio(
                right_summary["timing_ns"]["parent_process_elapsed_ns"]["median"],
                left_summary["timing_ns"]["parent_process_elapsed_ns"]["median"],
            ),
            "peak_rss_median_ratio": ratio(
                right_summary["process_peak_rss_bytes"]["median"],
                left_summary["process_peak_rss_bytes"]["median"],
            ),
        }
    passed = total_differences == 0
    qualified = passed and all(
        receipt["qualification"]["status"] == "qualified_reference_candidate"
        and receipt["qualification"]["isolated_locked_environment"] is True
        for receipt in (left, right)
    )
    if qualified:
        qualification_status = "qualified_reproducible_reference"
    elif passed:
        qualification_status = "semantic_reproduction_passed_but_unqualified"
    else:
        qualification_status = "reproduction_failed"
    return {
        "schema_version": B0_REPRODUCIBILITY_SCHEMA_VERSION,
        "left_receipt_id": left["receipt_id"],
        "right_receipt_id": right["receipt_id"],
        "passed": passed,
        "qualified": qualified,
        "qualification_status": qualification_status,
        "total_differences": total_differences,
        "reported_differences": differences,
        "performance_ratios": performance_ratios,
        "claim_boundary": "Semantic/environment reproducibility comparison; timing ratios are descriptive and non-gating.",
    }


def write_json_no_overwrite(output_path: str | Path, payload: Any) -> Path:
    destination = Path(output_path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(_artifact_bytes(payload))
    return destination
