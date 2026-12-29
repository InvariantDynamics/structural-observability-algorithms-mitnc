from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from collections.abc import Sequence
from typing import Any


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _peak_rss_bytes() -> int:
    maximum_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(maximum_rss)
    return int(maximum_rss * 1024)


def _workload_metadata(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    if name == "tiny-so-result.json":
        mof = payload["mof_record"]
        return {
            "node_count": len(mof["nodes"]),
            "affinity_elements": len(mof["nodes"]) ** 2,
        }
    if name == "synthetic-suite.json":
        return {
            "trial_count": len(payload["trials"]),
            "services_per_trial": payload["configuration"]["n_services"],
        }
    if name == "paired-generalization.json":
        return {"case_count": len(payload["cases"])}
    if name == "independent-provenance.json":
        return {
            "input_count": len(payload["inputs"]),
            "case_count": len(payload["cases"]),
        }
    raise ValueError(f"unsupported benchmark workload: {name!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", required=True)
    parser.add_argument("--warmups", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.warmups < 0:
        raise SystemExit("--warmups must be nonnegative")
    if args.iterations < 1:
        raise SystemExit("--iterations must be positive")

    worker_started_ns = time.perf_counter_ns()
    import_started_ns = time.perf_counter_ns()
    from .compatibility import build_legacy_artifact

    import_elapsed_ns = time.perf_counter_ns() - import_started_ns

    warmup_started_ns = time.perf_counter_ns()
    payload: dict[str, Any] | None = None
    for _ in range(args.warmups):
        payload = build_legacy_artifact(args.workload)
    warmup_elapsed_ns = time.perf_counter_ns() - warmup_started_ns

    hot_started_ns = time.perf_counter_ns()
    for _ in range(args.iterations):
        payload = build_legacy_artifact(args.workload)
    hot_elapsed_ns = time.perf_counter_ns() - hot_started_ns
    if payload is None:
        raise AssertionError("benchmark workload did not produce a payload")

    serialization_started_ns = time.perf_counter_ns()
    output_bytes = _canonical_bytes(payload)
    output_sha256 = hashlib.sha256(output_bytes).hexdigest()
    metadata = _workload_metadata(args.workload, payload)
    serialization_elapsed_ns = time.perf_counter_ns() - serialization_started_ns
    usage = resource.getrusage(resource.RUSAGE_SELF)

    result = {
        "worker_schema_version": "soa-legacy-b0-worker.v0.1",
        "workload": args.workload,
        "warmups": args.warmups,
        "iterations": args.iterations,
        "import_elapsed_ns": import_elapsed_ns,
        "warmup_elapsed_ns": warmup_elapsed_ns,
        "hot_elapsed_ns": hot_elapsed_ns,
        "hot_per_iteration_ns": hot_elapsed_ns / args.iterations,
        "serialization_elapsed_ns": serialization_elapsed_ns,
        "worker_total_elapsed_ns": time.perf_counter_ns() - worker_started_ns,
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "user_cpu_ns": round(usage.ru_utime * 1_000_000_000),
        "system_cpu_ns": round(usage.ru_stime * 1_000_000_000),
        "output_sha256": output_sha256,
        "output_bytes": len(output_bytes),
        "workload_metadata": metadata,
    }
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
