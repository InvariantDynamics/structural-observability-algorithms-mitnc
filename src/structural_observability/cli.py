from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .baseline_measurement import (
    BENCHMARK_WORKLOADS,
    compare_legacy_b0_receipts,
    write_json_no_overwrite,
    write_legacy_b0_receipt,
)
from .compatibility import (
    ComparisonPolicy,
    compare_to_legacy_baseline,
    write_legacy_baseline,
)
from .contract_surface import (
    compare_to_legacy_contract_surface,
    write_legacy_contract_surface,
)
from .independent_provenance import (
    paired_frame_independent_provenance_pilot,
    write_paired_frame_independent_provenance_pilot,
)
from .paired_generalization import (
    paired_frame_generalization_suite,
    write_paired_frame_generalization_suite,
)
from .m0_completion import write_m0_completion_receipt
from .reporting import suite_report, trials_to_csv, trials_to_jsonl, write_suite_exports
from .suite import run_suite


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="structural-observability",
        description="Structural Observability reference implementation command line interface.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_suite_parser = subparsers.add_parser(
        "run-suite",
        help="Run the deterministic synthetic SOA suite and emit report artifacts.",
    )
    run_suite_parser.add_argument("--n-trials", type=int, default=1, help="Trials per scenario slice.")
    run_suite_parser.add_argument("--base-seed", type=int, default=202, help="Base deterministic seed.")
    run_suite_parser.add_argument("--n-services", type=int, default=24, help="Number of services in each synthetic graph.")
    run_suite_parser.add_argument("--ci-seed", type=int, default=0, help="Seed for bootstrap confidence intervals.")
    run_suite_parser.add_argument("--out", type=Path, default=None, help="Output directory for report files.")
    run_suite_parser.add_argument("--json", action="store_true", help="Print suite_report.json payload to stdout.")
    run_suite_parser.add_argument("--jsonl", action="store_true", help="Print trial JSONL payload to stdout.")
    run_suite_parser.add_argument("--csv", action="store_true", help="Print trial CSV payload to stdout.")
    paired_parser = subparsers.add_parser(
        "run-paired-generalization-v0.1",
        help="Emit the deterministic paired-frame generalization suite",
    )
    paired_parser.add_argument("--out", type=Path, default=None)
    paired_parser.add_argument("--json", action="store_true")
    pilot_parser = subparsers.add_parser(
        "run-independent-provenance-v0.1",
        help="Emit the deterministic paired-frame independent-provenance pilot",
    )
    pilot_parser.add_argument("--out", type=Path, default=None)
    pilot_parser.add_argument("--json", action="store_true")
    freeze_parser = subparsers.add_parser(
        "freeze-legacy-baseline-v0.1",
        help="Write the immutable SOA v0.x compatibility baseline to a new directory.",
    )
    freeze_parser.add_argument("--out", type=Path, required=True)
    freeze_parser.add_argument("--json", action="store_true")
    compare_parser = subparsers.add_parser(
        "compare-legacy-baseline-v0.1",
        help="Compare the current SOA v0.x producers with a frozen compatibility baseline.",
    )
    compare_parser.add_argument("--expected", type=Path, required=True)
    compare_parser.add_argument(
        "--mode",
        choices=("exact", "portable"),
        default="exact",
        help="Use exact JSON comparison or tolerance-bounded float comparison.",
    )
    compare_parser.add_argument("--abs-tol", type=float, default=1e-10)
    compare_parser.add_argument("--rel-tol", type=float, default=1e-9)
    compare_parser.add_argument("--json", action="store_true")
    b0_parser = subparsers.add_parser(
        "benchmark-legacy-b0-v0.1",
        help="Measure a no-overwrite candidate B0 receipt for the legacy SOA path.",
    )
    b0_parser.add_argument("--expected", type=Path, required=True)
    b0_parser.add_argument("--out", type=Path, required=True)
    b0_parser.add_argument("--project-root", type=Path, default=Path.cwd())
    b0_parser.add_argument("--samples", type=int, default=7)
    b0_parser.add_argument("--warmups", type=int, default=1)
    b0_parser.add_argument(
        "--environment-kind",
        choices=("ambient", "isolated_locked"),
        default="ambient",
    )
    b0_parser.add_argument(
        "--workload",
        action="append",
        choices=tuple(BENCHMARK_WORKLOADS),
        dest="workloads",
    )
    b0_parser.add_argument("--json", action="store_true")
    b0_compare_parser = subparsers.add_parser(
        "compare-legacy-b0-receipts-v0.1",
        help="Compare semantic/environment invariants from two B0 receipts.",
    )
    b0_compare_parser.add_argument("--left", type=Path, required=True)
    b0_compare_parser.add_argument("--right", type=Path, required=True)
    b0_compare_parser.add_argument("--out", type=Path, default=None)
    b0_compare_parser.add_argument("--require-qualified", action="store_true")
    b0_compare_parser.add_argument("--json", action="store_true")
    contract_freeze_parser = subparsers.add_parser(
        "freeze-legacy-contract-surface-v0.1",
        help="Write immutable legacy API signatures and CLI golden behavior.",
    )
    contract_freeze_parser.add_argument("--baseline", type=Path, required=True)
    contract_freeze_parser.add_argument("--out", type=Path, required=True)
    contract_freeze_parser.add_argument(
        "--project-root", type=Path, default=Path.cwd()
    )
    contract_freeze_parser.add_argument("--json", action="store_true")
    contract_compare_parser = subparsers.add_parser(
        "compare-legacy-contract-surface-v0.1",
        help="Compare current API and CLI behavior with the frozen surface.",
    )
    contract_compare_parser.add_argument("--expected", type=Path, required=True)
    contract_compare_parser.add_argument("--baseline", type=Path, required=True)
    contract_compare_parser.add_argument(
        "--project-root", type=Path, default=Path.cwd()
    )
    contract_compare_parser.add_argument("--json", action="store_true")
    m0_parser = subparsers.add_parser(
        "emit-m0-completion-receipt-v0.1",
        help="Bind the frozen baseline, contracts, B0 evidence, and M0 gates.",
    )
    m0_parser.add_argument("--baseline", type=Path, required=True)
    m0_parser.add_argument("--contract", type=Path, required=True)
    m0_parser.add_argument("--left-b0", type=Path, required=True)
    m0_parser.add_argument("--right-b0", type=Path, required=True)
    m0_parser.add_argument("--b0-comparison", type=Path, required=True)
    m0_parser.add_argument("--project-root", type=Path, default=Path.cwd())
    m0_parser.add_argument("--out", type=Path, required=True)
    m0_parser.add_argument("--require-qualified", action="store_true")
    m0_parser.add_argument("--json", action="store_true")
    return parser


def _run_suite_command(args: argparse.Namespace) -> int:
    if args.n_trials < 1:
        raise SystemExit("--n-trials must be at least 1")
    if args.n_services < 2:
        raise SystemExit("--n-services must be at least 2")

    suite = run_suite(n_trials=args.n_trials, base_seed=args.base_seed, n_services=args.n_services)
    report = suite_report(suite, ci_seed=args.ci_seed)

    if args.out is not None:
        write_suite_exports(suite, args.out, ci_seed=args.ci_seed)

    emitted = False
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        emitted = True
    if args.jsonl:
        sys.stdout.write(trials_to_jsonl(suite.trials))
        emitted = True
    if args.csv:
        sys.stdout.write(trials_to_csv(suite.trials))
        emitted = True
    if not emitted and args.out is None:
        sys.stdout.write(json.dumps(report["aggregate"], indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-suite":
        return _run_suite_command(args)
    if args.command == "run-paired-generalization-v0.1":
        suite = paired_frame_generalization_suite()
        if args.out is not None:
            write_paired_frame_generalization_suite(args.out)
        if args.json or args.out is None:
            sys.stdout.write(
                json.dumps(suite, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        return 0
    if args.command == "run-independent-provenance-v0.1":
        pilot = paired_frame_independent_provenance_pilot()
        if args.out is not None:
            write_paired_frame_independent_provenance_pilot(args.out)
        if args.json or args.out is None:
            sys.stdout.write(
                json.dumps(pilot, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        return 0
    if args.command == "freeze-legacy-baseline-v0.1":
        try:
            manifest_path = write_legacy_baseline(args.out)
        except FileExistsError as exc:
            raise SystemExit(str(exc)) from exc
        if args.json:
            sys.stdout.write(manifest_path.read_text(encoding="utf-8"))
        else:
            sys.stdout.write(f"wrote immutable legacy baseline: {manifest_path}\n")
        return 0
    if args.command == "compare-legacy-baseline-v0.1":
        try:
            policy = ComparisonPolicy(
                mode=args.mode,
                abs_tol=args.abs_tol,
                rel_tol=args.rel_tol,
            )
            result = compare_to_legacy_baseline(args.expected, policy=policy)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        if args.json:
            sys.stdout.write(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        else:
            status = "PASS" if result["passed"] else "FAIL"
            sys.stdout.write(
                f"{status} {result['mode']} legacy compatibility comparison: "
                f"{result['total_differences']} difference(s)\n"
            )
        return 0 if result["passed"] else 1
    if args.command == "benchmark-legacy-b0-v0.1":
        try:
            receipt_path = write_legacy_b0_receipt(
                args.expected,
                args.out,
                project_root=args.project_root,
                samples_per_workload=args.samples,
                warmups_per_process=args.warmups,
                workloads=tuple(args.workloads) if args.workloads else None,
                environment_kind=args.environment_kind,
            )
        except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        if args.json:
            sys.stdout.write(receipt_path.read_text(encoding="utf-8"))
        else:
            sys.stdout.write(f"wrote candidate B0 receipt: {receipt_path}\n")
        return 0
    if args.command == "compare-legacy-b0-receipts-v0.1":
        try:
            result = compare_legacy_b0_receipts(args.left, args.right)
            if args.out is not None:
                write_json_no_overwrite(args.out, result)
        except (FileExistsError, FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        if args.json or args.out is None:
            sys.stdout.write(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        else:
            status = result["qualification_status"]
            sys.stdout.write(
                f"B0 reproducibility comparison: {status}; "
                f"{result['total_differences']} difference(s)\n"
            )
        accepted = result["qualified"] if args.require_qualified else result["passed"]
        return 0 if accepted else 1
    if args.command == "freeze-legacy-contract-surface-v0.1":
        try:
            manifest_path = write_legacy_contract_surface(
                args.baseline,
                args.out,
                project_root=args.project_root,
            )
        except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        if args.json:
            sys.stdout.write(manifest_path.read_text(encoding="utf-8"))
        else:
            sys.stdout.write(
                f"wrote immutable legacy contract surface: {manifest_path}\n"
            )
        return 0
    if args.command == "compare-legacy-contract-surface-v0.1":
        try:
            result = compare_to_legacy_contract_surface(
                args.expected,
                expected_baseline_dir=args.baseline,
                project_root=args.project_root,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        if args.json:
            sys.stdout.write(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        else:
            status = "PASS" if result["passed"] else "FAIL"
            sys.stdout.write(
                f"{status} exact legacy contract comparison: "
                f"{result['total_differences']} difference(s)\n"
            )
        return 0 if result["passed"] else 1
    if args.command == "emit-m0-completion-receipt-v0.1":
        try:
            receipt_path = write_m0_completion_receipt(
                args.out,
                expected_baseline_dir=args.baseline,
                expected_contract_dir=args.contract,
                left_b0_dir=args.left_b0,
                right_b0_dir=args.right_b0,
                b0_comparison_path=args.b0_comparison,
                project_root=args.project_root,
            )
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        if args.json:
            sys.stdout.write(receipt_path.read_text(encoding="utf-8"))
        else:
            sys.stdout.write(
                "M0 completion receipt: "
                f"{receipt['qualification']['status']}; {receipt_path}\n"
            )
        accepted = (
            receipt["qualification"]["qualified"]
            if args.require_qualified
            else receipt["qualification"]["required_evidence_passed"]
        )
        return 0 if accepted else 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
