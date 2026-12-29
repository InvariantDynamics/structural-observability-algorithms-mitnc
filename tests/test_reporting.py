from __future__ import annotations

import json
from pathlib import Path

from structural_observability.reporting import (
    bootstrap_mean_ci,
    grouped_summaries,
    suite_report,
    trials_to_csv,
    trials_to_jsonl,
)
from structural_observability.suite import run_suite


def test_bootstrap_mean_ci_is_deterministic() -> None:
    first = bootstrap_mean_ci([1.0, 2.0, 3.0], n_boot=200, seed=7)
    second = bootstrap_mean_ci([1.0, 2.0, 3.0], n_boot=200, seed=7)
    assert first == second
    assert first["n"] == 3
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]


def test_suite_report_contains_groups_and_denominator_warnings() -> None:
    suite = run_suite(n_trials=1, base_seed=202, n_services=10)
    report = suite_report(suite, ci_seed=11)
    assert "aggregate" in report
    assert "groups" in report
    assert "warnings" in report
    assert "small_denominator_trials" in report["warnings"]
    assert "invalid_denominator_trials" in report["warnings"]
    json.dumps(report, sort_keys=True, allow_nan=False)


def test_grouped_summaries_keep_scenario_fields() -> None:
    suite = run_suite(n_trials=1, base_seed=303, n_services=10)
    groups = grouped_summaries(suite.trials)
    assert groups
    for row in groups:
        assert "incident_mode" in row
        assert "missing_rate" in row
        assert "alpha" in row
        assert "M_SO_ci" in row


def test_jsonl_and_csv_exports_are_parseable_strings() -> None:
    suite = run_suite(n_trials=1, base_seed=404, n_services=10)
    jsonl = trials_to_jsonl(suite.trials)
    rows = [json.loads(line) for line in jsonl.splitlines()]
    assert len(rows) == len(suite.trials)
    csv_payload = trials_to_csv(suite.trials)
    assert csv_payload.startswith("trial_id,")
    assert "small_denominator_warning" in csv_payload.splitlines()[0]


def test_suite_regression_snapshot_for_fixed_seed() -> None:
    suite = run_suite(n_trials=1, base_seed=202, n_services=10)
    aggregate = suite.aggregate
    assert aggregate["n_trials"] == 12
    assert set(aggregate) >= {
        "mean_rank",
        "top1_rate",
        "top5_rate",
        "mean_M_SO",
        "small_denominator_warning_rate",
        "projected_shadow_detectability_rate",
        "strict_structural_observability_rate",
        "operational_superiority_rate",
    }
    assert 0.0 <= aggregate["top1_rate"] <= 1.0
    assert 0.0 <= aggregate["small_denominator_warning_rate"] <= 1.0


def test_suite_report_matches_fixed_seed_snapshot() -> None:
    fixture = json.loads((Path(__file__).parent / "fixtures" / "reports" / "suite_report_seed_202.json").read_text(encoding="utf-8"))
    report = suite_report(run_suite(n_trials=1, base_seed=202, n_services=10))
    for key, expected in fixture["aggregate"].items():
        assert report["aggregate"][key] == expected
    assert report["warnings"]["invalid_denominator_trials"] == fixture["warnings"]["invalid_denominator_trials"]
    assert report["warnings"]["small_denominator_trials"] == fixture["warnings"]["small_denominator_trials"]
