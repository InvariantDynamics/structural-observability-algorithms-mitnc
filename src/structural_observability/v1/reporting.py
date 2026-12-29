from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..records import _json_ready
from ..reporting import DEFAULT_GROUP_FIELDS, bootstrap_mean_ci, trials_to_csv, trials_to_jsonl
from ..suite import SuiteResult, TrialSummary
from .suite import median_r_obs, ratio_of_means_r_obs, summarize_trials


def grouped_summaries(
    trials: list[TrialSummary],
    *,
    group_fields: tuple[str, ...] = DEFAULT_GROUP_FIELDS,
    ci_seed: int = 0,
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[TrialSummary]] = defaultdict(list)
    for trial in trials:
        key = tuple(getattr(trial, field) for field in group_fields)
        groups[key].append(trial)
    rows: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda item: tuple(str(x) for x in item)):
        group_trials = groups[key]
        summary = summarize_trials(group_trials)
        row = {field: value for field, value in zip(group_fields, key, strict=True)}
        row.update(summary)
        row["M_SO_ci"] = bootstrap_mean_ci([trial.M_SO for trial in group_trials], seed=ci_seed)
        row["Delta_abs_ci"] = bootstrap_mean_ci([trial.Delta_abs for trial in group_trials], seed=ci_seed)
        row["R_obs_ci_when_defined"] = bootstrap_mean_ci(
            [trial.R_obs for trial in group_trials if trial.R_obs is not None],
            seed=ci_seed,
        )
        rows.append(_json_ready(row))
    return rows


def suite_report(suite: SuiteResult, *, ci_seed: int = 0) -> dict[str, Any]:
    aggregate = dict(suite.aggregate)
    aggregate.setdefault("ratio_of_means_R_obs", ratio_of_means_r_obs(suite.trials))
    aggregate.setdefault("median_R_obs", median_r_obs(suite.trials))
    return {
        "aggregate": _json_ready(aggregate),
        "groups": grouped_summaries(suite.trials, ci_seed=ci_seed),
        "warnings": {
            "small_denominator_trials": [trial.trial_id for trial in suite.trials if trial.small_denominator_warning],
            "invalid_denominator_trials": [trial.trial_id for trial in suite.trials if not trial.denominator_valid],
            "warning": (
                "Per-trial R_obs can spike when M_telemetry - M_random is small; "
                "prefer ratio_of_means_R_obs, median_R_obs, Delta_abs, and denominator metadata."
            ),
        },
    }


__all__ = [
    "DEFAULT_GROUP_FIELDS",
    "bootstrap_mean_ci",
    "grouped_summaries",
    "median_r_obs",
    "ratio_of_means_r_obs",
    "suite_report",
    "trials_to_csv",
    "trials_to_jsonl",
]
