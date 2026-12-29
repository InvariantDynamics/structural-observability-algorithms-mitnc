from __future__ import annotations

import csv
import json
from collections import defaultdict
from io import StringIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .records import _json_ready
from .suite import SuiteResult, TrialSummary, summarize_trials


DEFAULT_GROUP_FIELDS = ("incident_mode", "missing_rate", "alpha")


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | None]:
    data = np.asarray([float(value) for value in values if value is not None and np.isfinite(float(value))], dtype=float)
    if data.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    if data.size == 1 or n_boot <= 0:
        mean = float(data.mean())
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "n": int(data.size)}
    rng = np.random.default_rng(seed)
    boot = np.empty(int(n_boot), dtype=float)
    for idx in range(int(n_boot)):
        sample = rng.choice(data, size=data.size, replace=True)
        boot[idx] = float(sample.mean())
    return {
        "mean": float(data.mean()),
        "ci_low": float(np.quantile(boot, alpha / 2.0)),
        "ci_high": float(np.quantile(boot, 1.0 - (alpha / 2.0))),
        "n": int(data.size),
    }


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
    return {
        "aggregate": _json_ready(suite.aggregate),
        "groups": grouped_summaries(suite.trials, ci_seed=ci_seed),
        "warnings": {
            "small_denominator_trials": [trial.trial_id for trial in suite.trials if trial.small_denominator_warning],
            "invalid_denominator_trials": [trial.trial_id for trial in suite.trials if not trial.denominator_valid],
            "warning": "R_obs can spike when M_telemetry - M_random is small; use Delta_abs and denominator metadata for interpretation.",
        },
    }


def trials_to_jsonl(trials: list[TrialSummary]) -> str:
    return "\n".join(json.dumps(trial.to_dict(), sort_keys=True, allow_nan=False) for trial in trials) + ("\n" if trials else "")


def trials_to_csv(trials: list[TrialSummary]) -> str:
    if not trials:
        return ""
    output = StringIO()
    rows = [trial.to_dict() for trial in trials]
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return output.getvalue()


def write_suite_exports(suite: SuiteResult, output_dir: str | Path, *, ci_seed: int = 0) -> dict[str, Path]:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    report_path = path / "suite_report.json"
    jsonl_path = path / "trials.jsonl"
    csv_path = path / "trials.csv"
    report_path.write_text(json.dumps(suite_report(suite, ci_seed=ci_seed), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    jsonl_path.write_text(trials_to_jsonl(suite.trials), encoding="utf-8")
    csv_path.write_text(trials_to_csv(suite.trials), encoding="utf-8")
    return {"report": report_path, "jsonl": jsonl_path, "csv": csv_path}
