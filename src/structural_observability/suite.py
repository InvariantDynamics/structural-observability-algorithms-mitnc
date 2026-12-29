from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .records import SOAConfig, _json_ready
from .soa import SOAResult, run_soa
from .synthetic import ScenarioConfig, generate_synthetic_mesh, scenario_grid


@dataclass(slots=True)
class TrialSummary:
    trial_id: int
    config_id: int
    graph_seed: int
    telemetry_seed: int
    alpha: float
    incident_mode: str
    missing_rate: float
    true_root: str | None
    top1: str | None
    true_rank: int | None
    M_SO: float
    M_random: float
    M_telemetry: float
    M_topology: float
    M_best_single_channel: float
    R_obs: float | None
    Delta_obs: float | None
    Delta_abs: float
    denominator: float
    denominator_valid: bool
    small_denominator_warning: bool
    projected_shadow_detectability: bool
    strict_structural_observability: bool
    operational_superiority: bool
    claim_rung: str

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(asdict(self))


@dataclass(slots=True)
class SuiteResult:
    trials: list[TrialSummary]
    aggregate: dict[str, Any]
    source_records: list[SOAResult]

    def to_dict(self) -> dict[str, Any]:
        return {"trials": [trial.to_dict() for trial in self.trials], "aggregate": _json_ready(self.aggregate)}


def run_trial(
    scenario: ScenarioConfig,
    *,
    alpha: float,
    graph_seed: int,
    telemetry_seed: int,
    soa_config: SOAConfig | None = None,
) -> SOAResult:
    mesh = generate_synthetic_mesh(scenario, graph_seed=graph_seed, telemetry_seed=telemetry_seed)
    cfg = soa_config or SOAConfig(alpha=alpha, seed=telemetry_seed, topology_mode="reverse", diffusion_steps=2)
    cfg.alpha = float(alpha)
    cfg.seed = int(telemetry_seed)
    return run_soa(mesh, cfg)


def _trial_summary(result: SOAResult, *, trial_id: int, config_id: int, scenario: ScenarioConfig, alpha: float, graph_seed: int, telemetry_seed: int) -> TrialSummary:
    ranking = result.ranking_record
    calibration = result.calibration_record
    top1 = ranking.top_k.get("top1", [None])[0] if ranking.top_k.get("top1") else None
    report = result.control_report
    return TrialSummary(
        trial_id=int(trial_id),
        config_id=int(config_id),
        graph_seed=int(graph_seed),
        telemetry_seed=int(telemetry_seed),
        alpha=float(alpha),
        incident_mode=scenario.incident.mode,
        missing_rate=float(scenario.telemetry.missing_rate),
        true_root=ranking.true_root_if_known,
        top1=top1,
        true_rank=None if ranking.true_root_if_known is None else int(ranking.candidate_ranks[ranking.true_root_if_known]),
        M_SO=float(calibration.M_SO),
        M_random=float(calibration.M_random),
        M_telemetry=float(calibration.M_telemetry),
        M_topology=float(calibration.M_topology),
        M_best_single_channel=float(calibration.M_best_single_channel),
        R_obs=calibration.R_obs,
        Delta_obs=calibration.Delta_obs,
        Delta_abs=float(calibration.Delta_abs),
        denominator=float(calibration.denominator),
        denominator_valid=bool(calibration.denominator_valid),
        small_denominator_warning=bool(calibration.denominator_valid and abs(float(calibration.denominator)) < 0.05),
        projected_shadow_detectability=bool(report.projected_shadow_detectability),
        strict_structural_observability=bool(report.strict_structural_observability),
        operational_superiority=bool(report.operational_superiority),
        claim_rung=report.highest_supported_rung.value,
    )


def summarize_trials(trials: list[TrialSummary]) -> dict[str, Any]:
    if not trials:
        return {"n_trials": 0}
    ranks = np.asarray([trial.true_rank for trial in trials if trial.true_rank is not None], dtype=float)
    m_so = np.asarray([trial.M_SO for trial in trials], dtype=float)
    delta_abs = np.asarray([trial.Delta_abs for trial in trials], dtype=float)
    valid_recovery = np.asarray([trial.R_obs for trial in trials if trial.R_obs is not None], dtype=float)
    return {
        "n_trials": len(trials),
        "mean_rank": None if ranks.size == 0 else float(ranks.mean()),
        "top1_rate": float(np.mean([trial.top1 == trial.true_root for trial in trials])),
        "top5_rate": float(np.mean([(trial.true_rank is not None and trial.true_rank <= 5) for trial in trials])),
        "mean_M_SO": float(m_so.mean()),
        "mean_delta_abs": float(delta_abs.mean()),
        "recovery_denominator_valid_rate": float(np.mean([trial.denominator_valid for trial in trials])),
        "small_denominator_warning_rate": float(np.mean([trial.small_denominator_warning for trial in trials])),
        "mean_R_obs_when_defined": None if valid_recovery.size == 0 else float(valid_recovery.mean()),
        "projected_shadow_detectability_rate": float(np.mean([trial.projected_shadow_detectability for trial in trials])),
        "strict_structural_observability_rate": float(np.mean([trial.strict_structural_observability for trial in trials])),
        "operational_superiority_rate": float(np.mean([trial.operational_superiority for trial in trials])),
    }


def run_suite(*, n_trials: int = 2, base_seed: int = 101, n_services: int = 32) -> SuiteResult:
    configs = scenario_grid(n_services=n_services)
    trial_summaries: list[TrialSummary] = []
    records: list[SOAResult] = []
    trial_id = 0
    for config_id, (scenario, alpha) in enumerate(configs):
        for offset in range(n_trials):
            graph_seed = int(base_seed + config_id * 1000 + offset * 17)
            telemetry_seed = int(graph_seed + 5)
            result = run_trial(scenario, alpha=alpha, graph_seed=graph_seed, telemetry_seed=telemetry_seed)
            records.append(result)
            trial_summaries.append(
                _trial_summary(
                    result,
                    trial_id=trial_id,
                    config_id=config_id,
                    scenario=scenario,
                    alpha=alpha,
                    graph_seed=graph_seed,
                    telemetry_seed=telemetry_seed,
                )
            )
            trial_id += 1
    return SuiteResult(trials=trial_summaries, aggregate=summarize_trials(trial_summaries), source_records=records)
