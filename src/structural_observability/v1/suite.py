from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..records import SOAConfig
from ..soa import SOAResult
from ..suite import SuiteResult, TrialSummary, _trial_summary
from ..synthetic import GraphConfig, IncidentConfig, ScenarioConfig, TelemetryConfig, scenario_grid
from .soa import SOAConfigV1, run_soa
from .synthetic import censor_mesh, generate_synthetic_mesh


def run_trial(
    scenario: ScenarioConfig,
    *,
    alpha: float,
    graph_seed: int,
    telemetry_seed: int,
    soa_config: SOAConfig | None = None,
    allow_wrap: bool = False,
    potential_mode: str = "baseline_shift",
    diffusion_mode: str = "neumann",
) -> SOAResult:
    """Run one v1 synthetic trial without mutating caller-supplied ``soa_config``."""
    mesh = generate_synthetic_mesh(
        scenario,
        graph_seed=graph_seed,
        telemetry_seed=telemetry_seed,
        allow_wrap=allow_wrap,
        potential_mode=potential_mode,
    )
    if soa_config is None:
        cfg = SOAConfigV1(
            alpha=float(alpha),
            seed=int(telemetry_seed),
            topology_mode="reverse",
            diffusion_steps=2,
            potential_mode=potential_mode,
            diffusion_mode=diffusion_mode,
        )
    else:
        base_cfg = SOAConfigV1.from_legacy(
            soa_config,
            potential_mode=getattr(soa_config, "potential_mode", potential_mode),
            diffusion_mode=getattr(soa_config, "diffusion_mode", diffusion_mode),
        )
        cfg = replace(base_cfg, alpha=float(alpha), seed=int(telemetry_seed))
    return run_soa(mesh, cfg)


def ratio_of_means_r_obs(trials: list[TrialSummary]) -> float | None:
    """Aggregate recovery ratio computed as ratio of means to avoid small-denominator blowup."""
    if not trials:
        return None
    mean_so = float(np.mean([trial.M_SO for trial in trials]))
    mean_rand = float(np.mean([trial.M_random for trial in trials]))
    mean_tel = float(np.mean([trial.M_telemetry for trial in trials]))
    denom = mean_tel - mean_rand
    if denom <= 0.0:
        return None
    return float((mean_so - mean_rand) / denom)


def median_r_obs(trials: list[TrialSummary]) -> float | None:
    """Median per-trial ``R_obs`` across trials with a valid positive denominator."""
    valid = np.asarray(
        [trial.R_obs for trial in trials if trial.R_obs is not None],
        dtype=float,
    )
    if valid.size == 0:
        return None
    return float(np.median(valid))


def summarize_trials(trials: list[TrialSummary]) -> dict[str, Any]:
    if not trials:
        return {"n_trials": 0}
    ranks = np.asarray(
        [trial.true_rank for trial in trials if trial.true_rank is not None],
        dtype=float,
    )
    m_so = np.asarray([trial.M_SO for trial in trials], dtype=float)
    delta_abs = np.asarray([trial.Delta_abs for trial in trials], dtype=float)
    valid_recovery = np.asarray(
        [trial.R_obs for trial in trials if trial.R_obs is not None],
        dtype=float,
    )
    return {
        "n_trials": len(trials),
        "mean_rank": None if ranks.size == 0 else float(ranks.mean()),
        "top1_rate": float(np.mean([trial.top1 == trial.true_root for trial in trials])),
        "top5_rate": float(
            np.mean([(trial.true_rank is not None and trial.true_rank <= 5) for trial in trials])
        ),
        "mean_M_SO": float(m_so.mean()),
        "mean_delta_abs": float(delta_abs.mean()),
        "recovery_denominator_valid_rate": float(np.mean([trial.denominator_valid for trial in trials])),
        "small_denominator_warning_rate": float(
            np.mean([trial.small_denominator_warning for trial in trials])
        ),
        "mean_R_obs_when_defined": None if valid_recovery.size == 0 else float(valid_recovery.mean()),
        "median_R_obs": median_r_obs(trials),
        "ratio_of_means_R_obs": ratio_of_means_r_obs(trials),
        "projected_shadow_detectability_rate": float(
            np.mean([trial.projected_shadow_detectability for trial in trials])
        ),
        "strict_structural_observability_rate": float(
            np.mean([trial.strict_structural_observability for trial in trials])
        ),
        "operational_superiority_rate": float(
            np.mean([trial.operational_superiority for trial in trials])
        ),
    }


def run_suite(
    *,
    n_trials: int = 2,
    base_seed: int = 101,
    n_services: int = 32,
    vary_root_seed: bool = True,
    allow_wrap: bool = False,
    potential_mode: str = "baseline_shift",
    diffusion_mode: str = "neumann",
) -> SuiteResult:
    configs = scenario_grid(n_services=n_services)
    trial_summaries: list[TrialSummary] = []
    records: list[SOAResult] = []
    trial_id = 0
    for config_id, (scenario, alpha) in enumerate(configs):
        for offset in range(n_trials):
            graph_seed = int(base_seed + config_id * 1000 + offset * 17)
            telemetry_seed = int(graph_seed + 5)
            trial_scenario = (
                replace(
                    scenario,
                    incident=replace(scenario.incident, root_seed=int(graph_seed + 1009)),
                )
                if vary_root_seed
                else scenario
            )
            result = run_trial(
                trial_scenario,
                alpha=alpha,
                graph_seed=graph_seed,
                telemetry_seed=telemetry_seed,
                allow_wrap=allow_wrap,
                potential_mode=potential_mode,
                diffusion_mode=diffusion_mode,
            )
            records.append(result)
            trial_summaries.append(
                _trial_summary(
                    result,
                    trial_id=trial_id,
                    config_id=config_id,
                    scenario=trial_scenario,
                    alpha=alpha,
                    graph_seed=graph_seed,
                    telemetry_seed=telemetry_seed,
                )
            )
            trial_id += 1
    return SuiteResult(
        trials=trial_summaries,
        aggregate=summarize_trials(trial_summaries),
        source_records=records,
    )


def run_partial_observability_suite(
    *,
    n_trials: int = 8,
    base_seed: int = 101,
    n_services: int = 24,
    alpha: float = 0.5,
    sigma_sp: float = 0.6,
    topology_k: int | None = 6,
    diffusion_steps: int = 2,
    diffusion_beta: float = 0.85,
    imputation_gain: float = 0.85,
    incident_modes: tuple[str, ...] = ("single_hub", "single_nonhub"),
    missing_value: str = "nan",
) -> dict[str, Any]:
    """Benchmark SOA v1 under partial observability with paired-frame shadow evaluation.

    Evaluates five complementary regimes for each incident mode:
    - ``full_observability``: intact telemetry and topology reference
    - ``root_censored``: true root telemetry absent
    - ``root_plus_25pct_censored``: true root plus 25% of other nodes absent
    - ``nonroot_parent_censored_control``: negative control (root observed, 1-hop parent absent)
    - ``degraded_both_channels``: 50% dropped + 50% spurious edges + elevated confounders

    Compares baseline ``neumann`` against ``shadow_aware`` + observation-aware
    blending on the exact same synthetic meshes, and runs paired
    ``compare_observer_frames_v1`` shadow analysis on every restricted mesh.
    """
    regimes = (
        "full_observability",
        "root_censored",
        "root_plus_25pct_censored",
        "nonroot_parent_censored_control",
        "degraded_both_channels",
    )
    rows: list[dict[str, Any]] = []

    for inc_mode in incident_modes:
        for regime in regimes:
            stats: dict[str, list[float]] = {
                "neumann_M_SO": [],
                "neumann_rank": [],
                "shadow_M_SO": [],
                "shadow_rank": [],
                "shadow_M_telemetry": [],
                "shadow_M_topology": [],
                "shadow_M_shuffled_anomaly": [],
                "shadow_M_time_permuted": [],
                "shadow_M_degree": [],
                "shadow_M_random": [],
                "shadow_guidance_root_rank": [],
                "shadow_root_in_telemetry_blind": [],
                "shadow_gap_detected": [],
                "shadow_affinity_distortion": [],
            }
            for idx in range(int(n_trials)):
                graph_seed = int(base_seed + idx * 17)
                telemetry_seed = int(graph_seed + 5)
                is_degraded_both = regime == "degraded_both_channels"
                scenario = ScenarioConfig(
                    graph=GraphConfig(n_services=int(n_services)),
                    telemetry=TelemetryConfig(
                        confounder_rate=0.15 if is_degraded_both else 0.01,
                        confounder_amp=3.5 if is_degraded_both else 1.25,
                    ),
                    incident=IncidentConfig(mode=inc_mode, root_seed=int(graph_seed + 1009)),
                )
                full_mesh = generate_synthetic_mesh(
                    scenario,
                    graph_seed=graph_seed,
                    telemetry_seed=telemetry_seed,
                    allow_wrap=False,
                    potential_mode="baseline_shift",
                )
                root = str(full_mesh.metadata["true_root"])
                rng = np.random.default_rng(int(telemetry_seed + 333))
                others = [node for node in full_mesh.nodes if node != root]

                censored: set[str] = set()
                edge_drop = 0.0
                spurious_rate = 0.0
                if regime == "root_censored":
                    censored = {root}
                elif regime == "root_plus_25pct_censored":
                    k_ext = int(round(len(others) * 0.25))
                    censored = {root} | set(
                        str(x) for x in rng.choice(np.asarray(others, dtype=object), size=k_ext, replace=False)
                    )
                elif regime == "nonroot_parent_censored_control":
                    parents = [u for u, v in full_mesh.directed_edges if v == root]
                    censored = {parents[0]} if parents else {others[0]}
                elif regime == "degraded_both_channels":
                    edge_drop = 0.5
                    spurious_rate = 0.5

                restricted_mesh = (
                    censor_mesh(
                        full_mesh,
                        censored,
                        missing_value=missing_value,
                        edge_drop_rate=edge_drop,
                        spurious_edge_rate=spurious_rate,
                        seed=int(telemetry_seed + 777),
                    )
                    if (censored or edge_drop > 0.0 or spurious_rate > 0.0)
                    else full_mesh
                )

                neumann_cfg = SOAConfigV1(
                    alpha=float(alpha),
                    topology_mode="reverse",
                    sigma_sp=float(sigma_sp),
                    topology_k=topology_k,
                    diffusion_steps=int(diffusion_steps),
                    diffusion_beta=float(diffusion_beta),
                    diffusion_mode="neumann",
                    observation_aware_blending=False,
                    seed=telemetry_seed,
                )
                shadow_cfg = SOAConfigV1(
                    alpha=float(alpha),
                    topology_mode="reverse",
                    sigma_sp=float(sigma_sp),
                    topology_k=topology_k,
                    diffusion_steps=int(diffusion_steps),
                    diffusion_beta=float(diffusion_beta),
                    diffusion_mode="shadow_aware",
                    observation_aware_blending=True,
                    imputation_gain=float(imputation_gain),
                    seed=telemetry_seed,
                )

                ref_res = run_soa(full_mesh, neumann_cfg)
                neumann_res = run_soa(
                    restricted_mesh,
                    neumann_cfg,
                    reference_mof=ref_res.mof_record if restricted_mesh is not full_mesh else None,
                )
                shadow_res = run_soa(
                    restricted_mesh,
                    shadow_cfg,
                    reference_mof=ref_res.mof_record if restricted_mesh is not full_mesh else None,
                )

                stats["neumann_M_SO"].append(neumann_res.calibration_record.M_SO)
                stats["neumann_rank"].append(float(neumann_res.ranking_record.metrics["true_rank"] or n_services))
                stats["shadow_M_SO"].append(shadow_res.calibration_record.M_SO)
                stats["shadow_rank"].append(float(shadow_res.ranking_record.metrics["true_rank"] or n_services))
                stats["shadow_M_telemetry"].append(shadow_res.calibration_record.M_telemetry)
                stats["shadow_M_topology"].append(shadow_res.calibration_record.M_topology)
                stats["shadow_M_shuffled_anomaly"].append(shadow_res.calibration_record.M_shuffled_anomaly)
                if shadow_res.calibration_record.M_time_permuted is not None:
                    stats["shadow_M_time_permuted"].append(float(shadow_res.calibration_record.M_time_permuted))
                stats["shadow_M_degree"].append(shadow_res.calibration_record.M_degree)
                stats["shadow_M_random"].append(shadow_res.calibration_record.M_random)

                sh = neumann_res.shadow_record
                if sh.blind_set_summary.get("status") == "evaluated":
                    ranking = sh.blind_set_summary["diagnostic_evidence"]["guidance_inconsistency_ranking"]
                    stats["shadow_guidance_root_rank"].append(float(ranking.index(root) + 1))
                    stats["shadow_root_in_telemetry_blind"].append(
                        1.0 if root in sh.blind_set_summary.get("telemetry_blind_nodes", []) else 0.0
                    )
                    stats["shadow_gap_detected"].append(
                        1.0 if sh.blind_set_summary.get("shadow_gap_detected", False) else 0.0
                    )
                    if sh.affinity_distortion is not None:
                        stats["shadow_affinity_distortion"].append(float(sh.affinity_distortion))

            row: dict[str, Any] = {
                "incident_mode": inc_mode,
                "regime": regime,
                "n_trials": int(n_trials),
                "neumann_mean_M_SO": float(np.mean(stats["neumann_M_SO"])),
                "neumann_mean_rank": float(np.mean(stats["neumann_rank"])),
                "neumann_top1_rate": float(np.mean([r == 1.0 for r in stats["neumann_rank"]])),
                "shadow_aware_mean_M_SO": float(np.mean(stats["shadow_M_SO"])),
                "shadow_aware_mean_rank": float(np.mean(stats["shadow_rank"])),
                "shadow_aware_top1_rate": float(np.mean([r == 1.0 for r in stats["shadow_rank"]])),
                "mean_M_telemetry": float(np.mean(stats["shadow_M_telemetry"])),
                "mean_M_topology": float(np.mean(stats["shadow_M_topology"])),
                "mean_M_shuffled_anomaly": float(np.mean(stats["shadow_M_shuffled_anomaly"])),
                "mean_M_time_permuted": (
                    float(np.mean(stats["shadow_M_time_permuted"])) if stats["shadow_M_time_permuted"] else None
                ),
                "mean_M_degree": float(np.mean(stats["shadow_M_degree"])),
                "mean_M_random": float(np.mean(stats["shadow_M_random"])),
                "shadow_guidance_root_mean_rank": (
                    float(np.mean(stats["shadow_guidance_root_rank"]))
                    if stats["shadow_guidance_root_rank"]
                    else None
                ),
                "shadow_guidance_root_top1_rate": (
                    float(np.mean([r == 1.0 for r in stats["shadow_guidance_root_rank"]]))
                    if stats["shadow_guidance_root_rank"]
                    else None
                ),
                "shadow_root_telemetry_blind_rate": (
                    float(np.mean(stats["shadow_root_in_telemetry_blind"]))
                    if stats["shadow_root_in_telemetry_blind"]
                    else None
                ),
                "shadow_gap_detected_rate": (
                    float(np.mean(stats["shadow_gap_detected"]))
                    if stats["shadow_gap_detected"]
                    else None
                ),
                "shadow_mean_affinity_distortion": (
                    float(np.mean(stats["shadow_affinity_distortion"]))
                    if stats["shadow_affinity_distortion"]
                    else None
                ),
            }
            rows.append(row)

    return {
        "config": {
            "n_trials": int(n_trials),
            "base_seed": int(base_seed),
            "n_services": int(n_services),
            "alpha": float(alpha),
            "sigma_sp": float(sigma_sp),
            "topology_k": topology_k,
            "diffusion_steps": int(diffusion_steps),
            "diffusion_beta": float(diffusion_beta),
            "imputation_gain": float(imputation_gain),
            "incident_modes": list(incident_modes),
            "missing_value": missing_value,
        },
        "regimes": rows,
    }
