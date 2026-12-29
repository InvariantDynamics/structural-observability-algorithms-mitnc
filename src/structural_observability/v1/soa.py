from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..affinity import (
    blend_affinities,
    construct_neighborhoods,
    construct_telemetry_affinity,
    construct_telemetry_affinity_from_matrix,
    construct_topology_affinity,
)
from ..calibration import mrr_from_rank
from ..mesh import telemetry_array, telemetry_time_series, validate_mesh, weighted_out_degree
from ..operators import rank_nodes, ranking_metrics, simple_lagged_flow_operator
from ..records import (
    CalibrationRecord,
    FrameRecord,
    JsonDict,
    MeshRecord,
    MOFRecord,
    RankingRecord,
    SOAConfig,
    ShadowRecord,
)
from ..soa import SOAResult, _chart_coordinates, _rank_for_scores
from .claims import classify_claims
from .mesh import (
    extract_windows_from_metadata,
    node_telemetry_observability,
    summarize_time_series,
)
from .operators import backward_diffusion_operator, blend_affinities_observation_aware
from .shadow import compare_observer_frames_v1


@dataclass(slots=True)
class SOAConfigV1(SOAConfig):
    """Canonical v1 SOA configuration extending M0 ``SOAConfig`` additively."""

    potential_mode: str = "baseline_shift"
    diffusion_mode: str = "neumann"
    observation_aware_blending: bool = False
    imputation_gain: float = 0.85

    def __post_init__(self) -> None:
        SOAConfig.__post_init__(self)
        if self.potential_mode not in {"baseline_shift", "legacy_max_minus_mean"}:
            raise ValueError(f"unsupported potential_mode: {self.potential_mode!r}")
        if self.diffusion_mode not in {"neumann", "shadow_aware", "legacy_power"}:
            raise ValueError(f"unsupported diffusion_mode: {self.diffusion_mode!r}")
        if float(self.imputation_gain) < 0.0:
            raise ValueError("imputation_gain must be nonnegative")

    def operator_family(self) -> list[JsonDict]:
        if self.diffusion_mode == "neumann":
            kind = "finite_step_neumann_transpose_diffusion"
        elif self.diffusion_mode == "shadow_aware":
            kind = "finite_step_shadow_aware_neumann_transpose_diffusion"
        else:
            kind = "finite_step_transpose_diffusion"
        return [
            {
                "name": "backward_diffusion",
                "kind": kind,
                "parameters": {
                    "steps": int(self.diffusion_steps),
                    "beta": float(self.diffusion_beta),
                    "mode": self.diffusion_mode,
                    "observation_aware_blending": bool(self.observation_aware_blending),
                    "imputation_gain": float(self.imputation_gain),
                },
            },
            {
                "name": "simple_lagged_flow",
                "kind": "one_step_lagged_potential_flow",
                "parameters": {"max_lag": int(self.leadlag_max_lag)},
            },
        ]

    def to_frame_record(self) -> FrameRecord:
        record = SOAConfig.to_frame_record(self)
        record.potential_spec = {
            "window": "baseline_vs_incident" if self.potential_mode == "baseline_shift" else "single_record",
            "decay": "none",
            "aggregation": self.potential_mode,
            "normalization": "zscore_positive_clip",
            "observation_aware_blending": bool(self.observation_aware_blending),
        }
        return record

    @classmethod
    def from_legacy(
        cls,
        config: SOAConfig,
        *,
        potential_mode: str = "baseline_shift",
        diffusion_mode: str = "neumann",
        observation_aware_blending: bool = False,
        imputation_gain: float = 0.85,
    ) -> SOAConfigV1:
        if isinstance(config, cls):
            return config
        data = asdict(config)
        return cls(
            **data,
            potential_mode=potential_mode,
            diffusion_mode=diffusion_mode,
            observation_aware_blending=observation_aware_blending,
            imputation_gain=imputation_gain,
        )


def _resolve_potential_mode_and_windows(
    mesh: MeshRecord,
    config: SOAConfigV1,
    n_steps: int,
) -> tuple[str, tuple[int, int] | None, tuple[int, int] | None]:
    baseline_window, incident_window = extract_windows_from_metadata(mesh.metadata, n_steps)
    mode = config.potential_mode
    if mode == "baseline_shift" and (baseline_window is None or incident_window is None):
        mode = "legacy_max_minus_mean"
    return mode, baseline_window, incident_window


def _diagnostic_potential_v1(mesh: MeshRecord, config: SOAConfigV1) -> np.ndarray:
    if "diagnostic_potential" in mesh.metadata:
        potential = np.asarray(mesh.metadata["diagnostic_potential"], dtype=float).ravel()
        if potential.size != len(mesh.nodes):
            raise ValueError("metadata.diagnostic_potential length must equal node count")
        return np.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0)
    series = telemetry_time_series(mesh)
    if series is not None:
        mode, baseline_window, incident_window = _resolve_potential_mode_and_windows(
            mesh, config, series.shape[1]
        )
        _, potential = summarize_time_series(
            series,
            potential_mode=mode,
            baseline_window=baseline_window,
            incident_window=incident_window,
        )
        return potential
    features = telemetry_array(mesh)
    raw = np.linalg.norm(np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), axis=1)
    scale = float(raw.std())
    if scale <= 1e-12:
        return np.zeros_like(raw)
    return np.clip((raw - float(raw.mean())) / scale, 0.0, None)


def _telemetry_observability_v1(mesh: MeshRecord, config: SOAConfigV1) -> np.ndarray:
    """Determine data-driven per-node telemetry observability weights in ``[0, 1]``."""
    n_nodes = len(mesh.nodes)
    series = telemetry_time_series(mesh)
    if series is not None:
        _, baseline_window, incident_window = _resolve_potential_mode_and_windows(
            mesh, config, series.shape[1]
        )
        obs = node_telemetry_observability(
            series,
            baseline_window=baseline_window,
            incident_window=incident_window,
            epsilon=config.epsilon,
        )
    else:
        features = telemetry_array(mesh)
        finite = np.isfinite(features)
        row_has_signal = (
            finite.any(axis=1)
            & (np.max(np.abs(np.where(finite, features, 0.0)), axis=1) > config.epsilon)
        )
        obs = np.where(row_has_signal, finite.mean(axis=1), 0.0).astype(float)

    explicit = mesh.metadata.get("observed_mask")
    if explicit is not None:
        explicit_arr = np.clip(
            np.nan_to_num(np.asarray(explicit, dtype=float).ravel(), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        if explicit_arr.size != n_nodes:
            raise ValueError("metadata.observed_mask length must equal node count")
        obs = np.minimum(obs, explicit_arr)
    return obs


def _blend_frame_v1(
    topology_affinity: np.ndarray,
    telemetry_affinity: np.ndarray,
    observability: np.ndarray,
    *,
    alpha: float,
    config: SOAConfigV1,
) -> np.ndarray:
    if config.observation_aware_blending:
        return blend_affinities_observation_aware(
            topology_affinity,
            telemetry_affinity,
            observability,
            alpha=alpha,
            normalization_method=config.normalization_method,
            zero_row_policy=config.zero_row_affinity,
            symmetrize=config.symmetrize,
            epsilon=config.epsilon,
        )
    return blend_affinities(
        topology_affinity,
        telemetry_affinity,
        alpha=alpha,
        normalization_method=config.normalization_method,
        zero_row_policy=config.zero_row_affinity,
        symmetrize=config.symmetrize,
        epsilon=config.epsilon,
    )


def _scores_for_time_permuted_v1(
    mesh: MeshRecord,
    topology_affinity: np.ndarray,
    observability: np.ndarray,
    config: SOAConfigV1,
    rng: np.random.Generator,
) -> tuple[np.ndarray | None, bool]:
    series = telemetry_time_series(mesh)
    if series is None:
        return None, False
    permuted = np.array(series, copy=True)
    for node_idx in range(permuted.shape[0]):
        permuted[node_idx] = permuted[node_idx, rng.permutation(permuted.shape[1]), :]
    mode, baseline_window, incident_window = _resolve_potential_mode_and_windows(
        mesh, config, permuted.shape[1]
    )
    features, potential = summarize_time_series(
        permuted,
        potential_mode=mode,
        baseline_window=baseline_window,
        incident_window=incident_window,
    )
    telemetry_affinity = construct_telemetry_affinity_from_matrix(
        features,
        nodes=mesh.nodes,
        k=config.telemetry_k,
        standardize=config.standardize_telemetry,
        epsilon=config.epsilon,
    )
    S_time = _blend_frame_v1(
        topology_affinity,
        telemetry_affinity,
        observability,
        alpha=config.alpha,
        config=config,
    )
    return (
        backward_diffusion_operator(
            S_time,
            potential,
            steps=config.diffusion_steps,
            beta=config.diffusion_beta,
            mode=config.diffusion_mode,
            observability=observability,
            imputation_gain=config.imputation_gain,
            zero_row_policy=config.zero_row_affinity,
            epsilon=config.epsilon,
        ),
        True,
    )


def compute_calibration_v1(
    *,
    M_SO: float,
    M_random: float,
    M_degree: float,
    M_shuffled_anomaly: float,
    M_shuffled_telemetry: float,
    M_time_permuted: float | None,
    M_topology: float,
    M_telemetry: float,
    M_best_single_channel: float | None = None,
    control_ranks: dict[str, int] | None = None,
    control_scores: dict[str, object] | None = None,
    metadata: dict[str, object] | None = None,
) -> CalibrationRecord:
    m_best = (
        float(max(M_topology, M_telemetry))
        if M_best_single_channel is None
        else float(M_best_single_channel)
    )
    denominator = float(M_telemetry) - float(M_random)
    denominator_valid = bool(denominator > 0.0)
    R_obs = (float(M_SO) - float(M_random)) / denominator if denominator_valid else None
    Delta_obs = 1.0 - R_obs if R_obs is not None else None
    Delta_abs = float(M_SO) - float(M_random)

    applicable_controls = [
        float(M_random),
        float(M_degree),
        float(M_shuffled_anomaly),
        float(M_shuffled_telemetry),
    ]
    if M_time_permuted is not None:
        applicable_controls.append(float(M_time_permuted))
        lift_vs_time_permuted: bool | None = bool(M_SO > M_time_permuted)
    else:
        lift_vs_time_permuted = None

    gate_results: JsonDict = {
        "lift_vs_random": bool(M_SO > M_random),
        "lift_vs_degree": bool(M_SO > M_degree),
        "lift_vs_shuffled_anomaly": bool(M_SO > M_shuffled_anomaly),
        "lift_vs_shuffled_telemetry": bool(M_SO > M_shuffled_telemetry),
        "lift_vs_time_permuted": lift_vs_time_permuted,
        "lift_vs_topology": bool(M_SO > M_topology),
        "lift_vs_telemetry": bool(M_SO > M_telemetry),
        "lift_vs_best_single_channel": bool(M_SO > m_best),
        "control_lift_gate": bool(M_SO > max(applicable_controls)),
    }
    return CalibrationRecord(
        M_SO=float(M_SO),
        M_random=float(M_random),
        M_degree=float(M_degree),
        M_shuffled_anomaly=float(M_shuffled_anomaly),
        M_shuffled_telemetry=float(M_shuffled_telemetry),
        M_time_permuted=None if M_time_permuted is None else float(M_time_permuted),  # type: ignore[arg-type]
        M_topology=float(M_topology),
        M_telemetry=float(M_telemetry),
        M_best_single_channel=m_best,
        R_obs=None if R_obs is None else float(R_obs),
        Delta_obs=None if Delta_obs is None else float(Delta_obs),
        Delta_abs=float(Delta_abs),
        denominator_valid=denominator_valid,
        denominator=float(denominator),
        gate_results=gate_results,
        control_ranks=control_ranks or {},
        control_scores=control_scores or {},
        metadata=metadata or {},
    )


def run_soa(
    mesh: MeshRecord,
    config: SOAConfig | None = None,
    *,
    reference_mof: MOFRecord | None = None,
    shadow_inconsistency_threshold: float = 0.15,
) -> SOAResult:
    """Run the repaired canonical v1 Structural Observability Algorithm."""
    cfg = SOAConfigV1() if config is None else SOAConfigV1.from_legacy(config)
    validate_mesh(mesh)
    rng = np.random.default_rng(cfg.seed)
    true_root = mesh.metadata.get("true_root")
    true_root = None if true_root is None else str(true_root)

    observability = _telemetry_observability_v1(mesh, cfg)

    topology_affinity = construct_topology_affinity(
        mesh,
        k=cfg.topology_k,
        sigma_sp=cfg.sigma_sp,
        mode=cfg.topology_mode,
    )
    telemetry_affinity = construct_telemetry_affinity(
        mesh,
        k=cfg.telemetry_k,
        standardize=cfg.standardize_telemetry,
        epsilon=cfg.epsilon,
    )
    S_frame = _blend_frame_v1(
        topology_affinity,
        telemetry_affinity,
        observability,
        alpha=cfg.alpha,
        config=cfg,
    )
    neighborhoods = construct_neighborhoods(
        S_frame,
        mesh.nodes,
        k=cfg.neighborhood_k,
        threshold=cfg.neighborhood_threshold,
        include_self=cfg.include_self_neighborhood,
        empty_policy=cfg.empty_neighborhood,
        epsilon=cfg.epsilon,
    )
    potential = _diagnostic_potential_v1(mesh, cfg)
    backward_scores = backward_diffusion_operator(
        S_frame,
        potential,
        steps=cfg.diffusion_steps,
        beta=cfg.diffusion_beta,
        mode=cfg.diffusion_mode,
        observability=observability,
        imputation_gain=cfg.imputation_gain,
        zero_row_policy=cfg.zero_row_affinity,
        epsilon=cfg.epsilon,
    )
    previous = np.asarray(mesh.metadata.get("previous_potential", potential), dtype=float).ravel()
    if previous.size != len(mesh.nodes):
        previous = potential
    lagged_scores = simple_lagged_flow_operator(S_frame, potential, previous, epsilon=cfg.epsilon)

    ranked, true_rank, reciprocal_rank = _rank_for_scores(mesh.nodes, backward_scores, true_root)
    metrics = ranking_metrics(true_root, ranked)
    candidate_ranks = {node: rank + 1 for rank, node in enumerate(ranked)}
    ranking_record = RankingRecord(
        candidate_scores={node: float(score) for node, score in zip(mesh.nodes, backward_scores, strict=True)},
        candidate_ranks=candidate_ranks,
        top_k={"top1": ranked[:1], "top3": ranked[:3], "top5": ranked[:5], "top10": ranked[:10]},
        true_root_if_known=true_root,
        reciprocal_rank_if_known=reciprocal_rank,
        metrics=metrics,
    )

    random_ranked = [str(node) for node in rng.permutation(np.asarray(mesh.nodes, dtype=object)).tolist()]
    degree_scores = weighted_out_degree(mesh)
    shuffled_potential = rng.permutation(potential)
    telemetry_perm = rng.permutation(len(mesh.nodes))
    shuffled_telemetry_affinity = construct_telemetry_affinity_from_matrix(
        telemetry_array(mesh)[telemetry_perm],
        nodes=mesh.nodes,
        k=cfg.telemetry_k,
        standardize=cfg.standardize_telemetry,
        epsilon=cfg.epsilon,
    )
    S_shuffled_telemetry = _blend_frame_v1(
        topology_affinity,
        shuffled_telemetry_affinity,
        observability,
        alpha=cfg.alpha,
        config=cfg,
    )
    S_topology = blend_affinities(
        topology_affinity,
        telemetry_affinity,
        alpha=1.0,
        normalization_method=cfg.normalization_method,
        zero_row_policy=cfg.zero_row_affinity,
        symmetrize=cfg.symmetrize,
        epsilon=cfg.epsilon,
    )
    S_telemetry = blend_affinities(
        topology_affinity,
        telemetry_affinity,
        alpha=0.0,
        normalization_method=cfg.normalization_method,
        zero_row_policy=cfg.zero_row_affinity,
        symmetrize=cfg.symmetrize,
        epsilon=cfg.epsilon,
    )

    control_score_vectors: dict[str, np.ndarray] = {
        "degree": degree_scores,
        "shuffled_anomaly": backward_diffusion_operator(
            S_frame,
            shuffled_potential,
            steps=cfg.diffusion_steps,
            beta=cfg.diffusion_beta,
            mode=cfg.diffusion_mode,
            observability=observability,
            imputation_gain=cfg.imputation_gain,
            zero_row_policy=cfg.zero_row_affinity,
            epsilon=cfg.epsilon,
        ),
        "shuffled_telemetry": backward_diffusion_operator(
            S_shuffled_telemetry,
            potential,
            steps=cfg.diffusion_steps,
            beta=cfg.diffusion_beta,
            mode=cfg.diffusion_mode,
            observability=observability,
            imputation_gain=cfg.imputation_gain,
            zero_row_policy=cfg.zero_row_affinity,
            epsilon=cfg.epsilon,
        ),
        "topology": backward_diffusion_operator(
            S_topology,
            potential,
            steps=cfg.diffusion_steps,
            beta=cfg.diffusion_beta,
            mode=cfg.diffusion_mode,
            observability=observability,
            imputation_gain=cfg.imputation_gain,
            zero_row_policy=cfg.zero_row_affinity,
            epsilon=cfg.epsilon,
        ),
        "telemetry": backward_diffusion_operator(
            S_telemetry,
            potential,
            steps=cfg.diffusion_steps,
            beta=cfg.diffusion_beta,
            mode="neumann" if cfg.diffusion_mode == "shadow_aware" else cfg.diffusion_mode,
            zero_row_policy=cfg.zero_row_affinity,
            epsilon=cfg.epsilon,
        ),
    }
    time_scores, time_permuted_available = _scores_for_time_permuted_v1(
        mesh, topology_affinity, observability, cfg, rng
    )
    if time_permuted_available and time_scores is not None:
        control_score_vectors["time_permuted"] = time_scores

    control_rankings = {
        name: rank_nodes(mesh.nodes, scores)
        for name, scores in control_score_vectors.items()
    }
    control_rankings["random"] = random_ranked
    control_ranks: dict[str, int] = {}
    control_mrr: dict[str, float] = {}
    if true_root is not None:
        for name, ranked_nodes in control_rankings.items():
            rank = ranked_nodes.index(true_root) + 1
            control_ranks[name] = rank
            control_mrr[name] = mrr_from_rank(rank)
        M_SO = mrr_from_rank(int(true_rank)) if true_rank is not None else 0.0
    else:
        M_SO = 0.0
        control_mrr = {name: 0.0 for name in control_rankings}

    m_time_permuted: float | None = (
        control_mrr["time_permuted"] if time_permuted_available else None
    )

    calibration_record = compute_calibration_v1(
        M_SO=M_SO,
        M_random=control_mrr.get("random", 0.0),
        M_degree=control_mrr.get("degree", 0.0),
        M_shuffled_anomaly=control_mrr.get("shuffled_anomaly", 0.0),
        M_shuffled_telemetry=control_mrr.get("shuffled_telemetry", 0.0),
        M_time_permuted=m_time_permuted,
        M_topology=control_mrr.get("topology", 0.0),
        M_telemetry=control_mrr.get("telemetry", 0.0),
        control_ranks=control_ranks,
        control_scores={
            name: {node: float(score) for node, score in zip(mesh.nodes, scores, strict=True)}
            for name, scores in control_score_vectors.items()
        },
        metadata={
            "time_permuted_available": time_permuted_available,
            "time_permuted_status": "evaluated" if time_permuted_available else "not_applicable",
            "seed": int(cfg.seed),
            "potential_mode": cfg.potential_mode,
            "diffusion_mode": cfg.diffusion_mode,
        },
    )

    diagnostic_fields = {
        "backward_diffusion": [float(x) for x in backward_scores],
        "simple_lagged_flow": [float(x) for x in lagged_scores],
        "controls": {
            "shuffled_anomaly_backward_diffusion": [float(x) for x in control_score_vectors["shuffled_anomaly"]],
            "shuffled_telemetry_backward_diffusion": [float(x) for x in control_score_vectors["shuffled_telemetry"]],
            "time_permuted_backward_diffusion": (
                [float(x) for x in time_scores]
                if (time_permuted_available and time_scores is not None)
                else None
            ),
            "topology_only_backward_diffusion": [float(x) for x in control_score_vectors["topology"]],
            "telemetry_only_backward_diffusion": [float(x) for x in control_score_vectors["telemetry"]],
            "degree": [float(x) for x in degree_scores],
        },
    }
    frame_metadata = cfg.to_frame_record().to_dict()
    frame_metadata["telemetry_observability"] = {
        node: float(obs_val) for node, obs_val in zip(mesh.nodes, observability, strict=True)
    }
    mof_record = MOFRecord(
        nodes=list(mesh.nodes),
        S_frame=[[float(x) for x in row] for row in S_frame],
        chart_coordinates=_chart_coordinates(mesh, cfg),
        neighborhoods=neighborhoods,
        diagnostic_potential=[float(x) for x in potential],
        diagnostic_fields=diagnostic_fields,
        frame_metadata=frame_metadata,
    )
    if reference_mof is not None:
        shadow_record = compare_observer_frames_v1(
            reference_mof,
            mof_record,
            epsilon=max(float(cfg.epsilon), 1e-9),
            inconsistency_threshold=shadow_inconsistency_threshold,
        )
    else:
        shadow_record = ShadowRecord(
            source_frame="telemetry_only_reference",
            restricted_frame=mof_record.frame_metadata["frame_id"],
            alignment_map={
                "status": "not_evaluated",
                "method": None,
                "source_to_restricted": {},
            },
            affinity_distortion=None,
            neighborhood_distortion=None,
            diagnostic_field_distortion=None,
            guidance_inconsistency={},
            blind_set_summary={
                "status": "not_evaluated",
                "method": "toy_reference_run",
                "declared_blind_nodes": [],
                "candidate_support": {},
                "limitations": [
                    "The toy reference run does not perform a restricted-frame comparison."
                ],
                "diagnostic_evidence": {
                    "epsilon": None,
                    "node_count": None,
                    "shared_operators": [],
                    "support_rule": None,
                    "source_support": {},
                    "restricted_support": {},
                },
            },
        )
    control_report = classify_claims(calibration_record, ranking_record)
    return SOAResult(
        mof_record=mof_record,
        ranking_record=ranking_record,
        calibration_record=calibration_record,
        shadow_record=shadow_record,
        control_report=control_report,
    )
