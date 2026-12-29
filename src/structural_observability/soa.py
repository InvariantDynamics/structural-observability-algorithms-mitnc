from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .affinity import (
    blend_affinities,
    construct_neighborhoods,
    construct_telemetry_affinity,
    construct_telemetry_affinity_from_matrix,
    construct_topology_affinity,
)
from .calibration import compute_calibration, mrr_from_rank
from .claims import ControlReport, classify_claims
from .mesh import summarize_time_series, telemetry_array, telemetry_time_series, validate_mesh, weighted_out_degree
from .operators import backward_diffusion_operator, rank_nodes, ranking_metrics, simple_lagged_flow_operator
from .records import CalibrationRecord, MeshRecord, MOFRecord, RankingRecord, SOAConfig, ShadowRecord, _json_ready


@dataclass(slots=True)
class SOAResult:
    mof_record: MOFRecord
    ranking_record: RankingRecord
    calibration_record: CalibrationRecord
    shadow_record: ShadowRecord
    control_report: ControlReport

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(asdict(self))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _frame_metadata(config: SOAConfig) -> dict[str, Any]:
    return config.to_frame_record().to_dict()


def _diagnostic_potential(mesh: MeshRecord) -> np.ndarray:
    if "diagnostic_potential" in mesh.metadata:
        potential = np.asarray(mesh.metadata["diagnostic_potential"], dtype=float).ravel()
        if potential.size != len(mesh.nodes):
            raise ValueError("metadata.diagnostic_potential length must equal node count")
        return np.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0)
    series = telemetry_time_series(mesh)
    if series is not None:
        _, potential = summarize_time_series(series)
        return potential
    features = telemetry_array(mesh)
    raw = np.linalg.norm(np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), axis=1)
    scale = float(raw.std())
    if scale <= 1e-12:
        return np.zeros_like(raw)
    return np.clip((raw - float(raw.mean())) / scale, 0.0, None)


def _chart_coordinates(mesh: MeshRecord, config: SOAConfig) -> list[list[float] | None]:
    if config.chart_method == "none":
        return [None for _ in mesh.nodes]
    features = telemetry_array(mesh)
    dim = max(0, int(config.chart_dimension))
    if dim == 0:
        return [[] for _ in mesh.nodes]
    safe = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if safe.shape[1] < dim:
        safe = np.pad(safe, ((0, 0), (0, dim - safe.shape[1])), mode="constant")
    coords = safe[:, :dim]
    return [[float(x) for x in row] for row in coords]


def _rank_for_scores(nodes: list[str], scores: np.ndarray, true_root: str | None) -> tuple[list[str], int | None, float | None]:
    ranked = rank_nodes(nodes, scores)
    if true_root is None:
        return ranked, None, None
    rank = ranked.index(true_root) + 1
    return ranked, rank, mrr_from_rank(rank)


def _scores_for_time_permuted(mesh: MeshRecord, topology_affinity: np.ndarray, config: SOAConfig, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    series = telemetry_time_series(mesh)
    if series is None:
        return np.zeros(len(mesh.nodes), dtype=float), False
    permuted = np.array(series, copy=True)
    for node_idx in range(permuted.shape[0]):
        permuted[node_idx] = permuted[node_idx, rng.permutation(permuted.shape[1]), :]
    features, potential = summarize_time_series(permuted)
    telemetry_affinity = construct_telemetry_affinity_from_matrix(
        features,
        nodes=mesh.nodes,
        k=config.telemetry_k,
        standardize=config.standardize_telemetry,
        epsilon=config.epsilon,
    )
    S_time = blend_affinities(
        topology_affinity,
        telemetry_affinity,
        alpha=config.alpha,
        normalization_method=config.normalization_method,
        zero_row_policy=config.zero_row_affinity,
        symmetrize=config.symmetrize,
        epsilon=config.epsilon,
    )
    return (
        backward_diffusion_operator(
            S_time,
            potential,
            steps=config.diffusion_steps,
            beta=config.diffusion_beta,
            zero_row_policy=config.zero_row_affinity,
            epsilon=config.epsilon,
        ),
        True,
    )


def run_soa(mesh: MeshRecord, config: SOAConfig | None = None) -> SOAResult:
    config = config or SOAConfig()
    validate_mesh(mesh)
    rng = np.random.default_rng(config.seed)
    true_root = mesh.metadata.get("true_root")
    true_root = None if true_root is None else str(true_root)

    topology_affinity = construct_topology_affinity(mesh, k=config.topology_k, sigma_sp=config.sigma_sp, mode=config.topology_mode)
    telemetry_affinity = construct_telemetry_affinity(
        mesh,
        k=config.telemetry_k,
        standardize=config.standardize_telemetry,
        epsilon=config.epsilon,
    )
    S_frame = blend_affinities(
        topology_affinity,
        telemetry_affinity,
        alpha=config.alpha,
        normalization_method=config.normalization_method,
        zero_row_policy=config.zero_row_affinity,
        symmetrize=config.symmetrize,
        epsilon=config.epsilon,
    )
    neighborhoods = construct_neighborhoods(
        S_frame,
        mesh.nodes,
        k=config.neighborhood_k,
        threshold=config.neighborhood_threshold,
        include_self=config.include_self_neighborhood,
        empty_policy=config.empty_neighborhood,
        epsilon=config.epsilon,
    )
    potential = _diagnostic_potential(mesh)
    backward_scores = backward_diffusion_operator(
        S_frame,
        potential,
        steps=config.diffusion_steps,
        beta=config.diffusion_beta,
        zero_row_policy=config.zero_row_affinity,
        epsilon=config.epsilon,
    )
    previous = np.asarray(mesh.metadata.get("previous_potential", potential), dtype=float).ravel()
    if previous.size != len(mesh.nodes):
        previous = potential
    lagged_scores = simple_lagged_flow_operator(S_frame, potential, previous, epsilon=config.epsilon)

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
        k=config.telemetry_k,
        standardize=config.standardize_telemetry,
        epsilon=config.epsilon,
    )
    S_shuffled_telemetry = blend_affinities(
        topology_affinity,
        shuffled_telemetry_affinity,
        alpha=config.alpha,
        normalization_method=config.normalization_method,
        zero_row_policy=config.zero_row_affinity,
        symmetrize=config.symmetrize,
        epsilon=config.epsilon,
    )
    S_topology = blend_affinities(
        topology_affinity,
        telemetry_affinity,
        alpha=1.0,
        normalization_method=config.normalization_method,
        zero_row_policy=config.zero_row_affinity,
        symmetrize=config.symmetrize,
        epsilon=config.epsilon,
    )
    S_telemetry = blend_affinities(
        topology_affinity,
        telemetry_affinity,
        alpha=0.0,
        normalization_method=config.normalization_method,
        zero_row_policy=config.zero_row_affinity,
        symmetrize=config.symmetrize,
        epsilon=config.epsilon,
    )

    control_score_vectors = {
        "degree": degree_scores,
        "shuffled_anomaly": backward_diffusion_operator(
            S_frame,
            shuffled_potential,
            steps=config.diffusion_steps,
            beta=config.diffusion_beta,
            zero_row_policy=config.zero_row_affinity,
            epsilon=config.epsilon,
        ),
        "shuffled_telemetry": backward_diffusion_operator(
            S_shuffled_telemetry,
            potential,
            steps=config.diffusion_steps,
            beta=config.diffusion_beta,
            zero_row_policy=config.zero_row_affinity,
            epsilon=config.epsilon,
        ),
        "topology": backward_diffusion_operator(
            S_topology,
            potential,
            steps=config.diffusion_steps,
            beta=config.diffusion_beta,
            zero_row_policy=config.zero_row_affinity,
            epsilon=config.epsilon,
        ),
        "telemetry": backward_diffusion_operator(
            S_telemetry,
            potential,
            steps=config.diffusion_steps,
            beta=config.diffusion_beta,
            zero_row_policy=config.zero_row_affinity,
            epsilon=config.epsilon,
        ),
    }
    time_scores, time_permuted_available = _scores_for_time_permuted(mesh, topology_affinity, config, rng)
    control_score_vectors["time_permuted"] = time_scores

    control_rankings = {name: rank_nodes(mesh.nodes, scores) for name, scores in control_score_vectors.items()}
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

    calibration_record = compute_calibration(
        M_SO=M_SO,
        M_random=control_mrr.get("random", 0.0),
        M_degree=control_mrr.get("degree", 0.0),
        M_shuffled_anomaly=control_mrr.get("shuffled_anomaly", 0.0),
        M_shuffled_telemetry=control_mrr.get("shuffled_telemetry", 0.0),
        M_time_permuted=control_mrr.get("time_permuted", 0.0),
        M_topology=control_mrr.get("topology", 0.0),
        M_telemetry=control_mrr.get("telemetry", 0.0),
        control_ranks=control_ranks,
        control_scores={name: {node: float(score) for node, score in zip(mesh.nodes, scores, strict=True)} for name, scores in control_score_vectors.items()},
        metadata={"time_permuted_available": time_permuted_available, "seed": int(config.seed)},
    )

    diagnostic_fields = {
        "backward_diffusion": [float(x) for x in backward_scores],
        "simple_lagged_flow": [float(x) for x in lagged_scores],
        "controls": {
            "shuffled_anomaly_backward_diffusion": [float(x) for x in control_score_vectors["shuffled_anomaly"]],
            "shuffled_telemetry_backward_diffusion": [float(x) for x in control_score_vectors["shuffled_telemetry"]],
            "time_permuted_backward_diffusion": [float(x) for x in control_score_vectors["time_permuted"]],
            "topology_only_backward_diffusion": [float(x) for x in control_score_vectors["topology"]],
            "telemetry_only_backward_diffusion": [float(x) for x in control_score_vectors["telemetry"]],
            "degree": [float(x) for x in degree_scores],
        },
    }
    mof_record = MOFRecord(
        nodes=list(mesh.nodes),
        S_frame=[[float(x) for x in row] for row in S_frame],
        chart_coordinates=_chart_coordinates(mesh, config),
        neighborhoods=neighborhoods,
        diagnostic_potential=[float(x) for x in potential],
        diagnostic_fields=diagnostic_fields,
        frame_metadata=_frame_metadata(config),
    )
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
