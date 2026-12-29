from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

import numpy as np


JsonDict = dict[str, Any]


def _json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return _json_ready(asdict(value))
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, tuple | list):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if hasattr(value, "value") and not isinstance(value, str):
        return _json_ready(value.value)
    return value


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(_json_ready(payload), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class JsonRecord:
    def to_dict(self) -> JsonDict:
        return _json_ready(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(slots=True)
class MeshRecord(JsonRecord):
    time_index: str | int
    nodes: list[str]
    directed_edges: list[tuple[str, str]]
    edge_weights: list[float]
    telemetry_matrix: list[list[float]]
    metadata: JsonDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = [str(node) for node in self.nodes]
        self.directed_edges = [(str(u), str(v)) for u, v in self.directed_edges]
        self.edge_weights = [float(weight) for weight in self.edge_weights]
        self.telemetry_matrix = [[float(x) for x in row] for row in self.telemetry_matrix]


@dataclass(slots=True)
class FrameRecord(JsonRecord):
    projection_spec: JsonDict
    topology_affinity_spec: JsonDict
    telemetry_affinity_spec: JsonDict
    normalization_spec: JsonDict
    alpha: float
    chart_spec: JsonDict
    neighborhood_spec: JsonDict
    potential_spec: JsonDict
    operator_family: list[JsonDict]
    controls: list[str]
    fallback_policy: JsonDict
    epsilon: float
    seeds: list[int]
    config_hash: str
    frame_id: str = "default"


@dataclass(slots=True)
class MOFRecord(JsonRecord):
    nodes: list[str]
    S_frame: list[list[float]]
    chart_coordinates: list[list[float] | None]
    neighborhoods: dict[str, list[str]]
    diagnostic_potential: list[float]
    diagnostic_fields: JsonDict
    frame_metadata: JsonDict


@dataclass(slots=True)
class RankingRecord(JsonRecord):
    candidate_scores: dict[str, float]
    candidate_ranks: dict[str, int]
    top_k: dict[str, list[str]]
    true_root_if_known: str | None = None
    reciprocal_rank_if_known: float | None = None
    metrics: JsonDict = field(default_factory=dict)


@dataclass(slots=True)
class CalibrationRecord(JsonRecord):
    M_SO: float
    M_random: float
    M_degree: float
    M_shuffled_anomaly: float
    M_shuffled_telemetry: float
    M_time_permuted: float
    M_topology: float
    M_telemetry: float
    M_best_single_channel: float
    R_obs: float | None
    Delta_obs: float | None
    Delta_abs: float
    denominator_valid: bool
    denominator: float
    gate_results: JsonDict
    control_ranks: dict[str, int] = field(default_factory=dict)
    control_scores: JsonDict = field(default_factory=dict)
    metadata: JsonDict = field(default_factory=dict)


@dataclass(slots=True)
class ShadowRecord(JsonRecord):
    source_frame: str | None
    restricted_frame: str | None
    alignment_map: JsonDict
    affinity_distortion: float | None
    neighborhood_distortion: float | None
    diagnostic_field_distortion: float | None
    guidance_inconsistency: dict[str, float | None]
    blind_set_summary: JsonDict


@dataclass(slots=True)
class SOAConfig(JsonRecord):
    alpha: float = 0.5
    topology_k: int | None = None
    telemetry_k: int | None = None
    sigma_sp: float = 2.0
    topology_mode: str = "reverse"
    normalization_method: str = "row_normalized"
    symmetrize: bool = False
    standardize_telemetry: bool = True
    neighborhood_k: int | None = None
    neighborhood_threshold: float | None = 1e-12
    include_self_neighborhood: bool = False
    zero_row_affinity: str = "zero"
    empty_neighborhood: str = "undefined"
    chart_method: str = "identity"
    chart_dimension: int = 2
    diffusion_steps: int = 1
    diffusion_beta: float = 0.85
    leadlag_max_lag: int = 1
    seed: int = 0
    epsilon: float = 1e-9
    frame_id: str | None = None
    controls: tuple[str, ...] = (
        "random_rank",
        "weighted_out_degree",
        "shuffled_anomaly",
        "shuffled_telemetry",
        "time_permuted_telemetry",
        "topology_only",
        "telemetry_only",
        "best_single_channel",
    )

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.alpha) <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if self.diffusion_steps < 0:
            raise ValueError("diffusion_steps must be nonnegative")
        if not 0.0 <= self.diffusion_beta <= 1.0:
            raise ValueError("diffusion_beta must lie in [0, 1]")

    def config_hash(self) -> str:
        return _stable_hash(asdict(self))

    def operator_family(self) -> list[JsonDict]:
        return [
            {
                "name": "backward_diffusion",
                "kind": "finite_step_transpose_diffusion",
                "parameters": {"steps": int(self.diffusion_steps), "beta": float(self.diffusion_beta)},
            },
            {
                "name": "simple_lagged_flow",
                "kind": "one_step_lagged_potential_flow",
                "parameters": {"max_lag": int(self.leadlag_max_lag)},
            },
        ]

    def to_frame_record(self) -> FrameRecord:
        config_hash = self.config_hash()
        frame_id = self.frame_id or f"soa_alpha_{self.alpha:g}_{config_hash[:10]}"
        return FrameRecord(
            frame_id=frame_id,
            projection_spec={"method": "identity", "feature_projection": "all_columns"},
            topology_affinity_spec={
                "method": "shortest_path_knn",
                "k": self.topology_k,
                "sigma_sp": float(self.sigma_sp),
                "mode": self.topology_mode,
            },
            telemetry_affinity_spec={
                "method": "cosine_knn",
                "k": self.telemetry_k,
                "standardize": bool(self.standardize_telemetry),
            },
            normalization_spec={
                "method": self.normalization_method,
                "custom_description": "Topology and telemetry affinities are normalized separately, then blended with alpha as topology weight.",
            },
            alpha=float(self.alpha),
            chart_spec={"method": self.chart_method, "dimension": int(self.chart_dimension), "random_state": None},
            neighborhood_spec={
                "method": "threshold" if self.neighborhood_threshold is not None else "knn",
                "k": self.neighborhood_k,
                "threshold": self.neighborhood_threshold,
                "include_self": bool(self.include_self_neighborhood),
                "tie_policy": "score_descending_then_node_id",
            },
            potential_spec={"window": "single_record", "decay": "none", "aggregation": "provided_or_row_norm", "normalization": "zscore_positive_clip"},
            operator_family=self.operator_family(),
            controls=list(self.controls),
            fallback_policy={"empty_neighborhood": self.empty_neighborhood, "zero_row_affinity": self.zero_row_affinity},
            epsilon=float(self.epsilon),
            seeds=[int(self.seed)],
            config_hash=config_hash,
        )
