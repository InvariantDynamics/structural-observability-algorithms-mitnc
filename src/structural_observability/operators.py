from __future__ import annotations

import numpy as np

from .affinity import normalize_affinity


def transition_matrix_from_affinity(
    affinity: np.ndarray,
    *,
    zero_row_policy: str = "zero",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Build the row-stochastic frame transition matrix T_F."""
    T_frame = normalize_affinity(affinity, method="row_normalized", zero_row_policy=zero_row_policy, epsilon=epsilon)
    return T_frame


def row_stochastic(
    affinity: np.ndarray,
    *,
    zero_row_policy: str = "zero",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Compatibility alias for constructing T_F from an affinity matrix."""
    return transition_matrix_from_affinity(affinity, zero_row_policy=zero_row_policy, epsilon=epsilon)


def backward_diffusion_operator(
    affinity: np.ndarray,
    diagnostic_potential: np.ndarray,
    *,
    steps: int = 1,
    beta: float = 0.85,
    zero_row_policy: str = "zero",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Finite-step backward diffusion root score.

    The operator propagates potential through T_F transposed. This is the
    operator-first root-localization slice promoted from the source suite.
    """
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")
    potential = np.asarray(diagnostic_potential, dtype=float).ravel()
    matrix = np.asarray(affinity, dtype=float)
    if matrix.shape != (potential.size, potential.size):
        raise ValueError("affinity shape must match diagnostic potential length")
    score = np.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0)
    T_frame = transition_matrix_from_affinity(matrix, zero_row_policy=zero_row_policy, epsilon=epsilon)
    for _ in range(int(steps)):
        score = float(beta) * (T_frame.T @ score)
    return np.asarray(score, dtype=float)


def simple_lagged_flow_operator(
    affinity: np.ndarray,
    current_potential: np.ndarray,
    previous_potential: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """One-step lagged flow proxy: sum_u S[u,v] * (U_prev[u] - U_cur[v])."""
    matrix = np.nan_to_num(np.asarray(affinity, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    current = np.asarray(current_potential, dtype=float).ravel()
    previous = np.asarray(previous_potential, dtype=float).ravel()
    if matrix.shape != (current.size, current.size) or previous.size != current.size:
        raise ValueError("affinity and potential arrays must have compatible shapes")
    column_mass = matrix.sum(axis=0)
    flow = matrix.T @ previous - current * column_mass
    return np.where(np.abs(flow) < epsilon, 0.0, flow)


def normalize_directional_scores(effect_scores: np.ndarray, reference_scale: float | np.ndarray, *, epsilon: float = 1e-12) -> np.ndarray:
    """Normalize causal/neural directional effect scores into [0, 1]."""
    effects = np.asarray(effect_scores, dtype=float)
    scale = np.asarray(reference_scale, dtype=float)
    normalized = effects / (scale + epsilon)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(normalized, 0.0, 1.0)


def harmonic_mutual_observability(
    directional_scores: np.ndarray,
    *,
    assume_normalized: bool = False,
    epsilon: float = 1e-9,
) -> np.ndarray:
    """Harmonic mutual observability from bounded directional scores."""
    directional = np.asarray(directional_scores, dtype=float)
    if directional.ndim != 2 or directional.shape[0] != directional.shape[1]:
        raise ValueError("directional_scores must be a square matrix")
    bounded = directional if assume_normalized else np.clip(np.nan_to_num(directional, nan=0.0), 0.0, 1.0)
    numerator = 2.0 * bounded * bounded.T
    denominator = bounded + bounded.T + float(epsilon)
    mutual = numerator / denominator
    return np.clip(np.nan_to_num(mutual, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def observability_distance(mutual_observability: np.ndarray | float, *, epsilon: float = 1e-9) -> np.ndarray:
    """Bounded observability distance with zero distance at perfect mutual observability."""
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must lie in (0, 1)")
    mutual = np.clip(np.asarray(mutual_observability, dtype=float), 0.0, 1.0)
    distance = -np.log(float(epsilon) + (1.0 - float(epsilon)) * mutual)
    return np.maximum(distance, 0.0)


def rank_nodes(nodes: list[str], scores: np.ndarray) -> list[str]:
    values = np.asarray(scores, dtype=float).ravel()
    if values.size != len(nodes):
        raise ValueError("scores length must equal node count")
    safe = np.nan_to_num(values, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    return [node for node, _ in sorted(zip(nodes, safe, strict=True), key=lambda item: (-float(item[1]), item[0]))]


def ranking_metrics(true_node: str | None, ranked_nodes: list[str], *, k_values: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, int | bool | None]:
    if true_node is None:
        return {"true_rank": None, **{f"hit_top{k}": None for k in k_values}}
    if true_node not in ranked_nodes:
        raise ValueError(f"true_node {true_node!r} is absent from ranked_nodes")
    rank = ranked_nodes.index(true_node) + 1
    out: dict[str, int | bool | None] = {"true_rank": rank}
    for k in k_values:
        out[f"hit_top{k}"] = rank <= int(k)
    return out
