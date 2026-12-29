from __future__ import annotations

import numpy as np

from ..affinity import normalize_affinity
from ..operators import (
    backward_diffusion_operator as _legacy_backward_diffusion_operator,
    transition_matrix_from_affinity,
)


def blend_affinities_observation_aware(
    topology_affinity: np.ndarray,
    telemetry_affinity: np.ndarray,
    observability: np.ndarray,
    *,
    alpha: float,
    normalization_method: str = "row_normalized",
    zero_row_policy: str = "zero",
    symmetrize: bool = False,
    clear_diagonal: bool = True,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Blend topology and telemetry affinities with per-edge observation reliability.

    For edge ``(i, j)`` with node observability weights ``obs[i], obs[j] in [0, 1]``,
    effective telemetry coupling reliability is ``r_ij = obs[i] * obs[j]`` and
    effective structural weight is ``alpha_ij = 1 - (1 - alpha) * r_ij``.
    When all nodes are fully observed (``obs == 1``), this reduces identically
    to ``alpha * topo + (1 - alpha) * tele``. When node ``j`` lacks telemetry
    support (``obs[j] == 0``), structural edges into ``j`` retain full weight
    instead of being diluted by a missing-telemetry zero vector.
    """
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    topo = normalize_affinity(
        topology_affinity,
        method=normalization_method,
        zero_row_policy=zero_row_policy,
        epsilon=epsilon,
    )
    tele = normalize_affinity(
        telemetry_affinity,
        method=normalization_method,
        zero_row_policy=zero_row_policy,
        epsilon=epsilon,
    )
    if topo.shape != tele.shape:
        raise ValueError("topology and telemetry affinities must have the same shape")
    obs = np.clip(
        np.nan_to_num(np.asarray(observability, dtype=float).ravel(), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    if obs.size != topo.shape[0]:
        raise ValueError("observability length must equal affinity node count")
    reliability = np.outer(obs, obs)
    alpha_matrix = 1.0 - (1.0 - float(alpha)) * reliability
    blended = alpha_matrix * topo + (1.0 - alpha_matrix) * tele
    if symmetrize:
        blended = 0.5 * (blended + blended.T)
    blended = np.clip(np.nan_to_num(blended, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if clear_diagonal:
        np.fill_diagonal(blended, 0.0)
    return blended


def neumann_backward_diffusion_operator(
    affinity: np.ndarray,
    diagnostic_potential: np.ndarray,
    *,
    steps: int = 1,
    beta: float = 0.85,
    zero_row_policy: str = "zero",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Finite-step Neumann backward diffusion matching formal Def. (Backward diffusion score).

    Computes ``r^(0) = U_F`` and ``r^(k+1) = U_F + beta * T_F.T @ r^(k)`` for
    ``k = 0 .. steps - 1`` where ``T_F`` is the row-stochastic frame transition
    matrix. Unlike legacy power iteration, retaining ``+ U_F`` makes ``beta``
    genuinely control the weighting between local potential and upstream-propagated
    downstream mass.
    """
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")
    potential = np.asarray(diagnostic_potential, dtype=float).ravel()
    matrix = np.asarray(affinity, dtype=float)
    if matrix.shape != (potential.size, potential.size):
        raise ValueError("affinity shape must match diagnostic potential length")
    base = np.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0)
    score = base.copy()
    T_frame = transition_matrix_from_affinity(
        matrix,
        zero_row_policy=zero_row_policy,
        epsilon=epsilon,
    )
    for _ in range(int(steps)):
        score = base + float(beta) * (T_frame.T @ score)
    return np.asarray(score, dtype=float)


def shadow_aware_backward_diffusion_operator(
    affinity: np.ndarray,
    diagnostic_potential: np.ndarray,
    observability: np.ndarray | None = None,
    *,
    steps: int = 1,
    beta: float = 0.85,
    imputation_gain: float = 0.85,
    zero_row_policy: str = "zero",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Observation-aware Neumann backward diffusion for partial observability.

    For fully observed nodes (``obs[i] == 1``), uses the exact Neumann update
    ``r^(k+1)[i] = U_F[i] + beta * (T_F.T @ r^(k))[i]``. For partially or
    unobserved nodes (``obs[i] < 1``), missing local potential is not conflated
    with verified-healthy ``0.0``; instead it is conservatively imputed from the
    incoming upstream transition mean ``imputation_gain * flow[i] / sum_j T_F[j, i]``.
    Reduces identically to ``neumann_backward_diffusion_operator`` when all nodes
    are fully observed.
    """
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")
    if imputation_gain < 0.0:
        raise ValueError("imputation_gain must be nonnegative")
    potential = np.asarray(diagnostic_potential, dtype=float).ravel()
    matrix = np.asarray(affinity, dtype=float)
    if matrix.shape != (potential.size, potential.size):
        raise ValueError("affinity shape must match diagnostic potential length")
    base = np.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0)
    if observability is None:
        obs = np.ones_like(base, dtype=float)
    else:
        obs = np.clip(
            np.nan_to_num(np.asarray(observability, dtype=float).ravel(), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        if obs.size != base.size:
            raise ValueError("observability length must match diagnostic potential length")
    score = base.copy()
    T_frame = transition_matrix_from_affinity(
        matrix,
        zero_row_policy=zero_row_policy,
        epsilon=epsilon,
    )
    incoming_weight = T_frame.sum(axis=0)
    for _ in range(int(steps)):
        flow = T_frame.T @ score
        mean_downstream = np.where(
            incoming_weight > float(epsilon),
            flow / np.maximum(incoming_weight, float(epsilon)),
            0.0,
        )
        effective_base = obs * base + (1.0 - obs) * (float(imputation_gain) * mean_downstream)
        score = effective_base + float(beta) * flow
    return np.asarray(score, dtype=float)


def backward_diffusion_operator(
    affinity: np.ndarray,
    diagnostic_potential: np.ndarray,
    *,
    steps: int = 1,
    beta: float = 0.85,
    mode: str = "neumann",
    observability: np.ndarray | None = None,
    imputation_gain: float = 0.85,
    zero_row_policy: str = "zero",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Backward diffusion operator with ``neumann``, ``shadow_aware``, or ``legacy_power`` mode."""
    if mode == "neumann":
        return neumann_backward_diffusion_operator(
            affinity,
            diagnostic_potential,
            steps=steps,
            beta=beta,
            zero_row_policy=zero_row_policy,
            epsilon=epsilon,
        )
    if mode == "shadow_aware":
        return shadow_aware_backward_diffusion_operator(
            affinity,
            diagnostic_potential,
            observability=observability,
            steps=steps,
            beta=beta,
            imputation_gain=imputation_gain,
            zero_row_policy=zero_row_policy,
            epsilon=epsilon,
        )
    if mode == "legacy_power":
        return _legacy_backward_diffusion_operator(
            affinity,
            diagnostic_potential,
            steps=steps,
            beta=beta,
            zero_row_policy=zero_row_policy,
            epsilon=epsilon,
        )
    raise ValueError(f"unsupported backward diffusion mode: {mode!r}")
