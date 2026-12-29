from __future__ import annotations

from collections import deque

import numpy as np

from .mesh import telemetry_array, validate_mesh
from .records import MeshRecord


def _standardize_columns(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=float)
    finite = np.isfinite(values)
    safe = values.copy()
    for col in range(values.shape[1]):
        mask = finite[:, col]
        fill = float(values[mask, col].mean()) if mask.any() else 0.0
        safe[~mask, col] = fill
    means = safe.mean(axis=0, keepdims=True)
    stds = safe.std(axis=0, keepdims=True)
    stds[stds < 1e-12] = 1.0
    return (safe - means) / stds


def _top_k_positive(row: np.ndarray, labels: list[str], k: int | None, epsilon: float) -> list[int]:
    candidates = [(float(value), idx) for idx, value in enumerate(row) if float(value) > epsilon]
    candidates.sort(key=lambda item: (-item[0], labels[item[1]]))
    if k is not None:
        candidates = candidates[: max(0, int(k))]
    return [idx for _, idx in candidates]


def _adjacency_for_mode(mesh: MeshRecord, mode: str) -> dict[str, list[str]]:
    adjacency = {node: [] for node in mesh.nodes}
    mode = mode.lower()
    for source, target in mesh.directed_edges:
        if mode == "forward":
            adjacency[source].append(target)
        elif mode == "reverse":
            adjacency[target].append(source)
        elif mode == "undirected":
            adjacency[source].append(target)
            adjacency[target].append(source)
        else:
            raise ValueError(f"unknown topology mode: {mode}")
    return {node: sorted(set(neighbors)) for node, neighbors in adjacency.items()}


def _shortest_path_lengths(adjacency: dict[str, list[str]], start: str, max_depth: int) -> dict[str, int]:
    distances = {start: 0}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        depth = distances[node]
        if depth >= max_depth:
            continue
        for neighbor in adjacency[node]:
            if neighbor not in distances:
                distances[neighbor] = depth + 1
                queue.append(neighbor)
    return distances


def construct_topology_affinity(
    mesh: MeshRecord,
    *,
    k: int | None = None,
    sigma_sp: float = 2.0,
    mode: str = "reverse",
) -> np.ndarray:
    validate_mesh(mesh)
    if sigma_sp <= 0.0:
        raise ValueError("sigma_sp must be positive")
    n = len(mesh.nodes)
    if k is None:
        k = max(0, n - 1)
    max_depth = max(1, int(np.ceil(3.0 * sigma_sp)))
    adjacency = _adjacency_for_mode(mesh, mode)
    index = {node: i for i, node in enumerate(mesh.nodes)}
    affinity = np.zeros((n, n), dtype=float)
    for source in mesh.nodes:
        i = index[source]
        distances = _shortest_path_lengths(adjacency, source, max_depth=max_depth)
        candidates = [(node, depth) for node, depth in distances.items() if node != source]
        candidates.sort(key=lambda item: (item[1], item[0]))
        for node, depth in candidates[: max(0, int(k))]:
            j = index[node]
            affinity[i, j] = float(np.exp(-float(depth * depth) / (2.0 * sigma_sp * sigma_sp)))
    return affinity


def construct_telemetry_affinity_from_matrix(
    telemetry_matrix: np.ndarray,
    *,
    nodes: list[str] | None = None,
    k: int | None = None,
    standardize: bool = True,
    epsilon: float = 1e-12,
) -> np.ndarray:
    features = np.asarray(telemetry_matrix, dtype=float)
    if features.ndim != 2:
        raise ValueError("telemetry_matrix must be two-dimensional")
    n = features.shape[0]
    labels = nodes or [str(i) for i in range(n)]
    if len(labels) != n:
        raise ValueError("nodes length must equal telemetry row count")
    if k is None:
        k = max(0, n - 1)
    X = _standardize_columns(features) if standardize and features.shape[1] > 0 else np.nan_to_num(features, nan=0.0)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms < epsilon] = 1.0
    unit = X / norms
    similarity = unit @ unit.T
    similarity = np.nan_to_num(similarity, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(similarity, 0.0)
    similarity = np.clip(similarity, 0.0, None)
    affinity = np.zeros_like(similarity)
    for i in range(n):
        for j in _top_k_positive(similarity[i], labels, k, epsilon):
            affinity[i, j] = float(similarity[i, j])
    return affinity


def construct_telemetry_affinity(
    mesh: MeshRecord,
    *,
    k: int | None = None,
    standardize: bool = True,
    epsilon: float = 1e-12,
) -> np.ndarray:
    validate_mesh(mesh)
    return construct_telemetry_affinity_from_matrix(
        telemetry_array(mesh),
        nodes=mesh.nodes,
        k=k,
        standardize=standardize,
        epsilon=epsilon,
    )


def normalize_affinity(
    affinity: np.ndarray,
    *,
    method: str = "row_normalized",
    zero_row_policy: str = "zero",
    epsilon: float = 1e-12,
) -> np.ndarray:
    matrix = np.nan_to_num(np.asarray(affinity, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    matrix = np.clip(matrix, 0.0, None)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("affinity must be a square matrix")
    n = matrix.shape[0]
    method = method.lower()
    if method == "row_normalized":
        out = np.zeros_like(matrix)
        for i in range(n):
            row_sum = float(matrix[i].sum())
            if row_sum > epsilon:
                out[i] = matrix[i] / row_sum
            elif zero_row_policy == "self_loop":
                out[i, i] = 1.0
            elif zero_row_policy == "uniform":
                if n == 1:
                    out[i, i] = 1.0
                else:
                    out[i] = 1.0 / float(n - 1)
                    out[i, i] = 0.0
            elif zero_row_policy in {"zero", "drop"}:
                continue
            else:
                raise ValueError(f"unknown zero_row_policy: {zero_row_policy}")
        return out
    if method == "max_scaled":
        max_value = float(matrix.max(initial=0.0))
        return matrix / max_value if max_value > epsilon else np.zeros_like(matrix)
    if method == "symmetric_degree":
        degree = matrix.sum(axis=1)
        scale = np.zeros_like(degree)
        mask = degree > epsilon
        scale[mask] = 1.0 / np.sqrt(degree[mask])
        return (scale[:, None] * matrix) * scale[None, :]
    if method == "custom":
        return matrix.copy()
    raise ValueError(f"unknown normalization method: {method}")


def blend_affinities(
    topology_affinity: np.ndarray,
    telemetry_affinity: np.ndarray,
    *,
    alpha: float,
    normalization_method: str = "row_normalized",
    zero_row_policy: str = "zero",
    symmetrize: bool = False,
    clear_diagonal: bool = True,
    epsilon: float = 1e-12,
) -> np.ndarray:
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    topo = normalize_affinity(topology_affinity, method=normalization_method, zero_row_policy=zero_row_policy, epsilon=epsilon)
    tele = normalize_affinity(telemetry_affinity, method=normalization_method, zero_row_policy=zero_row_policy, epsilon=epsilon)
    if topo.shape != tele.shape:
        raise ValueError("topology and telemetry affinities must have the same shape")
    blended = float(alpha) * topo + (1.0 - float(alpha)) * tele
    if symmetrize:
        blended = 0.5 * (blended + blended.T)
    blended = np.clip(np.nan_to_num(blended, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if clear_diagonal:
        np.fill_diagonal(blended, 0.0)
    return blended


def construct_neighborhoods(
    affinity: np.ndarray,
    nodes: list[str],
    *,
    k: int | None = None,
    threshold: float | None = 1e-12,
    include_self: bool = False,
    empty_policy: str = "undefined",
    epsilon: float = 1e-12,
) -> dict[str, list[str]]:
    matrix = np.asarray(affinity, dtype=float)
    if matrix.shape != (len(nodes), len(nodes)):
        raise ValueError("affinity shape must match node count")
    out: dict[str, list[str]] = {}
    for i, node in enumerate(nodes):
        candidates: list[tuple[float, int]] = []
        for j, value in enumerate(matrix[i]):
            if not include_self and i == j:
                continue
            score = float(value)
            if threshold is not None:
                if score >= float(threshold):
                    candidates.append((score, j))
            elif score > epsilon:
                candidates.append((score, j))
        candidates.sort(key=lambda item: (-item[0], nodes[item[1]]))
        if k is not None:
            candidates = candidates[: max(0, int(k))]
        neighbors = [nodes[j] for _, j in candidates]
        if not neighbors:
            if empty_policy == "self_loop":
                neighbors = [node]
            elif empty_policy == "global_mean":
                neighbors = [other for other in nodes if include_self or other != node]
            elif empty_policy in {"undefined", "zero_vector", "skip"}:
                neighbors = []
            else:
                raise ValueError(f"unknown empty neighborhood policy: {empty_policy}")
        out[node] = neighbors
    return out
