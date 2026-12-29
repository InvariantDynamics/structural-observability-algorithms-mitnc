from __future__ import annotations

from typing import Any

import numpy as np

from .records import MeshRecord


def edge_weights_from_edges(edges: list[tuple[str, str]], weight: float = 1.0) -> list[float]:
    return [float(weight) for _ in edges]


def tiny_directed_root_mesh() -> MeshRecord:
    nodes = ["root", "svc_a", "svc_b", "leaf"]
    edges = [("root", "svc_a"), ("svc_a", "svc_b"), ("svc_b", "leaf")]
    series = [
        [[3.0, 2.5], [3.2, 2.7], [3.4, 2.8], [3.5, 3.0]],
        [[1.0, 0.8], [1.8, 1.5], [2.5, 2.1], [3.0, 2.6]],
        [[0.5, 0.4], [1.0, 0.8], [1.4, 1.2], [1.8, 1.5]],
        [[0.1, 0.1], [0.3, 0.2], [0.5, 0.3], [0.6, 0.4]],
    ]
    features, potential = summarize_time_series(np.asarray(series, dtype=float))
    return MeshRecord(
        time_index="tiny_directed_root",
        nodes=nodes,
        directed_edges=edges,
        edge_weights=edge_weights_from_edges(edges),
        telemetry_matrix=features.tolist(),
        metadata={"true_root": "root", "telemetry_time_series": series, "diagnostic_potential": potential.tolist()},
    )


def validate_mesh(mesh: MeshRecord) -> None:
    if not mesh.nodes:
        raise ValueError("mesh must contain at least one node")
    if len(set(mesh.nodes)) != len(mesh.nodes):
        raise ValueError("mesh nodes must be unique")
    if len(mesh.directed_edges) != len(mesh.edge_weights):
        raise ValueError("directed_edges and edge_weights must have the same length")
    known = set(mesh.nodes)
    for source, target in mesh.directed_edges:
        if source not in known or target not in known:
            raise ValueError(f"edge ({source!r}, {target!r}) references an unknown node")
    telemetry = telemetry_array(mesh)
    if telemetry.shape[0] != len(mesh.nodes):
        raise ValueError("telemetry_matrix row count must equal node count")


def telemetry_array(mesh: MeshRecord) -> np.ndarray:
    arr = np.asarray(mesh.telemetry_matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError("telemetry_matrix must be two-dimensional")
    return arr


def weighted_adjacency(mesh: MeshRecord) -> np.ndarray:
    validate_mesh(mesh)
    idx = {node: i for i, node in enumerate(mesh.nodes)}
    adj = np.zeros((len(mesh.nodes), len(mesh.nodes)), dtype=float)
    for (source, target), weight in zip(mesh.directed_edges, mesh.edge_weights, strict=True):
        adj[idx[source], idx[target]] += max(0.0, float(weight))
    return adj


def weighted_out_degree(mesh: MeshRecord) -> np.ndarray:
    return weighted_adjacency(mesh).sum(axis=1)


def telemetry_time_series(mesh: MeshRecord) -> np.ndarray | None:
    raw: Any = mesh.metadata.get("telemetry_time_series")
    if raw is None:
        return None
    if isinstance(raw, dict):
        arr = np.asarray([raw[node] for node in mesh.nodes], dtype=float)
    else:
        arr = np.asarray(raw, dtype=float)
    if arr.ndim != 3:
        raise ValueError("telemetry_time_series must have shape nodes x time x features")
    if arr.shape[0] != len(mesh.nodes):
        raise ValueError("telemetry_time_series first dimension must equal node count")
    return arr


def summarize_time_series(time_series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic node features and positive anomaly potential.

    Features concatenate per-node mean, max, and least-squares slope per telemetry
    channel. The potential mirrors the source experiment: average max-minus-mean
    magnitude, z-scored and positive-clipped.
    """
    values = np.asarray(time_series, dtype=float)
    if values.ndim != 3:
        raise ValueError("time_series must have shape nodes x time x features")
    n_nodes, n_steps, n_features = values.shape
    means = np.nanmean(values, axis=1)
    maxima = np.nanmax(values, axis=1)
    slopes = np.zeros((n_nodes, n_features), dtype=float)
    t = np.arange(n_steps, dtype=float)
    for i in range(n_nodes):
        for j in range(n_features):
            y = values[i, :, j]
            mask = np.isfinite(y)
            if mask.sum() < 3:
                continue
            design = np.vstack([t[mask], np.ones(mask.sum(), dtype=float)]).T
            slopes[i, j] = float(np.linalg.lstsq(design, y[mask], rcond=None)[0][0])
    features = np.concatenate([means, maxima, slopes], axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    raw_potential = np.nanmean(np.abs(maxima - means), axis=1)
    raw_potential = np.nan_to_num(raw_potential, nan=0.0, posinf=0.0, neginf=0.0)
    centered = raw_potential - float(raw_potential.mean())
    scale = float(raw_potential.std())
    if scale <= 1e-12:
        potential = np.zeros_like(raw_potential)
    else:
        potential = np.clip(centered / scale, 0.0, None)
    return features, potential
