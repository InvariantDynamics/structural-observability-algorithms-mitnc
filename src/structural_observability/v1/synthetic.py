from __future__ import annotations

import numpy as np

from ..records import MeshRecord
from ..synthetic import (
    GraphConfig,
    IncidentConfig,
    ScenarioConfig,
    TelemetryConfig,
    _ar1,
    _shortest_distances,
    generate_directed_graph,
    scenario_grid,
)
from .mesh import summarize_time_series


def shift_incident_window(
    incident_window: np.ndarray,
    lag: int,
    *,
    allow_wrap: bool = False,
) -> np.ndarray:
    """Shift an incident boxcar window forward by ``lag`` steps.

    With ``allow_wrap=False`` (canonical v1), causal right-shifting zero-pads
    the prefix and truncates past ``T`` so delayed downstream signals never
    wrap around into the pre-incident baseline ``[0, t0)``.
    """
    window = np.asarray(incident_window, dtype=float)
    shift = int(lag)
    if allow_wrap:
        return np.roll(window, shift)
    if shift < 0:
        raise ValueError("lag must be nonnegative when allow_wrap=False")
    shifted = np.zeros_like(window, dtype=float)
    if shift == 0:
        shifted[:] = window
    elif shift < window.size:
        shifted[shift:] = window[: window.size - shift]
    return shifted


def simulate_telemetry(
    nodes: list[str],
    edges: list[tuple[str, str]],
    hubs: list[str],
    config: TelemetryConfig,
    incident: IncidentConfig,
    seed: int,
    *,
    allow_wrap: bool = False,
) -> tuple[np.ndarray, str, dict[str, int]]:
    rng = np.random.default_rng(seed)
    root_rng = np.random.default_rng(incident.root_seed)
    hub_set = set(hubs)
    non_hubs = [node for node in nodes if node not in hub_set] or list(nodes)
    if incident.mode == "single_hub":
        root_pool = hubs or nodes
    elif incident.mode == "single_nonhub":
        root_pool = non_hubs
    else:
        raise ValueError(f"unsupported incident mode: {incident.mode}")
    true_root = str(root_rng.choice(np.asarray(root_pool, dtype=object)))
    distances = _shortest_distances(nodes, edges, true_root)
    series = np.zeros((len(nodes), config.T, config.n_metrics), dtype=float)
    type_bias = rng.normal(0.0, 0.15, size=(len(nodes), config.n_metrics))
    for i in range(len(nodes)):
        for metric in range(config.n_metrics):
            series[i, :, metric] = _ar1(config.T, config.base_sigma, config.ar, rng) + type_bias[i, metric]
    incident_window = np.zeros(config.T, dtype=float)
    incident_window[config.t0 : config.t1] = 1.0
    for i, node in enumerate(nodes):
        distance = distances[node]
        if distance >= 10**9:
            continue
        lag = int(distance * config.lag_per_hop)
        shifted = shift_incident_window(incident_window, lag, allow_wrap=allow_wrap)
        signal = shifted * config.incident_amp * (config.attenuation**distance)
        sensitivity = rng.uniform(0.7, 1.3, size=config.n_metrics)
        sensitivity[0] *= 1.4
        series[i] += signal[:, None] * sensitivity[None, :]
    if config.confounder_rate > 0.0:
        mask = rng.random((len(nodes), config.T)) < config.confounder_rate
        for i, t in zip(*np.where(mask), strict=False):
            metric = int(rng.integers(0, config.n_metrics))
            series[i, t, metric] += float(rng.uniform(0.0, config.confounder_amp))
    if config.missing_rate > 0.0:
        missing = rng.random(series.shape) < config.missing_rate
        series[missing] = np.nan
    return series, true_root, distances


def generate_synthetic_mesh(
    config: ScenarioConfig | None = None,
    *,
    graph_seed: int = 0,
    telemetry_seed: int = 5,
    allow_wrap: bool = False,
    potential_mode: str = "baseline_shift",
) -> MeshRecord:
    config = config or ScenarioConfig()
    nodes, edges, weights, hubs = generate_directed_graph(config.graph, graph_seed)
    series, true_root, distances = simulate_telemetry(
        nodes,
        edges,
        hubs,
        config.telemetry,
        config.incident,
        telemetry_seed,
        allow_wrap=allow_wrap,
    )
    baseline_window = (0, int(config.telemetry.t0))
    incident_window = (int(config.telemetry.t0), int(config.telemetry.t1))
    features, potential = summarize_time_series(
        series,
        potential_mode=potential_mode,
        baseline_window=baseline_window,
        incident_window=incident_window,
    )
    return MeshRecord(
        time_index=f"synthetic_{graph_seed}_{telemetry_seed}",
        nodes=nodes,
        directed_edges=edges,
        edge_weights=weights,
        telemetry_matrix=features.tolist(),
        metadata={
            "true_root": true_root,
            "hubs": hubs,
            "distances_from_root": distances,
            "telemetry_time_series": series.tolist(),
            "diagnostic_potential": potential.tolist(),
            "baseline_window": [baseline_window[0], baseline_window[1]],
            "incident_window": [incident_window[0], incident_window[1]],
            "potential_mode": potential_mode,
            "allow_wrap": bool(allow_wrap),
            "graph_seed": int(graph_seed),
            "telemetry_seed": int(telemetry_seed),
            "incident_mode": config.incident.mode,
        },
    )


def censor_mesh(
    mesh: MeshRecord,
    censored_nodes: set[str] | list[str] | tuple[str, ...],
    *,
    missing_value: str = "nan",
    edge_drop_rate: float = 0.0,
    spurious_edge_rate: float = 0.0,
    seed: int = 0,
    potential_mode: str | None = None,
) -> MeshRecord:
    """Create a partial-observability restricted copy of a synthetic ``MeshRecord``.

    Supports censoring telemetry on ``censored_nodes`` (via ``"nan"`` for missing
    sensors or ``"zero"`` for dead/flatline sensors) and optional topology
    degradation (dropping true edges and/or injecting spurious edges).
    """
    if missing_value not in {"nan", "zero"}:
        raise ValueError(f"unsupported missing_value: {missing_value!r}")
    if not 0.0 <= float(edge_drop_rate) <= 1.0:
        raise ValueError("edge_drop_rate must lie in [0, 1]")
    if float(spurious_edge_rate) < 0.0:
        raise ValueError("spurious_edge_rate must be nonnegative")
    if "telemetry_time_series" not in mesh.metadata:
        raise ValueError("censor_mesh requires metadata['telemetry_time_series']")

    censor_set = set(censored_nodes)
    series = np.asarray(mesh.metadata["telemetry_time_series"], dtype=float).copy()
    fill = np.nan if missing_value == "nan" else 0.0
    for idx, node in enumerate(mesh.nodes):
        if node in censor_set:
            series[idx, :, :] = fill

    mode = str(potential_mode or mesh.metadata.get("potential_mode", "baseline_shift"))
    raw_bw = mesh.metadata.get("baseline_window")
    raw_iw = mesh.metadata.get("incident_window")
    bw = None if raw_bw is None else (int(raw_bw[0]), int(raw_bw[1]))
    iw = None if raw_iw is None else (int(raw_iw[0]), int(raw_iw[1]))
    features, potential = summarize_time_series(
        series,
        potential_mode=mode,
        baseline_window=bw,
        incident_window=iw,
    )

    rng = np.random.default_rng(int(seed))
    edges = list(mesh.directed_edges)
    weights = list(mesh.edge_weights)
    if float(edge_drop_rate) > 0.0 and edges:
        keep = [idx for idx in range(len(edges)) if rng.random() >= float(edge_drop_rate)]
        edges = [edges[idx] for idx in keep]
        weights = [weights[idx] for idx in keep]
    if float(spurious_edge_rate) > 0.0 and len(mesh.nodes) >= 2:
        edge_set = set(edges)
        n_add = int(round(len(mesh.directed_edges) * float(spurious_edge_rate)))
        added = 0
        attempts = 0
        max_attempts = max(1, n_add * 25)
        while added < n_add and attempts < max_attempts:
            attempts += 1
            pair = rng.choice(np.asarray(mesh.nodes, dtype=object), size=2, replace=False)
            candidate = (str(pair[0]), str(pair[1]))
            if candidate not in edge_set:
                edge_set.add(candidate)
                edges.append(candidate)
                weights.append(1.0)
                added += 1

    meta = dict(mesh.metadata)
    meta["telemetry_time_series"] = series.tolist()
    meta["diagnostic_potential"] = potential.tolist()
    meta["censored_nodes"] = sorted(censor_set)
    meta["censor_missing_value"] = missing_value
    meta["edge_drop_rate"] = float(edge_drop_rate)
    meta["spurious_edge_rate"] = float(spurious_edge_rate)
    return MeshRecord(
        time_index=f"{mesh.time_index}_restricted",
        nodes=list(mesh.nodes),
        directed_edges=edges,
        edge_weights=weights,
        telemetry_matrix=features.tolist(),
        metadata=meta,
    )


__all__ = [
    "GraphConfig",
    "IncidentConfig",
    "ScenarioConfig",
    "TelemetryConfig",
    "censor_mesh",
    "generate_directed_graph",
    "generate_synthetic_mesh",
    "scenario_grid",
    "shift_incident_window",
    "simulate_telemetry",
]
