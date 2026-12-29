from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .mesh import summarize_time_series
from .records import MeshRecord


@dataclass(slots=True)
class GraphConfig:
    n_services: int = 32
    n_domains: int = 4
    intra_p: float = 0.28
    inter_p: float = 0.04
    hub_frac: float = 0.08
    hub_out_p: float = 0.55
    hub_in_p: float = 0.20
    weight_mu: float = 1.0
    weight_sigma: float = 0.10


@dataclass(slots=True)
class TelemetryConfig:
    T: int = 48
    t0: int = 16
    t1: int = 36
    n_metrics: int = 3
    base_sigma: float = 0.12
    ar: float = 0.45
    incident_amp: float = 3.0
    lag_per_hop: int = 2
    attenuation: float = 0.65
    missing_rate: float = 0.0
    confounder_rate: float = 0.01
    confounder_amp: float = 1.25


@dataclass(slots=True)
class IncidentConfig:
    mode: str = "single_nonhub"  # single_nonhub | single_hub
    root_seed: int = 0


@dataclass(slots=True)
class ScenarioConfig:
    graph: GraphConfig = field(default_factory=GraphConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    incident: IncidentConfig = field(default_factory=IncidentConfig)


def _domain_labels(n_services: int, n_domains: int, rng: np.random.Generator) -> list[int]:
    labels = [idx % max(1, n_domains) for idx in range(n_services)]
    rng.shuffle(labels)
    return [int(label) for label in labels]


def generate_directed_graph(config: GraphConfig, seed: int) -> tuple[list[str], list[tuple[str, str]], list[float], list[str]]:
    if config.n_services < 2:
        raise ValueError("n_services must be at least 2")
    rng = np.random.default_rng(seed)
    nodes = [f"svc_{idx:03d}" for idx in range(config.n_services)]
    labels = _domain_labels(config.n_services, config.n_domains, rng)
    edges: set[tuple[str, str]] = set()
    for i, source in enumerate(nodes):
        for j, target in enumerate(nodes):
            if i == j:
                continue
            p = config.intra_p if labels[i] == labels[j] else config.inter_p
            if rng.random() < p:
                edges.add((source, target))
    n_hubs = max(1, int(round(config.n_services * config.hub_frac)))
    hubs = [str(node) for node in rng.choice(np.asarray(nodes, dtype=object), size=n_hubs, replace=False).tolist()]
    for hub in hubs:
        for node in nodes:
            if node == hub:
                continue
            if rng.random() < config.hub_out_p:
                edges.add((hub, node))
            if rng.random() < config.hub_in_p:
                edges.add((node, hub))
    ordered_edges = sorted(edges)
    weights = [float(max(0.05, rng.normal(config.weight_mu, config.weight_sigma))) for _ in ordered_edges]
    return nodes, ordered_edges, weights, hubs


def _shortest_distances(nodes: list[str], edges: list[tuple[str, str]], root: str) -> dict[str, int]:
    adjacency = {node: [] for node in nodes}
    for source, target in edges:
        adjacency[source].append(target)
    distances = {root: 0}
    queue: deque[str] = deque([root])
    while queue:
        node = queue.popleft()
        for nxt in sorted(adjacency[node]):
            if nxt not in distances:
                distances[nxt] = distances[node] + 1
                queue.append(nxt)
    unreachable = 10**9
    return {node: int(distances.get(node, unreachable)) for node in nodes}


def _ar1(T: int, sigma: float, ar: float, rng: np.random.Generator) -> np.ndarray:
    values = np.zeros(T, dtype=float)
    noise = rng.normal(0.0, sigma, size=T)
    for idx in range(1, T):
        values[idx] = ar * values[idx - 1] + noise[idx]
    return values


def simulate_telemetry(
    nodes: list[str],
    edges: list[tuple[str, str]],
    hubs: list[str],
    config: TelemetryConfig,
    incident: IncidentConfig,
    seed: int,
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
        signal = np.roll(incident_window, lag) * config.incident_amp * (config.attenuation**distance)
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


def generate_synthetic_mesh(config: ScenarioConfig | None = None, *, graph_seed: int = 0, telemetry_seed: int = 5) -> MeshRecord:
    config = config or ScenarioConfig()
    nodes, edges, weights, hubs = generate_directed_graph(config.graph, graph_seed)
    series, true_root, distances = simulate_telemetry(nodes, edges, hubs, config.telemetry, config.incident, telemetry_seed)
    window = series[:, config.telemetry.t0 : config.telemetry.t1, :]
    features, potential = summarize_time_series(window)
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
            "graph_seed": int(graph_seed),
            "telemetry_seed": int(telemetry_seed),
            "incident_mode": config.incident.mode,
        },
    )


def scenario_grid(
    *,
    alphas: tuple[float, ...] = (0.0, 0.5, 1.0),
    missing_rates: tuple[float, ...] = (0.0, 0.10),
    incident_modes: tuple[str, ...] = ("single_nonhub", "single_hub"),
    n_services: int = 32,
) -> list[tuple[ScenarioConfig, float]]:
    base = ScenarioConfig(graph=GraphConfig(n_services=n_services), telemetry=TelemetryConfig(), incident=IncidentConfig())
    out: list[tuple[ScenarioConfig, float]] = []
    for incident_mode in incident_modes:
        for missing_rate in missing_rates:
            for alpha in alphas:
                out.append(
                    (
                        replace(
                            base,
                            telemetry=replace(base.telemetry, missing_rate=float(missing_rate)),
                            incident=replace(base.incident, mode=incident_mode),
                        ),
                        float(alpha),
                    )
                )
    return out
