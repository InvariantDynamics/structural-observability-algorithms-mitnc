from __future__ import annotations

import json

from structural_observability import SOAConfig, generate_synthetic_mesh, run_suite
from structural_observability.suite import run_trial, summarize_trials
from structural_observability.synthetic import GraphConfig, IncidentConfig, ScenarioConfig, TelemetryConfig


def test_synthetic_mesh_generation_is_deterministic() -> None:
    scenario = ScenarioConfig(graph=GraphConfig(n_services=12), telemetry=TelemetryConfig(T=24, t0=8, t1=18), incident=IncidentConfig(root_seed=3))
    first = generate_synthetic_mesh(scenario, graph_seed=11, telemetry_seed=29).to_json()
    second = generate_synthetic_mesh(scenario, graph_seed=11, telemetry_seed=29).to_json()
    assert first == second


def test_synthetic_mesh_contains_time_series_and_root_metadata() -> None:
    scenario = ScenarioConfig(graph=GraphConfig(n_services=10), telemetry=TelemetryConfig(T=20, t0=6, t1=16), incident=IncidentConfig(mode="single_nonhub"))
    mesh = generate_synthetic_mesh(scenario, graph_seed=1, telemetry_seed=2)
    assert mesh.metadata["true_root"] in mesh.nodes
    assert "telemetry_time_series" in mesh.metadata
    assert len(mesh.telemetry_matrix) == len(mesh.nodes)


def test_run_trial_preserves_control_visibility() -> None:
    scenario = ScenarioConfig(graph=GraphConfig(n_services=14), telemetry=TelemetryConfig(T=28, t0=8, t1=22), incident=IncidentConfig(root_seed=1))
    result = run_trial(scenario, alpha=0.5, graph_seed=7, telemetry_seed=13, soa_config=SOAConfig(diffusion_steps=2))
    controls = result.mof_record.diagnostic_fields["controls"]
    for key in (
        "shuffled_anomaly_backward_diffusion",
        "shuffled_telemetry_backward_diffusion",
        "time_permuted_backward_diffusion",
        "topology_only_backward_diffusion",
        "telemetry_only_backward_diffusion",
    ):
        assert key in controls
    assert "aggregate_negative_control" not in controls


def test_run_suite_returns_serializable_aggregate() -> None:
    suite = run_suite(n_trials=1, base_seed=202, n_services=12)
    payload = suite.to_dict()
    assert payload["aggregate"]["n_trials"] == len(payload["trials"])
    assert payload["aggregate"]["n_trials"] > 0
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_suite_summary_keeps_claim_rungs_separate() -> None:
    suite = run_suite(n_trials=1, base_seed=303, n_services=10)
    summary = summarize_trials(suite.trials)
    assert "projected_shadow_detectability_rate" in summary
    assert "strict_structural_observability_rate" in summary
    assert "operational_superiority_rate" in summary
    assert summary["projected_shadow_detectability_rate"] >= summary["operational_superiority_rate"]
