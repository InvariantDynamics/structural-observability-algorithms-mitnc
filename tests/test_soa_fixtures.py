from __future__ import annotations

import json
from pathlib import Path

from structural_observability import MeshRecord, SOAConfig, run_soa


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _mesh_fixture(name: str) -> MeshRecord:
    data = json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))
    data["directed_edges"] = [tuple(edge) for edge in data["directed_edges"]]
    return MeshRecord(**data)


def test_tiny_directed_graph_ranks_known_root() -> None:
    mesh = _mesh_fixture("tiny_directed_graph_known_root.json")
    result = run_soa(mesh, SOAConfig(alpha=1.0, topology_mode="reverse", topology_k=2, telemetry_k=2, diffusion_steps=1, seed=7))
    assert result.ranking_record.top_k["top1"] == ["root"]
    assert result.ranking_record.reciprocal_rank_if_known == 1.0


def test_soa_run_is_deterministic_by_seed() -> None:
    mesh = _mesh_fixture("tiny_directed_graph_known_root.json")
    config = SOAConfig(alpha=0.75, topology_mode="reverse", topology_k=2, telemetry_k=2, diffusion_steps=1, seed=13)
    first = run_soa(mesh, config).to_json()
    second = run_soa(mesh, config).to_json()
    assert first == second


def test_negative_controls_remain_visible_and_not_averaged_away() -> None:
    mesh = _mesh_fixture("tiny_directed_graph_known_root.json")
    result = run_soa(mesh, SOAConfig(alpha=0.5, topology_mode="reverse", topology_k=2, telemetry_k=2, diffusion_steps=1, seed=5))
    calibration = result.calibration_record.to_dict()
    for key in (
        "M_shuffled_anomaly",
        "M_shuffled_telemetry",
        "M_time_permuted",
        "M_topology",
        "M_telemetry",
        "M_best_single_channel",
    ):
        assert key in calibration
    controls = result.mof_record.diagnostic_fields["controls"]
    assert "shuffled_anomaly_backward_diffusion" in controls
    assert "shuffled_telemetry_backward_diffusion" in controls
    assert "time_permuted_backward_diffusion" in controls
    assert "aggregate_negative_control" not in controls


def test_time_permuted_telemetry_control_is_available_when_time_series_fixture_present() -> None:
    mesh = _mesh_fixture("time_permuted_telemetry_negative_control.json")
    result = run_soa(mesh, SOAConfig(alpha=0.5, topology_mode="reverse", topology_k=2, telemetry_k=2, diffusion_steps=1, seed=17))
    assert result.calibration_record.metadata["time_permuted_available"] is True
    assert "M_time_permuted" in result.calibration_record.to_dict()

def test_empty_neighborhood_fixture_uses_explicit_fallback() -> None:
    mesh = _mesh_fixture("empty_neighborhood_zero_row.json")
    result = run_soa(
        mesh,
        SOAConfig(alpha=1.0, topology_k=1, telemetry_k=1, neighborhood_threshold=1e-12, empty_neighborhood="undefined", seed=1),
    )
    assert result.mof_record.neighborhoods == {"a": [], "b": []}
