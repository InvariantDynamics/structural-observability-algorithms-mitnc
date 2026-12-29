from __future__ import annotations

import math

import pytest

from structural_observability.records import MOFRecord, RankingRecord
from structural_observability.v1 import (
    SOAConfigV1,
    build_observer_support_credit_controls,
    build_observer_support_credit_report,
    censor_mesh,
    generate_synthetic_mesh,
    run_soa,
)


def _manual_mof() -> MOFRecord:
    return MOFRecord(
        nodes=["a", "b", "c", "d"],
        S_frame=[
            [0.0, 0.5, 0.5, 0.0],
            [0.4, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0, 0.0],
        ],
        chart_coordinates=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        neighborhoods={"a": ["b", "c"], "b": ["a"], "c": [], "d": ["a"]},
        diagnostic_potential=[0.1, 0.2, 0.3, 0.4],
        diagnostic_fields={
            "backward_diffusion": [0.8, 0.2, 0.0, 0.0],
            "simple_lagged_flow": [0.25, 0.25, 0.25, 0.25],
            "controls": {
                "shuffled_anomaly_backward_diffusion": [0.1, 0.2, 0.3, 0.4],
                "time_permuted_backward_diffusion": None,
                "degree": [2.0, 1.0, 0.0, 1.0],
            },
        },
        frame_metadata={
            "frame_id": "support-credit-test-frame",
            "telemetry_observability": {
                "a": 1.0,
                "b": 1.0,
                "c": 0.0,
                "d": 0.5,
            },
        },
    )


def test_support_credit_report_quantifies_support_credit_and_telemetry_blindness() -> None:
    mof = _manual_mof()
    ranking = RankingRecord(
        candidate_scores={"a": 0.1, "b": 0.3, "c": 0.4, "d": 0.2},
        candidate_ranks={"c": 1, "b": 2, "d": 3, "a": 4},
        top_k={"top1": ["c"]},
    )
    report = build_observer_support_credit_report(
        mof,
        ranking_record=ranking,
        dense_support_threshold=0.5,
    )
    assert report["schema_version"] == "sno.soa_support_credit.v1"
    assert report["evidence_class"] == "SOA_OBSERVER_SUPPORT_CREDIT_DIAGNOSTIC"
    assert report["claim_classification"] == "observer_support_credit_not_evidence"
    assert report["authority_state"] == "NO_AUTHORITY"
    assert report["observer_frame_id"] == "support-credit-test-frame"
    assert report["node_count"] == 4

    assert report["support"]["mean_active_neighbors_per_node"] == pytest.approx(1.0)
    assert report["support"]["median_active_neighbors_per_node"] == pytest.approx(1.0)
    assert report["support"]["max_active_neighbors_per_node"] == 2
    assert report["support"]["zero_support_node_count"] == 1
    assert report["support"]["dense_node_fraction"] == pytest.approx(0.25)

    assert report["telemetry"]["evaluated"] is True
    assert report["telemetry"]["blind_nodes"] == ["c"]
    assert report["telemetry"]["blind_node_count"] == 1
    assert report["telemetry"]["mean_observability"] == pytest.approx(0.625)

    credit = report["diffusion_credit"]
    assert credit["top_10_credit_share"] == pytest.approx(1.0)
    assert credit["nodes_for_80pct_credit"] == 1
    assert credit["max_node_credit_share"] == pytest.approx(0.8)
    assert credit["credit_weighted_support_fraction"] == pytest.approx(0.6)
    assert credit["credit_from_dense_nodes"] == pytest.approx(0.8)

    ranking_credit = report["ranking_credit"]
    assert ranking_credit["top_10_credit_share"] == pytest.approx(1.0)
    assert ranking_credit["nodes_for_80pct_credit"] == 3
    assert ranking_credit["max_node_credit_share"] == pytest.approx(0.4)

    by_node = {item["node_id"]: item for item in report["node_summaries"]}
    assert by_node["a"]["support_count"] == 2
    assert by_node["c"]["telemetry_blind"] is True
    assert by_node["c"]["support_count"] == 0
    assert by_node["a"]["credit"] == pytest.approx(0.8)
    assert by_node["a"]["ranking_credit"] == pytest.approx(0.1)

    controls = build_observer_support_credit_controls(mof)
    assert "backward_diffusion" in controls["field_reports"]
    assert "simple_lagged_flow" in controls["field_reports"]
    assert "controls.shuffled_anomaly_backward_diffusion" in controls["field_reports"]
    assert "controls.degree" in controls["field_reports"]
    assert controls["not_evaluated_fields"] == ["controls.time_permuted_backward_diffusion"]


def test_support_credit_report_on_v1_partial_observability_run_is_deterministic() -> None:
    full_mesh = generate_synthetic_mesh(graph_seed=101, telemetry_seed=106)
    root = str(full_mesh.metadata["true_root"])
    restricted_mesh = censor_mesh(full_mesh, {root}, missing_value="nan")
    cfg = SOAConfigV1(
        alpha=0.5,
        sigma_sp=0.6,
        topology_k=6,
        diffusion_steps=2,
        diffusion_mode="shadow_aware",
        observation_aware_blending=True,
        seed=106,
    )
    full_result = run_soa(full_mesh, cfg)
    restricted_result = run_soa(
        restricted_mesh,
        cfg,
        reference_mof=full_result.mof_record,
    )
    report = build_observer_support_credit_report(
        restricted_result.mof_record,
        ranking_record=restricted_result.ranking_record,
    )
    repeated = build_observer_support_credit_report(
        restricted_result.mof_record,
        ranking_record=restricted_result.ranking_record,
    )
    assert report == repeated
    assert root in report["telemetry"]["blind_nodes"]
    assert report["node_count"] == len(restricted_result.mof_record.nodes)
    assert 0.0 <= report["diffusion_credit"]["top_10_credit_share"] <= 1.0 + 1e-12
    assert math.isfinite(report["support"]["mean_active_neighbors_per_node"])
    controls = build_observer_support_credit_controls(restricted_result.mof_record)
    assert "backward_diffusion" in controls["field_reports"]
    assert "controls.shuffled_anomaly_backward_diffusion" in controls["field_reports"]
    assert "controls.time_permuted_backward_diffusion" in controls["field_reports"]


def test_support_credit_report_fails_closed_on_invalid_inputs() -> None:
    mof = _manual_mof()
    mof.S_frame = [[0.0, 1.0], [1.0, 0.0]]
    with pytest.raises(ValueError, match="square and aligned"):
        build_observer_support_credit_report(mof)

    mof = _manual_mof()
    mof.diagnostic_fields.pop("backward_diffusion")
    with pytest.raises(ValueError, match="backward_diffusion"):
        build_observer_support_credit_report(mof)

    with pytest.raises(ValueError):
        build_observer_support_credit_report(_manual_mof(), support_epsilon=-1.0)
    with pytest.raises(ValueError):
        build_observer_support_credit_report(_manual_mof(), dense_support_threshold=1.5)
