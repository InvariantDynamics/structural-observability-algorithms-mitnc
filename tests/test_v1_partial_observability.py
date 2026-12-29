from __future__ import annotations

import warnings

import numpy as np
import pytest

from structural_observability import (
    GraphConfig,
    IncidentConfig,
    ScenarioConfig,
    TelemetryConfig,
    blend_affinities,
    compare_observer_frames,
)
from structural_observability.v1 import (
    SOAConfigV1,
    backward_diffusion_operator,
    blend_affinities_observation_aware,
    censor_mesh,
    compare_observer_frames_v1,
    generate_synthetic_mesh,
    neumann_backward_diffusion_operator,
    node_telemetry_observability,
    run_partial_observability_suite,
    run_soa,
    shadow_aware_backward_diffusion_operator,
    summarize_time_series,
)


def test_all_nan_and_flatline_censored_nodes_produce_no_warnings_and_zero_observability() -> None:
    rng = np.random.default_rng(123)
    series = rng.normal(0.0, 0.2, size=(4, 30, 3))
    series[0, :, :] = np.nan  # missing sensor
    series[1, :, :] = 0.0  # dead/flatline zero sensor
    series[2, 12:24, :] += 3.0  # active anomalous sensor

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        features, potential = summarize_time_series(
            series,
            potential_mode="baseline_shift",
            baseline_window=(0, 12),
            incident_window=(12, 24),
        )
        obs = node_telemetry_observability(
            series,
            baseline_window=(0, 12),
            incident_window=(12, 24),
        )

    assert np.isfinite(features).all()
    assert np.isfinite(potential).all()
    assert obs[0] == 0.0
    assert obs[1] == 0.0
    assert obs[2] == pytest.approx(1.0)
    assert obs[3] == pytest.approx(1.0)
    assert potential[2] > potential[3] >= 0.0


def test_observation_aware_blending_and_shadow_diffusion_reduce_to_canonical_under_full_obs() -> None:
    topo = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.2, 0.8, 0.0],
        ],
        dtype=float,
    )
    tele = np.array(
        [
            [0.0, 0.6, 0.4],
            [0.5, 0.0, 0.5],
            [0.1, 0.9, 0.0],
        ],
        dtype=float,
    )
    full_obs = np.ones(3, dtype=float)
    potential = np.array([1.0, 1.5, 2.0], dtype=float)

    blended_full = blend_affinities_observation_aware(topo, tele, full_obs, alpha=0.5)
    blended_plain = blend_affinities(topo, tele, alpha=0.5)
    np.testing.assert_allclose(blended_full, blended_plain)

    shadow_full = shadow_aware_backward_diffusion_operator(
        blended_full, potential, observability=full_obs, steps=2, beta=0.85
    )
    neumann_full = neumann_backward_diffusion_operator(
        blended_plain, potential, steps=2, beta=0.85
    )
    np.testing.assert_allclose(shadow_full, neumann_full)

    # When node 0 (parent) is unobserved, edge (1 -> 0) keeps full structural weight (1.0 vs 0.5)
    partial_obs = np.array([0.0, 1.0, 1.0], dtype=float)
    blended_partial = blend_affinities_observation_aware(topo, tele, partial_obs, alpha=0.5)
    assert blended_partial[1, 0] > blended_plain[1, 0]
    assert blended_partial[1, 0] == pytest.approx(1.0)

    # Via dispatcher
    dispatched = backward_diffusion_operator(
        blended_partial,
        np.array([0.0, 2.0, 1.0], dtype=float),
        steps=2,
        beta=0.85,
        mode="shadow_aware",
        observability=partial_obs,
    )
    assert dispatched[0] > 0.0


def test_compare_observer_frames_v1_detects_telemetry_blind_root_and_preserves_m0_metrics() -> None:
    scenario = ScenarioConfig(
        graph=GraphConfig(n_services=16),
        telemetry=TelemetryConfig(),
        incident=IncidentConfig(mode="single_nonhub", root_seed=211),
    )
    full_mesh = generate_synthetic_mesh(scenario, graph_seed=101, telemetry_seed=106)
    root = str(full_mesh.metadata["true_root"])
    restricted_mesh = censor_mesh(full_mesh, {root}, missing_value="nan")

    cfg = SOAConfigV1(
        alpha=0.5,
        topology_mode="reverse",
        sigma_sp=0.6,
        topology_k=6,
        diffusion_steps=2,
        diffusion_mode="shadow_aware",
        observation_aware_blending=True,
        seed=106,
    )
    full_res = run_soa(full_mesh, cfg)
    rest_res = run_soa(restricted_mesh, cfg, reference_mof=full_res.mof_record)

    base_shadow = compare_observer_frames(full_res.mof_record, rest_res.mof_record)
    v1_shadow = compare_observer_frames_v1(full_res.mof_record, rest_res.mof_record)

    # Preserves frozen M0 distortion metrics bit-for-bit
    assert v1_shadow.affinity_distortion == pytest.approx(base_shadow.affinity_distortion)
    assert v1_shadow.neighborhood_distortion == pytest.approx(base_shadow.neighborhood_distortion)
    assert v1_shadow.diagnostic_field_distortion == pytest.approx(base_shadow.diagnostic_field_distortion)
    assert v1_shadow.guidance_inconsistency == base_shadow.guidance_inconsistency

    # Surfaces telemetry-blind root even though topology edges stay intact
    assert root in v1_shadow.blind_set_summary["telemetry_blind_nodes"]
    assert v1_shadow.blind_set_summary["shadow_gap_detected"] is True
    assert rest_res.shadow_record.blind_set_summary["status"] == "evaluated"
    assert root in rest_res.shadow_record.blind_set_summary["telemetry_blind_nodes"]

    # Strict JSON serialization succeeds
    rest_res.to_json()


def test_partial_observability_suite_recovers_censored_root_and_passes_negative_control() -> None:
    report = run_partial_observability_suite(
        n_trials=8,
        base_seed=101,
        n_services=20,
        alpha=0.5,
        sigma_sp=0.6,
        topology_k=6,
        diffusion_steps=2,
        diffusion_beta=0.85,
        imputation_gain=0.85,
    )
    by_key = {(row["incident_mode"], row["regime"]): row for row in report["regimes"]}

    # Hub root-censored: shadow-aware beats both plain Neumann and telemetry-only
    hub_rc = by_key[("single_hub", "root_censored")]
    assert hub_rc["shadow_aware_mean_M_SO"] > hub_rc["neumann_mean_M_SO"]
    assert hub_rc["shadow_aware_mean_M_SO"] > hub_rc["mean_M_telemetry"]
    assert hub_rc["shadow_aware_mean_M_SO"] >= 0.85
    assert hub_rc["shadow_root_telemetry_blind_rate"] == pytest.approx(1.0)
    assert hub_rc["shadow_gap_detected_rate"] == pytest.approx(1.0)

    # Non-hub root-censored: shadow-aware delivers strong lift over plain Neumann and telemetry-only
    nonhub_rc = by_key[("single_nonhub", "root_censored")]
    assert nonhub_rc["shadow_aware_mean_M_SO"] > nonhub_rc["neumann_mean_M_SO"] + 0.25
    assert nonhub_rc["shadow_aware_mean_M_SO"] > nonhub_rc["mean_M_telemetry"] + 0.30
    assert nonhub_rc["shadow_root_telemetry_blind_rate"] == pytest.approx(1.0)

    # Negative control: censoring 1-hop parent of an observed root does not collapse accuracy
    nonhub_neg = by_key[("single_nonhub", "nonroot_parent_censored_control")]
    assert nonhub_neg["shadow_aware_mean_M_SO"] >= 0.75
    assert nonhub_neg["shadow_aware_mean_M_SO"] > nonhub_neg["mean_M_shuffled_anomaly"]
    assert nonhub_neg["shadow_root_telemetry_blind_rate"] == pytest.approx(0.0)
