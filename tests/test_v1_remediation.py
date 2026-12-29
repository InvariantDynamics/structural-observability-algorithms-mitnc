from __future__ import annotations

import numpy as np
import pytest

from structural_observability import (
    ClaimRung,
    GraphConfig,
    IncidentConfig,
    MeshRecord,
    RankingRecord,
    SOAConfig,
    ScenarioConfig,
    TelemetryConfig,
    compute_calibration,
)
from structural_observability.operators import backward_diffusion_operator as legacy_backward_diffusion
from structural_observability.suite import TrialSummary
from structural_observability.v1 import (
    SOAConfigV1,
    backward_diffusion_operator,
    classify_claims,
    generate_synthetic_mesh,
    median_r_obs,
    neumann_backward_diffusion_operator,
    ratio_of_means_r_obs,
    run_soa,
    run_suite,
    run_trial,
    shift_incident_window,
    suite_report,
    summarize_time_series,
    summarize_trials,
)


def test_neumann_backward_diffusion_formula_and_beta_sensitivity() -> None:
    # Chain: root -> mid -> leaf; reverse-oriented affinity has rows pointing
    # upstream so T_F.T pushes downstream potential back to root.
    affinity = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    # Leaf has strong downstream anomaly, mid has stronger local potential.
    # For small beta, local potential U_F dominates (mid > root);
    # for larger beta, upstream accumulation makes root overtake mid.
    potential = np.array([1.0, 1.2, 2.0], dtype=float)

    low_beta = neumann_backward_diffusion_operator(affinity, potential, steps=2, beta=0.05)
    high_beta = neumann_backward_diffusion_operator(affinity, potential, steps=2, beta=0.95)

    # Exact closed-form check for 2 steps: U + beta*T^T U + beta^2*(T^T)^2 U
    # T^T @ [1.0, 1.2, 2.0] = [1.2, 2.0, 0.0]
    # (T^T)^2 @ [1.0, 1.2, 2.0] = [2.0, 0.0, 0.0]
    for beta, observed in ((0.05, low_beta), (0.95, high_beta)):
        expected = np.array(
            [
                1.0 + beta * 1.2 + (beta**2) * 2.0,
                1.2 + beta * 2.0,
                2.0,
            ],
            dtype=float,
        )
        np.testing.assert_allclose(observed, expected)

    # Beta genuinely changes the ranking between root (0) and mid (1) / leaf (2)
    assert np.argmax(low_beta) == 2
    assert low_beta[1] > low_beta[0]
    assert np.argmax(high_beta) == 0
    assert high_beta[0] > high_beta[1]

    # Legacy power mode still reproduces the exact M0 operator
    np.testing.assert_allclose(
        backward_diffusion_operator(affinity, potential, steps=2, beta=0.85, mode="legacy_power"),
        legacy_backward_diffusion(affinity, potential, steps=2, beta=0.85),
    )


def test_shift_incident_window_no_wrap_prevents_baseline_contamination() -> None:
    window = np.zeros(24, dtype=float)
    window[10:20] = 1.0

    no_wrap = shift_incident_window(window, lag=8, allow_wrap=False)
    assert no_wrap[:10].sum() == 0.0
    assert no_wrap[18:24].sum() == 6.0

    wrapped = shift_incident_window(window, lag=8, allow_wrap=True)
    assert wrapped[:4].sum() == 4.0  # legacy np.roll leaks into t=0..3


def test_baseline_shift_potential_preserves_boxcar_step_and_beats_time_permuted() -> None:
    # Construct a clean boxcar step incident: node 0 is true root with constant step
    # across [t0, t1), node 1 has lagged attenuated step, nodes 2-3 have background noise.
    rng = np.random.default_rng(42)
    T, t0, t1 = 48, 16, 36
    series = rng.normal(0.0, 0.1, size=(4, T, 2))
    series[0, t0:t1, :] += 4.0
    series[1, t0 + 4 : t1 + 4, :] += 2.0

    _, legacy_pot = summarize_time_series(
        series,
        potential_mode="legacy_max_minus_mean",
        incident_window=(t0, t1),
    )
    _, repaired_pot = summarize_time_series(
        series,
        potential_mode="baseline_shift",
        baseline_window=(0, t0),
        incident_window=(t0, t1),
    )

    # Legacy max-minus-mean inside [t0, t1) cancels the constant step on node 0
    assert legacy_pot[1] > legacy_pot[0]
    # Baseline-shift preserves the constant step and ranks node 0 highest
    assert repaired_pot[0] > repaired_pot[1] > 0.0

    # End-to-end synthetic step incident check: baseline_shift SOA beats time-permuted control
    scenario = ScenarioConfig(
        graph=GraphConfig(n_services=24, n_domains=4),
        telemetry=TelemetryConfig(T=48, t0=16, t1=36, incident_amp=3.0, base_sigma=0.12),
        incident=IncidentConfig(mode="single_nonhub", root_seed=7),
    )
    m_so_vals: list[float] = []
    m_tp_vals: list[float] = []
    for seed in range(10):
        trial_scenario = ScenarioConfig(
            graph=scenario.graph,
            telemetry=scenario.telemetry,
            incident=IncidentConfig(mode="single_nonhub", root_seed=100 + seed),
        )
        res = run_trial(
            trial_scenario,
            alpha=0.5,
            graph_seed=200 + seed,
            telemetry_seed=300 + seed,
            potential_mode="baseline_shift",
            diffusion_mode="neumann",
        )
        assert res.calibration_record.metadata["time_permuted_available"] is True
        assert res.calibration_record.M_time_permuted is not None
        m_so_vals.append(res.calibration_record.M_SO)
        m_tp_vals.append(float(res.calibration_record.M_time_permuted))

    assert float(np.mean(m_so_vals)) > float(np.mean(m_tp_vals))


def test_missing_time_series_marks_time_permuted_not_applicable() -> None:
    mesh = MeshRecord(
        time_index="no_ts",
        nodes=["z_root", "a_leaf", "b_mid"],
        directed_edges=[("z_root", "b_mid"), ("b_mid", "a_leaf")],
        edge_weights=[1.0, 1.0],
        telemetry_matrix=[[5.0, 4.0], [0.1, 0.1], [1.0, 0.8]],
        metadata={"true_root": "z_root"},
    )
    result = run_soa(mesh, SOAConfigV1(alpha=0.5, diffusion_steps=1, seed=3))

    assert result.calibration_record.metadata["time_permuted_available"] is False
    assert result.calibration_record.metadata["time_permuted_status"] == "not_applicable"
    assert result.calibration_record.M_time_permuted is None
    assert "time_permuted" not in result.calibration_record.control_ranks
    assert "time_permuted" not in result.calibration_record.control_scores
    assert result.calibration_record.gate_results["lift_vs_time_permuted"] is None
    assert result.mof_record.diagnostic_fields["controls"]["time_permuted_backward_diffusion"] is None
    # Serializes cleanly to strict JSON
    result.to_json()


def test_classify_claims_gates_operational_superiority_strictly() -> None:
    # Case 1: Beats telemetry and topology, but worse than random (denominator invalid)
    cal_worse_than_random = compute_calibration(
        M_SO=0.5,
        M_random=1.0,
        M_degree=0.2,
        M_shuffled_anomaly=0.2,
        M_shuffled_telemetry=0.2,
        M_time_permuted=0.2,
        M_topology=0.33,
        M_telemetry=0.14,
    )
    rep1 = classify_claims(cal_worse_than_random)
    assert rep1.projected_shadow_detectability is False
    assert rep1.strict_structural_observability is False
    assert rep1.operational_superiority is False
    assert rep1.highest_supported_rung == ClaimRung.INSUFFICIENT

    # Case 2: Projected passes and beats telemetry/topology, but fails a negative control
    cal_control_fail = compute_calibration(
        M_SO=0.8,
        M_random=0.1,
        M_degree=0.9,
        M_shuffled_anomaly=0.1,
        M_shuffled_telemetry=0.1,
        M_time_permuted=0.1,
        M_topology=0.5,
        M_telemetry=0.4,
    )
    rep2 = classify_claims(cal_control_fail)
    assert rep2.projected_shadow_detectability is True
    assert rep2.strict_structural_observability is False
    assert rep2.operational_superiority is False
    assert rep2.highest_supported_rung == ClaimRung.PROJECTED_SHADOW_DETECTABILITY

    # Case 3: Controls pass and projected passes, but rank gate fails
    cal_rank_fail = compute_calibration(
        M_SO=0.8,
        M_random=0.1,
        M_degree=0.2,
        M_shuffled_anomaly=0.1,
        M_shuffled_telemetry=0.1,
        M_time_permuted=0.1,
        M_topology=0.5,
        M_telemetry=0.4,
    )
    bad_ranking = RankingRecord(
        candidate_scores={"root": 0.1},
        candidate_ranks={"root": 15},
        top_k={"top1": ["other"]},
        true_root_if_known="root",
        reciprocal_rank_if_known=1.0 / 15.0,
    )
    rep3 = classify_claims(cal_rank_fail, bad_ranking, strict_top_k=10)
    assert rep3.projected_shadow_detectability is True
    assert rep3.strict_structural_observability is False
    assert rep3.operational_superiority is False
    assert rep3.highest_supported_rung == ClaimRung.PROJECTED_SHADOW_DETECTABILITY

    # Case 4: All gates pass -> OPERATIONAL_SUPERIORITY
    good_ranking = RankingRecord(
        candidate_scores={"root": 1.0},
        candidate_ranks={"root": 1},
        top_k={"top1": ["root"]},
        true_root_if_known="root",
        reciprocal_rank_if_known=1.0,
    )
    rep4 = classify_claims(cal_rank_fail, good_ranking, strict_top_k=10)
    assert rep4.projected_shadow_detectability is True
    assert rep4.strict_structural_observability is True
    assert rep4.operational_superiority is True
    assert rep4.highest_supported_rung == ClaimRung.OPERATIONAL_SUPERIORITY


def test_run_trial_does_not_mutate_caller_soa_config() -> None:
    scenario = ScenarioConfig(
        graph=GraphConfig(n_services=10),
        telemetry=TelemetryConfig(T=24, t0=8, t1=18),
        incident=IncidentConfig(root_seed=2),
    )
    caller_legacy_cfg = SOAConfig(alpha=0.25, seed=99, diffusion_steps=2)
    run_trial(scenario, alpha=0.75, graph_seed=11, telemetry_seed=22, soa_config=caller_legacy_cfg)
    assert caller_legacy_cfg.alpha == 0.25
    assert caller_legacy_cfg.seed == 99

    caller_v1_cfg = SOAConfigV1(alpha=0.25, seed=99, diffusion_steps=2)
    run_trial(scenario, alpha=0.75, graph_seed=11, telemetry_seed=22, soa_config=caller_v1_cfg)
    assert caller_v1_cfg.alpha == 0.25
    assert caller_v1_cfg.seed == 99


def test_reporting_ratio_of_means_and_median_resist_small_denominator_blowup() -> None:
    def _make_trial(tid: int, m_so: float, m_rand: float, m_tel: float) -> TrialSummary:
        denom = m_tel - m_rand
        r_obs = (m_so - m_rand) / denom if denom > 0 else None
        return TrialSummary(
            trial_id=tid,
            config_id=0,
            graph_seed=tid,
            telemetry_seed=tid,
            alpha=0.5,
            incident_mode="single_nonhub",
            missing_rate=0.0,
            true_root="svc_000",
            top1="svc_000",
            true_rank=1,
            M_SO=m_so,
            M_random=m_rand,
            M_telemetry=m_tel,
            M_topology=0.5,
            M_best_single_channel=max(0.5, m_tel),
            R_obs=r_obs,
            Delta_obs=None if r_obs is None else 1.0 - r_obs,
            Delta_abs=m_so - m_rand,
            denominator=denom,
            denominator_valid=denom > 0,
            small_denominator_warning=0 < denom < 0.05,
            projected_shadow_detectability=bool(r_obs is not None and r_obs > 0),
            strict_structural_observability=True,
            operational_superiority=True,
            claim_rung=ClaimRung.OPERATIONAL_SUPERIORITY.value,
        )

    # Trial 0 has tiny denominator 0.001 -> per-trial R_obs = 500.0!
    trials = [
        _make_trial(0, m_so=0.60, m_rand=0.10, m_tel=0.101),
        _make_trial(1, m_so=0.60, m_rand=0.10, m_tel=0.60),
        _make_trial(2, m_so=0.60, m_rand=0.10, m_tel=0.60),
    ]
    summary = summarize_trials(trials)
    assert summary["mean_R_obs_when_defined"] > 100.0  # per-trial mean blows up
    assert summary["median_R_obs"] == pytest.approx(1.0)
    assert summary["ratio_of_means_R_obs"] == pytest.approx(ratio_of_means_r_obs(trials))
    assert summary["ratio_of_means_R_obs"] < 2.0
    assert median_r_obs(trials) == pytest.approx(1.0)

    suite = run_suite(n_trials=1, base_seed=202, n_services=10)
    rep = suite_report(suite, ci_seed=0)
    assert "ratio_of_means_R_obs" in rep["aggregate"]
    assert "median_R_obs" in rep["aggregate"]
    for row in rep["groups"]:
        assert "ratio_of_means_R_obs" in row
        assert "median_R_obs" in row


def test_generate_synthetic_mesh_records_window_metadata() -> None:
    cfg = ScenarioConfig(
        graph=GraphConfig(n_services=8),
        telemetry=TelemetryConfig(T=30, t0=10, t1=22),
        incident=IncidentConfig(root_seed=1),
    )
    mesh = generate_synthetic_mesh(cfg, graph_seed=5, telemetry_seed=9)
    assert mesh.metadata["baseline_window"] == [0, 10]
    assert mesh.metadata["incident_window"] == [10, 22]
    assert mesh.metadata["potential_mode"] == "baseline_shift"
    assert mesh.metadata["allow_wrap"] is False
