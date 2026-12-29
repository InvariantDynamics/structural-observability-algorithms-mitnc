from __future__ import annotations

from .records import CalibrationRecord


def mrr_from_rank(rank: int) -> float:
    if int(rank) <= 0:
        raise ValueError("rank must be positive")
    return 1.0 / float(rank)


def compute_calibration(
    *,
    M_SO: float,
    M_random: float,
    M_degree: float,
    M_shuffled_anomaly: float,
    M_shuffled_telemetry: float,
    M_time_permuted: float,
    M_topology: float,
    M_telemetry: float,
    M_best_single_channel: float | None = None,
    control_ranks: dict[str, int] | None = None,
    control_scores: dict[str, object] | None = None,
    metadata: dict[str, object] | None = None,
) -> CalibrationRecord:
    m_best = float(max(M_topology, M_telemetry)) if M_best_single_channel is None else float(M_best_single_channel)
    denominator = float(M_telemetry) - float(M_random)
    denominator_valid = bool(denominator > 0.0)
    R_obs = (float(M_SO) - float(M_random)) / denominator if denominator_valid else None
    Delta_obs = 1.0 - R_obs if R_obs is not None else None
    Delta_abs = float(M_SO) - float(M_random)
    gate_results = {
        "lift_vs_random": bool(M_SO > M_random),
        "lift_vs_degree": bool(M_SO > M_degree),
        "lift_vs_shuffled_anomaly": bool(M_SO > M_shuffled_anomaly),
        "lift_vs_shuffled_telemetry": bool(M_SO > M_shuffled_telemetry),
        "lift_vs_time_permuted": bool(M_SO > M_time_permuted),
        "lift_vs_topology": bool(M_SO > M_topology),
        "lift_vs_telemetry": bool(M_SO > M_telemetry),
        "lift_vs_best_single_channel": bool(M_SO > m_best),
        "control_lift_gate": bool(
            M_SO > max(M_random, M_degree, M_shuffled_anomaly, M_shuffled_telemetry, M_time_permuted)
        ),
    }
    return CalibrationRecord(
        M_SO=float(M_SO),
        M_random=float(M_random),
        M_degree=float(M_degree),
        M_shuffled_anomaly=float(M_shuffled_anomaly),
        M_shuffled_telemetry=float(M_shuffled_telemetry),
        M_time_permuted=float(M_time_permuted),
        M_topology=float(M_topology),
        M_telemetry=float(M_telemetry),
        M_best_single_channel=m_best,
        R_obs=None if R_obs is None else float(R_obs),
        Delta_obs=None if Delta_obs is None else float(Delta_obs),
        Delta_abs=float(Delta_abs),
        denominator_valid=denominator_valid,
        denominator=float(denominator),
        gate_results=gate_results,
        control_ranks=control_ranks or {},
        control_scores=control_scores or {},
        metadata=metadata or {},
    )


def calibration_from_metrics(
    *,
    M_SO: float,
    M_random: float,
    M_degree: float,
    M_shuffled_anomaly: float,
    M_shuffled_telemetry: float,
    M_time_permuted: float,
    M_topology: float,
    M_telemetry: float,
    M_best_single_channel: float | None = None,
) -> CalibrationRecord:
    """Compatibility wrapper for metric-only calibration fixtures."""
    return compute_calibration(
        M_SO=M_SO,
        M_random=M_random,
        M_degree=M_degree,
        M_shuffled_anomaly=M_shuffled_anomaly,
        M_shuffled_telemetry=M_shuffled_telemetry,
        M_time_permuted=M_time_permuted,
        M_topology=M_topology,
        M_telemetry=M_telemetry,
        M_best_single_channel=M_best_single_channel,
    )
