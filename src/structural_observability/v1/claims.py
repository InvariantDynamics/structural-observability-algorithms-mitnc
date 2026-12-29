from __future__ import annotations

from ..claims import ClaimRung, ControlReport
from ..records import CalibrationRecord, RankingRecord


def classify_claims(
    calibration: CalibrationRecord,
    ranking: RankingRecord | None = None,
    *,
    strict_top_k: int = 10,
) -> ControlReport:
    """Classify claim rungs with strict monotonic gating.

    ``OPERATIONAL_SUPERIORITY`` requires both ``projected_shadow_detectability``
    and ``strict_structural_observability`` (control lift + rank gate) in addition
    to exceeding telemetry-only and best-single-channel baselines.
    """
    projected = bool(
        calibration.denominator_valid
        and calibration.R_obs is not None
        and calibration.R_obs > 0.0
    )
    rank_gate = True
    true_rank = None
    if ranking is not None and ranking.true_root_if_known is not None:
        true_rank = ranking.candidate_ranks[ranking.true_root_if_known]
        rank_gate = true_rank <= int(strict_top_k)
    strict_controls = bool(calibration.gate_results.get("control_lift_gate", False))
    strict = bool(strict_controls and rank_gate)
    operational = bool(
        projected
        and strict
        and calibration.M_SO > calibration.M_telemetry
        and calibration.M_SO > calibration.M_best_single_channel
    )

    if operational:
        rung = ClaimRung.OPERATIONAL_SUPERIORITY
    elif strict:
        rung = ClaimRung.STRICT_STRUCTURAL_OBSERVABILITY
    elif projected:
        rung = ClaimRung.PROJECTED_SHADOW_DETECTABILITY
    else:
        rung = ClaimRung.INSUFFICIENT

    rationale = [
        f"projected_shadow_detectability={projected}",
        f"control_lift_gate={strict_controls}",
        f"rank_gate_top_{strict_top_k}={rank_gate}",
        f"operational_superiority={operational}",
    ]
    if true_rank is not None:
        rationale.append(f"true_rank={true_rank}")
    return ControlReport(
        projected_shadow_detectability=projected,
        strict_structural_observability=strict,
        operational_superiority=operational,
        highest_supported_rung=rung,
        rationale=rationale,
        gate_results={**calibration.gate_results, "rank_gate": rank_gate},
    )
