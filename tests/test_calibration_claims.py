from __future__ import annotations

import json
from pathlib import Path

from structural_observability import ClaimRung, compute_calibration
from structural_observability.claims import classify_claims


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict[str, float]:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def test_recovery_defined_only_when_telemetry_beats_random() -> None:
    data = _load("telemetry_reference_beats_random.json")
    data.pop("description")
    record = compute_calibration(**data)
    assert record.denominator_valid is True
    assert record.R_obs is not None
    assert record.Delta_obs is not None
    assert record.Delta_abs == record.M_SO - record.M_random


def test_invalid_denominator_emits_undefined_recovery_and_delta_abs() -> None:
    data = _load("telemetry_reference_not_beats_random.json")
    data.pop("description")
    record = compute_calibration(**data)
    assert record.denominator_valid is False
    assert record.R_obs is None
    assert record.Delta_obs is None
    assert record.Delta_abs == record.M_SO - record.M_random


def test_claim_classification_keeps_rungs_separate() -> None:
    record = compute_calibration(
        M_SO=0.6,
        M_random=0.2,
        M_degree=0.1,
        M_shuffled_anomaly=0.1,
        M_shuffled_telemetry=0.1,
        M_time_permuted=0.1,
        M_topology=0.4,
        M_telemetry=0.8,
    )
    report = classify_claims(record)
    assert report.projected_shadow_detectability is True
    assert report.operational_superiority is False
    assert report.highest_supported_rung in {
        ClaimRung.PROJECTED_SHADOW_DETECTABILITY,
        ClaimRung.STRICT_STRUCTURAL_OBSERVABILITY,
    }
