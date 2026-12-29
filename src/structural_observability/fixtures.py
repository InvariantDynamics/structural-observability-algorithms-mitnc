from __future__ import annotations

from structural_observability.calibration import calibration_from_metrics
from structural_observability.mesh import tiny_directed_root_mesh
from structural_observability.records import CalibrationRecord, MeshRecord


def tiny_directed_graph_known_root() -> MeshRecord:
    return tiny_directed_root_mesh()


def telemetry_reference_beats_random() -> CalibrationRecord:
    return calibration_from_metrics(
        M_SO=0.60,
        M_random=0.25,
        M_degree=0.20,
        M_shuffled_anomaly=0.20,
        M_shuffled_telemetry=0.20,
        M_time_permuted=0.20,
        M_topology=0.40,
        M_telemetry=0.75,
    )


def telemetry_reference_not_above_random() -> CalibrationRecord:
    return calibration_from_metrics(
        M_SO=0.40,
        M_random=0.50,
        M_degree=0.20,
        M_shuffled_anomaly=0.20,
        M_shuffled_telemetry=0.20,
        M_time_permuted=0.20,
        M_topology=0.30,
        M_telemetry=0.25,
    )


def shuffled_anomaly_negative_control() -> CalibrationRecord:
    return calibration_from_metrics(
        M_SO=0.65,
        M_random=0.25,
        M_degree=0.30,
        M_shuffled_anomaly=0.60,
        M_shuffled_telemetry=0.25,
        M_time_permuted=0.25,
        M_topology=0.45,
        M_telemetry=0.70,
    )


def time_permuted_telemetry_negative_control() -> CalibrationRecord:
    return calibration_from_metrics(
        M_SO=0.65,
        M_random=0.25,
        M_degree=0.30,
        M_shuffled_anomaly=0.25,
        M_shuffled_telemetry=0.25,
        M_time_permuted=0.62,
        M_topology=0.45,
        M_telemetry=0.70,
    )


def zero_row_affinity_fixture() -> dict[str, object]:
    return {"S_frame": [[0.0, 0.0], [0.0, 0.0]], "fallback_policy": {"zero_row_affinity": "zero", "empty_neighborhood": "empty_list"}}
