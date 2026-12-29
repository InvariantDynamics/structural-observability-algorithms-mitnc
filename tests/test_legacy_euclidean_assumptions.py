from __future__ import annotations

import numpy as np
import pytest

from structural_observability import (
    MOFRecord,
    MeshRecord,
    SOAConfig,
    compare_observer_frames,
    run_soa,
)
from structural_observability.affinity import (
    construct_telemetry_affinity_from_matrix,
)


def _mesh(
    telemetry: list[list[float]],
    *,
    metadata: dict[str, object] | None = None,
) -> MeshRecord:
    nodes = [f"n{index}" for index in range(len(telemetry))]
    return MeshRecord(
        time_index="legacy-euclidean-characterization",
        nodes=nodes,
        directed_edges=[],
        edge_weights=[],
        telemetry_matrix=telemetry,
        metadata=metadata or {},
    )


def _mof(
    *,
    frame_id: str,
    affinity: list[list[float]],
    diagnostic_fields: dict[str, object],
) -> MOFRecord:
    return MOFRecord(
        nodes=["a", "b"],
        S_frame=affinity,
        chart_coordinates=[[0.0], [1.0]],
        neighborhoods={"a": ["b"], "b": ["a"]},
        diagnostic_potential=[0.0, 0.0],
        diagnostic_fields=diagnostic_fields,
        frame_metadata={"frame_id": frame_id},
    )


def test_euc_001_telemetry_affinity_is_standardized_positive_cosine() -> None:
    telemetry = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ]
    )

    affinity = construct_telemetry_affinity_from_matrix(
        telemetry,
        nodes=["a", "b", "c", "d"],
        standardize=True,
    )

    np.testing.assert_array_equal(
        affinity,
        np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        ),
    )


def test_euc_002_fallback_potential_is_positive_zscore_of_row_l2_norm() -> None:
    result = run_soa(
        _mesh([[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]]),
        SOAConfig(chart_method="none", seed=7),
    )

    row_norms = np.array([5.0, 0.0, 10.0])
    expected = np.clip(
        (row_norms - row_norms.mean()) / row_norms.std(),
        0.0,
        None,
    )
    np.testing.assert_allclose(result.mof_record.diagnostic_potential, expected)


def test_euc_003_identity_chart_slices_and_zero_pads_telemetry() -> None:
    mesh = _mesh(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        metadata={"diagnostic_potential": [0.0, 1.0]},
    )

    sliced = run_soa(mesh, SOAConfig(chart_dimension=2, seed=11))
    padded = run_soa(mesh, SOAConfig(chart_dimension=4, seed=11))

    assert sliced.mof_record.chart_coordinates == [[1.0, 2.0], [4.0, 5.0]]
    assert padded.mof_record.chart_coordinates == [
        [1.0, 2.0, 3.0, 0.0],
        [4.0, 5.0, 6.0, 0.0],
    ]


def test_euc_004_and_005_shadow_uses_frobenius_and_nodewise_cosine() -> None:
    epsilon = 1e-6
    source = _mof(
        frame_id="source",
        affinity=[[0.0, 3.0], [4.0, 0.0]],
        diagnostic_fields={"op_a": [1.0, 2.0], "op_b": [0.0, 0.0]},
    )
    restricted = _mof(
        frame_id="restricted",
        affinity=[[0.0, 0.0], [0.0, 0.0]],
        diagnostic_fields={"op_a": [0.0, 2.0], "op_b": [1.0, 0.0]},
    )

    shadow = compare_observer_frames(source, restricted, epsilon=epsilon)

    assert shadow.affinity_distortion == pytest.approx(5.0 / (5.0 + epsilon))
    assert shadow.guidance_inconsistency == {"a": 1.0, "b": 0.0}
    assert shadow.diagnostic_field_distortion == pytest.approx(0.5)


def test_euc_006_only_shared_finite_scalar_node_fields_participate() -> None:
    shared = {
        "alpha": [1.0, 2.0],
        "zeta": [3.0, 4.0],
        "controls": {"nested": [1.0, 2.0]},
        "wrong_length": [1.0],
        "boolean_field": [True, False],
        "non_finite": [1.0, float("inf")],
        "string_field": ["1", "2"],
    }
    source = _mof(
        frame_id="source",
        affinity=[[0.0, 1.0], [1.0, 0.0]],
        diagnostic_fields={**shared, "source_only": [5.0, 6.0]},
    )
    restricted = _mof(
        frame_id="restricted",
        affinity=[[0.0, 1.0], [1.0, 0.0]],
        diagnostic_fields={**shared, "restricted_only": [7.0, 8.0]},
    )

    shadow = compare_observer_frames(source, restricted)

    assert shadow.blind_set_summary["diagnostic_evidence"]["shared_operators"] == [
        "alpha",
        "zeta",
    ]
    assert shadow.diagnostic_field_distortion == pytest.approx(0.0)
