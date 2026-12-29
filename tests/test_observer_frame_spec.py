from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

import structural_observability
from structural_observability.frames import GeometrySpec, ObserverFrameSpec


PROJECT_ROOT = Path(__file__).parents[1]
VECTOR_ROOT = PROJECT_ROOT / "tests" / "vectors" / "observer-frame-spec-v1.0"


def _vector_geometry() -> GeometrySpec:
    return GeometrySpec(
        geometry_kind="vector_euclidean",
        backend_id="legacy.vector_euclidean",
        backend_version="0.1.0",
        capability_requirements=(
            "neighborhoods.v1",
            "pairwise_affinity.v1",
            "distance.v1",
        ),
        coordinate_domain={
            "kind": "finite_vectors",
            "dimension": 2,
            "scalar": "float64",
        },
        validity_domain={
            "requires": ["finite_coordinates", "shared_coordinate_system"]
        },
        invalidation_conditions=(
            "coordinate_dimension_mismatch",
            "nonfinite_coordinate",
        ),
    )


def _vector_frame(**overrides: object) -> ObserverFrameSpec:
    values: dict[str, object] = {
        "frame_id": "soa-v1-vector-contract-example",
        "system_ref": "mesh-contract:tiny-directed-root.v0.2",
        "scope": {"nodes": "all", "edge_domain": "directed"},
        "time_spec": {"mode": "single_record", "time_index": 0},
        "query_ref": "query:root-cause-ranking.v0.2",
        "projection_spec": {
            "method": "identity",
            "feature_projection": "all_columns",
        },
        "affinity_spec": {
            "method": "legacy_normalize_then_blend",
            "topology_weight": 0.5,
        },
        "representation_spec": {
            "kind": "legacy_chart",
            "chart_method": "identity",
            "dimension": 2,
        },
        "geometry_spec": _vector_geometry(),
        "neighborhood_spec": {
            "method": "threshold",
            "threshold": 1e-12,
            "include_self": False,
        },
        "potential_spec": {
            "window": "single_record",
            "aggregation": "provided_or_row_norm",
        },
        "operator_family": (
            {
                "name": "backward_diffusion",
                "kind": "finite_step_transpose_diffusion",
                "parameters": {"steps": 1, "beta": 0.85},
            },
        ),
        "control_suite": (
            "random_rank",
            "weighted_out_degree",
            "shuffled_anomaly",
        ),
        "fallback_policy": {
            "default": "fail_closed",
            "routes": [
                {
                    "failure_classes": ["empty_neighborhood"],
                    "target": "undefined_with_reporting",
                },
                {
                    "failure_classes": ["zero_row_affinity"],
                    "target": "zero_transition_row",
                },
            ],
        },
        "numerical_policy": {
            "policy_id": "legacy-exact.v0.2",
            "epsilon": 1e-9,
            "nonfinite": "reject",
        },
        "resolution_policy": {
            "mode": "pinned",
            "pinned_geometry_kind": "vector_euclidean",
        },
        "compute_budget": {
            "budget_class": "declaration_only",
            "on_exhaustion": "reject",
        },
        "uncertainty_spec": {
            "mode": "explicit",
            "missing_estimate": "not_evaluated",
        },
        "missingness_policy": {
            "mode": "declared_legacy",
            "undeclared_missingness": "reject",
        },
        "lineage_refs": (
            "formal:structural-observability.v0.2",
            "contract:legacy-frame-record.v0.2",
        ),
        "evidence_ceiling": "contract_conformance_only",
    }
    values.update(overrides)
    return ObserverFrameSpec(**values)


def _validators() -> tuple[Draft202012Validator, Draft202012Validator]:
    schema_root = files("structural_observability") / "schemas" / "v1"
    geometry_schema = json.loads(
        (schema_root / "geometry_spec_v1_0.schema.json").read_text()
    )
    frame_schema = json.loads(
        (schema_root / "observer_frame_spec_v1_0.schema.json").read_text()
    )
    registry = Registry().with_resource(
        geometry_schema["$id"],
        Resource.from_contents(geometry_schema),
    )
    return (
        Draft202012Validator(geometry_schema),
        Draft202012Validator(frame_schema, registry=registry),
    )


def test_vector_contract_matches_golden_vectors_and_schemas() -> None:
    geometry = _vector_geometry()
    frame = _vector_frame()
    expected_geometry = json.loads(
        (VECTOR_ROOT / "geometry-vector-euclidean.json").read_text()
    )
    expected_frame = json.loads(
        (VECTOR_ROOT / "observer-frame-vector-euclidean.json").read_text()
    )
    geometry_validator, frame_validator = _validators()

    assert geometry.to_dict() == expected_geometry
    assert frame.to_dict() == expected_frame
    assert list(geometry_validator.iter_errors(geometry.to_dict())) == []
    assert list(frame_validator.iter_errors(frame.to_dict())) == []
    assert GeometrySpec.from_dict(expected_geometry) == geometry
    assert ObserverFrameSpec.from_dict(expected_frame) == frame


def test_declarations_are_deeply_immutable_and_canonical() -> None:
    frame = _vector_frame()

    with pytest.raises(TypeError):
        frame.scope["nodes"] = "subset"  # type: ignore[index]
    with pytest.raises(TypeError):
        frame.geometry_spec.coordinate_domain["dimension"] = 3  # type: ignore[index]
    assert json.loads(frame.to_json()) == frame.to_dict()
    assert frame.to_json() == ObserverFrameSpec.from_dict(frame.to_dict()).to_json()


def test_content_digest_detects_tampering_and_semantic_change() -> None:
    frame = _vector_frame()
    changed = _vector_frame(query_ref="query:alternate")
    tampered = frame.to_dict()
    tampered["query_ref"] = "query:tampered"

    assert changed.content_digest != frame.content_digest
    with pytest.raises(ValueError, match="content_digest mismatch"):
        ObserverFrameSpec.from_dict(tampered)

    malformed_geometry = frame.geometry_spec.to_dict()
    malformed_geometry["capability_requirements"] = "distance.v1"
    with pytest.raises(TypeError, match="sequence of strings"):
        GeometrySpec.from_dict(malformed_geometry)


def test_authority_fallback_and_pinned_resolution_fail_closed() -> None:
    with pytest.raises(ValueError, match="NO_AUTHORITY"):
        _vector_frame(authority="EXECUTE")
    with pytest.raises(ValueError, match="generic fallback"):
        _vector_frame(
            fallback_policy={
                "default": "fail_closed",
                "routes": [{"failure_classes": ["any"], "target": "vector"}],
            }
        )
    with pytest.raises(ValueError, match="pinned resolution"):
        _vector_frame(
            resolution_policy={
                "mode": "pinned",
                "pinned_geometry_kind": "graph_discrete",
            }
        )


def test_intrinsic_declaration_requires_metric_connection_path_and_claim_limit() -> None:
    common = {
        "geometry_kind": "riemannian_intrinsic",
        "backend_id": "research.intrinsic",
        "backend_version": "0.1.0",
        "capability_requirements": ("distance.v1", "transport.v1"),
        "coordinate_domain": {"kind": "manifold_points", "dimension": 2},
        "validity_domain": {"manifold_status": "model_assumption"},
    }
    with pytest.raises(ValueError, match="metric_spec"):
        GeometrySpec(**common)

    with pytest.raises(ValueError, match="curvature_spec"):
        GeometrySpec(
            **common,
            metric_spec={
                "constructor": "declared_only",
                "positive_definiteness_policy": "reject_non_spd",
            },
            connection_spec={
                "type": "levi_civita",
                "assumptions": ["metric_spd"],
            },
            path_policy={
                "selection_rule": "unique_shortest_or_abstain",
                "cut_locus_policy": "abstain",
                "singularity_policy": "abstain",
                "disconnected_policy": "abstain",
                "nonconvergence_policy": "abstain",
            },
            curvature_spec={},
        )

    intrinsic = GeometrySpec(
        **common,
        metric_spec={
            "constructor": "declared_only",
            "positive_definiteness_policy": "reject_non_spd",
        },
        connection_spec={"type": "levi_civita", "assumptions": ["metric_spd"]},
        path_policy={
            "selection_rule": "unique_shortest_or_abstain",
            "cut_locus_policy": "abstain",
            "singularity_policy": "abstain",
            "disconnected_policy": "abstain",
            "nonconvergence_policy": "abstain",
        },
        invalidation_conditions=("metric_not_spd", "path_ambiguous"),
    )
    geometry_validator, _ = _validators()

    assert intrinsic.validity_domain["manifold_status"] == "model_assumption"
    assert list(geometry_validator.iter_errors(intrinsic.to_dict())) == []


def test_nonfinite_declaration_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        _vector_frame(numerical_policy={"epsilon": float("nan")})


def test_v1_namespace_does_not_expand_frozen_legacy_package_root() -> None:
    assert "GeometrySpec" not in structural_observability.__all__
    assert "ObserverFrameSpec" not in structural_observability.__all__
