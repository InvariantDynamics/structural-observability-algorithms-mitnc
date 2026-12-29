from __future__ import annotations

import json
from importlib.resources import files

import pytest
from jsonschema import Draft202012Validator

from structural_observability import MOFRecord, compare_observer_frames


def _mof(
    *,
    frame_id: str,
    nodes: list[str] | None = None,
    affinity: list[list[float]] | None = None,
    neighborhoods: dict[str, list[str]] | None = None,
    backward: list[float] | None = None,
    lagged: list[float] | None = None,
) -> MOFRecord:
    node_ids = nodes or ["a", "b", "c"]
    return MOFRecord(
        nodes=node_ids,
        S_frame=affinity
        or [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        chart_coordinates=[[float(index), 0.0] for index in range(len(node_ids))],
        neighborhoods=neighborhoods
        or {
            "a": ["b"],
            "b": ["c"],
            "c": ["a"],
        },
        diagnostic_potential=[0.0 for _ in node_ids],
        diagnostic_fields={
            "backward_diffusion": backward or [1.0, 1.0, 1.0],
            "simple_lagged_flow": lagged or [0.5, 0.5, 0.5],
            "controls": {},
        },
        frame_metadata={"frame_id": frame_id},
    )


def _schema() -> dict:
    root = files("structural_observability") / "schemas"
    return json.loads(
        (root / "shadow_record_v0_2.schema.json").read_text(encoding="utf-8")
    )


def test_identity_control_has_zero_paired_distortion() -> None:
    source = _mof(frame_id="source")
    restricted = _mof(frame_id="identity-control")

    shadow = compare_observer_frames(source, restricted)
    errors = list(Draft202012Validator(_schema()).iter_errors(shadow.to_dict()))

    assert not errors, [(list(error.path), error.message) for error in errors]
    assert shadow.affinity_distortion == pytest.approx(0.0)
    assert shadow.neighborhood_distortion == pytest.approx(0.0)
    assert shadow.diagnostic_field_distortion == pytest.approx(0.0)
    assert shadow.guidance_inconsistency == {"a": 0.0, "b": 0.0, "c": 0.0}
    assert shadow.blind_set_summary["declared_blind_nodes"] == []
    assert set(shadow.blind_set_summary["candidate_support"].values()) == {
        "supported"
    }


def test_node_order_permutation_is_removed_by_explicit_alignment() -> None:
    source = _mof(frame_id="source")
    restricted = _mof(
        frame_id="permuted-control",
        nodes=["c", "a", "b"],
        affinity=[
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        neighborhoods={"c": ["a"], "a": ["b"], "b": ["c"]},
        backward=[1.0, 1.0, 1.0],
        lagged=[0.5, 0.5, 0.5],
    )

    shadow = compare_observer_frames(source, restricted)

    assert shadow.alignment_map["source_to_restricted"] == {
        "a": "a",
        "b": "b",
        "c": "c",
    }
    assert shadow.affinity_distortion == pytest.approx(0.0)
    assert shadow.neighborhood_distortion == pytest.approx(0.0)
    assert shadow.diagnostic_field_distortion == pytest.approx(0.0)


def test_restricted_frame_declares_only_source_supported_collapse_as_blind() -> None:
    source = _mof(frame_id="source")
    restricted = _mof(
        frame_id="restricted",
        affinity=[
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        neighborhoods={"a": ["b"], "b": [], "c": []},
        backward=[1.0, 1.0, 0.0],
        lagged=[0.5, 0.5, 0.0],
    )

    shadow = compare_observer_frames(source, restricted)
    summary = shadow.blind_set_summary

    assert shadow.affinity_distortion is not None and shadow.affinity_distortion > 0.0
    assert shadow.neighborhood_distortion == pytest.approx(2.0 / 3.0)
    assert shadow.diagnostic_field_distortion == pytest.approx(1.0 / 3.0)
    assert shadow.guidance_inconsistency == {"a": 0.0, "b": 0.0, "c": 1.0}
    assert summary["declared_blind_nodes"] == ["c"]
    assert summary["candidate_support"] == {
        "a": "supported",
        "b": "supported",
        "c": "unsupported",
    }
    assert summary["diagnostic_evidence"]["source_support"]["c"] == "supported"
    assert summary["diagnostic_evidence"]["restricted_support"]["c"] == "unsupported"
    assert not list(Draft202012Validator(_schema()).iter_errors(shadow.to_dict()))


def test_non_bijective_alignment_fails_closed() -> None:
    with pytest.raises(ValueError, match="alignment values"):
        compare_observer_frames(
            _mof(frame_id="source"),
            _mof(frame_id="restricted"),
            source_to_restricted={"a": "a", "b": "a", "c": "c"},
        )


def test_no_shared_scalar_operator_fails_closed() -> None:
    restricted = _mof(frame_id="restricted")
    restricted.diagnostic_fields = {"different_operator": [1.0, 1.0, 1.0]}

    with pytest.raises(ValueError, match="shared scalar diagnostic operator"):
        compare_observer_frames(_mof(frame_id="source"), restricted)
