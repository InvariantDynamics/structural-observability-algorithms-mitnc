from __future__ import annotations

import hashlib
import json
from importlib.resources import files

from jsonschema import Draft202012Validator, FormatChecker

from structural_observability import paired_frame_generalization_suite


def _schema(name: str) -> dict:
    root = files("structural_observability") / "schemas"
    return json.loads((root / name).read_text(encoding="utf-8"))


def test_suite_is_deterministic_and_contract_valid() -> None:
    first = paired_frame_generalization_suite()
    second = paired_frame_generalization_suite()
    validator = Draft202012Validator(
        _schema("paired_shadow_suite_v0_1.schema.json"),
        format_checker=FormatChecker(),
    )

    assert first == second
    assert not list(validator.iter_errors(first))
    assert len(first["families"]) == 4
    assert len(first["cases"]) == 16


def test_every_embedded_record_conforms_to_its_upstream_schema() -> None:
    suite = paired_frame_generalization_suite()
    mof_validator = Draft202012Validator(_schema("mof_record_v0_2.schema.json"))
    shadow_validator = Draft202012Validator(_schema("shadow_record_v0_2.schema.json"))

    for case in suite["cases"]:
        assert not list(mof_validator.iter_errors(case["source_mof"]))
        assert not list(mof_validator.iter_errors(case["restricted_mof"]))
        assert not list(shadow_validator.iter_errors(case["shadow_record"]))


def test_suite_schema_rejects_expectations_that_conflict_with_case_kind() -> None:
    suite = paired_frame_generalization_suite()
    suite["cases"][0]["expected"]["metric_relation"] = "support_collapse_nonzero"
    validator = Draft202012Validator(_schema("paired_shadow_suite_v0_1.schema.json"))

    assert list(validator.iter_errors(suite))


def test_no_distortion_controls_are_invariant_across_all_families() -> None:
    controls = [
        case
        for case in paired_frame_generalization_suite()["cases"]
        if case["case_kind"] in {"identity_control", "permutation_control"}
    ]

    assert len(controls) == 8
    for case in controls:
        shadow = case["shadow_record"]
        assert shadow["affinity_distortion"] == 0.0
        assert shadow["neighborhood_distortion"] == 0.0
        assert shadow["diagnostic_field_distortion"] == 0.0
        assert shadow["blind_set_summary"]["declared_blind_nodes"] == []
        assert shadow["blind_set_summary"]["candidate_support"][case["candidate_id"]] == "supported"


def test_support_preserving_distortion_does_not_manufacture_blindness() -> None:
    controls = [
        case
        for case in paired_frame_generalization_suite()["cases"]
        if case["case_kind"] == "support_preserving_control"
    ]

    assert len(controls) == 4
    for case in controls:
        shadow = case["shadow_record"]
        assert shadow["affinity_distortion"] > 0.0
        assert shadow["neighborhood_distortion"] == 0.0
        assert shadow["diagnostic_field_distortion"] == 0.0
        assert shadow["blind_set_summary"]["declared_blind_nodes"] == []
        assert shadow["blind_set_summary"]["candidate_support"][case["candidate_id"]] == "supported"


def test_single_node_support_collapse_is_detected_in_every_family() -> None:
    boundaries = [
        case
        for case in paired_frame_generalization_suite()["cases"]
        if case["case_kind"] == "support_collapse_boundary"
    ]

    assert len(boundaries) == 4
    for case in boundaries:
        shadow = case["shadow_record"]
        candidate_id = case["candidate_id"]
        assert shadow["affinity_distortion"] > 0.0
        assert shadow["neighborhood_distortion"] > 0.0
        assert shadow["diagnostic_field_distortion"] > 0.0
        assert shadow["blind_set_summary"]["declared_blind_nodes"] == [candidate_id]
        assert shadow["blind_set_summary"]["candidate_support"][candidate_id] == "unsupported"


def test_suite_payload_has_frozen_digest() -> None:
    payload = (
        json.dumps(
            paired_frame_generalization_suite(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )

    assert hashlib.sha256(payload).hexdigest() == (
        "4852d222fc56d7af57423e78243c75637388de83a6d22a609d25895908b937fa"
    )
