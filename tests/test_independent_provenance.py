from __future__ import annotations

import hashlib
import json
from importlib.resources import files

from jsonschema import Draft202012Validator, FormatChecker

from structural_observability import (
    MeshRecord,
    SOAConfig,
    load_pilot_inputs,
    paired_frame_independent_provenance_pilot,
    run_soa,
)


def _schema(name: str) -> dict:
    root = files("structural_observability") / "schemas"
    return json.loads((root / name).read_text(encoding="utf-8"))


def _canonical_bytes(document: dict) -> bytes:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def test_pilot_is_deterministic_and_contract_valid() -> None:
    first = paired_frame_independent_provenance_pilot()
    second = paired_frame_independent_provenance_pilot()
    validator = Draft202012Validator(
        _schema("paired_shadow_pilot_v0_1.schema.json"),
        format_checker=FormatChecker(),
    )

    assert first == second
    assert not list(validator.iter_errors(first))
    assert len(first["inputs"]) == 2
    assert len(first["cases"]) == 8
    assert first["producer_path"]["v0_11_generator_reused"] is False


def test_source_records_are_recomputed_by_the_normal_soa_path() -> None:
    pilot = paired_frame_independent_provenance_pilot()
    by_id = {item["input_id"]: item for item in pilot["inputs"]}

    for document in load_pilot_inputs():
        expected = run_soa(
            MeshRecord(**document["mesh"]), SOAConfig(**document["config"])
        ).mof_record.to_dict()
        input_record = by_id[document["input_id"]]
        assert input_record["source_mof"] == expected
        assert input_record["input_sha256"] == hashlib.sha256(
            _canonical_bytes(document)
        ).hexdigest()


def test_input_artifacts_have_frozen_digests() -> None:
    observed = {
        document["input_id"]: hashlib.sha256(
            _canonical_bytes(document)
        ).hexdigest()
        for document in load_pilot_inputs()
    }

    assert observed == {
        "diamond-dag-5": "de4bdc76072508761ad3e72b686a12ff124d336ad195d17bbd3440ab105f2665",
        "asymmetric-service-6": "1dd82f12aa164949332fd30b3134fbe7c7873600f2866c5bb6bb90913f7ede24",
    }


def test_every_embedded_record_conforms_to_upstream_schemas() -> None:
    pilot = paired_frame_independent_provenance_pilot()
    mof_validator = Draft202012Validator(_schema("mof_record_v0_2.schema.json"))
    shadow_validator = Draft202012Validator(
        _schema("shadow_record_v0_2.schema.json")
    )

    for case in pilot["cases"]:
        assert not list(mof_validator.iter_errors(case["source_mof"]))
        assert not list(mof_validator.iter_errors(case["restricted_mof"]))
        assert not list(shadow_validator.iter_errors(case["shadow_record"]))


def test_frozen_case_conditions_hold_for_both_inputs() -> None:
    pilot = paired_frame_independent_provenance_pilot()

    for case in pilot["cases"]:
        shadow = case["shadow_record"]
        kind = case["case_kind"]
        target = case["candidate_id"]
        if kind in {"identity_control", "permutation_control"}:
            assert shadow["affinity_distortion"] == 0.0
            assert shadow["neighborhood_distortion"] == 0.0
            assert shadow["diagnostic_field_distortion"] == 0.0
            assert shadow["blind_set_summary"]["declared_blind_nodes"] == []
        elif kind == "support_preserving_control":
            assert shadow["affinity_distortion"] > 0.0
            assert shadow["neighborhood_distortion"] == 0.0
            assert shadow["diagnostic_field_distortion"] == 0.0
            assert shadow["blind_set_summary"]["declared_blind_nodes"] == []
        else:
            assert shadow["affinity_distortion"] > 0.0
            assert shadow["neighborhood_distortion"] > 0.0
            assert shadow["diagnostic_field_distortion"] > 0.0
            assert shadow["blind_set_summary"]["declared_blind_nodes"] == [target]


def test_pilot_payload_has_frozen_digest() -> None:
    payload = _canonical_bytes(paired_frame_independent_provenance_pilot()) + b"\n"

    assert hashlib.sha256(payload).hexdigest() == (
        "73462cfb9b600b2dc4fac16935d9d807f56b717ecadd459a7d86d02604c1ac72"
    )
