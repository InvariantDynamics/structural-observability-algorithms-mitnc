from __future__ import annotations

import json
from importlib.resources import files

from jsonschema import Draft202012Validator, FormatChecker

from structural_observability import MeshRecord, SOAConfig, run_soa


def test_json_schema_files_parse() -> None:
    schema_root = files("structural_observability") / "schemas"
    for name in (
        "frame_record_v0_2.schema.json",
        "legacy_api_contract_v0_1.schema.json",
        "legacy_cli_contract_v0_1.schema.json",
        "legacy_contract_surface_comparison_v0_1.schema.json",
        "legacy_contract_surface_v0_1.schema.json",
        "m0_completion_receipt_v0_1.schema.json",
        "mof_record_v0_2.schema.json",
        "shadow_record_v0_1.schema.json",
        "shadow_record_v0_2.schema.json",
    ):
        schema = json.loads((schema_root / name).read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert "required" in schema

    for name in (
        "geometry_spec_v1_0.schema.json",
        "observer_frame_spec_v1_0.schema.json",
    ):
        schema = json.loads(
            (schema_root / "v1" / name).read_text(encoding="utf-8")
        )
        Draft202012Validator.check_schema(schema)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert "required" in schema


def test_runtime_shadow_record_conforms_to_v0_2_schema() -> None:
    schema_root = files("structural_observability") / "schemas"
    schema = json.loads(
        (schema_root / "shadow_record_v0_2.schema.json").read_text(encoding="utf-8")
    )
    mesh = MeshRecord(
        time_index="t0",
        nodes=["a", "b"],
        directed_edges=[("a", "b")],
        edge_weights=[1.0],
        telemetry_matrix=[[0.0], [1.0]],
        metadata={"true_root": "a", "diagnostic_potential": [0.0, 1.0]},
    )
    shadow = run_soa(mesh, SOAConfig(alpha=1.0, topology_k=1, seed=1)).shadow_record
    errors = list(
        Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(
            shadow.to_dict()
        )
    )

    assert not errors, [(list(error.path), error.message) for error in errors]
    assert shadow.blind_set_summary["status"] == "not_evaluated"
    assert shadow.alignment_map["status"] == "not_evaluated"
    assert shadow.blind_set_summary["declared_blind_nodes"] == []
    assert shadow.blind_set_summary["candidate_support"] == {}


def test_not_evaluated_shadow_cannot_declare_blind_nodes() -> None:
    schema_root = files("structural_observability") / "schemas"
    schema = json.loads(
        (schema_root / "shadow_record_v0_2.schema.json").read_text(encoding="utf-8")
    )
    shadow = {
        "source_frame": "source",
        "restricted_frame": "restricted",
        "alignment_map": {
            "status": "not_evaluated",
            "method": None,
            "source_to_restricted": {},
        },
        "affinity_distortion": None,
        "neighborhood_distortion": None,
        "diagnostic_field_distortion": None,
        "guidance_inconsistency": {},
        "blind_set_summary": {
            "status": "not_evaluated",
            "method": "boundary-test",
            "declared_blind_nodes": ["node-a"],
            "candidate_support": {},
            "limitations": ["No comparison was performed."],
            "diagnostic_evidence": {
                "epsilon": None,
                "node_count": None,
                "shared_operators": [],
                "support_rule": None,
                "source_support": {},
                "restricted_support": {},
            },
        },
    }

    errors = list(Draft202012Validator(schema).iter_errors(shadow))

    assert errors


def test_records_serialize_to_json() -> None:
    mesh = MeshRecord(
        time_index="t0",
        nodes=["a", "b"],
        directed_edges=[("a", "b")],
        edge_weights=[1.0],
        telemetry_matrix=[[0.0], [1.0]],
        metadata={"true_root": "a", "diagnostic_potential": [0.0, 1.0]},
    )
    result = run_soa(mesh, SOAConfig(alpha=1.0, topology_k=1, seed=1))
    for record in (
        mesh,
        result.mof_record,
        result.ranking_record,
        result.calibration_record,
        result.shadow_record,
        result.control_report,
    ):
        payload = json.loads(record.to_json())
        assert isinstance(payload, dict)
