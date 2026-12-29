from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from typing import Any

from .records import MeshRecord, MOFRecord, SOAConfig
from .shadow import SUPPORT_RULE, compare_observer_frames
from .soa import run_soa

PILOT_SCHEMA_VERSION = "paired-shadow-pilot.v0.1"
PILOT_ID = "paired-frame-independent-provenance-v0.12"
GENERATED_AT = "2026-08-02T02:00:00Z"
INPUT_FILES = (
    "diamond_dag.v0.12.json",
    "asymmetric_service.v0.12.json",
)
CASE_KINDS = (
    "identity_control",
    "permutation_control",
    "support_preserving_control",
    "support_collapse_boundary",
)


def _canonical_bytes(document: dict[str, Any]) -> bytes:
    return json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _digest(document: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(document)).hexdigest()


def _frame_digest(frame_id: str) -> str:
    return hashlib.sha256(frame_id.encode("utf-8")).hexdigest()


def load_pilot_inputs() -> list[dict[str, Any]]:
    root = files("structural_observability") / "pilot_inputs"
    return [
        json.loads((root / name).read_text(encoding="utf-8"))
        for name in INPUT_FILES
    ]


def _source_mof(input_document: dict[str, Any]) -> MOFRecord:
    mesh = MeshRecord(**input_document["mesh"])
    config = SOAConfig(**input_document["config"])
    return run_soa(mesh, config).mof_record


def _with_frame_id(payload: dict[str, Any], frame_id: str) -> MOFRecord:
    payload["frame_metadata"] = dict(payload["frame_metadata"])
    payload["frame_metadata"]["frame_id"] = frame_id
    payload["frame_metadata"]["config_hash"] = _frame_digest(frame_id)
    return MOFRecord(**payload)


def _identity(source: MOFRecord, frame_id: str) -> MOFRecord:
    return _with_frame_id(source.to_dict(), frame_id)


def _permutation(source: MOFRecord, frame_id: str) -> MOFRecord:
    nodes = list(reversed(source.nodes))
    source_index = {node: index for index, node in enumerate(source.nodes)}
    indices = [source_index[node] for node in nodes]
    payload = source.to_dict()
    payload["nodes"] = nodes
    payload["S_frame"] = [
        [source.S_frame[left][right] for right in indices] for left in indices
    ]
    payload["chart_coordinates"] = [
        source.chart_coordinates[index] for index in indices
    ]
    payload["diagnostic_potential"] = [
        source.diagnostic_potential[index] for index in indices
    ]
    payload["diagnostic_fields"] = {
        name: [values[index] for index in indices]
        if isinstance(values, list) and len(values) == len(source.nodes)
        else values
        for name, values in source.diagnostic_fields.items()
    }
    return _with_frame_id(payload, frame_id)


def _support_preserving(source: MOFRecord, frame_id: str) -> MOFRecord:
    payload = source.to_dict()
    payload["S_frame"] = [
        [float(value) * 0.5 for value in row] for row in source.S_frame
    ]
    payload["diagnostic_fields"] = {
        name: [float(value) * 0.5 for value in values]
        if isinstance(values, list) and len(values) == len(source.nodes)
        else values
        for name, values in source.diagnostic_fields.items()
    }
    return _with_frame_id(payload, frame_id)


def _support_collapse(
    source: MOFRecord, frame_id: str, target_node: str
) -> MOFRecord:
    payload = source.to_dict()
    target_index = source.nodes.index(target_node)
    affinity = [[float(value) for value in row] for row in source.S_frame]
    for index in range(len(source.nodes)):
        affinity[target_index][index] = 0.0
        affinity[index][target_index] = 0.0
    payload["S_frame"] = affinity
    payload["neighborhoods"] = {
        node: []
        if node == target_node
        else [neighbor for neighbor in neighbors if neighbor != target_node]
        for node, neighbors in source.neighborhoods.items()
    }
    payload["diagnostic_fields"] = {
        name: [
            0.0 if index == target_index else float(value)
            for index, value in enumerate(values)
        ]
        if isinstance(values, list) and len(values) == len(source.nodes)
        else values
        for name, values in source.diagnostic_fields.items()
    }
    return _with_frame_id(payload, frame_id)


def _case(input_document: dict[str, Any], case_kind: str) -> dict[str, Any]:
    source = _source_mof(input_document)
    input_id = input_document["input_id"]
    target_node = input_document["target_node"]
    frame_id = f"{PILOT_ID}-{input_id}-{case_kind}"
    if case_kind == "identity_control":
        restricted = _identity(source, frame_id)
        transformation = "identity_copy"
        metric_relation = "zero"
        candidate_support = "supported"
        blind_nodes: list[str] = []
    elif case_kind == "permutation_control":
        restricted = _permutation(source, frame_id)
        transformation = "node_order_reversal"
        metric_relation = "zero"
        candidate_support = "supported"
        blind_nodes = []
    elif case_kind == "support_preserving_control":
        restricted = _support_preserving(source, frame_id)
        transformation = "uniform_field_scale"
        metric_relation = "support_preserving_nonzero"
        candidate_support = "supported"
        blind_nodes = []
    elif case_kind == "support_collapse_boundary":
        restricted = _support_collapse(source, frame_id, target_node)
        transformation = "single_node_support_collapse"
        metric_relation = "support_collapse_nonzero"
        candidate_support = "unsupported"
        blind_nodes = [target_node]
    else:
        raise ValueError(f"unknown case kind {case_kind!r}")
    shadow = compare_observer_frames(source, restricted)
    return {
        "case_id": f"{input_id}-{case_kind}",
        "input_id": input_id,
        "family": input_document["family"],
        "node_count": len(source.nodes),
        "case_kind": case_kind,
        "candidate_id": target_node,
        "provenance": {
            "input_sha256": _digest(input_document),
            "source_method": "run_soa",
            "transformation": transformation,
            "comparison_method": "paired_mof_comparison_v0.1",
        },
        "source_mof": source.to_dict(),
        "restricted_mof": restricted.to_dict(),
        "shadow_record": shadow.to_dict(),
        "expected": {
            "metric_relation": metric_relation,
            "candidate_support": candidate_support,
            "declared_blind_nodes": blind_nodes,
        },
    }


def paired_frame_independent_provenance_pilot() -> dict[str, Any]:
    """Return the frozen v0.12 pilot from normal-pipeline source inputs."""
    inputs = load_pilot_inputs()
    source_records = [
        {
            "input_id": document["input_id"],
            "family": document["family"],
            "node_count": len(document["mesh"]["nodes"]),
            "input_sha256": _digest(document),
            "input_document": document,
            "source_mof": _source_mof(document).to_dict(),
        }
        for document in inputs
    ]
    cases = [
        _case(document, case_kind)
        for document in inputs
        for case_kind in CASE_KINDS
    ]
    return {
        "schema_version": PILOT_SCHEMA_VERSION,
        "pilot_id": PILOT_ID,
        "generated_at": GENERATED_AT,
        "producer_path": {
            "source_method": "run_soa",
            "transformation_method": "declared_mof_transform_v0.1",
            "comparison_method": "paired_mof_comparison_v0.1",
            "v0_11_generator_reused": False,
        },
        "comparison_contract": {
            "method": "paired_mof_comparison_v0.1",
            "shadow_schema_version": "shadow-record.v0.2",
            "mof_schema_version": "mof-record.v0.2",
            "support_rule": SUPPORT_RULE,
            "epsilon": 1e-9,
        },
        "inputs": source_records,
        "cases": cases,
        "limitations": [
            "The pilot inputs use the normal run_soa source path but remain deterministic synthetic fixtures.",
            "The declared MOF transformations are implemented in this producer repository and are not organizationally independent.",
            "Only node-bijective alignment, shared scalar operators, and two fixed input graphs are evaluated.",
        ],
    }


def write_paired_frame_independent_provenance_pilot(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(
        _canonical_bytes(paired_frame_independent_provenance_pilot()) + b"\n"
    )
    return output_path
