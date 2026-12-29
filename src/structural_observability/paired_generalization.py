from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .records import MOFRecord
from .shadow import SUPPORT_RULE, compare_observer_frames

SUITE_SCHEMA_VERSION = "paired-shadow-suite.v0.1"
SUITE_ID = "paired-frame-generalization-v0.11"
GENERATED_AT = "2026-08-01T23:30:00Z"
CASE_KINDS = (
    "identity_control",
    "permutation_control",
    "support_preserving_control",
    "support_collapse_boundary",
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _family_edges(family: str, size: int) -> list[tuple[int, int]]:
    if family == "path":
        return [(index, index + 1) for index in range(size - 1)]
    if family == "star":
        return [(0, index) for index in range(1, size)]
    if family == "cycle":
        return [(index, (index + 1) % size) for index in range(size)]
    if family == "binary_tree":
        return [((index - 1) // 2, index) for index in range(1, size)]
    raise ValueError(f"unknown family {family!r}")


def _source_mof(family: str, size: int) -> MOFRecord:
    nodes = [f"{family}_{index}" for index in range(size)]
    affinity = [[0.0 for _ in nodes] for _ in nodes]
    neighborhoods = {node: [] for node in nodes}
    for left, right in _family_edges(family, size):
        affinity[left][right] = 1.0
        affinity[right][left] = 1.0
        neighborhoods[nodes[left]].append(nodes[right])
        neighborhoods[nodes[right]].append(nodes[left])
    for neighbors in neighborhoods.values():
        neighbors.sort()
    values = [float(index + 1) for index in range(size)]
    return MOFRecord(
        nodes=nodes,
        S_frame=affinity,
        chart_coordinates=[[float(index), float(index % 2)] for index in range(size)],
        neighborhoods=neighborhoods,
        diagnostic_potential=[0.0 for _ in nodes],
        diagnostic_fields={
            "backward_diffusion": values,
            "simple_lagged_flow": [value * 0.5 for value in values],
            "controls": {},
        },
        frame_metadata={
            "frame_id": f"{SUITE_ID}-{family}-{size}-source",
            "alpha": 1.0,
            "normalization_spec": {"method": "symmetric_binary"},
            "neighborhood_spec": {"method": "graph"},
            "operator_family": [
                {"name": "backward_diffusion", "kind": "synthetic_scalar"},
                {"name": "simple_lagged_flow", "kind": "synthetic_scalar"},
            ],
            "fallback_policy": {
                "empty_neighborhood": "undefined",
                "zero_row_affinity": "zero",
            },
            "epsilon": 1e-9,
            "config_hash": _digest(f"{SUITE_ID}:{family}:{size}:source"),
        },
    )


def _copy_mof(source: MOFRecord, *, frame_id: str) -> MOFRecord:
    payload = source.to_dict()
    payload["frame_metadata"] = dict(payload["frame_metadata"])
    payload["frame_metadata"]["frame_id"] = frame_id
    payload["frame_metadata"]["config_hash"] = _digest(frame_id)
    return MOFRecord(**payload)


def _permuted_mof(source: MOFRecord, *, frame_id: str) -> MOFRecord:
    nodes = list(reversed(source.nodes))
    source_index = {node: index for index, node in enumerate(source.nodes)}
    indices = [source_index[node] for node in nodes]
    payload = source.to_dict()
    payload["nodes"] = nodes
    payload["S_frame"] = [
        [source.S_frame[left][right] for right in indices] for left in indices
    ]
    payload["chart_coordinates"] = [source.chart_coordinates[index] for index in indices]
    payload["diagnostic_potential"] = [
        source.diagnostic_potential[index] for index in indices
    ]
    payload["diagnostic_fields"] = {
        name: [values[index] for index in indices]
        if isinstance(values, list) and len(values) == len(source.nodes)
        else values
        for name, values in source.diagnostic_fields.items()
    }
    payload["frame_metadata"] = dict(payload["frame_metadata"])
    payload["frame_metadata"]["frame_id"] = frame_id
    payload["frame_metadata"]["config_hash"] = _digest(frame_id)
    return MOFRecord(**payload)


def _support_preserving_mof(source: MOFRecord, *, frame_id: str) -> MOFRecord:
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
    payload["frame_metadata"] = dict(payload["frame_metadata"])
    payload["frame_metadata"]["frame_id"] = frame_id
    payload["frame_metadata"]["config_hash"] = _digest(frame_id)
    return MOFRecord(**payload)


def _support_collapse_mof(
    source: MOFRecord, *, frame_id: str, candidate_id: str
) -> MOFRecord:
    payload = source.to_dict()
    candidate_index = source.nodes.index(candidate_id)
    affinity = [[float(value) for value in row] for row in source.S_frame]
    for index in range(len(source.nodes)):
        affinity[candidate_index][index] = 0.0
        affinity[index][candidate_index] = 0.0
    payload["S_frame"] = affinity
    payload["neighborhoods"] = {
        node: []
        if node == candidate_id
        else [neighbor for neighbor in neighbors if neighbor != candidate_id]
        for node, neighbors in source.neighborhoods.items()
    }
    payload["diagnostic_fields"] = {
        name: [0.0 if index == candidate_index else float(value) for index, value in enumerate(values)]
        if isinstance(values, list) and len(values) == len(source.nodes)
        else values
        for name, values in source.diagnostic_fields.items()
    }
    payload["frame_metadata"] = dict(payload["frame_metadata"])
    payload["frame_metadata"]["frame_id"] = frame_id
    payload["frame_metadata"]["config_hash"] = _digest(frame_id)
    return MOFRecord(**payload)


def _case(family: str, size: int, case_kind: str) -> dict[str, Any]:
    source = _source_mof(family, size)
    candidate_id = source.nodes[-1]
    frame_id = f"{SUITE_ID}-{family}-{size}-{case_kind}"
    if case_kind == "identity_control":
        restricted = _copy_mof(source, frame_id=frame_id)
        relation = "zero"
        expected_support = "supported"
        expected_blind_nodes: list[str] = []
    elif case_kind == "permutation_control":
        restricted = _permuted_mof(source, frame_id=frame_id)
        relation = "zero"
        expected_support = "supported"
        expected_blind_nodes = []
    elif case_kind == "support_preserving_control":
        restricted = _support_preserving_mof(source, frame_id=frame_id)
        relation = "support_preserving_nonzero"
        expected_support = "supported"
        expected_blind_nodes = []
    elif case_kind == "support_collapse_boundary":
        restricted = _support_collapse_mof(
            source, frame_id=frame_id, candidate_id=candidate_id
        )
        relation = "support_collapse_nonzero"
        expected_support = "unsupported"
        expected_blind_nodes = [candidate_id]
    else:
        raise ValueError(f"unknown case kind {case_kind!r}")
    shadow = compare_observer_frames(source, restricted)
    return {
        "case_id": f"{family}-{size}-{case_kind}",
        "family": family,
        "node_count": size,
        "case_kind": case_kind,
        "candidate_id": candidate_id,
        "source_mof": source.to_dict(),
        "restricted_mof": restricted.to_dict(),
        "shadow_record": shadow.to_dict(),
        "expected": {
            "metric_relation": relation,
            "candidate_support": expected_support,
            "declared_blind_nodes": expected_blind_nodes,
        },
    }


def paired_frame_generalization_suite() -> dict[str, Any]:
    """Return the frozen deterministic v0.11 cross-family suite artifact."""
    families = (("path", 4), ("star", 5), ("cycle", 6), ("binary_tree", 7))
    cases = [
        _case(family, size, case_kind)
        for family, size in families
        for case_kind in CASE_KINDS
    ]
    return {
        "schema_version": SUITE_SCHEMA_VERSION,
        "suite_id": SUITE_ID,
        "generated_at": GENERATED_AT,
        "comparison_contract": {
            "method": "paired_mof_comparison_v0.1",
            "shadow_schema_version": "shadow-record.v0.2",
            "mof_schema_version": "mof-record.v0.2",
            "support_rule": SUPPORT_RULE,
            "epsilon": 1e-9,
        },
        "families": [
            {"family": family, "node_count": size} for family, size in families
        ],
        "cases": cases,
        "limitations": [
            "The suite is deterministic synthetic confirmation, not production evidence.",
            "The topology families and single-node collapse mechanism are hand constructed.",
            "Only declared node-bijective alignment and shared scalar diagnostic operators are evaluated.",
        ],
    }


def write_paired_frame_generalization_suite(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            paired_frame_generalization_suite(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_path
