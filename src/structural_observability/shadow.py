from __future__ import annotations

import math

import numpy as np

from .records import MOFRecord, ShadowRecord

SUPPORT_RULE = "incident_affinity_and_shared_operator_signal"


def _finite_square_matrix(record: MOFRecord, label: str) -> np.ndarray:
    matrix = np.asarray(record.S_frame, dtype=float)
    size = len(record.nodes)
    if matrix.shape != (size, size) or not np.isfinite(matrix).all():
        raise ValueError(f"{label} S_frame must be a finite node-count square matrix")
    return matrix


def _validated_nodes(record: MOFRecord, label: str) -> list[str]:
    nodes = record.nodes
    if not nodes or any(not isinstance(node, str) or not node for node in nodes):
        raise ValueError(f"{label} nodes must be non-empty strings")
    if len(nodes) != len(set(nodes)):
        raise ValueError(f"{label} nodes must be unique")
    if set(record.neighborhoods) != set(nodes):
        raise ValueError(f"{label} neighborhood keys must equal its node set")
    for node, neighbors in record.neighborhoods.items():
        if (
            not isinstance(neighbors, list)
            or len(neighbors) != len(set(neighbors))
            or any(neighbor not in nodes for neighbor in neighbors)
        ):
            raise ValueError(f"{label} neighborhood {node!r} is not closed over its node set")
    return nodes


def _frame_id(record: MOFRecord, label: str) -> str:
    frame_id = record.frame_metadata.get("frame_id")
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError(f"{label} frame_metadata.frame_id must be a non-empty string")
    return frame_id


def _alignment(
    source_nodes: list[str],
    restricted_nodes: list[str],
    source_to_restricted: dict[str, str] | None,
) -> dict[str, str]:
    alignment = (
        dict(source_to_restricted)
        if source_to_restricted is not None
        else {node: node for node in source_nodes}
    )
    if set(alignment) != set(source_nodes):
        raise ValueError("alignment keys must equal the source node set")
    if set(alignment.values()) != set(restricted_nodes):
        raise ValueError("alignment values must bijectively equal the restricted node set")
    if len(alignment.values()) != len(set(alignment.values())):
        raise ValueError("alignment must be bijective")
    return alignment


def _numeric_operator_vectors(record: MOFRecord) -> dict[str, np.ndarray]:
    vectors: dict[str, np.ndarray] = {}
    for name, value in record.diagnostic_fields.items():
        if not isinstance(name, str) or not isinstance(value, list):
            continue
        if len(value) != len(record.nodes):
            continue
        if any(not isinstance(item, int | float) or isinstance(item, bool) for item in value):
            continue
        vector = np.asarray(value, dtype=float)
        if np.isfinite(vector).all():
            vectors[name] = vector
    return vectors


def _cosine_distance(left: np.ndarray, right: np.ndarray, epsilon: float) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= epsilon and right_norm <= epsilon:
        return 0.0
    if left_norm <= epsilon or right_norm <= epsilon:
        return 1.0
    cosine = float(np.dot(left, right) / (left_norm * right_norm))
    distance = float(1.0 - np.clip(cosine, -1.0, 1.0))
    return 0.0 if distance <= epsilon else distance


def _support_by_node(
    affinity: np.ndarray,
    operator_matrix: np.ndarray,
    nodes: list[str],
    epsilon: float,
) -> dict[str, str]:
    result: dict[str, str] = {}
    for index, node in enumerate(nodes):
        incident_mass = float(
            np.abs(affinity[index, :]).sum() + np.abs(affinity[:, index]).sum()
        )
        operator_support = bool(np.any(np.abs(operator_matrix[index, :]) > epsilon))
        affinity_support = incident_mass > epsilon
        if affinity_support and operator_support:
            result[node] = "supported"
        elif not affinity_support and not operator_support:
            result[node] = "unsupported"
        else:
            result[node] = "ambiguous"
    return result


def compare_observer_frames(
    source: MOFRecord,
    restricted: MOFRecord,
    *,
    source_to_restricted: dict[str, str] | None = None,
    epsilon: float = 1e-9,
) -> ShadowRecord:
    """Compare two node-bijective MOF records in one explicit alignment frame.

    The output is an operational field-comparison record. A declared blind node
    means support is present in the source field and absent in the restricted
    field under the frozen support rule; it is not a latent-state identifiability
    claim.
    """
    if not isinstance(epsilon, int | float) or isinstance(epsilon, bool):
        raise TypeError("epsilon must be a positive finite number")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be a positive finite number")

    source_nodes = _validated_nodes(source, "source")
    restricted_nodes = _validated_nodes(restricted, "restricted")
    alignment = _alignment(source_nodes, restricted_nodes, source_to_restricted)
    source_affinity = _finite_square_matrix(source, "source")
    restricted_affinity = _finite_square_matrix(restricted, "restricted")

    source_index = {node: index for index, node in enumerate(source_nodes)}
    inverse_alignment = {target: source_node for source_node, target in alignment.items()}
    aligned_source_indices = [source_index[inverse_alignment[node]] for node in restricted_nodes]
    aligned_source_affinity = source_affinity[np.ix_(aligned_source_indices, aligned_source_indices)]

    source_vectors = _numeric_operator_vectors(source)
    restricted_vectors = _numeric_operator_vectors(restricted)
    shared_operators = sorted(set(source_vectors) & set(restricted_vectors))
    if not shared_operators:
        raise ValueError("paired comparison requires at least one shared scalar diagnostic operator")

    aligned_source_fields = np.column_stack(
        [source_vectors[name][aligned_source_indices] for name in shared_operators]
    )
    restricted_fields = np.column_stack(
        [restricted_vectors[name] for name in shared_operators]
    )

    source_norm = float(np.linalg.norm(aligned_source_affinity, ord="fro"))
    affinity_distortion = float(
        np.linalg.norm(aligned_source_affinity - restricted_affinity, ord="fro")
        / (source_norm + epsilon)
    )

    neighborhood_distances = []
    for restricted_node in restricted_nodes:
        source_node = inverse_alignment[restricted_node]
        aligned_neighbors = {
            alignment[neighbor] for neighbor in source.neighborhoods[source_node]
        }
        restricted_neighbors = set(restricted.neighborhoods[restricted_node])
        union = aligned_neighbors | restricted_neighbors
        distance = 0.0 if not union else 1.0 - len(aligned_neighbors & restricted_neighbors) / len(union)
        neighborhood_distances.append(distance)
    neighborhood_distortion = float(np.mean(neighborhood_distances))

    guidance_values = [
        _cosine_distance(aligned_source_fields[index], restricted_fields[index], epsilon)
        for index in range(len(restricted_nodes))
    ]
    guidance_inconsistency = {
        node: float(guidance_values[index])
        for index, node in enumerate(restricted_nodes)
    }
    diagnostic_field_distortion = float(np.mean(guidance_values))

    source_support_aligned = _support_by_node(
        aligned_source_affinity,
        aligned_source_fields,
        restricted_nodes,
        epsilon,
    )
    restricted_support = _support_by_node(
        restricted_affinity,
        restricted_fields,
        restricted_nodes,
        epsilon,
    )
    blind_nodes = sorted(
        node
        for node in restricted_nodes
        if source_support_aligned[node] == "supported"
        and restricted_support[node] == "unsupported"
    )

    return ShadowRecord(
        source_frame=_frame_id(source, "source"),
        restricted_frame=_frame_id(restricted, "restricted"),
        alignment_map={
            "status": "evaluated",
            "method": "node_bijection",
            "source_to_restricted": dict(sorted(alignment.items())),
        },
        affinity_distortion=affinity_distortion,
        neighborhood_distortion=neighborhood_distortion,
        diagnostic_field_distortion=diagnostic_field_distortion,
        guidance_inconsistency=guidance_inconsistency,
        blind_set_summary={
            "status": "evaluated",
            "method": "paired_mof_comparison_v0.1",
            "declared_blind_nodes": blind_nodes,
            "candidate_support": restricted_support,
            "limitations": [
                "Blind nodes are support-collapse proxies under the declared paired MOF fields, not latent-state identifiability proofs.",
                "Only node-bijective alignment and shared scalar diagnostic operators are evaluated.",
            ],
            "diagnostic_evidence": {
                "epsilon": epsilon,
                "node_count": len(restricted_nodes),
                "shared_operators": shared_operators,
                "support_rule": SUPPORT_RULE,
                "source_support": source_support_aligned,
                "restricted_support": restricted_support,
            },
        },
    )
