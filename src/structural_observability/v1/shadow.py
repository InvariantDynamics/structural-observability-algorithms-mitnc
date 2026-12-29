from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..records import MOFRecord, ShadowRecord
from ..shadow import compare_observer_frames


def _observational_support(record: MOFRecord, epsilon: float) -> dict[str, str]:
    """Classify per-node observational support separately from topological support.

    Uses ``frame_metadata['telemetry_observability']`` when available, falling back
    to finite nonzero ``diagnostic_potential`` when telemetry observability metadata
    was not recorded.
    """
    nodes = record.nodes
    raw_obs = record.frame_metadata.get("telemetry_observability")
    if isinstance(raw_obs, dict) and set(raw_obs) == set(nodes):
        out: dict[str, str] = {}
        for node in nodes:
            value = raw_obs[node]
            if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value)):
                out[node] = "observed" if float(value) > epsilon else "telemetry_blind"
            else:
                out[node] = "unknown"
        return out
    potential = np.asarray(record.diagnostic_potential, dtype=float).ravel()
    if potential.size == len(nodes):
        return {
            node: ("observed" if math.isfinite(float(potential[idx])) and abs(float(potential[idx])) > epsilon else "unobserved_or_zero")
            for idx, node in enumerate(nodes)
        }
    return {node: "unknown" for node in nodes}


def compare_observer_frames_v1(
    source: MOFRecord,
    restricted: MOFRecord,
    *,
    source_to_restricted: dict[str, str] | None = None,
    epsilon: float = 1e-9,
    inconsistency_threshold: float = 0.15,
) -> ShadowRecord:
    """Compare paired observer frames while separating topological and observational support.

    Preserves the frozen M0 ``compare_observer_frames`` metrics and
    ``declared_blind_nodes`` semantics, and adds:
    - ``telemetry_blind_nodes``: nodes that were observationally supported in the
      source frame and lost telemetry support in the restricted frame (even when
      topological edges remain intact).
    - ``shadow_candidate_nodes``: nodes whose paired ``guidance_inconsistency``
      exceeds ``inconsistency_threshold``, ordered by descending inconsistency.
    - ``guidance_inconsistency_ranking``: complete deterministic node ranking.
    """
    if not math.isfinite(float(inconsistency_threshold)) or float(inconsistency_threshold) < 0.0:
        raise ValueError("inconsistency_threshold must be a nonnegative finite number")

    base = compare_observer_frames(
        source,
        restricted,
        source_to_restricted=source_to_restricted,
        epsilon=epsilon,
    )
    alignment: dict[str, str] = dict(base.alignment_map["source_to_restricted"])
    inverse_alignment = {target: src for src, target in alignment.items()}

    source_obs = _observational_support(source, epsilon)
    restricted_obs = _observational_support(restricted, epsilon)
    aligned_source_obs = {
        node: source_obs[inverse_alignment[node]]
        for node in restricted.nodes
    }
    telemetry_blind_nodes = sorted(
        node
        for node in restricted.nodes
        if aligned_source_obs[node] == "observed"
        and restricted_obs[node] == "telemetry_blind"
    )

    ranked_guidance = sorted(
        base.guidance_inconsistency.items(),
        key=lambda item: (-float(item[1]), item[0]),
    )
    guidance_ranking = [node for node, _ in ranked_guidance]
    shadow_candidate_nodes = [
        node
        for node, value in ranked_guidance
        if float(value) >= float(inconsistency_threshold)
    ]

    summary: dict[str, Any] = dict(base.blind_set_summary)
    evidence: dict[str, Any] = dict(summary.get("diagnostic_evidence", {}))
    evidence.update(
        {
            "inconsistency_threshold": float(inconsistency_threshold),
            "source_observational_support": aligned_source_obs,
            "restricted_observational_support": restricted_obs,
            "guidance_inconsistency_ranking": guidance_ranking,
        }
    )
    summary["method"] = "paired_mof_comparison_v1.0"
    summary["telemetry_blind_nodes"] = telemetry_blind_nodes
    summary["shadow_candidate_nodes"] = shadow_candidate_nodes
    summary["shadow_gap_detected"] = bool(
        summary.get("declared_blind_nodes")
        or telemetry_blind_nodes
        or shadow_candidate_nodes
    )
    summary["diagnostic_evidence"] = evidence
    limitations = list(summary.get("limitations", []))
    limitations.append(
        "Telemetry-blind and shadow-candidate indicators reflect paired observer-frame differences; they do not prove latent identifiability without structural assumptions."
    )
    summary["limitations"] = limitations

    return ShadowRecord(
        source_frame=base.source_frame,
        restricted_frame=base.restricted_frame,
        alignment_map=base.alignment_map,
        affinity_distortion=base.affinity_distortion,
        neighborhood_distortion=base.neighborhood_distortion,
        diagnostic_field_distortion=base.diagnostic_field_distortion,
        guidance_inconsistency=base.guidance_inconsistency,
        blind_set_summary=summary,
    )
