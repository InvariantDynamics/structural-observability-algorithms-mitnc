"""Observer support/credit diagnostics for SOA v1 frames.

This module applies the sparse-basis accounting vocabulary popularized by
Goodfire's "Neuron-Based Attention Might Just Work" to Structural Observability
observer frames: it measures active support, dense-node share, credit
concentration, and telemetry-blind separation without creating evidence or
changing ranking/calibration semantics.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..records import MOFRecord, RankingRecord

SUPPORT_CREDIT_SCHEMA_VERSION = "sno.soa_support_credit.v1"
SUPPORT_CREDIT_EVIDENCE_CLASS = "SOA_OBSERVER_SUPPORT_CREDIT_DIAGNOSTIC"
SUPPORT_CREDIT_CLAIM_CLASSIFICATION = "observer_support_credit_not_evidence"
DEFAULT_SUPPORT_EPSILON = 1e-12
DEFAULT_DENSE_SUPPORT_THRESHOLD = 0.20


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _credit_shares(values: Sequence[Any], nodes: Sequence[str], label: str) -> np.ndarray:
    if len(values) != len(nodes):
        raise ValueError(f"{label} must have one value per MOF node")
    scores = np.asarray([_finite_float(item, label) for item in values], dtype=np.float64)
    positive = np.maximum(scores, 0.0)
    total = float(np.sum(positive))
    if total <= 0.0:
        positive = np.abs(scores)
        total = float(np.sum(positive))
    if total <= 0.0:
        return np.zeros(scores.shape, dtype=np.float64)
    return positive / total


def _neurons_for_credit(credit_shares: np.ndarray, target: float = 0.8) -> int:
    if credit_shares.size == 0:
        return 0
    ordered = np.sort(np.asarray(credit_shares, dtype=np.float64))[::-1]
    cumulative = np.cumsum(ordered)
    return int(np.searchsorted(cumulative, float(target) - 1e-12) + 1)


def _summarize_credit(
    credit_shares: np.ndarray,
    support_fraction: np.ndarray,
    *,
    dense_support_threshold: float,
) -> dict[str, Any]:
    dense_mask = support_fraction >= float(dense_support_threshold)
    return {
        "top_10_credit_share": float(np.sum(np.sort(credit_shares)[::-1][:10])),
        "nodes_for_80pct_credit": _neurons_for_credit(credit_shares, 0.8),
        "max_node_credit_share": float(np.max(credit_shares)) if credit_shares.size else 0.0,
        "credit_weighted_support_fraction": float(
            np.sum(credit_shares * support_fraction)
        )
        if credit_shares.size
        else 0.0,
        "credit_from_dense_nodes": float(np.sum(credit_shares[dense_mask]))
        if credit_shares.size
        else 0.0,
        "dense_node_fraction": float(np.mean(dense_mask)) if dense_mask.size else 0.0,
    }


def _telemetry_summary(mof_record: MOFRecord) -> tuple[list[str], list[float | None], dict[str, Any]]:
    raw = mof_record.frame_metadata.get("telemetry_observability")
    nodes = list(mof_record.nodes)
    if not isinstance(raw, Mapping):
        return [], [None for _ in nodes], {
            "evaluated": False,
            "mean_observability": None,
            "blind_nodes": [],
            "blind_node_count": 0,
        }
    values: list[float | None] = []
    blind_nodes: list[str] = []
    for node in nodes:
        value = raw.get(node)
        if isinstance(value, bool) or not isinstance(value, int | float):
            values.append(None)
            continue
        number = float(value)
        if not math.isfinite(number):
            values.append(None)
            continue
        values.append(number)
        if number <= DEFAULT_SUPPORT_EPSILON:
            blind_nodes.append(str(node))
    finite = [value for value in values if value is not None]
    return blind_nodes, values, {
        "evaluated": True,
        "mean_observability": float(np.mean(finite)) if finite else None,
        "blind_nodes": blind_nodes,
        "blind_node_count": len(blind_nodes),
    }


def build_observer_support_credit_report(
    mof_record: MOFRecord,
    *,
    ranking_record: RankingRecord | None = None,
    score_field: str = "backward_diffusion",
    support_epsilon: float = DEFAULT_SUPPORT_EPSILON,
    dense_support_threshold: float = DEFAULT_DENSE_SUPPORT_THRESHOLD,
) -> dict[str, Any]:
    """Build a deterministic, metadata-only support/credit report for one MOF frame."""
    if support_epsilon < 0.0 or not math.isfinite(float(support_epsilon)):
        raise ValueError("support_epsilon must be a finite nonnegative number")
    if not 0.0 <= float(dense_support_threshold) <= 1.0:
        raise ValueError("dense_support_threshold must lie in [0, 1]")
    nodes = [str(node) for node in mof_record.nodes]
    node_count = len(nodes)
    if node_count == 0:
        raise ValueError("MOFRecord must contain at least one node")
    affinity = np.asarray(mof_record.S_frame, dtype=np.float64)
    if affinity.shape != (node_count, node_count):
        raise ValueError("S_frame must be square and aligned with MOF nodes")
    if not np.isfinite(affinity).all():
        raise ValueError("S_frame must contain only finite values")

    active = np.abs(affinity) > float(support_epsilon)
    row_counts = np.sum(active, axis=1).astype(int)
    col_counts = np.sum(active, axis=0).astype(int)
    denominator = max(node_count - 1, 1)
    support_fraction = row_counts.astype(np.float64) / float(denominator)

    telemetry_blind, telemetry_values, telemetry_summary = _telemetry_summary(mof_record)

    scores = mof_record.diagnostic_fields.get(score_field)
    if not isinstance(scores, list):
        raise ValueError(f"diagnostic_fields[{score_field!r}] must be a list")
    diffusion_credit = _credit_shares(scores, nodes, f"diagnostic_fields.{score_field}")
    diffusion_summary = _summarize_credit(
        diffusion_credit,
        support_fraction,
        dense_support_threshold=float(dense_support_threshold),
    )

    ranking_summary: dict[str, Any] | None = None
    ranking_credit: np.ndarray | None = None
    if ranking_record is not None:
        ranking_by_node = ranking_record.candidate_scores
        ranking_values = [
            ranking_by_node.get(node, 0.0)
            for node in nodes
        ]
        ranking_credit = _credit_shares(
            ranking_values, nodes, "ranking_record.candidate_scores"
        )
        ranking_summary = _summarize_credit(
            ranking_credit,
            support_fraction,
            dense_support_threshold=float(dense_support_threshold),
        )

    blind_set = set(telemetry_blind)
    node_summaries = []
    for index, node in enumerate(nodes):
        node_summaries.append(
            {
                "node_id": node,
                "support_count": int(row_counts[index]),
                "in_support_count": int(col_counts[index]),
                "support_fraction": float(support_fraction[index]),
                "telemetry_observability": telemetry_values[index],
                "telemetry_blind": node in blind_set,
                "credit": float(diffusion_credit[index]),
                "ranking_credit": (
                    float(ranking_credit[index])
                    if ranking_credit is not None
                    else None
                ),
            }
        )

    return {
        "schema_version": SUPPORT_CREDIT_SCHEMA_VERSION,
        "evidence_class": SUPPORT_CREDIT_EVIDENCE_CLASS,
        "claim_classification": SUPPORT_CREDIT_CLAIM_CLASSIFICATION,
        "authority_state": "NO_AUTHORITY",
        "observer_frame_id": mof_record.frame_metadata.get("frame_id"),
        "node_count": node_count,
        "parameters": {
            "score_field": score_field,
            "support_epsilon": float(support_epsilon),
            "dense_support_threshold": float(dense_support_threshold),
        },
        "support": {
            "mean_active_neighbors_per_node": float(np.mean(row_counts)),
            "median_active_neighbors_per_node": float(np.median(row_counts)),
            "max_active_neighbors_per_node": int(np.max(row_counts)),
            "zero_support_node_count": int(np.sum(row_counts == 0)),
            "dense_node_fraction": float(
                np.mean(support_fraction >= float(dense_support_threshold))
            ),
        },
        "telemetry": telemetry_summary,
        "diffusion_credit": diffusion_summary,
        "ranking_credit": ranking_summary,
        "node_summaries": node_summaries,
        "limitations": [
            "Diagnostic support/credit accounting only; does not alter ranking, calibration, or shadow semantics.",
            "Credit concentration is not evidence of a causal mechanism or of interpretable model neurons.",
            "Dense-node and telemetry-blind indicators are observer-frame diagnostics, not latent identifiability proofs.",
        ],
    }


def build_observer_support_credit_controls(
    mof_record: MOFRecord,
    *,
    support_epsilon: float = DEFAULT_SUPPORT_EPSILON,
    dense_support_threshold: float = DEFAULT_DENSE_SUPPORT_THRESHOLD,
) -> dict[str, Any]:
    """Summarize support/credit over primary and control score fields in one MOF."""
    nodes = [str(node) for node in mof_record.nodes]
    if not nodes:
        raise ValueError("MOFRecord must contain at least one node")
    affinity = np.asarray(mof_record.S_frame, dtype=np.float64)
    if affinity.shape != (len(nodes), len(nodes)) or not np.isfinite(affinity).all():
        raise ValueError("S_frame must be finite and aligned with MOF nodes")
    active = np.abs(affinity) > float(support_epsilon)
    support_fraction = np.sum(active, axis=1).astype(np.float64) / float(
        max(len(nodes) - 1, 1)
    )
    reports: dict[str, Any] = {}
    not_evaluated: list[str] = []
    fields = mof_record.diagnostic_fields
    candidates: list[tuple[str, Any]] = []
    for name in ("backward_diffusion", "simple_lagged_flow"):
        if name in fields:
            candidates.append((name, fields[name]))
    controls = fields.get("controls")
    if isinstance(controls, Mapping):
        for name in sorted(controls):
            candidates.append((f"controls.{name}", controls[name]))
    for name, values in candidates:
        if not isinstance(values, list) or len(values) != len(nodes):
            not_evaluated.append(name)
            continue
        try:
            credit = _credit_shares(values, nodes, name)
        except ValueError:
            not_evaluated.append(name)
            continue
        reports[name] = _summarize_credit(
            credit,
            support_fraction,
            dense_support_threshold=float(dense_support_threshold),
        )
    return {
        "schema_version": "sno.soa_support_credit_controls.v1",
        "evidence_class": SUPPORT_CREDIT_EVIDENCE_CLASS,
        "claim_classification": SUPPORT_CREDIT_CLAIM_CLASSIFICATION,
        "authority_state": "NO_AUTHORITY",
        "field_reports": reports,
        "not_evaluated_fields": sorted(not_evaluated),
        "limitations": [
            "Control field summaries are deterministic diagnostics of the same observer frame; they are not hypothesis tests.",
        ],
    }


__all__ = [
    "DEFAULT_DENSE_SUPPORT_THRESHOLD",
    "DEFAULT_SUPPORT_EPSILON",
    "SUPPORT_CREDIT_CLAIM_CLASSIFICATION",
    "SUPPORT_CREDIT_EVIDENCE_CLASS",
    "SUPPORT_CREDIT_SCHEMA_VERSION",
    "build_observer_support_credit_controls",
    "build_observer_support_credit_report",
]
