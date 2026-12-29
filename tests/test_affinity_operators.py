from __future__ import annotations

import pathlib

import numpy as np

from structural_observability.affinity import blend_affinities, construct_neighborhoods, normalize_affinity
from structural_observability.operators import (
    harmonic_mutual_observability,
    normalize_directional_scores,
    observability_distance,
)


def test_affinity_blend_uses_alpha_as_topology_weight() -> None:
    topology = np.array([[0.0, 2.0], [0.0, 0.0]])
    telemetry = np.array([[0.0, 0.0], [3.0, 0.0]])
    blended = blend_affinities(topology, telemetry, alpha=0.75, zero_row_policy="zero")
    np.testing.assert_allclose(blended, np.array([[0.0, 0.75], [0.25, 0.0]]))


def test_empty_neighborhood_and_zero_row_fallback_behavior() -> None:
    zero = np.zeros((2, 2), dtype=float)
    normalized = normalize_affinity(zero, zero_row_policy="zero")
    np.testing.assert_allclose(normalized, zero)
    neighborhoods = construct_neighborhoods(zero, ["a", "b"], empty_policy="undefined")
    assert neighborhoods == {"a": [], "b": []}
    self_loop = construct_neighborhoods(zero, ["a", "b"], empty_policy="self_loop")
    assert self_loop == {"a": ["a"], "b": ["b"]}


def test_observability_distance_is_zero_at_perfect_mutual_observability() -> None:
    distance = observability_distance(np.array([[1.0]]), epsilon=1e-9)
    assert float(distance[0, 0]) >= 0.0
    assert float(distance[0, 0]) <= 1e-8


def test_normalized_causal_scores_are_bounded_before_harmonic_scoring() -> None:
    effects = np.array([[0.0, 4.0], [-1.0, 2.0]])
    normalized = normalize_directional_scores(effects, reference_scale=2.0)
    assert float(normalized.min()) >= 0.0
    assert float(normalized.max()) <= 1.0
    mutual = harmonic_mutual_observability(normalized, assume_normalized=True)
    assert float(mutual.min()) >= 0.0
    assert float(mutual.max()) <= 1.0


def test_no_projection_symbol_used_for_transition_matrices_in_code_or_docs() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    paths = list((root / "src").rglob("*.py")) + list((root / "docs").rglob("*.md")) + [root / "README.md"]
    offending: list[str] = []
    for path in paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            compact = line.lower()
            if "p_f" in compact and ("transition" in compact or "row-normalized" in compact or "matrix" in compact):
                offending.append(f"{path}:{line_no}:{line}")
    assert offending == []
