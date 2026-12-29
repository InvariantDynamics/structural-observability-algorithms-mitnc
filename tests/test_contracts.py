from __future__ import annotations

import json
import re
from importlib.resources import files

import numpy as np

from structural_observability.affinity import blend_affinities
from structural_observability.calibration import calibration_from_metrics
from structural_observability.fixtures import telemetry_reference_beats_random, telemetry_reference_not_above_random
from structural_observability.mesh import MeshRecord, edge_weights_from_edges, tiny_directed_root_mesh
from structural_observability.operators import harmonic_mutual_observability, observability_distance, row_stochastic
from structural_observability.soa import SOAConfig, run_soa


def test_json_schema_files_parse() -> None:
    schema_root = files("structural_observability.schemas")
    for name in ("frame_record_v0_2.schema.json", "mof_record_v0_2.schema.json"):
        payload = json.loads(schema_root.joinpath(name).read_text())
        assert payload["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert "required" in payload


def test_preserved_formal_package_artifacts_exist_and_parse() -> None:
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    formal_root = root / "structural_observability_v0_2_package"
    expected = (
        "structural_observability_formal_definitions_v0_2.md",
        "structural_observability_formal_definitions_v0_2.docx",
        "frame_record_v0_2.schema.json",
        "mof_record_v0_2.schema.json",
    )
    for name in expected:
        assert (formal_root / name).exists()
    for name in ("frame_record_v0_2.schema.json", "mof_record_v0_2.schema.json"):
        payload = json.loads((formal_root / name).read_text(encoding="utf-8"))
        assert payload["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert "required" in payload


def test_canonical_latex_formal_spec_and_tectonic_target_exist() -> None:
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    latex_path = root / "docs" / "formal" / "structural_observability.tex"
    makefile_path = root / "Makefile"
    latex = latex_path.read_text(encoding="utf-8")
    makefile = makefile_path.read_text(encoding="utf-8")
    assert "Implementation-Facing Formal Specification" in latex
    assert r"P_{\mathcal{F}}" in latex
    assert r"T_{\mathcal{F}}" in latex
    assert "docs-formal:" in makefile
    assert "tectonic --outdir docs/formal/build docs/formal/structural_observability.tex" in makefile


def test_records_serialize_to_json() -> None:
    frame = SOAConfig(seed=1).to_frame_record()
    json.loads(frame.to_json())
    report = run_soa(tiny_directed_root_mesh(), SOAConfig(seed=1))
    json.loads(report.to_json())


def test_soa_run_is_deterministic_by_seed() -> None:
    mesh = tiny_directed_root_mesh()
    cfg = SOAConfig(seed=42, alpha=0.4)
    first = run_soa(mesh, cfg).to_json()
    second = run_soa(mesh, cfg).to_json()
    assert first == second


def test_recovery_metrics_defined_only_when_telemetry_beats_random() -> None:
    valid = calibration_from_metrics(M_SO=0.5, M_random=0.25, M_degree=0.2, M_shuffled_anomaly=0.1, M_shuffled_telemetry=0.1, M_time_permuted=0.1, M_topology=0.3, M_telemetry=0.75)
    assert valid.denominator_valid is True
    assert valid.R_obs is not None
    assert valid.Delta_obs is not None
    invalid = calibration_from_metrics(M_SO=0.5, M_random=0.5, M_degree=0.2, M_shuffled_anomaly=0.1, M_shuffled_telemetry=0.1, M_time_permuted=0.1, M_topology=0.3, M_telemetry=0.25)
    assert invalid.denominator_valid is False
    assert invalid.R_obs is None
    assert invalid.Delta_obs is None
    assert invalid.Delta_abs == 0.0


def test_affinity_blend_uses_alpha_as_topology_weight() -> None:
    topology = np.array([[0.0, 2.0], [0.0, 0.0]])
    telemetry = np.array([[0.0, 0.0], [3.0, 0.0]])
    blended = blend_affinities(topology, telemetry, alpha=0.25)
    assert np.isclose(blended[0, 1], 0.25)
    assert np.isclose(blended[1, 0], 0.75)


def test_no_p_f_for_transition_matrices_in_code_docs() -> None:
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    bad = []
    paths = (
        list((root / "src").rglob("*.py"))
        + list((root / "docs").rglob("*.md"))
        + list((root / "docs" / "formal").rglob("*.tex"))
        + list((root / "structural_observability_v0_2_package").rglob("*.md"))
        + [root / "README.md"]
    )
    projection_symbols = ("P_F", r"P_{\\mathcal{F}}", r"P_{\mathcal{F}}")
    transition_terms = re.compile(r"transition|row-normalized|backward diffusion|diffusion root score", re.IGNORECASE)
    allowed_projection_guardrails = (
        "reserved for observer-frame projection",
        "is projection notation only",
        "does not use projection notation for transition matrices",
    )
    for path in paths:
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if any(guardrail in line for guardrail in allowed_projection_guardrails):
                continue
            if any(symbol in line for symbol in projection_symbols) and transition_terms.search(line):
                bad.append(f"{path}:{line_number}:{line}")
    assert bad == []


def test_observability_distance_zero_at_perfect_mutual_observability() -> None:
    d = observability_distance(np.array([[1.0]]), epsilon=1e-9)
    assert d[0, 0] >= 0.0
    assert d[0, 0] < 1e-8


def test_normalized_scores_are_bounded_before_harmonic_mutual_scoring() -> None:
    directional = np.array([[0.0, 10.0], [5.0, 0.0]])
    mutual = harmonic_mutual_observability(directional)
    assert np.all(mutual >= 0.0)
    assert np.all(mutual <= 1.0)
    assert 0.0 < mutual[0, 1] <= 1.0


def test_negative_controls_remain_visible() -> None:
    report = run_soa(tiny_directed_root_mesh(), SOAConfig(seed=3))
    controls = report.mof_record.diagnostic_fields["controls"]
    for name in ("shuffled_anomaly_backward_diffusion", "shuffled_telemetry_backward_diffusion", "time_permuted_backward_diffusion", "topology_only_backward_diffusion", "telemetry_only_backward_diffusion"):
        assert name in controls
    for gate in ("lift_vs_shuffled_anomaly", "lift_vs_shuffled_telemetry", "lift_vs_time_permuted"):
        assert gate in report.calibration_record.gate_results


def test_zero_row_affinity_explicit_fallback() -> None:
    S = np.zeros((3, 3))
    assert np.all(row_stochastic(S, zero_row_policy="zero") == 0.0)
    uniform = row_stochastic(S, zero_row_policy="uniform")
    assert np.allclose(uniform, (np.ones((3, 3)) - np.eye(3)) / 2.0)


def test_required_fixture_invalid_denominator_path() -> None:
    record = calibration_from_metrics(M_SO=0.25, M_random=0.5, M_degree=0.2, M_shuffled_anomaly=0.1, M_shuffled_telemetry=0.1, M_time_permuted=0.1, M_topology=0.2, M_telemetry=0.25)
    assert record.denominator_valid is False
    assert record.R_obs is None
    assert record.Delta_abs == -0.25


def test_named_calibration_fixtures_cover_valid_and_invalid_denominators() -> None:
    assert telemetry_reference_beats_random().denominator_valid is True
    invalid = telemetry_reference_not_above_random()
    assert invalid.denominator_valid is False
    assert invalid.R_obs is None


def test_tiny_directed_graph_fixture_has_known_root() -> None:
    mesh = tiny_directed_root_mesh()
    assert mesh.metadata["true_root"] == "root"
    assert ("root", "svc_a") in mesh.directed_edges
