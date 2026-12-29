from __future__ import annotations

import hashlib
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).parents[1]
FORMAL_ROOT = PROJECT_ROOT / "docs" / "formal"
ADR_ROOT = PROJECT_ROOT / "docs" / "adr"
VALIDATION_ROOT = PROJECT_ROOT / "docs" / "validation"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v0_formal_sources_remain_byte_exact() -> None:
    assert _sha256(FORMAL_ROOT / "structural_observability.tex") == (
        "4a0de622a3d3f54d7a197f90b9e0ab7445fcfe734e0c22e034e2a63d1d2f1bdf"
    )
    assert _sha256(
        PROJECT_ROOT
        / "structural_observability_v0_2_package"
        / "structural_observability_formal_definitions_v0_2.md"
    ) == "8a683a1a16ef7b418a03814dfc961b1ea8a84b8db321e9cb8b94e57b445bd494"


def test_v1_formal_supplement_is_additive_and_claim_bounded() -> None:
    path = FORMAL_ROOT / "soa_geometry_realizations_and_compiler_v1_0.tex"
    source = path.read_text(encoding="utf-8")
    normalized = " ".join(source.split())
    required = (
        "Normative Candidate Supplement to Structural Observability v0.2",
        "does not redefine the Mutual Observability Field as a manifold",
        "No smoothness assumption is required",
        "NO\\_AUTHORITY",
        "Graph/discrete realization",
        "Vector/Euclidean realization",
        "Riemannian/intrinsic realization",
        "Typed tangent spaces and parallel transport",
        "Path-qualified transport",
        "Flat limiting contract",
        "Kernel and compiler boundary",
        "Compatibility precedence",
        "Failures are retained evidence",
    )

    assert all(item in normalized for item in required)
    assert "becomes normative only after architecture and" in normalized
    assert "run\\_soa(mesh, config)" in source
    assert "\\PT^{\\nabla}_{\\gamma}(u_p)" in source


def test_m1_adrs_are_proposed_and_cover_the_current_decision_set() -> None:
    expected = {
        "0020-soa-v1-semantic-invariants-and-compatibility-baseline.md": (
            "Canonical Structural Observability v0.2 semantics",
            "NO_AUTHORITY",
        ),
        "0021-coordinated-soa-ofs-ownership-and-compiler-split.md": (
            "SOA kernel owns semantics",
            "OFS owns immutable reference binding",
        ),
        "0022-observer-frame-spec-and-legacy-frame-record.md": (
            "FrameRecord v0.2` remains unchanged",
            "NOT_REPRESENTABLE",
        ),
    }

    assert sorted(path.name for path in ADR_ROOT.glob("*.md")) == sorted(expected)
    for name, required in expected.items():
        source = (ADR_ROOT / name).read_text(encoding="utf-8")
        assert "- Status: Proposed" in source
        assert "## Context" in source
        assert "## Decision" in source
        assert "## Consequences" in source
        assert "## Rejected alternatives" in source
        assert "## Acceptance evidence" in source
        assert all(item in source for item in required)


def test_threat_failure_register_has_unique_stable_ids_and_deferred_evidence() -> None:
    source = (
        VALIDATION_ROOT / "soa_v1_threat_failure_model.md"
    ).read_text(encoding="utf-8")
    ids = re.findall(r"^\| ([A-Z]+-[0-9]{3}) \|", source, flags=re.MULTILINE)
    expected_prefixes = {
        "DECL",
        "GEO",
        "COMP",
        "RUN",
        "EVID",
        "COMPAT",
        "SUPPLY",
    }

    assert len(ids) == 29
    assert len(ids) == len(set(ids))
    assert {item.split("-")[0] for item in ids} == expected_prefixes
    assert "M1.1 covered" in source
    assert "Deferred M2" in source
    assert "Deferred M4" in source
    assert "Deferred M7" in source
    assert "No aggregate score can override a failed blocking row." in source
    assert "fallback or rollback" in source


def test_makefile_has_separate_v1_formal_build_target() -> None:
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")

    assert "docs-formal-v1:" in makefile
    assert (
        "tectonic --outdir docs/formal/build "
        "docs/formal/soa_geometry_realizations_and_compiler_v1_0.tex"
    ) in makefile
