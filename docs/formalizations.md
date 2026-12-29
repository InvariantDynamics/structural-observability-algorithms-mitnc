# Formalizations

This repository preserves the formal Structural Observability specification alongside the executable Python reference implementation. Math-heavy formal work should live in LaTeX. Markdown is used only as an index and navigation surface.

## Canonical formal source

- `docs/formal/structural_observability.tex`

Build with:

```bash
make docs-formal
```

The generated PDF is a build artifact under `docs/formal/build/` and is not the source of truth.

## SOA v1 normative candidate supplement

- `docs/formal/soa_geometry_realizations_and_compiler_v1_0.tex`

Build with:

```bash
make docs-formal-v1
```

The v1 supplement is additive and remains a Proposed review artifact. It
defines geometry realizations, tangent-space and transport semantics, compiler
ownership, deterministic plans, failure/abstention, compatibility precedence,
and `NO_AUTHORITY`. It does not edit or replace the canonical v0.2 source.

## Preserved provenance artifacts

- `structural_observability_v0_2_package/structural_observability_formal_definitions_v0_2.md`
- `structural_observability_v0_2_package/structural_observability_formal_definitions_v0_2.docx`

These imported artifacts preserve the v0.2 formal definition draft lineage. They are not the living implementation-facing formal source. The LaTeX source above is the canonical source for future math-heavy edits.

The preserved v0.2 draft covers:

- latent systems and observability regimes;
- observability meshes and graphs;
- observer frames, frame admissibility, restriction, and projection;
- topology and telemetry affinity construction;
- normalized blended frame affinity `S_F(t; alpha)`;
- transition matrix notation `T_F` for row-normalized affinity dynamics;
- charts, neighborhoods, diagnostic potentials, and Mutual Observability Fields;
- directional observability, symmetric mutual observability, and observability distance;
- perceptual shadows and field distortion;
- structural diagnostic operators, ranking, and the Structural Observability Algorithm;
- telemetry-calibrated recovery, denominator guards, claim gates, and non-claim boundaries;
- neural tomology/tomography as formal extensions, not empirical claims of this package.

## Machine-readable contract artifacts

- `src/structural_observability/schemas/frame_record_v0_2.schema.json`
- `src/structural_observability/schemas/mof_record_v0_2.schema.json`
- `structural_observability_v0_2_package/frame_record_v0_2.schema.json`
- `structural_observability_v0_2_package/mof_record_v0_2.schema.json`

The `src/` copies are packaged with the Python library. The `structural_observability_v0_2_package/` copies preserve the imported formal package as source provenance.

The additive SOA v1 declaration schemas live under
`src/structural_observability/schemas/v1/`. They define `GeometrySpec v1.0`
and `ObserverFrameSpec v1.0` without modifying the v0.2 artifacts. Their
implementation-facing contract is documented in
`docs/contracts/observer_frame_spec_v1_0.md`.

## Executable preservation checks

The test suite preserves critical formal invariants:

- `P_F` / `P_{\mathcal{F}}` is projection notation only.
- `T_F` / `T_{\mathcal{F}}` is transition-matrix notation.
- `alpha` is the topology weight in normalized affinity blending.
- observability distance is nonnegative and zero at perfect mutual observability.
- directional causal/neural effect scores are bounded before harmonic mutual-observability aggregation.
- telemetry-calibrated recovery is undefined when `M_telemetry <= M_random`, while `Delta_abs` remains defined.
- negative controls remain named and visible.
- projected-shadow detectability, strict structural-observability gates, and operational superiority remain separate claim rungs.

## Scope boundary

The formalization corpus is broader than the current Python implementation. The implementation is a deterministic reference slice for SOA/MOF construction, structural operators, controls, calibration, reporting, CLI execution, and bounded node-bijective frame comparison. It does not yet implement general frame alignment, full perceptual-shadow distortion, distinguishability-collapse diagnostics, or neural scan experiments.
