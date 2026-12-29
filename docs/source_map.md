# Source Map

This implementation was created from read-only inspection of the following source artifacts.

## Formal contract

- `structural-observability/docs/library/structural-observability-formal-definitions.md`
  - Source for SOA/MOF definitions, record fields, affinity convention, transition notation, observability distance, calibration guard, controls, and claim boundaries.
- `docs/formal/structural_observability.tex`
  - Canonical implementation-facing LaTeX formal specification for future math-heavy edits.
- `structural_observability_v0_2_package/structural_observability_formal_definitions_v0_2.md`
  - Preserved in-repository formal definition draft. It is broader than the executable reference slice and includes perceptual-shadow, field-distortion, structural-observability, bounded-navigability, and neural tomology/tomography formal extensions.
- `docs/formalizations.md`
  - Index mapping preserved formal artifacts to executable contracts and invariant tests.

## Schemas

- `structural-observability/docs/library/schemas/frame_record_v0_2.schema.json`
  - Copied into package schemas and used as the `FrameRecord` contract reference.
- `structural-observability/docs/library/schemas/mof_record_v0_2.schema.json`
  - Copied into package schemas and used as the `MOFRecord` contract reference.

## Reusable experiment code

- `structural-observability/experiments/src/ps_suite/_types.py`
  - Source for configuration field names and defaults.
- `structural-observability/experiments/src/ps_suite/affinity.py`
  - Source for topology/telemetry affinity, row normalization, and `alpha` blend convention.
- `structural-observability/experiments/src/ps_suite/operators.py`
  - Source for row-stochastic transition construction, backward diffusion, anomaly time series, and lead-lag flow.
- `structural-observability/experiments/src/ps_suite/runner.py`
  - Source for record construction, calibration metrics, canonical controls, deterministic seed pattern, and denominator-valid guard.
- `structural-observability/experiments/src/ps_suite/cartography.py`
  - Source for probability normalization and shadow/cartography metric boundary concepts.
- `structural-observability/experiments/src/ps_suite/embedding.py`
  - Source for chart/divergence operator framing; this reference implementation keeps charting minimal.
- `structural-observability/experiments/src/ps_suite/graphgen.py`
  - Source for directed graph semantics and weighted out-degree controls.
- `structural-observability/experiments/src/ps_suite/telemetry.py`
  - Source for deterministic telemetry and time-series perturbation ideas.
- `structural-observability/experiments/src/ps_suite/scenarios.py`
  - Source for falsification-oriented configuration slices.
- `structural-observability/experiments/src/ps_suite/utils.py`
  - Source for ranking, MRR, entropy, and deterministic utility patterns.

## Source tests and report

- `structural-observability/experiments/tests/test_runner.py`
  - Source for denominator guard, schema parsing, record-presence, and pilot-column expectations.
- `structural-observability/experiments/tests/test_cartography.py`
  - Source for safe normalization and cartography helper expectations.
- `structural-observability/experiments/reports/structural_observability_suite.md`
  - Source for scientific contract, control list, negative controls, calibration interpretation, and claim boundary language.

## Paper alignment

- `structural-observability/projects/perceptual-shadows/papers/v4/EXPERIMENT_ALIGNMENT.md`
  - Source for current paper-to-experiment binding, `alpha` convention correction, and non-claim boundaries.
- `structural-observability/projects/perceptual-shadows/papers/v4/README.md`
  - Source for v4 paper alignment status and private claim posture.

## SOA v1 controlled-upgrade sources

- `docs/m0_contract_and_completion.md`
  - Qualified boundary permitting additive M1 declarations only after the
    exact legacy baseline, API/CLI surface, B0 evidence, and Euclidean
    assumption inventory pass.
- `docs/contracts/observer_frame_spec_v1_0.md`
  - M1.1 implementation contract for immutable `GeometrySpec` and
    `ObserverFrameSpec` declarations.
- `docs/formal/soa_geometry_realizations_and_compiler_v1_0.tex`
  - M1.2 normative candidate for optional geometry realizations, tangent-space
    semantics, the kernel/compiler boundary, and compatibility precedence.
- `docs/adr/0020-soa-v1-semantic-invariants-and-compatibility-baseline.md`
  - Proposed decision preserving canonical SOA/MOF semantics and the v0.x
    compatibility baseline as blocking constraints.
- `docs/adr/0021-coordinated-soa-ofs-ownership-and-compiler-split.md`
  - Proposed ownership boundary between the SOA kernel, SOA compiler, and OFS
    immutable reference binding.
- `docs/adr/0022-observer-frame-spec-and-legacy-frame-record.md`
  - Proposed additive schema and future lossless-adapter boundary.

## Second-slice mapping

- `src/structural_observability/synthetic.py`
  - Maps the source graph and telemetry simulator concepts into a dependency-light deterministic generator.
- `src/structural_observability/suite.py`
  - Maps the source runner/report pattern into typed trial summaries and aggregate metrics.
- `src/structural_observability/examples/run_synthetic_suite.py`
  - Provides the small validation entrypoint corresponding to the source suite smoke run.
- `src/structural_observability/reporting.py`
  - Adds the report/export layer needed for review artifacts: grouped summaries, bootstrap intervals, denominator warnings, JSONL, and CSV.
- `src/structural_observability/shadow.py`
  - Implements the bounded paired-frame field-distortion formulas and explicit
    node alignment from Definitions 21-24 while retaining the latent blind-set
    and general alignment problems as non-claims.
- `src/structural_observability/paired_generalization.py`
  - Builds the deterministic 16-case path, star, cycle, and binary-tree suite
    over the unchanged paired-frame comparison for downstream conformance
    pinning. This is synthetic candidate evidence, not general alignment or
    tomology validation.
- `src/structural_observability/schemas/paired_shadow_suite_v0_1.schema.json`
  - Defines the strict suite envelope and binds each case kind to its frozen
    expected metric relation and support outcome.
- `src/structural_observability/independent_provenance.py`
  - Builds the v0.12 candidate pilot from separately packaged inputs through
    the normal `run_soa` producer path, then applies the frozen four-condition
    paired-frame matrix without importing the v0.11 generator.
- `src/structural_observability/pilot_inputs/*.v0.12.json`
  - Frozen diamond-DAG and asymmetric-service input documents. These change
    fixture provenance, not organizational independence or evidence class.
- `src/structural_observability/schemas/paired_shadow_pilot_v0_1.schema.json`
  - Defines the strict provenance, input, embedded-record, transformation, and
    expectation envelope for the eight-case pilot artifact.
