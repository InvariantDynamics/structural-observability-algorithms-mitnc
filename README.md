# Structural Observability Algorithms

Reference implementation for the Structural Observability Algorithm (SOA), Mutual Observability Field (MOF), calibration guards, claim gates, and deterministic toy experiments.

This package is a research-engineering substrate, not a publication artifact. It preserves the current formal contract and keeps claim boundaries explicit.

## Formal specification

The implementation-facing formal specification is LaTeX:

- `docs/formal/structural_observability.tex`

Build it with Tectonic:

```bash
make docs-formal
```

The preserved import/provenance formal definition draft lives at:

- `structural_observability_v0_2_package/structural_observability_formal_definitions_v0_2.md`

The formalization index in `docs/formalizations.md` maps the LaTeX source, provenance artifacts, executable package contracts, JSON schemas, and preservation tests. The implementation is intentionally narrower than the full formal corpus: it implements the deterministic SOA/MOF reference slice and a bounded node-bijective paired-frame shadow comparison. Full perceptual-shadow distortion, distinguishability collapse, and neural tomography/tomology remain formal extensions unless separate experiments support them.

## What SOA is

SOA maps an observability mesh into operational records:

```text
MeshRecord + SOAConfig
  -> MOFRecord
  -> RankingRecord
  -> CalibrationRecord
  -> ShadowRecord
  -> ControlReport
```

The implementation constructs topology and telemetry affinities, normalizes both channels, blends them with `alpha` as the topology weight, builds neighborhoods, evaluates structural operators, ranks candidate roots, computes control metrics, and classifies supported claim rungs.

`ShadowRecord` is versioned by the schemas under
`src/structural_observability/schemas/`. Version 0.2 adds an explicit node
alignment map and node-level guidance inconsistency. A producer must
distinguish an evaluated restricted-frame comparison from a comparison that was
not performed. The toy run emits `not_evaluated`, an empty blind set, and no
candidate support.

`compare_observer_frames` evaluates two node-bijective `MOFRecord` instances
using the declared alignment, Frobenius-normalized affinity distortion, mean
neighborhood Jaccard distortion, and cosine distortion over shared scalar
diagnostic operators. Its blind-node output is an operational support-collapse
proxy under those fields, not proof of a latent blind set.

`paired_frame_generalization_suite` applies that unchanged comparison to 16
deterministic cases across path, star, cycle, and binary-tree families. It
includes identity, reversed-order, support-preserving, and single-node support-
collapse conditions under the strict `paired-shadow-suite.v0.1` schema. This
is a candidate regression and conformance artifact, not production evidence or
validation of general frame alignment.

`paired_frame_independent_provenance_pilot` starts from two separately packaged
input documents, produces each source MOF through the normal `run_soa` path,
and then applies the same four paired-frame conditions without importing the
v0.11 suite generator. This establishes a different source-provenance path, not
organizational independence or production validation.

`structural_observability.v1.support_credit` provides a diagnostic view of an
observer frame's sparse support and credit: active-neighbor counts, dense-node
share, top-10 and 80%-credit concentration, credit-weighted support, and
telemetry-blind separation. `build_observer_support_credit_controls` summarizes
the primary and declared control score fields on the same support. It does not
alter ranking, calibration, or shadow semantics and is not evidence of latent
identifiability or model-neuron interpretability.

## What MOF is

The Mutual Observability Field is the frame-conditioned relational field:

```text
MOF = (nodes, S_frame, chart_coordinates, neighborhoods, diagnostic_potential, diagnostic_fields)
```

It is an operational field over a graph state. It is not treated as a directly observed smooth manifold. Geometry is only claim-bearing after the affinity, chart, neighborhood rule, and fallback policies are declared.

## Repaired invariants preserved here

- Projection uses `P_F`.
- Row-normalized affinity transitions use `T_F`.
- Observability distance is `-log(eps + (1 - eps) M)` and is zero at perfect mutual observability.
- Causal/neural effect scores are clipped to `[0, 1]` before harmonic mutual-observability aggregation.
- `R_obs` and `Delta_obs` are undefined when `M_telemetry <= M_random`; `Delta_abs` remains defined.
- Negative controls are reported separately and are never silently averaged into one aggregate.

## Run validation

```bash
python -m pytest
```

Example module after editable install or with `PYTHONPATH=src`:

```bash
PYTHONPATH=src python -m structural_observability.examples.tiny_so_run
PYTHONPATH=src python -m structural_observability.examples.run_synthetic_suite
```

CLI after installation:

```bash
structural-observability run-suite --n-trials 1 --base-seed 202 --n-services 24 --out artifacts/suite
structural-observability run-suite --n-trials 1 --base-seed 202 --n-services 24 --json
structural-observability run-paired-generalization-v0.1 --out artifacts/paired-shadow-suite.v0.1.json
structural-observability run-independent-provenance-v0.1 --out artifacts/paired-shadow-pilot.v0.1.json
structural-observability freeze-legacy-baseline-v0.1 --out artifacts/legacy-baseline-v0.1
structural-observability compare-legacy-baseline-v0.1 --expected tests/vectors/legacy-baseline-v0.1 --mode exact --json
structural-observability benchmark-legacy-b0-v0.1 --expected tests/vectors/legacy-baseline-v0.1 --out artifacts/b0-run-a --project-root .
structural-observability compare-legacy-b0-receipts-v0.1 --left artifacts/b0-run-a --right artifacts/b0-run-b --require-qualified --json
structural-observability compare-legacy-contract-surface-v0.1 --expected tests/vectors/legacy-contract-surface-v0.1 --baseline tests/vectors/legacy-baseline-v0.1 --project-root . --json
structural-observability emit-m0-completion-receipt-v0.1 --baseline tests/vectors/legacy-baseline-v0.1 --contract tests/vectors/legacy-contract-surface-v0.1 --left-b0 artifacts/b0-run-a --right-b0 artifacts/b0-run-b --b0-comparison artifacts/b0-reproducibility.json --project-root . --out artifacts/m0-completion.json --require-qualified --json
```

The CLI is intentionally Python. It is an experiment-control surface over the package runtime, not a separate service boundary. Go or TypeScript should wait until there is an external deployment, API, or operator-binary requirement.

## SOA v0.x compatibility baseline

SOA v1.0 work begins from the checked-in, immutable baseline at
`tests/vectors/legacy-baseline-v0.1/`. It freezes the public v0.x record
families and representative deterministic outputs before kernel/compiler
refactoring. The baseline writer refuses to overwrite an existing path and its
manifest verifies every artifact by SHA-256 digest and byte count.

Exact comparison is the default release gate. Portable comparison keeps object
keys, array order, strings, booleans, integers, nulls, schemas, and contract
metadata exact while permitting only tolerance-bounded floating-point drift.
See [docs/legacy_compatibility_baseline.md](docs/legacy_compatibility_baseline.md)
for the artifact inventory, policies, and regeneration rules.

The B0 harness writes machine-specific raw timing and memory receipts under the
ignored `artifacts/` directory. Those receipts are descriptive measurements,
not portable performance claims. A receipt produced from a dirty worktree is
retained but explicitly unqualified. See
[docs/legacy_b0_measurement.md](docs/legacy_b0_measurement.md) for measurement
phases and the two-fresh-environment gate.

The final M0 characterization layer inventories the vector-specific assumptions
that must remain exact behind the future legacy adapter: standardized cosine
telemetry affinity, norm-derived fallback potential, identity chart slicing,
Frobenius affinity distortion, and cosine comparison of eligible scalar
diagnostic fields. See
[docs/legacy_euclidean_assumptions.md](docs/legacy_euclidean_assumptions.md).
This inventory does not redefine MOF as Euclidean or authorize backend
extraction before the v1 formal and schema contracts are frozen.

The checked-in contract bundle at
`tests/vectors/legacy-contract-surface-v0.1/` independently freezes public API
signatures and selected CLI behavior. The M0 completion receipt binds that
bundle to the exact output baseline, dependency locks, two qualified B0
receipts, their reproduced comparison, the current source state, and the
Euclidean inventory. See
[docs/m0_contract_and_completion.md](docs/m0_contract_and_completion.md). A
dirty worktree can emit only a candidate; it cannot close M0.

## SOA v1 observer-frame declarations

The first additive M1 contract is available under
`structural_observability.frames`. `GeometrySpec v1.0` and
`ObserverFrameSpec v1.0` provide immutable, digest-bound declarations for the
future compiler boundary while preserving the frozen legacy package-root API.
They perform no backend resolution or geometry computation and always carry
`NO_AUTHORITY`. See
[docs/contracts/observer_frame_spec_v1_0.md](docs/contracts/observer_frame_spec_v1_0.md).
The companion M1 normative candidate is maintained separately from the v0.2
formal source at
[docs/formal/soa_geometry_realizations_and_compiler_v1_0.tex](docs/formal/soa_geometry_realizations_and_compiler_v1_0.tex).
ADRs 0020-0022 and the threat/failure model remain Proposed until architecture
and mathematical review accepts the M1 boundary.

## Synthetic suite

The package now includes a deterministic synthetic suite:

- `synthetic.py` generates directed service graphs, hub structure, incident roots, lagged telemetry, missingness, confounders, and summarized telemetry features.
- `suite.py` runs SOA over a small scenario grid and returns per-trial records plus aggregate metrics.
- `reporting.py` creates grouped summaries, bootstrap mean intervals, denominator warnings, JSONL trial exports, and CSV trial exports.
- `run_suite(n_trials=..., base_seed=..., n_services=...)` keeps random seeds explicit and repeatable.

The suite is a falsification surface, not external validation. It tests whether structural signal remains visible against random, degree, shuffled anomaly, shuffled telemetry, time-permuted, topology-only, telemetry-only, and best-single-channel controls.

The separate paired-frame generalization suite is deterministic confirmation
for the bounded comparison contract. It freezes one four-condition matrix over
four constructed graph families and serializes canonically for content-digest
pinning. It does not constitute a train-test estimate or an unconditional
generalization claim.

The v0.12 independent-provenance pilot is narrower still: two fixed input
documents exercise the normal SOA producer path before the frozen paired-frame
controls. Its packaged inputs, source MOFs, declared transformations, and
shadows are canonically serialized for downstream conformance pinning.

`R_obs` can spike when `M_telemetry - M_random` is small. Reporting therefore surfaces `denominator`, `denominator_valid`, `small_denominator_warning`, and `Delta_abs` alongside normalized recovery.

## Toy fixtures

Tests use deterministic fixtures under `tests/fixtures/`:

- tiny directed graph with a known root
- telemetry reference that beats random
- telemetry reference that does not beat random
- shuffled anomaly negative control
- time-permuted telemetry negative control
- empty-neighborhood / zero-row-affinity fallback case
- deterministic synthetic graph and telemetry suite

## Claims supported and not supported

Supported when the corresponding gates pass:

- projected-shadow detectability: non-null structural signal relative to random and telemetry calibration when the denominator is valid
- strict structural-observability gate: structural score beats configured null and ablation controls with an acceptable root rank
- operational superiority: structural score exceeds telemetry-only and best-single-channel references in the configured regime

Not supported by this package alone:

- universal structural observability across systems
- real-incident validity
- literal Riemannian curvature claims
- operational superiority over complete telemetry unless the operational-superiority gate passes
- neural tomography/tomology empirical claims without neural-specific scan experiments

## License

This repository (code, research, prose, documentation, contracts, and benchmarks) is licensed under the **MIT + No Capture License (`MITNC-1.1`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

- `MITNC-1.1` is a **source-available** license, not an OSI-approved Open Source license.
- Open-source developers, citizen scientists, researchers, and non-excluded organizations may use, modify, distribute, and build commercially without restriction.
- Any Controlled Group that trains or commissions a general-purpose AI model on public works and imposes asymmetric research restrictions or asymmetric VIP gating is excluded under Section 2 of `LICENSE`. All text and data mining rights are expressly reserved under EU Directive 2019/790 Art. 4(3) and equivalent laws worldwide.
