# SOA v0.x Legacy Compatibility Baseline

Status: active SOA v1.0 migration gate

Baseline ID: `soa-legacy-reference-mitnc-v0.1`

Source revision: `def22191b523066cf47955af5586b990c695396a`

## Purpose

This baseline freezes representative outputs from the working SOA v0.x
implementation before the v1.0 kernel/compiler refactor. It is the executable
compatibility boundary for the existing `run_soa` entrypoint and the canonical
`MOFRecord`, `RankingRecord`, `CalibrationRecord`, and `ShadowRecord` output
families.

The baseline does not redefine Structural Observability, prove scientific
validity, or authorize action. It provides compatibility and regression
evidence only. Intrinsic or Riemannian geometry remains an optional future
realization selected above this preserved contract.

## Frozen artifacts

The checked-in baseline lives at `tests/vectors/legacy-baseline-v0.1/`.

| Artifact | Contract surface |
|---|---|
| `tiny-so-result.json` | Canonical end-to-end `run_soa` result over the tiny directed-root mesh |
| `synthetic-suite.json` | Deterministic synthetic scenario report and trial records |
| `calibration-fixtures.json` | Calibration, negative-control, and zero-row fallback behavior |
| `paired-generalization.json` | Existing paired-frame generalization artifact |
| `independent-provenance.json` | Existing independent-provenance pilot artifact |
| `manifest.json` | Contract metadata, packaged-schema digests, artifact digests, byte counts, and limitations |

Every producer value is normalized through canonical JSON before hashing and
comparison. This makes the public serialized contract authoritative over
Python-only representation details such as string-backed enum subclasses.

## Immutability and integrity

Create a baseline only at a path that does not exist:

```bash
structural-observability freeze-legacy-baseline-v0.1 \
  --out artifacts/legacy-baseline-v0.1
```

The command refuses to overwrite a file, directory, or symbolic link. Loading
a baseline verifies:

- the manifest self-digest;
- the baseline schema version;
- artifact paths are local filenames;
- every artifact SHA-256 digest; and
- every artifact byte count.

Do not regenerate the checked-in baseline merely to make a failing comparison
pass. A baseline change requires an explicit compatibility review, a new
versioned baseline ID and directory, and a recorded reason for every accepted
semantic difference.

## Comparison policies

Exact mode is the default and required for same-runtime regression checks:

```bash
structural-observability compare-legacy-baseline-v0.1 \
  --expected tests/vectors/legacy-baseline-v0.1 \
  --mode exact \
  --json
```

Exact mode compares the manifest and all artifact fields. Floating-point
values must have the same finite binary representation after JSON parsing.

Portable mode is reserved for an approved runtime or platform matrix:

```bash
structural-observability compare-legacy-baseline-v0.1 \
  --expected tests/vectors/legacy-baseline-v0.1 \
  --mode portable \
  --abs-tol 1e-10 \
  --rel-tol 1e-9 \
  --json
```

Portable mode permits only tolerance-bounded float differences. Types, object
keys, array lengths and order, integers, strings, booleans, nulls, baseline
identity, source revision, schema digests, contract metadata, limitations, and
artifact membership remain exact. A portable pass is not interchangeable with
an exact pass; the mode and runtime environment are retained in the comparison
record.

The comparator exits `0` on conformance and `1` on a detected difference.
Malformed or integrity-invalid baselines terminate without producing a pass.

## Change control

For each candidate kernel/compiler change:

1. Run the focused tests for the changed surface.
2. Run the exact legacy comparison against the checked-in baseline.
3. Run the complete repository test suite.
4. Inspect every reported field difference; do not accept aggregate-only
   similarity.
5. If cross-runtime execution is in scope, run the approved portable matrix and
   retain its comparison records separately.

A v1.0 component may move behind a new interface only after its legacy adapter
produces an exact baseline pass. Future vector and intrinsic backends must add
new tests and records without weakening this gate.

## Current boundary

This baseline completes the first compatibility-freeze slice of milestone M0.
The companion [B0 measurement procedure](legacy_b0_measurement.md) implements
environment-lock, API/CLI, timing, memory, and reproducibility receipts. The
[Euclidean assumption inventory](legacy_euclidean_assumptions.md) freezes the
legacy vector-specific behavior without redefining MOF. The
[M0 contract and completion procedure](m0_contract_and_completion.md) promotes
the API/CLI surfaces into an independent golden bundle and binds all retained
evidence. Phase 0 closes only when that procedure emits a
`qualified_m0_complete` receipt from clean, frozen source.
