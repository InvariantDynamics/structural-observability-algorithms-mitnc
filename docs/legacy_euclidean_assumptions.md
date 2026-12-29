# Legacy Euclidean Assumption Inventory v0.1

## Status and scope

This document closes the implicit-Euclidean-assumption inventory required by
SOA v1.0 Phase 0. It describes the behavior of the frozen SOA v0.x reference
implementation at baseline `soa-legacy-reference-mitnc-v0.1`.

The inventory is a characterization contract, not a geometry abstraction and
not a proposal to redefine the Mutual Observability Field (MOF). Canonical SOA
and MOF semantics remain discrete and frame-conditioned. The operations below
are properties of the current vector realization. A later backend extraction
must preserve them through the legacy adapter while allowing other backends to
implement the same semantic requests without pretending that graph or tangent
quantities are ordinary Euclidean vectors.

Executable characterizations live in
`tests/test_legacy_euclidean_assumptions.py`. The immutable end-to-end record
gate remains `tests/vectors/legacy-baseline-v0.1/`.

## Inventory

| ID | Legacy operation | Current realization | Source boundary | Required v1 treatment |
|---|---|---|---|---|
| `EUC-001` | Telemetry affinity | Column mean imputation and population standardization, row L2 normalization, Euclidean cosine similarity, zero diagonal, clipping of nonpositive similarity, then deterministic positive top-k selection | `affinity.construct_telemetry_affinity_from_matrix` | Preserve exactly in the legacy/vector adapter. A backend must declare an affinity capability; graph or intrinsic modes must not silently reuse coordinate cosine. |
| `EUC-002` | Fallback diagnostic potential | When no declared potential or time series exists, the L2 norm of each finite-sanitized telemetry row is population-z-scored and positive-clipped | `soa._diagnostic_potential` through `soa.run_soa` | Preserve the precedence and formula in legacy/vector mode. Other realizations require a declared scalar-potential constructor or must return typed missingness. |
| `EUC-003` | Identity chart | Finite-sanitized telemetry rows are sliced to the first declared dimensions and zero-padded when the requested dimension is wider | `soa._chart_coordinates` through `soa.run_soa` | Treat this as a vector chart implementation, not the definition of a chart. Intrinsic coordinates must carry chart identity and domain. |
| `EUC-004` | Affinity shadow distortion | The Frobenius norm of the aligned matrix difference is divided by the source matrix Frobenius norm plus the declared epsilon | `shadow.compare_observer_frames` | Preserve as the legacy matrix-field comparison. A different backend must name and version its field-distance realization. |
| `EUC-005` | Diagnostic guidance comparison | At each aligned node, shared operator scalars are assembled into an ordinary vector and compared by Euclidean cosine distance; the record stores per-node values and their arithmetic mean | `shadow.compare_observer_frames` | Preserve in legacy/vector mode. Tangent-space quantities may be compared only after declared transport into one tangent space. |
| `EUC-006` | Scalar diagnostic-field eligibility | Only shared, top-level, finite numeric lists of length `|V|` participate. Nested controls, booleans, non-finite values, wrong-length lists, and one-sided fields are excluded | `shadow._numeric_operator_vectors` through `shadow.compare_observer_frames` | Keep the v0.x filter exact. V1 result types must distinguish scalars, coordinate vectors, and tangent vectors rather than infer semantics from JSON shape. |

## Explicitly non-Euclidean legacy behavior

Not every numerical array in v0.x is an implicit Euclidean geometry claim.
The topology affinity is constructed from directed graph shortest-path depth;
neighborhoods are ordered graph/affinity selections; backward diffusion is a
transition-field operator; and neighborhood shadow distortion is Jaccard set
distance. These remain graph/discrete operations unless a future frame and
backend explicitly declare another realization.

## Characterization gates

The focused tests freeze the following observations:

1. standardized collinear telemetry produces the exact positive cosine
   neighborhoods and prunes negative cross-direction similarity;
2. fallback potential equals the positive-clipped population z-score of row
   L2 norms;
3. identity chart construction slices and zero-pads telemetry coordinates;
4. affinity and diagnostic shadow distortions use the documented Frobenius and
   cosine formulas, including epsilon placement;
5. only the documented shared scalar fields participate in comparison.

These tests supplement rather than replace the exact end-to-end compatibility
comparison. A future refactor passes the M0 gate only when both layers pass.

## Phase boundary

This inventory does not authorize backend extraction. Phase 1 must first freeze
the normative geometry-realization supplement, ADRs, v1 schemas, numerical
policy, and failure model. Phase 2 may then move these operations behind typed
capabilities while the legacy adapter continues to produce exact v0.x records.
