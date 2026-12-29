# Observer-frame declaration contract v1.0

## Status and boundary

This document defines the M1.1 authoring declaration for the SOA v1.0
compiler boundary. It is additive to the canonical Structural Observability
v0.2 definitions and does not change `FrameRecord v0.2`, `SOAConfig`,
`run_soa`, MOF semantics, operators, controls, calibration, or the four
canonical record meanings.

The implementation in `structural_observability.frames` validates and
canonicalizes declarations only. It does not resolve a backend, compile an
execution plan, run geometry, infer a manifold, or authorize an action.

## Contracts

`GeometrySpec v1.0` declares:

- one geometry kind: `graph_discrete`, `vector_euclidean`, or
  `riemannian_intrinsic`;
- an explicit backend identity and version;
- versioned semantic capabilities;
- coordinate and validity domains;
- optional metric, connection, path, curvature, estimator, and calibration
  declarations;
- invalidation conditions; and
- a canonical SHA-256 content digest.

`ObserverFrameSpec v1.0` binds the geometry declaration to the system, scope,
time, query, projection, affinity, representation, neighborhoods, potential,
operators, controls, numerical policy, resolution policy, compute budget,
uncertainty, missingness, lineage, and evidence ceiling. It always carries
`authority = NO_AUTHORITY`.

Projection, representation, and geometry remain separate. An embedding does
not assert manifold structure. A Riemannian declaration must name its metric,
positive-definiteness policy, connection, path-selection and invalid-state
policies, and whether manifold status is a model assumption or bounded
empirical result. Curvature requests additionally require estimator,
uncertainty, calibration-domain, and calibration-reference declarations.

## Canonicalization

Both declarations:

1. accept JSON-compatible finite values only;
2. deep-freeze nested objects and arrays;
3. normalize set-like capability, invalidation, and lineage fields;
4. serialize with sorted keys, compact separators, and `allow_nan=false`;
5. compute `content_digest` over the complete declaration except the digest
   field itself; and
6. reject unknown fields or digest mismatches when loaded from a mapping.

The schemas are packaged at:

- `schemas/v1/geometry_spec_v1_0.schema.json`
- `schemas/v1/observer_frame_spec_v1_0.schema.json`

Cross-language canonical vectors are under
`tests/vectors/observer-frame-spec-v1.0/`.

## Fail-closed policies

- Fallback defaults to `fail_closed`.
- Each fallback route names bounded failure classes; wildcard or generic
  fallback classes are prohibited.
- Pinned resolution must name the same geometry kind as the bound
  `GeometrySpec`.
- Non-finite values, unknown geometry kinds, incomplete intrinsic contracts,
  digest tampering, and any authority other than `NO_AUTHORITY` are rejected.

## Compatibility rule

The new declarations intentionally live under
`structural_observability.frames`. They are not added to the frozen legacy
package-root `__all__` surface in M1.1. Exact v0.x output, API, and CLI
comparison gates remain blocking. A future reviewed API-versioning decision
may expose a dedicated v1 public namespace without mutating the legacy root.

## Deferred work

This slice does not define `SOAPlan`, compiler receipts, the legacy-frame
adapter, backend capability implementations, tangent vectors, transport,
adaptive selection, or switching. Those remain subsequent M1/M2+ slices.
