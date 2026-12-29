# ADR-0022: ObserverFrameSpec and legacy FrameRecord compatibility

- Status: Proposed
- Date: 2026-08-20
- Scope: SOA v1.0 Phase 1 and Phase 2

## Context

`FrameRecord v0.2` is a canonical compatibility representation emitted from
`SOAConfig`. It does not carry every declaration needed by the v1 compiler,
including geometry capabilities, validity domains, compute budgets, resolution
policy, uncertainty, or evidence ceiling.

Silently expanding or reinterpreting `FrameRecord` would break the frozen API
and blur the difference between an authoring declaration and an execution
record.

## Decision

`FrameRecord v0.2` remains unchanged. `ObserverFrameSpec v1.0` is an additive,
immutable authoring declaration. `GeometrySpec v1.0` is its explicit geometry
subcontract. A future `CompiledObserverFrame` is an immutable backend-bound
plan input; it is not interchangeable with either authoring or legacy records.

M1.1 places the new types under `structural_observability.frames` and does not
add them to the frozen package-root `__all__` surface.

The Phase-2 legacy adapter must satisfy:

- `from_v0(SOAConfig | FrameRecord)` selects `vector_euclidean`, frozen legacy
  algorithms, strict compatibility, original controls, seeds, fallbacks, and
  numerical behavior;
- conversion adds no geometry-sensitive diagnostics or inferred manifold claim;
- identical v0 inputs produce deterministic, digest-stable v1 declarations;
- reverse conversion succeeds only when every v1 field is representable in
  v0.2; and
- non-representable conversion returns `NOT_REPRESENTABLE` with reasons, never
  a lossy approximation.

Projection, representation, and geometry remain separate fields. An identity
or learned chart does not imply an intrinsic manifold.

## Consequences

- M1 schemas can evolve additively without mutating historical v0.2 artifacts.
- A dedicated reviewed v1 namespace is required before package-root exposure.
- The adapter becomes a mandatory exact-compatibility surface in M2.
- Reverse conversion is intentionally partial.
- Compiler-only data cannot leak into legacy canonical records.

## Rejected alternatives

- Adding optional v1 fields directly to `FrameRecord v0.2`.
- Inferring geometry kind from `chart_spec`.
- Exporting new root symbols and weakening the M0 API snapshot to make it pass.
- Best-effort reverse conversion that discards unsupported fields.

## Acceptance evidence

This ADR remains Proposed. M1.1 schema/digest tests and unchanged legacy
comparisons are candidate evidence. Acceptance additionally requires the
Phase-2 lossless adapter, representability tests, and exact golden outputs.
