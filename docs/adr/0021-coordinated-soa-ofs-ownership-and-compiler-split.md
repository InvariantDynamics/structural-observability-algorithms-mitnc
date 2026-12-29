# ADR-0021: Coordinated SOA/OFS ownership and compiler split

- Status: Proposed
- Date: 2026-08-20
- Scope: SOA v1.0 and coordinated OFS release

## Context

Structural Observability, the SOA runtime, and OFS are related but distinct
systems. Combining them into one implicit runtime would blur mathematical
semantics, implementation selection, evidence binding, and action authority.
It would also make rollback and independent conformance testing harder.

## Decision

The coordinated release preserves three ownership boundaries.

### SOA kernel owns semantics

The kernel owns projection, affinity construction and normalization, chart or
representation construction, neighborhoods, diagnostic potential, pre-
operator MOF construction, structural operators, ranking, controls,
calibration, shadow diagnostics, and canonical record emission.

### SOA compiler owns realization binding

The compiler owns declaration validation, capability resolution, deterministic
backend and algorithm selection, numerical and budget checks, fallback-route
validation, serializable `SOAPlan` generation, and compile/switch receipts.

The compiler cannot change a kernel stage, control suite, calibration rule,
claim class, missing-value disposition, or authority. Missing or ambiguous
capabilities reject compilation.

### OFS owns immutable reference binding

OFS validates and binds immutable frame, plan, execution, compatibility, and
switch references. It does not import geometry implementations, execute SOA,
recompute SOA metrics, or infer action authority from a successful receipt.

Repository separation remains logical even where adapters are coordinated.
SOA can be tested without OFS, and removing an OFS adapter must leave the SOA
kernel and compiler green.

## Consequences

- `structural-observability-algorithms` remains the reference location for SOA
  semantic code, geometry capabilities, compiler plans, and execution receipts.
- OFS integrations consume versioned references and read-back validation, not
  mutable in-memory geometry objects.
- Dynamic network loading is prohibited. Backend discovery in reproducible mode
  is a closed, allow-listed operation.
- Rollback can disable a backend or adapter without a schema-destructive data
  migration.
- Cross-repository release gates require exact artifact digests and cannot rely
  on branch names or mutable tags.

## Rejected alternatives

- Moving SOA metric computation into OFS.
- A single service that declares, compiles, executes, binds evidence, and
  authorizes actions.
- Runtime download of geometry backends.
- Allowing OFS to reinterpret missing SOA evidence as a successful zero.

## Acceptance evidence

This ADR remains Proposed until both repository owners approve the boundary and
cross-repository adapter tests demonstrate immutable reference binding without
metric recomputation or authority leakage.
