# ADR-0020: SOA v1 semantic invariants and compatibility baseline

- Status: Proposed
- Date: 2026-08-20
- Scope: SOA v1.0 Phase 1

## Context

The working SOA v0.x package implements the canonical discrete,
frame-conditioned MOF construction, diagnostic operators, ranking, controls,
calibration, and shadow records. M0 froze and qualified its output, API, CLI,
source, environment, performance, and Euclidean-assumption evidence.

SOA v1 introduces explicit observer-frame and geometry declarations. Without a
precedence rule, those additions could accidentally reinterpret MOF as
necessarily Euclidean or Riemannian, weaken a control, fill an invalid value,
or treat higher numerical resolution as stronger evidence.

## Decision

Canonical Structural Observability v0.2 semantics and the qualified v0.x
compatibility baseline are blocking constraints for v1.

The following are release invariants:

1. MOF remains the discrete, frame-conditioned tuple
   `(V, S_F, Phi_F, N_F, U_F, D_F)`; smoothness is optional and evidentiary.
2. `run_soa(mesh, config)` remains the strict legacy compatibility entry point.
3. `MOFRecord`, `RankingRecord`, `CalibrationRecord`, and `ShadowRecord` retain
   their meanings and legacy serialization under the compatibility API.
4. Negative controls remain separately visible.
5. `R_obs` and `Delta_obs` remain undefined when their telemetry denominator
   is invalid; `Delta_abs` remains separate.
6. Missing, invalid, abstaining, and incomplete states are preserved rather
   than converted to plausible numerical defaults.
7. All v1 declarations and receipts retain `NO_AUTHORITY`.
8. No weighted score, backend benefit, or new capability can override a failed
   exact compatibility gate.

Geometry and compiler artifacts are additive. A Riemannian realization is one
optional implementation under an observer frame; it is not the definition of
SOA or MOF.

## Consequences

- Additive v1 APIs use a versioned namespace until public API evolution is
  separately approved.
- Legacy regression blocks backend extraction or release promotion.
- New sidecars may add provenance and execution evidence but cannot be embedded
  into legacy canonical JSON.
- Compatibility tests remain mandatory through all later milestones.
- Some beneficial refactors may be deferred if they cannot demonstrate exact
  compatibility.

## Rejected alternatives

- Rewriting v0.x operators around Riemannian primitives.
- Treating vector behavior as an implementation bug to be corrected in place.
- Allowing tolerance comparison for keys, ranks, nullability, controls, or
  membership.
- Treating compiler conformance as scientific or operational validation.

## Acceptance evidence

This ADR remains Proposed until architecture and formal review confirms that
the v1 supplement, schemas, and implementation preserve these invariants. M0
qualification is prerequisite evidence, not automatic acceptance of M1.
