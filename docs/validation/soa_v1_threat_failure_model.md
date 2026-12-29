# SOA v1 threat and failure model

## Status and scope

This is the M1.2 threat/failure model for declarations, compiler boundaries,
geometry realizations, evidence, and coordinated OFS binding. It is not a
security certification, backend implementation report, or production incident
model. Rows marked `M1.1 covered` have executable declaration checks; all other
rows remain blocking requirements for later milestones.

Every failure is preserved as evidence. A fallback or rollback changes the
disposition; it does not erase the failed operation or promote it to valid.

## Trust boundaries

| Boundary | Trusted input | Untrusted or separately validated input | Required output |
|---|---|---|---|
| Declaration loader | Versioned schema and canonicalizer | User-authored frame/geometry JSON | Immutable declaration or typed rejection |
| Compiler frontend | Validated declaration and mesh contract | Backend registry and policy request | Deterministic plan or typed rejection |
| Geometry binding | Allow-listed descriptor and digest | Data, solvers, optional dependencies | Typed result with validity metadata |
| Runtime | Compiled plan and immutable input epoch | Cache, resource availability, cancellation | Canonical outputs plus receipts or no canonical output |
| OFS adapter | Immutable SOA references and schemas | External binding request | Validated references retaining `NO_AUTHORITY` |

## Threat and failure register

| ID | Failure or threat | Detection | Required disposition | Evidence retained | Coverage |
|---|---|---|---|---|---|
| DECL-001 | Unknown schema or field | Exact schema/model field roster | Reject before digest acceptance | Input digest, field paths, schema version | M1.1 covered |
| DECL-002 | Digest tampering or stale nested declaration | Canonical recomputation | Reject; never patch in place | Expected/observed digests | M1.1 covered |
| DECL-003 | NaN, infinity, or non-JSON value | Deep finite canonicalization | Reject | Field path and value class | M1.1 covered |
| DECL-004 | Generic or silent fallback | Bounded failure-class validation | Reject declaration | Route and prohibited class | M1.1 covered |
| DECL-005 | Authority escalation | Constant authority validation | Reject anything except `NO_AUTHORITY` | Requested authority | M1.1 covered |
| DECL-006 | Pinned resolution conflicts with geometry | Cross-field validation | Reject | Both declared kinds | M1.1 covered |
| GEO-001 | Unsupported capability | Compiler capability closure | Reject plan | Missing capability and candidates | Deferred M2 |
| GEO-002 | Invalid or non-SPD metric | Domain, symmetry, factorization, eigenvalue checks | Intrinsic result `NOT_EVALUATED` | Metric digest, point/domain, diagnostic | Deferred M4 |
| GEO-003 | Ill-conditioned metric | Frozen condition threshold | Regularize only if declared; otherwise abstain | Condition number and policy | Deferred M4 |
| GEO-004 | Ambiguous geodesic or cut locus | Path-policy and solver diagnostics | Abstain or use declared local patch | Candidate paths and residuals | Deferred M4 |
| GEO-005 | Transport non-convergence | Residual/iteration gate | `NOT_EVALUATED`; no zero substitute | Path, connection, residual, iterations | Deferred M4 |
| GEO-006 | Cross-point vector comparison without transport | Tangent identity/type check | Reject operation or plan | Base points and type identities | Deferred M4 |
| GEO-007 | Graph disconnection treated as a connecting geodesic | Connectivity/domain check | Preserve components or abstain | Component identities | Deferred M3/M4 |
| GEO-008 | Curvature proxy mislabeled as intrinsic curvature | Capability and semantic-type validation | Reject binding/claim | Capability and estimator identities | Deferred M4/M5 |
| COMP-001 | Ambiguous backend binding | Deterministic registry resolution | Reject plan | Candidate descriptors | Deferred M2/M6 |
| COMP-002 | Budget reduction silently weakens semantics | Budget/semantic plan diff | Reject or compile separately declared degradation | Both plan digests and reason | Deferred M6 |
| COMP-003 | Compiler changes controls, calibration, nullability, or claim class | Static semantic pass and legacy comparison | Reject/block release | Plan diff and golden comparison | Deferred M2/M6 |
| COMP-004 | Nondeterministic plan | Repeated canonical compile | Reject compiler version | Input and divergent plan digests | Deferred M6 |
| RUN-001 | Stale warm cache | Full cache-key digest check | Evict; remain on current primary | Stale/current keys | Deferred M7 |
| RUN-002 | Mixed frame, backend, or epoch output | Receipt identity closure | Discard candidate; no canonical output | All conflicting identities | Deferred M7 |
| RUN-003 | Timeout, cancellation, or memory risk | Watchdog/resource gate | Cancel at committed boundary | Partial diagnostics, no promoted result | Deferred M7 |
| RUN-004 | Selector flapping | Hysteresis and dwell counters | Freeze safe primary and alert | Trigger history and state | Deferred M7 |
| RUN-005 | Vector/intrinsic disagreement exceeds envelope | Dual-run comparison | Withhold candidate; retain counterevidence | Both output digests and comparison | Deferred M5/M7 |
| EVID-001 | Conformance promoted to scientific support | Evidence-ceiling check | Withhold claim | Requested and permitted claim classes | Deferred M6/M8 |
| EVID-002 | Failed/abstaining evidence omitted | Receipt completeness validation | Reject evidence bundle | Missing artifact identifiers | Deferred M6/M8 |
| EVID-003 | OFS recomputes or reinterprets SOA metric | Adapter removal and read-back tests | Reject binding | Source and observed reference values | Deferred coordinated release |
| EVID-004 | Action authority inferred from SOA/OFS output | Authority closure | Reject action binding | Source authority and attempted escalation | Deferred coordinated release |
| COMPAT-001 | Legacy output/API/CLI regression | Exact M0 golden comparisons | Block merge/release | Full comparison receipt | Continuously covered |
| SUPPLY-001 | Optional backend loaded dynamically or from unexpected bytes | Allow-list, version, and package digest | Reject backend | Descriptor and package digest | Deferred M3/M4 |

## Abuse and misuse cases

1. An author labels an embedding `riemannian_intrinsic` without declaring a
   metric, connection, path policy, or manifold-status limit.
2. A backend returns zero for an unsupported curvature or failed transport,
   making missing evidence look like agreement.
3. A compiler selects vector fallback for every intrinsic failure through a
   wildcard route and reports one blended success.
4. A selector uses held-out results to relax thresholds after evaluation.
5. A runtime combines a warm cache from one frame or epoch with another plan.
6. An OFS consumer interprets a valid receipt as entitlement to act.

Each case must fail closed and preserve its attempted input and reason code.

## Verification strategy

- M1: schema/model parity, canonical digests, `NO_AUTHORITY`, fallback and
  intrinsic-declaration rejection, document invariants.
- M2/M3: capability closure, legacy adapter exactness, registry determinism,
  graph/vector conformance, optional-backend removal.
- M4/M5: analytic metric/geodesic/transport/curvature oracles, invalid states,
  flat limit, density/noise surfaces, negative controls.
- M6/M7: repeated compiler determinism, budget faults, cache corruption,
  cancellation, mixed epochs, flapping, disagreement, rollback.
- M8/coordinated release: clean-room artifacts, evidence-ceiling closure, OFS
  read-back without recomputation, and authority non-escalation.

No aggregate score can override a failed blocking row.
