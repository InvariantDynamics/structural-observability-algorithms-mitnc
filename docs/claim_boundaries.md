# Claim Boundaries

## Evidence classes

### Projected-shadow detectability

Supported when normalized observability recovery is defined and positive:

```text
denominator_valid == true and R_obs > 0
```

This means the projected structural field preserved non-null signal relative to the random null floor and telemetry reference. It does not imply operational superiority.

### Strict structural-observability gate

Supported when structural performance beats configured controls and the known root falls inside the configured top-k gate.

Controls must remain separately visible:

- random rank
- degree baseline
- shuffled anomaly
- shuffled telemetry
- time-permuted telemetry
- best single channel

### Operational superiority

Supported only when the structural score exceeds telemetry-only and best-single-channel references under the intended deployment regime.

## Non-claims

The implementation does not claim:

- every system exposes a literal smooth manifold
- chart divergence is Riemannian curvature
- synthetic toy fixtures validate real incidents
- structural methods beat complete telemetry in fully observed regimes
- neural tomography is empirically validated without neural scan experiments

## Reporting rule

Report projected-shadow detectability, strict structural-observability gates, and operational superiority as separate fields. Do not collapse them into one success label.
