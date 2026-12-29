# Required deterministic fixtures

1. `tiny_directed_root.json` — tiny directed graph with known root.
2. `telemetry_beats_random.json` — telemetry reference denominator is valid.
3. `telemetry_not_above_random.json` — telemetry reference does not beat random; normalized recovery is undefined and `Delta_abs` remains defined.
4. `shuffled_anomaly_control.json` — shuffled anomaly control remains visible.
5. `time_permuted_control.json` — time-permuted telemetry control remains visible.
6. `zero_row_affinity.json` — empty-neighborhood / zero-row-affinity fallback case.
