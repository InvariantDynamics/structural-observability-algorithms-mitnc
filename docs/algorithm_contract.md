# Algorithm Contract

## Objective

Implement the Structural Observability Algorithm as a deterministic, inspectable Python package that emits machine-readable records.

## Input contract

`MeshRecord` contains:

- `time_index`
- `nodes`
- `directed_edges`
- `edge_weights`
- `telemetry_matrix`
- `metadata`

`SOAConfig` defines:

- topology affinity mode and `k`
- telemetry affinity `k`
- normalization method
- `alpha`, where `alpha` weights topology and `1-alpha` weights telemetry
- chart and neighborhood rules
- empty-neighborhood and zero-row-affinity fallbacks
- diffusion parameters
- random seed
- enabled controls

## Procedure

1. Validate the mesh.
2. Construct topology affinity from graph reachability.
3. Construct telemetry affinity from node feature similarity.
4. Normalize topology and telemetry affinities separately.
5. Blend affinities with `alpha` as topology weight.
6. Construct neighborhoods from the blended affinity.
7. Construct diagnostic potential.
8. Apply structural operators.
9. Rank candidate roots.
10. Compute canonical controls.
11. Compute telemetry-calibrated recovery only when the denominator is valid.
12. Emit records and claim gates.

## Paired-frame shadow contract

`compare_observer_frames(source, restricted, source_to_restricted=...)`
implements the bounded frame-comparison slice. It requires:

- unique, closed node sets connected by a bijective alignment;
- finite square affinity matrices;
- at least one shared scalar diagnostic operator; and
- a positive finite numerical stabilizer.

It reports the formal draft's Frobenius-normalized affinity distortion, mean
neighborhood Jaccard distortion, and per-node cosine guidance distortion. The
mean of the node-level cosine distances is the diagnostic-field distortion.

A node is declared blind only when the frozen support proxy changes from
`supported` in the aligned source field to `unsupported` in the restricted
field. Support requires both nonzero incident affinity and nonzero output from
at least one shared operator. This is a support-collapse diagnostic, not a
latent-state distinguishability or causal claim.

Identity and node-order permutation controls must produce zero distortion.
Non-bijective alignment and missing shared operators fail closed.

`paired_frame_generalization_suite()` preserves this comparison and support
rule in a deterministic 16-case matrix. Path, star, cycle, and binary-tree
families each contain identity, reversed-node-order, support-preserving scale,
and single-node support-collapse cases. The `paired-shadow-suite.v0.1` schema
binds each case kind to its expected metric relation and support class. The
suite is canonically serialized for digest pinning and remains synthetic
contract evidence only.

`paired_frame_independent_provenance_pilot()` changes the source provenance
without changing the paired-frame decision rule. It loads two versioned input
documents from `pilot_inputs/`, constructs each source `MOFRecord` through
`run_soa`, applies identity, node-order reversal, uniform field scaling, and
single-node support collapse through a separate transformation implementation,
and emits the same bounded comparison fields. The pilot schema records that the
v0.11 generator was not reused. This is code-path independence only; the inputs
and transformations remain synthetic and repository-owned.

## Operator notation

`P_F` denotes observer-frame projection.

`T_F` denotes the row-normalized transition matrix derived from frame affinity.

The package does not use projection notation for transition matrices.

## Canonical controls

- `M_SO`
- `M_random`
- `M_degree`
- `M_shuffled_anomaly`
- `M_shuffled_telemetry`
- `M_time_permuted`
- `M_topology`
- `M_telemetry`
- `M_best_single_channel`

## Calibration guard

When `M_telemetry > M_random`:

```text
R_obs = (M_SO - M_random) / (M_telemetry - M_random)
Delta_obs = 1 - R_obs
```

When `M_telemetry <= M_random`:

```text
R_obs = null
Delta_obs = null
Delta_abs = M_SO - M_random
```

`Delta_abs` is always defined.

## Fallback policy

Empty neighborhoods and zero-row affinities are admissible only with explicit fallback metadata. The default reference behavior is conservative:

- empty neighborhoods: `undefined` -> empty list
- zero-row affinity: `zero` -> zero transition row

Alternative explicit policies include `self_loop` and `uniform` for zero rows, and `self_loop` or `global_mean` for empty neighborhoods.

## Synthetic suite contract

The package includes a deterministic toy suite for regression testing. It is not external validation.

`synthetic.py` creates directed service nodes, hub-biased topology, incident roots from `single_nonhub` or `single_hub` strata, lagged telemetry propagation, optional missingness and confounders, summarized telemetry features, and diagnostic potential.

`suite.py` runs SOA across scenario slices and reports rank metrics, calibration fields, denominator-valid recovery rate, projected-shadow detectability rate, strict structural-observability gate rate, and operational-superiority rate.

The suite must keep each negative control as a named field. It must not collapse shuffled anomaly, shuffled telemetry, and time-permuted telemetry into one aggregate control.

## Reporting contract

`reporting.py` derives report artifacts from `SuiteResult` without mutating source records:

- grouped summaries by incident mode, missingness, and alpha;
- bootstrap mean confidence intervals for `M_SO`, `Delta_abs`, and defined `R_obs`;
- invalid-denominator trial IDs;
- small-denominator warning trial IDs;
- JSONL and CSV export strings for trial summaries;
- optional file export through `write_suite_exports`.

Normalized recovery must be interpreted with denominator metadata. A high `R_obs` with a small denominator is a scale warning, not a standalone superiority result.

## CLI contract

The command line interface is Python and wraps the package runtime directly:

```bash
structural-observability run-suite --n-trials 1 --base-seed 202 --n-services 24 --out artifacts/suite
structural-observability run-paired-generalization-v0.1 --out artifacts/paired-shadow-suite.v0.1.json
structural-observability run-independent-provenance-v0.1 --out artifacts/paired-shadow-pilot.v0.1.json
```

It may emit `suite_report.json`, `trials.jsonl`, and `trials.csv`. It must not write outside the requested output directory. If no output directory or explicit stream format is provided, it prints the aggregate report to stdout.
