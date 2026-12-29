# SOA v0.x B0 Measurement Procedure

Status: active M0.2 implementation

Receipt schema: `soa-legacy-b0-receipt.v0.1`

Raw sample schema: `soa-legacy-b0-sample.v0.1`

## Purpose and claim boundary

B0 measures the working SOA v0.x path before kernel/compiler extraction. It
anchors later performance ratios and confirms that a fresh runtime reproduces
the frozen semantic outputs. It does not establish production capacity,
scientific validity, intrinsic geometry utility, or action authority.

Raw B0 artifacts are machine-specific and belong under the ignored
`artifacts/` directory. The schemas, harness, tests, and procedure are tracked;
routine timing samples are not treated as portable golden vectors.

## Measured object

The harness measures four deterministic legacy producers:

| Workload | Fixed input | Default hot iterations per process |
|---|---|---:|
| `tiny-so-result.json` | Canonical four-node directed-root mesh | 25 |
| `synthetic-suite.json` | One trial per scenario, seed 202, ten services | 1 |
| `paired-generalization.json` | Frozen paired-frame generalization suite | 2 |
| `independent-provenance.json` | Frozen independent-provenance pilot | 1 |

Each sample runs in a new Python process. The child process reports:

- package-import time;
- declared warmup time;
- total and per-iteration hot time;
- canonical-output serialization time;
- worker total time;
- user and system CPU time; and
- process peak resident memory.

The parent independently records end-to-end process elapsed time. Peak RSS is
the high-water mark for the complete child process, including interpreter,
imports, warmup, execution, and serialization; it is not incremental operator
allocation.

Every sample must reproduce the canonical JSON digest from the frozen legacy
baseline. A digest difference aborts measurement rather than producing a
performance result for changed semantics.

## Environment and contract receipt

The receipt also freezes:

- expected and observed Git revisions, ancestry, dirty paths, a runtime-source
  tree digest, and byte comparison of the pre-existing legacy runtime files;
- `pyproject.toml` and `uv.lock` SHA-256 digests;
- Python implementation, version, ABI, OS, architecture, CPU identity, and
  byte order;
- NumPy version and sanitized BLAS, LAPACK, machine, and SIMD identities;
- benchmark child thread controls;
- every exported public package symbol and callable signature;
- legacy CLI exit codes, normalized output digests, and semantic summaries;
- exact compatibility-preflight result; and
- schema digests, raw-sample digest, byte count, and record count.

The benchmark child environment fixes `PYTHONHASHSEED=0` and common numerical
thread controls to one. This controls the reference measurement process; it is
not a claim that every deployment must remain single-threaded.

## Generate a candidate receipt

```bash
structural-observability benchmark-legacy-b0-v0.1 \
  --expected tests/vectors/legacy-baseline-v0.1 \
  --out artifacts/b0-run-a \
  --project-root . \
  --environment-kind ambient \
  --samples 7 \
  --warmups 1 \
  --json
```

The destination must not exist. The command writes:

- `receipt.json` — environment, contracts, summary distributions,
  qualification, limitations, and a self-digest;
- `raw-samples.jsonl` — all per-process measurements and output digests.

Receipt loading rejects symlinked artifacts, self-digest mismatch, raw-sample
digest mismatch, byte-count mismatch, and record-count mismatch.

## Qualification rules

A single receipt has one of four states:

| State | Meaning |
|---|---|
| `qualified_reference_candidate` | Baseline is an ancestor, legacy runtime bytes match it, and the worktree is clean |
| `unqualified_dirty_worktree` | Semantics may pass, but local changes prevent promotion |
| `unqualified_revision_mismatch` | The frozen baseline is not an ancestor of the observed Git revision |
| `unqualified_legacy_source_mismatch` | A pre-existing legacy runtime file differs from its frozen baseline bytes |

Unqualified receipts are retained as candidate engineering evidence. They must
not be renamed, copied, or summarized as the reference B0.

## Two-fresh-environment reproduction

Run the harness twice through isolated, locked environments after the source
state is frozen:

```bash
uv run --isolated --locked --extra dev --python 3.12 \
  structural-observability benchmark-legacy-b0-v0.1 \
  --expected tests/vectors/legacy-baseline-v0.1 \
  --out artifacts/b0-run-a \
  --project-root . \
  --environment-kind isolated_locked \
  --samples 7 \
  --warmups 1

uv run --isolated --locked --extra dev --python 3.12 \
  structural-observability benchmark-legacy-b0-v0.1 \
  --expected tests/vectors/legacy-baseline-v0.1 \
  --out artifacts/b0-run-b \
  --project-root . \
  --environment-kind isolated_locked \
  --samples 7 \
  --warmups 1
```

Then compare the invariant surfaces:

```bash
structural-observability compare-legacy-b0-receipts-v0.1 \
  --left artifacts/b0-run-a \
  --right artifacts/b0-run-b \
  --out artifacts/b0-reproducibility.json \
  --require-qualified \
  --json
```

The semantic reproduction gate requires distinct receipt identities and
compares source, locks, environment, API, CLI, configuration, workload
metadata, and output digests exactly. Raw timing and memory values are
deliberately excluded from exact equality; their median ratios are reported
descriptively. `--require-qualified` returns failure unless both receipts came
from qualifying clean source and explicitly declared isolated locked runtimes.

## Promotion gate

B0 may be promoted only when:

1. both isolated receipts pass exact legacy compatibility;
2. both reproduce every workload output digest;
3. environment, lock, API, CLI, and workload invariants match exactly;
4. both report `qualified_reference_candidate`;
5. raw samples and comparison output are retained; and
6. timing or memory outliers have an explicit engineering disposition.

Passing this gate establishes a reproducible reference measurement on the
named platform. It does not establish performance on other hardware or under
production concurrency.

The two qualified receipts and their comparison remain immutable inputs to the
[M0 contract and completion procedure](m0_contract_and_completion.md). That
procedure verifies their digests again, compares their API/CLI contracts with
the checked-in golden contract surface, and refuses Phase-0 qualification from
a dirty worktree.
