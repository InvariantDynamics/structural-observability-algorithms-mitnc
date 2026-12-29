# SOA v1.0 M0 Contract Lock and Completion Receipt

Status: active M0.4 implementation and promotion gate

Contract surface: `soa-legacy-contract-surface-c28549f-v0.1`

Completion receipt: `soa-v1-m0-completion-receipt.v0.1`

## Purpose

M0.4 makes the remaining Phase-0 evidence independently executable. The B0
harness already captures the package API and selected CLI behavior inside each
machine-specific receipt. This slice also freezes those surfaces under
`tests/vectors/legacy-contract-surface-v0.1/` so ordinary compatibility checks
do not require a performance run.

The completion receipt then binds and revalidates, without rewriting or
reinterpreting:

- the immutable v0.x output baseline and exact comparison;
- the API/CLI contract bundle and exact comparison;
- the current Git revision, Git tree, runtime-source digest, and worktree state;
- `pyproject.toml` and `uv.lock` digests;
- two independently identified B0 receipts and their raw-sample digests;
- a recomputed comparison of those B0 receipts;
- the retained B0 comparison artifact; and
- the `EUC-001` through `EUC-006` assumption inventory.

This is an engineering compatibility gate. It is not scientific validation,
production qualification, a geometry claim, deployment approval, or action
authority.

## Frozen contract bundle

The checked-in directory contains:

| Artifact | Frozen surface |
|---|---|
| `api-signatures.json` | Every public `structural_observability.__all__` export, its kind, module, and inspectable signature |
| `cli-golden.json` | Selected success and failure commands, arguments, exit codes, output digests, byte counts, and semantic summaries |
| `manifest.json` | Baseline binding, schema and artifact digests, byte counts, limitations, and manifest self-digest |

The CLI cases cover the deterministic suite, paired generalization,
independent-provenance pilot, exact legacy comparison, and two invalid-input
failures. The snapshot is deliberately exact. Portable numerical tolerances do
not apply to API names, signatures, CLI arguments, exit codes, JSON structure,
or output bytes.

Compare current behavior with the frozen bundle:

```bash
structural-observability compare-legacy-contract-surface-v0.1 \
  --expected tests/vectors/legacy-contract-surface-v0.1 \
  --baseline tests/vectors/legacy-baseline-v0.1 \
  --project-root . \
  --json
```

The freeze command refuses to overwrite any existing destination. It exists to
create a new reviewed version, not to refresh the checked-in bundle after a
failure:

```bash
structural-observability freeze-legacy-contract-surface-v0.1 \
  --baseline tests/vectors/legacy-baseline-v0.1 \
  --out artifacts/legacy-contract-surface-candidate \
  --project-root .
```

A changed API or CLI requires explicit compatibility review and a new
versioned bundle. Do not regenerate v0.1 to accept drift.

## Emit the completion receipt

Raw B0 measurements and completion receipts remain under the ignored
`artifacts/` directory. Emit a candidate with:

```bash
structural-observability emit-m0-completion-receipt-v0.1 \
  --baseline tests/vectors/legacy-baseline-v0.1 \
  --contract tests/vectors/legacy-contract-surface-v0.1 \
  --left-b0 artifacts/b0-qualified-a \
  --right-b0 artifacts/b0-qualified-b \
  --b0-comparison artifacts/b0-qualified-reproducibility.json \
  --project-root . \
  --out artifacts/m0-completion-receipt.v0.1.json \
  --require-qualified \
  --json
```

The destination must not exist. Receipt loading verifies the receipt
self-digest. B0 receipt loading independently verifies each receipt digest and
its raw-sample digest, byte count, and record count. The provided B0 comparison
must exactly equal a fresh comparison of the two bound receipts.

## Qualification states

| State | Meaning |
|---|---|
| `qualified_m0_complete` | Every evidence gate passes and the current worktree is clean |
| `candidate_dirty_worktree` | Every retained evidence gate passes, but local changes prevent qualification |
| `not_qualified_evidence_failure` | At least one baseline, contract, B0, lock, runtime, or inventory gate fails |

The default CLI accepts a candidate only when all non-cleanliness evidence
passes. `--require-qualified` returns failure unless the receipt is
`qualified_m0_complete`. Failure records are retained; the tool does not repair,
replace, omit, or regenerate evidence to make M0 pass.

## Phase boundary

M0 is closed only by a `qualified_m0_complete` receipt emitted from clean,
frozen source after the implementation is committed. Until then, the receipt
is a candidate. M1 may define the normative geometry-realization supplement,
ADRs, `ObserverFrameSpec`, `GeometrySpec`, `SOAPlan`, and receipt schemas only
after this gate succeeds. Backend extraction and intrinsic geometry remain out
of scope until those M1 contracts are reviewed.
