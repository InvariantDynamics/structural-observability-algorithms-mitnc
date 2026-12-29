# Contributing to Structural Observability Algorithms

This repository is distributed under the **MIT + No Capture License (`MITNC-1.1`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). It is source-available, not OSI open source.

By submitting a pull request or patch you confirm you hold the rights to contribute under `MITNC-1.1`, add no secrets or private data, and are not acting for an Excluded Party as defined in Section 2 of `LICENSE`.

## Local Validation

```sh
uv run --locked --extra dev --python 3.12 python -m pytest -q
```

Or with the Makefile:

```sh
make test
```

## License

See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
