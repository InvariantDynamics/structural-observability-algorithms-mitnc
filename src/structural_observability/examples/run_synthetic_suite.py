from __future__ import annotations

import json

from structural_observability.suite import run_suite
from structural_observability.reporting import suite_report


def main() -> None:
    suite = run_suite(n_trials=1, base_seed=202, n_services=24)
    print(json.dumps(suite_report(suite), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
