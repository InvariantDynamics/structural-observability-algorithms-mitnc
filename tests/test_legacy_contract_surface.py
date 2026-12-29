from __future__ import annotations

import hashlib
import json
import shutil
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from structural_observability.cli import main
from structural_observability.contract_surface import (
    API_CONTRACT_FILENAME,
    CLI_CONTRACT_FILENAME,
    build_legacy_contract_surface,
    compare_to_legacy_contract_surface,
    load_legacy_contract_surface,
    write_legacy_contract_surface,
)


PROJECT_ROOT = Path(__file__).parents[1]
BASELINE = PROJECT_ROOT / "tests" / "vectors" / "legacy-baseline-v0.1"
CONTRACT = PROJECT_ROOT / "tests" / "vectors" / "legacy-contract-surface-v0.1"


def _schema(name: str) -> dict[str, object]:
    root = files("structural_observability") / "schemas"
    return json.loads((root / name).read_text(encoding="utf-8"))


def _canonical_bytes(value: object, *, newline: bool = False) -> bytes:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return payload + (b"\n" if newline else b"")


def _errors(schema_name: str, payload: object) -> list[tuple[list[object], str]]:
    return [
        (list(error.path), error.message)
        for error in Draft202012Validator(_schema(schema_name)).iter_errors(payload)
    ]


def test_checked_in_contract_surface_is_deterministic_and_schema_valid() -> None:
    frozen = load_legacy_contract_surface(CONTRACT)
    current = build_legacy_contract_surface(BASELINE, project_root=PROJECT_ROOT)
    comparison = compare_to_legacy_contract_surface(
        CONTRACT,
        expected_baseline_dir=BASELINE,
        project_root=PROJECT_ROOT,
    )

    assert frozen == current
    assert comparison["passed"] is True
    assert comparison["total_differences"] == 0
    assert not _errors(
        "legacy_contract_surface_v0_1.schema.json",
        frozen.manifest,
    )
    assert not _errors(
        "legacy_api_contract_v0_1.schema.json",
        frozen.artifacts[API_CONTRACT_FILENAME],
    )
    assert not _errors(
        "legacy_cli_contract_v0_1.schema.json",
        frozen.artifacts[CLI_CONTRACT_FILENAME],
    )
    assert not _errors(
        "legacy_contract_surface_comparison_v0_1.schema.json",
        comparison,
    )


def test_contract_writer_is_no_overwrite_and_integrity_checked(
    tmp_path: Path,
) -> None:
    output = tmp_path / "contract"
    manifest_path = write_legacy_contract_surface(
        BASELINE,
        output,
        project_root=PROJECT_ROOT,
    )

    assert manifest_path == output / "manifest.json"
    assert load_legacy_contract_surface(output) == build_legacy_contract_surface(
        BASELINE,
        project_root=PROJECT_ROOT,
    )
    with pytest.raises(FileExistsError, match="contract surface output already exists"):
        write_legacy_contract_surface(
            BASELINE,
            output,
            project_root=PROJECT_ROOT,
        )

    (output / API_CONTRACT_FILENAME).write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contract artifact digest mismatch"):
        load_legacy_contract_surface(output)


def test_exact_comparator_reports_integrity_valid_api_signature_drift(
    tmp_path: Path,
) -> None:
    changed = tmp_path / "changed-contract"
    shutil.copytree(CONTRACT, changed)
    api_path = changed / API_CONTRACT_FILENAME
    api = json.loads(api_path.read_text(encoding="utf-8"))
    api["exports"]["run_soa"]["signature"] = "(changed: bool) -> None"
    api_bytes = _canonical_bytes(api, newline=True)
    api_path.write_bytes(api_bytes)

    manifest_path = changed / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][API_CONTRACT_FILENAME]["sha256"] = hashlib.sha256(
        api_bytes
    ).hexdigest()
    manifest["artifacts"][API_CONTRACT_FILENAME]["bytes"] = len(api_bytes)
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = hashlib.sha256(
        _canonical_bytes(manifest)
    ).hexdigest()
    manifest_path.write_bytes(_canonical_bytes(manifest, newline=True))

    comparison = compare_to_legacy_contract_surface(
        changed,
        expected_baseline_dir=BASELINE,
        project_root=PROJECT_ROOT,
    )

    assert comparison["passed"] is False
    assert comparison["total_differences"] > 0
    assert any(
        item["path"].endswith("/exports/run_soa/signature")
        for item in comparison["reported_differences"]
    )


def test_cli_freezes_and_compares_contract_surface(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "contract"

    assert (
        main(
            [
                "freeze-legacy-contract-surface-v0.1",
                "--baseline",
                str(BASELINE),
                "--out",
                str(output),
                "--project-root",
                str(PROJECT_ROOT),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "compare-legacy-contract-surface-v0.1",
                "--expected",
                str(output),
                "--baseline",
                str(BASELINE),
                "--project-root",
                str(PROJECT_ROOT),
                "--json",
            ]
        )
        == 0
    )
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["passed"] is True
    assert comparison["total_differences"] == 0
