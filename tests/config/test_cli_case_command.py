from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from petsc_ssr.cli import main as cli_main
from petsc_ssr.cli.commands.case import case_override, explain_case_payload, validate_all_cases_payload, validate_case_payload


ROOT = Path(__file__).resolve().parents[2]
CASE_ROOT = ROOT / "benchmarks" / "cases"


def test_case_command_payloads_are_importable_without_cli_main_dispatch() -> None:
    case_toml = CASE_ROOT / "3d-heterogeneous-ssr-p4" / "case.toml"

    validation = validate_case_payload(case_toml)
    explanation = explain_case_payload(case_toml)

    assert validation["case"] == "3d-heterogeneous-ssr-p4"
    assert validation["mesh_profile"] == "default"
    assert validation["linear_profile"] == "pmg-deflated-baseline"
    assert validation["resolved_pmg"]["p2_policy"] == "cap"
    assert explanation["mesh_profile"] == "default"
    assert explanation["linear"]["profile"] == "pmg-deflated-baseline"
    assert explanation["continuation"]["profile"] == "indirect-classic"


def test_validate_all_cases_payload_reports_committed_case_set() -> None:
    payload = validate_all_cases_payload(CASE_ROOT)

    assert payload["count"] == 21
    assert payload["valid"] == 21
    assert payload["errors"] == 0
    cases = {entry["case"]: entry for entry in payload["cases"]}
    assert cases["3d-heterogeneous-ssr-p4"]["linear_profile"] == "pmg-deflated-baseline"
    assert cases["3d-heterogeneous-ssr-p4-legacy-rollers"]["linear_profile"] == "pmg-deflated-baseline"
    assert cases["3d-heterogeneous-seepage-ssr-comsol"]["mesh_profile"] == "glued_bottom"
    assert cases["3d-homogeneous-seepage-ssr-concave"]["mesh_profile"] == "glued_bottom"
    assert cases["3d-homogeneous-ssr-p2"]["mesh_profile"] == "glued_bottom"
    assert cases["3d-homogeneous-ssr-p2-legacy-rollers"]["mesh_profile"] == "legacy_rollers"
    assert cases["3d-homogeneous-ssr-p4"]["element"] == "P4"
    assert cases["3d-homogeneous-ssr-p4"]["mesh_profile"] == "glued_bottom"
    assert cases["3d-homogeneous-ssr-p4"]["newton_profile"] == "indirect-regularized-dlambda-stop"
    assert cases["3d-siopt-ll"]["mesh_profile"] == "glued_bottom"
    assert cases["3d-siopt-ssr"]["mesh_profile"] == "glued_bottom"
    assert cases["2d-sloan2013-seepage"]["seepage_profile"] == "sloan2013-steady"


def test_case_validate_all_cli_prints_summary(capsys) -> None:
    status = cli_main.main(["case", "validate", "--all"])

    assert status == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] == 21
    assert payload["errors"] == 0


def test_case_command_override_keeps_case_toml_mathematical(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("petsc_ssr.cli.commands.case.ENGINE_ROOT", tmp_path)
    source = CASE_ROOT / "3d-heterogeneous-ssr-p4" / "case.toml"

    override = case_override(source, profile="pmg-deflated-baseline", output_preset="performance")
    raw = tomllib.loads(override.read_text(encoding="utf-8"))

    assert override.is_relative_to(tmp_path / ".local" / "tmp" / "case_overrides")
    assert raw["linear"] == {"profile": "pmg-deflated-baseline"}
    assert raw["output"] == {"preset": "performance"}
    assert "execution" not in raw


@pytest.mark.parametrize("command", ["validate", "explain", "dry-run"])
def test_an_error_in_a_case_file_is_a_message_without_traceback(command: str, tmp_path: Path, capsys) -> None:
    if command == "dry-run":
        pytest.importorskip("mpi4py", reason="the legacy backend needs mpi4py")
    text = (CASE_ROOT / "2d-homogeneous-ll" / "case.toml").read_text(encoding="utf-8")
    path = tmp_path / "case.toml"
    path.write_text(text.replace('\nprofile = "limit-load-tight-it100"\n', "\n"), encoding="utf-8")
    output = ["--output", str(tmp_path / "out")] if command == "dry-run" else []

    assert cli_main.main(["case", command, str(path), *output]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("petsc-ssr: error: A limit-load case must name [newton].profile.")
    assert captured.err.count("\n") == 1
