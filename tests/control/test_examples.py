"""The example scripts run, and a driven run leaves the usual artifacts."""

from __future__ import annotations

import csv
import json

import pytest
from support import ROOT, launch, require_control

EXAMPLES = ROOT / "examples" / "python-control"


@pytest.fixture(scope="module", autouse=True)
def control():
    require_control()


@pytest.mark.parametrize(
    ("script", "arguments", "factor"),
    [
        ("level0_one_call.py", (), 1.2099),
        ("level1_continuation.py", (), 1.2065),
        ("level2_newton.py", (), 1.2099),
        ("level3_linear.py", ("ksp",), 1.2099),
        ("level3_linear.py", ("fgmres",), 1.2099),
        ("level3_linear.py", ("richardson",), 1.2099),
    ],
)
def test_example(tmp_path, monkeypatch, script, arguments, factor) -> None:
    monkeypatch.chdir(tmp_path)
    launch(EXAMPLES / script, *arguments, layout="2x1")
    (output,) = (tmp_path / ".local" / "control").iterdir()
    info = json.loads((output / "data" / "run_info.json").read_text())
    assert info["session"]["pieces"]["driver"] == "petsc_ssr.control"
    assert json.loads((output / "command.json").read_text())["command"][1].endswith(script)
    assert (output / "exports" / "final_solution.vtu").is_file()
    with (output / "data" / "continuation_curve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((output / "data" / "summary.json").read_text())
    found = [float(value) for name, value in rows[-1].items() if "lambda" in name or "factor" in name]
    assert any(value == pytest.approx(factor, abs=5e-4) for value in found), (rows[-1], summary)
    if script.startswith("level1"):
        assert set(info["session"]["pieces"]["replaced"]) == {"monitor", "step_control", "stopping"}
        assert info["session"]["stop_text"] == "the largest displacement exceeds 0.5"
        assert summary["stop_reason"] == "driver_stop"
