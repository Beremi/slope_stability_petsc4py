"""The parts that need no engine: constants, launcher, agreement on one rank."""

from __future__ import annotations

import math
import re
import subprocess
import sys

import pytest
from support import PROGRAMS, ROOT, require_control

from petsc_ssr import control
from petsc_ssr.control import continuation, records
from petsc_ssr.control.launch import run_script

HEADER = ROOT / "extern" / "slope_stability_petsc" / "include" / "slope" / "session.h"
#: Type in the header, prefix of its values, and the class here.
ENUMS = [
    ("Status", "ERROR_", records.Status), ("Field", "FIELD_", records.Field),
    ("Control", "CONTROL_", records.Control), ("Moves", "MOVES_", records.Moves),
    ("System", "SYSTEM_", records.System), ("Outcome", "OUTCOME_", records.Outcome),
    ("Stopping", "STOP_", records.Criterion), ("Verdict", "VERDICT_", records.Verdict),
    ("LineSearch", "LINE_", records.Line), ("Method", "", records.Method),
    ("Role", "ROLE_", records.Role), ("Guess", "GUESS_", records.Guess),
    ("StepController", "STEP_", records.Step), ("Reason", "END_", records.End),
    ("Side", "SIDE_", records.Side), ("Projector", "PROJECTOR_", records.Projector),
]


def _values(name: str, prefix: str) -> dict[str, int]:
    text = re.sub(r"/\*.*?\*/", "", HEADER.read_text(encoding="utf-8"), flags=re.DOTALL)
    end = text.index(f"}} SsSession{name};")
    body = text[text.rindex("typedef enum {", 0, end) : end]
    return {key: int(value) for key, value in re.findall(rf"SS_SESSION_{prefix}(\w+) = (\d+)", body)}


@pytest.mark.parametrize(("name", "prefix", "kind"), ENUMS, ids=[item[0] for item in ENUMS])
def test_constants_are_those_of_the_header(name, prefix, kind) -> None:
    here = {item.name: int(item) for item in kind}
    there = _values(name, prefix)
    assert here
    assert here.items() <= there.items() if kind is records.Status else here == there


def test_version_is_that_of_the_header() -> None:
    assert f"#define SS_SESSION_API_VERSION {records.API_VERSION}\n" in HEADER.read_text()


def test_package_loads_without_petsc() -> None:
    code = (
        "import sys; from petsc_ssr import control; control.Secant, control.solve_case, control.Predictor;"
        "bad = {'petsc4py', 'mpi4py', '_petsc_ssr_session'} & set(sys.modules); assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(ROOT / "src")})
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        control.nothing  # noqa: B018
    from importlib import import_module

    for module, names in control._EXPORTS.items():
        if module != "session":  # it loads MPI
            assert all(hasattr(import_module(f"petsc_ssr.control.{module}"), name) for name in names)


def test_minimum_and_maximum_ignore_nan_as_in_c() -> None:
    nan = math.nan
    assert continuation.fmin(nan, 2.0) == continuation.fmin(2.0, nan) == 2.0
    assert continuation.fmax(nan, 2.0) == continuation.fmax(2.0, 1.0) == 2.0
    assert math.isnan(continuation.fmin(nan, nan))


def test_launcher_refuses_a_missing_script(capsys) -> None:
    assert run_script("absent.py") == 2
    assert "There is no script absent.py" in capsys.readouterr().err


def test_launcher_returns_the_code_of_the_script(tmp_path) -> None:
    require_control()
    script = tmp_path / "script.py"
    script.write_text("import sys; sys.exit(int(sys.argv[1]))")
    assert run_script(script, ["3"], binding="none") == 3
    assert run_script(script, ["0"], binding="none") == 0


def test_another_interface_version_is_refused(tmp_path) -> None:
    require_control()
    script = tmp_path / "script.py"
    script.write_text(
        "from petsc_ssr.control import records\n"
        "records.API_VERSION = 7\n"
        "from petsc_ssr.control import open_case\n"
    )
    from support import launch

    assert PROGRAMS.is_dir()
    error = launch(script, fails=True).stderr
    assert "has interface version 6, this package needs 7. Run `make engine-python`" in error


def test_another_petsc4py_is_refused(tmp_path) -> None:
    require_control()
    (tmp_path / "petsc4py.py").write_text("")
    script = tmp_path / "script.py"
    script.write_text(
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import petsc4py\n"
        "from petsc_ssr.control import open_case\n"
    )
    from support import launch

    assert "petsc4py is already loaded from" in launch(script, fails=True).stderr
