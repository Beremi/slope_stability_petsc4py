"""Every replaceable piece is really used, and a failure ends all ranks."""

from __future__ import annotations

import json
import time

import pytest
from support import PROGRAMS, launch, prepare, require_control

from petsc_ssr.control.launch import run_script

CASE = "2d-homogeneous-ssr"


@pytest.fixture(scope="module", autouse=True)
def control():
    require_control()


def _result(run) -> dict:
    return json.loads((run.result_directory / "result.json").read_text())


def test_continuation_pieces(tmp_path) -> None:
    names = ("predictor", "step_control", "stopping", "newton", "monitor")
    others = ("unequal", "cancelled", "cancelled-newton", "cancelled-early")
    runs = {name: prepare(CASE, tmp_path / name, layout="2x1", steps=5) for name in names + others}
    output = launch("continuation_pieces.py", tmp_path, layout="2x1").stdout
    report = json.loads(output.splitlines()[-1])
    for name in names:
        pieces = _result(runs[name])["extensions"]["session"]["pieces"]
        assert list(pieces["replaced"]) == [name]
        assert len(pieces["replaced"][name]["source_sha256"]) == 64
    assert report["predictor"]["calls"] >= 3
    assert report["newton"]["calls"] >= 5
    assert report["monitor"]["calls"] == 5
    assert report["newton"]["factor"] == report["monitor"]["factor"] != report["predictor"]["factor"]
    assert report["stopping"]["text"] == "three points are enough"
    assert report["stopping"]["reason"] == "DRIVER"
    assert report["stopping"]["points"] == 3
    assert _result(runs["stopping"])["extensions"]["session"]["stop_text"] == "three points are enough"
    assert report["step_control"]["last_step"] == pytest.approx(7.0)
    assert "the step control returned different numbers" in report["unequal"]
    assert not runs["unequal"].result_directory.exists()
    for name in ("cancelled", "cancelled-newton"):
        assert report[name] == ["CANCELLED", False, True, 3]
        assert _result(runs[name])["terminal_status"]["status"] == "cancelled"
        assert not (tmp_path / f"{name}-artifacts").exists()  # a partial result is not converted
    assert report["cancelled-early"] == 16  # Status.CANCELLED


@pytest.mark.parametrize("kind", ["piece", "newton", "script", "collective"])
def test_failure_on_one_rank_ends_the_job(tmp_path, kind) -> None:
    run = prepare(CASE, tmp_path / "run", layout="4x1", steps=5)
    start = time.monotonic()
    failed = launch("failure.py", kind, run.directory, layout="4x1", fails=True, timeout=60)
    assert time.monotonic() - start < 50
    assert f"{'script' if kind == 'script' else 'piece'} broken on one rank" in failed.stderr
    assert not run.result_directory.exists()
    name = {"piece": "the stopping rule", "newton": "the line search"}.get(kind)
    if name:
        for rank in (0, 2, 3):
            assert f"rank {rank} was told: {name} failed on rank 1" in failed.stdout


NEWTON = ("engine", "convergence", "line_search", "regularization", "linear")
KRYLOV = (
    "engine", "ksp", "fgmres", "preconditioner", "fgmres_preconditioner", "deflation",
    "no_deflation", "compare", "compare_projected",
)


def _solve_all(root, case, names, **options):
    runs = {name: prepare(case, root / name, layout="2x1", **options) for name in names}
    output = launch("solver_pieces.py", root, *names, layout="2x1").stdout
    pieces = {
        name: _result(run)["extensions"]["session"]["pieces"]["replaced"] for name, run in runs.items()
    }
    return json.loads(output.splitlines()[-1]), pieces


#: A preconditioner that is a fixed linear operator: no FGMRES in the PMG cycle.
FIXED = {"pmg.smoother": "chebyshev", "pmg.coarse_solver": "preonly_lu"}


def test_other_types_of_the_petsc_ksp(tmp_path) -> None:
    """They keep the unpreconditioned norm and precondition from the right."""
    names = ("engine", "gmres", "lgmres", "bcgs")
    report, _ = _solve_all(tmp_path, CASE, names, steps=4, settings=FIXED)
    for name in names[1:]:
        assert report[name]["calls"]["ksp"] > 3
        assert report[name]["refusals"] == 0
        assert report[name]["factor"] == pytest.approx(report["engine"]["factor"], rel=1e-3)


@pytest.mark.parametrize("case", [CASE, "2d-sloan2013-seepage"])
def test_a_refused_solution_is_explained(tmp_path, case) -> None:
    prepare(case, tmp_path / "refused", layout="2x1", steps=0 if "seepage" in case else 4)
    completed = launch("solver_pieces.py", tmp_path, "refused", layout="2x1")
    report = json.loads(completed.stdout.splitlines()[-1])["refused"]
    assert completed.stderr.count("warning: the engine refused the solution") == 1
    if "seepage" in case:
        text = report["error"]
    else:
        assert report["end"][:4] == ["MINIMUM_STEP", False, False, 0]
        assert report["refusals"] == report["calls"]["refused"] > 1
        text = report["end"][4]
        assert f"refused {report['refusals']} solutions" in text
        assert "the run failed (MINIMUM_STEP); no artifacts were written" in completed.stderr
    assert "Refused for the system" in text
    assert "reported residual norm 0, true residual norm " in text
    assert "limit " in text and "must measure the unpreconditioned residual" in text


def test_newton_pieces(tmp_path) -> None:
    report, pieces = _solve_all(tmp_path, CASE, NEWTON, steps=4)
    for name in NEWTON[1:]:
        assert report[name]["calls"][name] > 3
        assert list(pieces[name]) == [name]
        assert report[name]["factor"] != report["engine"]["factor"]
        assert report[name]["factor"] == pytest.approx(report["engine"]["factor"], rel=1e-2)


@pytest.mark.parametrize("projector", ["GENERAL", "A_ORTHOGONAL"])
def test_linear_pieces(tmp_path, projector) -> None:
    # The general projector is the one of the case.
    settings = {} if projector == "GENERAL" else {"deflation.projector": "legacy_a_orthogonal"}
    # With the general projector the engine can refuse solutions found without it.
    names = [name for name in KRYLOV if projector != "GENERAL" or name != "no_deflation"]
    report, pieces = _solve_all(tmp_path, CASE, names, steps=4, settings=settings)
    assert report["engine"]["projector"] == projector
    for name in names[1:]:
        assert report[name]["factor"] == pytest.approx(report["engine"]["factor"], rel=1e-3)
        assert name == "fgmres_preconditioner" or report[name]["calls"][name.split("_projected")[0]] > 3
    assert report["fgmres_preconditioner"]["calls"]["preconditioner"] > 3
    assert set(pieces["ksp"]) == {"configure"}
    assert set(pieces["preconditioner"]) == {"preconditioner"}
    for name in ("compare", "compare_projected"):
        assert report[name]["difference"] < 1e-7


def test_a_failed_run_keeps_its_states_and_its_exit_code(tmp_path, capfd) -> None:
    out = tmp_path / "out"
    code = run_script(PROGRAMS / "partial.py", [str(out)], layout="2x1", binding="none")
    captured = capfd.readouterr()
    assert code == 5, captured.err
    reason, success, published, states, factor = json.loads(captured.out.splitlines()[-1])
    assert (reason, success, states) == ("RETRY_LIMIT", False, 3)
    assert "the run failed (RETRY_LIMIT)" in captured.err
    if not published:
        assert not (out / "data" / "run_info.json").exists()
        pytest.skip("this engine publishes nothing after a failure")
    assert "after 3 accepted states" in captured.err and "are partial" in captured.err
    info = json.loads((out / "data" / "run_info.json").read_text())
    assert info["partial"] is True
    assert info["lambda_last"] == factor
    assert info["run_info"]["step_count"] == 3
    assert (out / "exports" / "final_solution.vtu").is_file()


def test_linear_pieces_of_the_seepage(tmp_path) -> None:
    names = ("engine", "ksp", "fgmres", "preconditioner", "fgmres_preconditioner", "compare")
    report, _ = _solve_all(tmp_path, "2d-sloan2013-seepage", names)
    for name in names[1:]:
        assert report[name]["pressure"] == pytest.approx(report["engine"]["pressure"], rel=1e-6)
    assert report["compare"]["difference"] < 1e-7


def test_a_piece_is_given_once() -> None:
    from petsc_ssr.control import Newton
    from petsc_ssr.control.case import _nest

    with pytest.raises(TypeError, match="give line_search to the newton solver, not beside it"):
        _nest({"line_search": 1, "newton": Newton()}, "newton", Newton, ("line_search",))
