"""The rules that end a run, on a path given by a formula and on real runs."""

from __future__ import annotations

import json
from itertools import pairwise
from types import SimpleNamespace

import pytest
from support import launch, prepare, require_control

from petsc_ssr import control
from petsc_ssr.control.records import Record


class Vector:
    """A displacement of one component."""

    def __init__(self) -> None:
        self.value = 0.0

    def copy(self, target: Vector) -> None:
        target.value = self.value

    def axpy(self, scale: float, other: Vector) -> None:
        self.value += scale * other.value

    def destroy(self) -> None:
        pass


class Session:
    """The calls of a limit load; the solve at a work returns ``law(work)``."""

    def __init__(self, law) -> None:
        self.law, self.calls = law, []
        self.agreement = SimpleNamespace(call=lambda name, function, *arguments: function(*arguments))

    def create_state(self) -> Vector:
        return Vector()

    reference_load = create_state

    def describe_pieces(self, *arguments) -> None:
        pass

    garbage_cleanup = describe_pieces

    def attempt_begin(self, attempt) -> None:
        self.calls.append("begin")

    def solve_work(self, work, factor, guess, solution) -> Record:
        solution.value = work
        return Record(outcome=control.Outcome.CONVERGED, iterations=1, factor=self.law(work))

    def attempt_commit(self, state, point) -> None:
        self.calls.append("commit")

    def attempt_rollback(self) -> None:
        self.calls.append("rollback")

    def finish(self, reason, success, step, text) -> Record:
        self.finished = (control.End(reason), success)
        return Record(published=True)


def solve(law=lambda work: 1.0 - (1.0 - work / 10.0) ** 2, stopping=None, **settings):
    """Limit load with work steps of 1; the default law has its peak 1 at the work 10."""
    session = Session(law)
    info = Record(**{
        "method": control.Method.LIMIT_LOAD, "work_step_initial": 1.0, "work_step_minimum": 1.0e-12,
        "work_maximum": 20.0, "accepted_step_limit": 100, "retry_limit": 5,
        "factor_increment_stop": 0.0, "scaled_slope_tolerance": 0.0, **settings,
    })
    loop = control.LimitLoad(session, step_control=control.StepControl(), stopping=stopping)
    run = loop.solve(info, Vector())
    assert session.finished == (run.reason, run.success)
    assert run.state.value == run.work == run.points[-1].work
    return run, session


def test_a_limit_load_ends_at_its_peak() -> None:
    run, session = solve(relative_slope_tolerance=1.0e-9)
    assert (run.reason, run.success, run.work, run.factor) == (control.End.SCALED_SLOPE, True, 10.0, 1.0)
    assert session.calls == ["begin", "commit"] * 10 + ["begin", "rollback"]


@pytest.mark.parametrize(("tolerance", "work"), [(0.5, 8.0), (0.3, 9.0), (0.2, 10.0)])
def test_a_limit_load_ends_at_a_small_relative_slope(tolerance, work) -> None:
    run, session = solve(relative_slope_tolerance=tolerance)
    assert (run.reason, run.success, run.work) == (control.End.SCALED_SLOPE, True, work)
    assert session.calls == ["begin", "commit"] * int(work)
    before, last = run.points[-2:]
    slope = (last.factor - before.factor) / last.factor * last.work
    assert slope <= tolerance


def test_the_first_loaded_state_never_ends_the_run_by_its_slope() -> None:
    run, session = solve(lambda work: work - 2.0, relative_slope_tolerance=0.99, accepted_step_limit=2)
    assert run.reason == control.End.STEP_LIMIT  # the factor fell to -1, then rose to 0
    assert "rollback" not in session.calls


@pytest.mark.parametrize(
    ("settings", "reason", "work"),
    [
        # A small increment comes before a small slope, and both before the largest work.
        ({"relative_slope_tolerance": 0.5, "factor_increment_stop": 0.06}, "MINIMUM_STEP", 8.0),
        ({"relative_slope_tolerance": 0.5, "work_maximum": 8.0}, "SCALED_SLOPE", 8.0),
        ({"relative_slope_tolerance": 0.5, "work_maximum": 7.0}, "WORK_HORIZON", 7.0),
        ({"relative_slope_tolerance": 0.5, "accepted_step_limit": 8}, "SCALED_SLOPE", 8.0),
        # The peak comes before the small increment, which would accept the fallen factor.
        ({"relative_slope_tolerance": 1.0e-9, "factor_increment_stop": 1.0e-3}, "SCALED_SLOPE", 10.0),
        ({"factor_increment_stop": 1.0e-3}, "MINIMUM_STEP", 11.0),
        # Without the rule, and with an interface that does not know it.
        ({"relative_slope_tolerance": 0.0}, "WORK_HORIZON", 20.0),
        ({}, "WORK_HORIZON", 20.0),
    ],
)
def test_order_of_the_rules(settings, reason, work) -> None:
    run, _ = solve(**settings)
    assert (run.reason.name, run.success, run.work) == (reason, True, work)


@pytest.mark.parametrize("case", ["2d-homogeneous-ll", "2d-homogeneous-ssr", "v1-2d-homo-ssr-direct"])
def test_an_end_before_the_commit_publishes_the_last_accepted_state(tmp_path, case) -> None:
    """The run has the states of one that ends after the same state by its number of steps."""
    require_control()
    dropped = prepare(case, tmp_path / "dropped", layout="2x1", steps=6)
    limited = prepare(case, tmp_path / "limited", layout="2x1", steps=4)
    output = launch("stopping.py", dropped.directory, limited.directory, layout="2x1").stdout
    report = json.loads(output.splitlines()[-1])
    assert report["dropped"]["end"] == ["DRIVER", True, "before the fifth state"]
    assert report["limited"]["end"][:2] == ["STEP_LIMIT", True]
    assert report["dropped"]["points"] == report["limited"]["points"]
    assert len(report["dropped"]["points"]) == 4
    assert report["dropped"]["state"] == report["limited"]["state"]
    results = [json.loads((run.result_directory / "result.json").read_text()) for run in (dropped, limited)]
    assert results[0]["terminal_status"]["status"] == results[1]["terminal_status"]["status"]


def test_the_relative_slope_ends_a_real_limit_load(tmp_path) -> None:
    require_control()
    run = prepare("2d-homogeneous-ll", tmp_path / "run", layout="2x1")
    output = launch("stopping.py", run.directory, "--relative-slope", 0.3, layout="2x1").stdout
    report = json.loads(output.splitlines()[-1])["dropped"]
    assert report["end"][:2] == ["SCALED_SLOPE", True]
    points = report["points"]
    slopes = [
        (new[0] - old[0]) / (new[1] - old[1]) * new[1] / new[0]
        for old, new in pairwise(points)
    ]
    assert slopes[-1] <= 0.3 < min(slopes[:-1])
