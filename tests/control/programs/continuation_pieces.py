"""One replaced piece of the continuation per run, all in one process: ``PROGRAM ROOT``."""

import json
import sys
from pathlib import Path

from petsc_ssr import control
from petsc_ssr.control.agreement import DifferentValuesError

root = Path(sys.argv[1])
calls = {}


def count(name):
    calls[name] = calls.get(name, 0) + 1


class Predictor(control.Predictor):
    guess = control.Guess.SECANT

    def predict(self, path, attempt):
        count("predictor")
        path.current.copy(attempt.guess)
        return path.factor + 0.001


class Steps(control.StepControl):
    def accepted(self, path, attempt):
        count("step_control")
        return 7.0


class Stopping(control.Stopping):
    def accepted(self, path, attempt):
        count("stopping")
        return "three points are enough" if len(path.points) >= 3 else None


class Newton(control.EngineNewton):
    def solve_fixed(self, *arguments):
        count("newton")
        return super().solve_fixed(*arguments)

    def solve_work(self, *arguments):
        count("newton")
        return super().solve_work(*arguments)


def monitor(path, attempt):
    count("monitor")
    assert attempt.solution is path.current
    assert path.points[-1].factor == path.factor


pieces = {
    "predictor": Predictor(), "step_control": Steps(), "stopping": Stopping(),
    "newton": Newton(), "monitor": monitor,
}
report = {}
for name, piece in pieces.items():
    with control.open_prepared(root / name) as session:
        run = control.solve_case(session, **{name: piece})
        report[name] = {
            "calls": calls[name], "factor": run.factor, "reason": run.reason.name,
            "text": run.text, "points": len(run.points),
            "last_step": run.points[-1].work - run.points[-2].work,
        }
        rank = session.communicator.rank


class Unequal(control.StepControl):
    def accepted(self, path, attempt):
        return 5.0 + rank


with control.open_prepared(root / "unequal") as session:
    try:
        control.solve_case(session, step_control=Unequal())
    except DifferentValuesError as error:
        report["unequal"] = str(error)
if rank == 0:
    print(json.dumps(report))
