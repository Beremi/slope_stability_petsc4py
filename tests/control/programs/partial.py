"""A run whose linear solves are refused after three states: ``PROGRAM OUTPUT``."""

import json
import sys

from petsc_ssr import control


class Breaks(control.EngineKSP):
    broken = False

    def solve(self, system):
        if self.broken:
            return control.Record(reason=2, iterations=0, reported_norm=0.0, initial_norm=1.0)
        return super().solve(system)


krylov = Breaks()


def watch(path, attempt):
    krylov.broken = path.accepted >= 3


run = control.solve_case("2d-homogeneous-ssr", output=sys.argv[1], krylov=krylov, monitor=watch)
if control.is_root():
    print(json.dumps([run.reason.name, run.success, run.published, len(run.points), run.factor]))
