"""End runs before a commit: ``stopping.py DROPPED LIMITED``."""

import json
import sys

from petsc_ssr import control


class BeforeTheFifth(control.EngineStopping):
    def converged(self, path, attempt):
        return "before the fifth state" if len(path.points) == 4 else None


runs = {"dropped": (sys.argv[1], BeforeTheFifth()), "limited": (sys.argv[2], None)}
report = {}
for name, (directory, rule) in runs.items():
    with control.open_prepared(directory) as session:
        run = control.solve_case(session, stopping=rule)
        assert run.published
        report[name] = {
            "end": [run.reason.name, run.success, run.text],
            "points": [[point.factor, point.work, point.control] for point in run.points],
            "state": run.state.norm(),
        }
        rank = session.communicator.rank
if rank == 0:
    print(json.dumps(report), flush=True)
