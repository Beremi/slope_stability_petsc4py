"""Fail on rank 1 only: ``failure.py KIND DIRECTORY``."""

import sys

from petsc_ssr import control

kind = sys.argv[1]
with control.open_prepared(sys.argv[2]) as session:
    rank = session.communicator.rank

    class Stopping(control.EngineStopping):
        def accepted(self, path, attempt):
            if len(path.points) == 3 and rank == 1:
                raise ValueError("piece broken on one rank")
            if kind == "collective" and len(path.points) == 3:
                path.current.norm()
            return super().accepted(path, attempt)

    if kind == "script" and rank == 1:
        raise ValueError("script broken on one rank")
    try:
        control.solve_case(session, stopping=Stopping())
    except control.PeerError as error:
        print(f"rank {rank} was told: {error}", flush=True)
        raise
