"""Solve prepared runs one after the other in one process: ``solve.py LEVEL DIRECTORY...``."""

import sys

from petsc_ssr import control


def pieces(level):
    """Pieces that repeat the engine's decisions at a level of the control."""
    if level == "1":
        return {}
    if level == "2":
        return {"newton": control.Newton()}
    if level == "3":
        return {"linear": control.LinearSolver()}
    raise SystemExit(f"unknown level {level}")


for directory in sys.argv[2:]:
    with control.open_prepared(directory) as session:
        run = control.solve_case(session, **pieces(sys.argv[1]))
        assert run.published
