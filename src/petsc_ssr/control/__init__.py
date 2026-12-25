"""Drive the C engine from Python and replace its loops piece by piece.

The simplest script solves a case as the engine does::

    from petsc_ssr import control

    run = control.solve_case("2d-homogeneous-ssr", output="out/reference")

Every keyword replaces one piece, for example ``step_control=MySteps()``; the rest stays.
Start scripts with ``petsc-ssr control -n 4 -t 2 script.py``.  See docs/python-control.md.

The pieces need neither PETSc nor MPI to be written.  Opening a case does, and needs
``make engine-python``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "continuation": (
        "Attempt", "Continuation", "CurrentState", "DirectSSR", "EngineNewton", "EngineSteps",
        "EngineStopping", "Finish", "IndirectSSR", "LimitLoad", "Path", "Predictor", "Run",
        "Secant", "StepControl", "Stopping", "solve_continuation",
    ),
    "case": ("solve_case", "solve_seepage"),
    "newton": ("Convergence", "Iteration", "LineSearch", "Newton", "Regularization"),
    "linear": (
        "Deflation", "EngineKSP", "EngineLinear", "FGMRES", "LinearSolver", "LinearSystem",
        "NoDeflation", "PetscKSP", "Preconditioner",
    ),
    "session": ("Session", "is_root", "open_case", "open_prepared"),
    "agreement": ("DifferentValuesError", "PeerError"),
    "environment": ("ControlUnavailableError",),
    "prepare": ("PreparationError",),
    "records": (
        "Control", "Criterion", "End", "Field", "Guess", "Line", "Method", "Moves", "Outcome",
        "Projector", "Record", "Role", "SessionError", "Side", "Status", "Step", "System", "Verdict",
    ),
}
_MODULES = {name: module for module, names in _EXPORTS.items() for name in names}


def __getattr__(name: str) -> Any:
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{module}"), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_MODULES])
