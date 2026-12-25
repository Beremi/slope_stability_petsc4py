"""Solve a whole case with one call, with any piece replaced."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .continuation import EngineNewton, Run, solve_continuation
from .records import End, Field, Outcome


def solve_case(
    case: str | Path | Any,
    *,
    output: str | Path | None = None,
    settings: Mapping[str, float | int | str] | None = None,
    **pieces: Any,
) -> Run:
    """Solve a case; without pieces the result has the bits of ``petsc-ssr run``.

    ``case`` and ``output`` are those of :func:`petsc_ssr.control.open_case`.  ``case`` can also
    be an open session, which stays open.  The pieces are

    - ``predictor``, ``step_control``, ``stopping``, ``monitor`` and ``newton`` of the
      continuation, see :class:`petsc_ssr.control.Continuation`.
    """
    from .session import Session, open_case

    if isinstance(case, Session):
        return _solve(case, pieces)
    if output is None:
        raise TypeError("solve_case needs an output directory")
    with open_case(case, output=output, settings=settings) as session:
        return _solve(session, pieces)


def _solve(session: Any, pieces: dict[str, Any]) -> Run:
    pressure = None
    if session.has_seepage:
        pressure = solve_seepage(session, newton=pieces.get("newton"))
    if session.has_mechanics:
        return solve_continuation(session, **pieces)
    summary = session.finish(End.DRIVER, True)
    nan = float("nan")
    return Run(nan, nan, End.DRIVER, True, None, (), summary.published, pressure)


def solve_seepage(session: Any, *, newton: Any = None) -> Any:
    """Solve the seepage, accept it and return the pressure.

    ``newton`` needs a method ``solve_seepage(session, pressure)`` as in
    :class:`petsc_ssr.control.EngineNewton`; without it the engine's solver is used.

    Raises:
        RuntimeError: No start of the solve converged.
    """
    pressure = session.create_state(Field.SEEPAGE)
    solver = newton if hasattr(newton, "solve_seepage") else EngineNewton()
    session.describe_pieces({"newton": newton if solver is newton else None}, "Seepage")
    solve = session.agreement.call("the seepage solver", solver.solve_seepage, session, pressure)
    if solve.outcome not in (Outcome.CONVERGED, Outcome.RELAXED):
        error = RuntimeError(f"the seepage did not converge: {Outcome(solve.outcome).name.lower()}")
        error._petsc_ssr_agreed = True  # type: ignore[attr-defined]
        raise error
    session.seepage_accept(pressure)
    return pressure
