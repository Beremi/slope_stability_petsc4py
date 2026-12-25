"""A session of the engine: vectors, solves and the record of one run.

:func:`open_case` compiles and resolves a benchmark case and opens it on all ranks of the
MPI job.  The methods of :class:`Session` are those of the C interface; the comments in
``slope/session.h`` of the engine are their reference.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import environment
from .agreement import Agreement, install_hook, is_agreed
from .records import End, Record, SessionError

if TYPE_CHECKING:
    from typing_extensions import Self

_native = environment.load()

from mpi4py import MPI
from petsc4py import PETSc

rule_stopping = _native.rule_stopping
rule_line_search = _native.rule_line_search
rule_regularization = _native.rule_regularization
rule_linear_tolerance = _native.rule_linear_tolerance


class Session(_native.Session):  # type: ignore[misc, name-defined]
    """One open run.  Use it as a context manager, or call :meth:`close`.

    Attributes:
        communicator: Ranks of the job.
        agreement: Calls pieces so that all ranks learn about a failure.
        has_seepage: Whether the pressure is still to be solved and accepted.
        has_mechanics: Whether the problem has a displacement.
        output: Directory for the converted result, or None.
        summary: What :meth:`finish` left, or None.
        refusals: Linear solves of own Krylov methods whose solution the engine refused.
    """

    def __init__(
        self,
        problem: str | Path,
        resolved_run: str | Path,
        result: str | Path,
        *,
        communicator: Any = None,
        seepage: bool = False,
        mechanics: bool = True,
        directory: str | Path | None = None,
        output: str | Path | None = None,
        **options: Any,
    ) -> None:
        self.communicator = MPI.COMM_WORLD if communicator is None else communicator
        self.has_seepage, self.has_mechanics = seepage, mechanics
        self.directory = None if directory is None else Path(directory)
        self.output = None if output is None else Path(output)
        self.summary: Record | None = None
        self.refusals = 0
        self._first_refusal = ""
        self._pieces: dict[str, Any] = {}
        super().__init__(
            self.communicator, str(problem), str(resolved_run), str(result),
            defer_seepage=seepage, **options,
        )
        self.agreement = Agreement(self.communicator)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: object, error: BaseException | None, trace: object) -> None:
        if error is None or not is_agreed(error):
            # The others may still be in a loop, or fail as well.
            self.agreement.settle("the script", error)
        self.close()

    def close(self) -> None:
        """Release everything.  An open attempt is rolled back."""
        if self.is_open:
            super().close()
            self.agreement.free()

    def describe_pieces(self, replaced: Mapping[str, Any], loop: str) -> None:
        """Write into the result which parts were not those of the engine.

        A piece can have pieces itself, in a dictionary ``replaced``.
        """
        self._pieces.setdefault("driver", "petsc_ssr.control")
        loops = self._pieces.setdefault("loops", [])
        pieces = self._pieces.setdefault("replaced", {})
        if loop not in loops:
            loops.append(loop)

        def add(items: Mapping[str, Any]) -> None:
            for name, piece in items.items():
                if piece is None:
                    continue
                kind = type(piece)
                if kind.__module__.startswith(__package__ or "petsc_ssr.control"):
                    if kind.__name__ not in loops:
                        loops.append(kind.__name__)
                else:
                    pieces[name] = _describe(piece)
                add(getattr(piece, "replaced", {}))

        add(replaced)
        self.set_pieces(json.dumps(self._pieces))

    def note_refusal(self, text: str) -> None:
        """Count a refused linear solve; rank 0 prints the first one."""
        self.refusals += 1
        if self.refusals == 1:
            self._first_refusal = text
            self._say(f"warning: the engine refused the solution of a linear solve: {text}. "
                      "Further ones are only counted.")

    def describe_refusals(self) -> str | None:
        """The number of refused linear solves and the first one, or None without any."""
        if not self.refusals:
            return None
        return (f"the engine refused {self.refusals} solutions of the Krylov method; "
                f"the first: {self._first_refusal}")

    def _say(self, text: str) -> None:
        if self.communicator.rank == 0:
            print(f"petsc-ssr control: {text}", file=sys.stderr, flush=True)

    def finish(self, reason: int, success: bool, next_step: float = float("nan"),
               text: str | None = None) -> Record:
        """End the run, publish it and write this repository's artifacts to ``output``.

        A failed run is published by the engine if its step could not be reduced further
        after an accepted state.  Its artifacts then hold the states before the failure and
        are marked as partial.  A cancelled run is published, but not converted.
        """
        self.summary = super().finish(int(reason), success, next_step, text)
        cancelled = reason == End.CANCELLED
        written = (
            self.summary.published and not cancelled
            and self.output is not None and self.directory is not None
        )
        if written:
            self.agreement.call("the conversion of the result", self._convert)
        if not success and not cancelled:
            kept = (
                f" after {self.summary.accepted_states} accepted states; the artifacts in "
                f"{self.output} hold them and are partial" if written else "; no artifacts were written"
            )
            self._say(f"the run failed ({End(reason).name}){kept}" + (f". {text}" if text else ""))
            if self.communicator.rank == 0:
                environment.report_failure(End(reason).name)
        return self.summary

    def _convert(self) -> None:
        from . import prepare

        if self.communicator.rank == 0:
            prepare.call("convert", directory=str(self.directory), output=str(self.output))


def open_case(
    case: str | Path,
    *,
    output: str | Path,
    settings: Mapping[str, float | int | str] | None = None,
    petsc_options: str | None = None,
    engine_prefix: str | Path | None = None,
) -> Session:
    """Prepare a case for the ranks and threads of this job and open it.

    Args:
        case: Path of a ``case.toml``, or the name of a benchmark case such as
            ``2d-homogeneous-ssr``.
        output: Directory of the artifacts; an earlier run in it is replaced.  The engine's
            own files go to ``output/engine``.
        settings: Engine settings by path, such as ``{"linear.relative_tolerance": 1e-3}``.
        petsc_options: PETSc options of the session only.
        engine_prefix: Engine to use instead of the one of ``make engine-python``.
    """
    from . import prepare

    communicator = MPI.COMM_WORLD
    install_hook()
    layout = f"{communicator.size}x{environment.threads()}"
    bound = environment.is_bound()

    def make() -> dict[str, Any] | None:
        if communicator.rank != 0:
            return None
        return prepare.call(
            "open", case=str(prepare.find_case(case)), output=str(Path(output).resolve()),
            layout=layout, binding="core" if bound else "none", settings=dict(settings or {}),
            command=[sys.executable, *sys.argv],
            engine_prefix=None if engine_prefix is None else str(engine_prefix),
        )

    gate = Agreement(communicator)
    try:
        paths = communicator.bcast(gate.call("the preparation of the case", make))
    finally:
        gate.free()
    return _open(paths, Path(output).resolve(), petsc_options)


def is_root() -> bool:
    """Whether this is rank 0, for output."""
    return MPI.COMM_WORLD.rank == 0


def open_prepared(directory: str | Path, *, output: str | Path | None = None,
                  petsc_options: str | None = None) -> Session:
    """Open a run that :func:`petsc_ssr.engine.prepare_run` prepared for this layout."""
    directory = Path(directory).resolve()
    install_hook()
    record = json.loads((directory / "input" / "run.json").read_text(encoding="utf-8"))
    problem = directory / record["package"]
    physics = json.loads((problem / "problem.json").read_text(encoding="utf-8"))["physics"]
    paths = {
        "directory": str(directory),
        "problem": str(problem),
        "resolved_run": str(directory / record["resolved_run"]),
        "result": str(directory / record["result"]),
        "live": str((directory / record["journal"]).parent),
        "seepage": physics["seepage"],
        "mechanics": physics["mechanics"],
    }
    return _open(paths, None if output is None else Path(output).resolve(), petsc_options)


def _open(paths: Mapping[str, Any], output: Path | None, petsc_options: str | None) -> Session:
    return Session(
        paths["problem"], paths["resolved_run"], paths["result"],
        seepage=paths["seepage"], mechanics=paths["mechanics"], directory=paths["directory"],
        output=output, run_directory=paths["live"], petsc_options=petsc_options,
    )


def _describe(piece: Any) -> dict[str, str]:
    kind = piece if inspect.isroutine(piece) or inspect.isclass(piece) else type(piece)
    text = {"name": kind.__qualname__, "module": kind.__module__}
    try:
        source = inspect.getsource(kind)
    except (OSError, TypeError):
        return text
    return {**text, "source_sha256": hashlib.sha256(source.encode()).hexdigest()}


__all__ = ["PETSc", "Session", "SessionError", "is_root", "open_case", "open_prepared"]
