"""Find and load what ``make engine-python`` built.

It lies next to the engine: ``<prefix>-python`` holds mpi4py, petsc4py and the binding
``_petsc_ssr_session``.  petsc4py must be the one of the engine's PETSc, so another
petsc4py in the process is an error.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from types import ModuleType

from ..engine.policies import EngineBackendError

#: Set by the launcher when it binds ranks and threads to cores.
BOUND_VARIABLE = "PETSC_SSR_CONTROL_BOUND"
#: File in which a session tells the launcher that a run failed.
FAILURES_VARIABLE = "PETSC_SSR_CONTROL_FAILURES"


class ControlUnavailableError(EngineBackendError):
    """The engine cannot be driven from this Python process."""


def python_directory(prefix: Path) -> Path:
    """Directory of the Python packages of an engine installation."""
    return prefix.with_name(prefix.name + "-python")


def load(engine_prefix: str | Path | None = None) -> ModuleType:
    """Load the binding, and MPI and PETSc with it.

    Raises:
        ControlUnavailableError: The packages are missing, or another petsc4py is loaded.
    """
    loaded = sys.modules.get("_petsc_ssr_session")
    if loaded is not None:
        return loaded
    # The engine's Python package is needed for this, and only for this.
    from ..engine.launch import EngineSourceWarning, find_engine

    with warnings.catch_warnings():
        # Rank 0 warns when it prepares the case.
        warnings.simplefilter("ignore", EngineSourceWarning)
        directory = python_directory(find_engine(engine_prefix).prefix)
    if not list(directory.glob("_petsc_ssr_session*")):
        raise ControlUnavailableError(
            f"The Python packages of the engine are missing ({directory}). "
            "Build them with `make engine-python`; see docs/python-control.md."
        )
    for name in ("petsc4py", "mpi4py"):
        module = sys.modules.get(name)
        if module is not None and not _inside(module, directory):
            raise ControlUnavailableError(
                f"{name} is already loaded from {module.__file__}. The engine needs the one in "
                f"{directory}: import petsc_ssr.control first, or start the script with "
                "`petsc-ssr control`."
            )
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    import mpi4py

    if "mpi4py.MPI" not in sys.modules:
        mpi4py.rc.thread_level = "funneled"
    import _petsc_ssr_session  # type: ignore[import-not-found]

    return _petsc_ssr_session


def threads() -> int:
    """OpenMP threads of this process, as set before its start."""
    return int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])


def _inside(module: ModuleType, directory: Path) -> bool:
    file = getattr(module, "__file__", None)
    return file is not None and Path(file).resolve().is_relative_to(directory.resolve())


def is_bound() -> bool:
    """Whether ``petsc-ssr control`` bound the ranks and threads to cores."""
    return os.environ.get(BOUND_VARIABLE) == "1"


def report_failure(reason: str) -> None:
    """Tell the launcher about a failed run, so that its exit code says so."""
    path = os.environ.get(FAILURES_VARIABLE)
    if path:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(reason + "\n")
