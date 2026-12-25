"""Start a Python script on the ranks and threads of a layout, as the engine is started."""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path

from slope_stability.launch import (
    LaunchError,
    LaunchLayout,
    launch_environment,
    mpiexec_command,
    run_bounded_process,
)

from ..backends import exit_on_termination
from ..engine.launch import (
    EngineExit,
    EngineSourceWarning,
    find_engine,
    refuse_nested_mpi,
)
from ..engine.policies import EngineBackendError
from .environment import (
    BOUND_VARIABLE,
    FAILURES_VARIABLE,
    ControlUnavailableError,
    python_directory,
)

_LONGEST_SECONDS = 30 * 24 * 3600.0


def script_command(
    script: str | Path,
    arguments: Sequence[str] = (),
    *,
    layout: str = "1x1",
    binding: str = "core",
    mpiexec: str = "mpiexec",
    engine_prefix: str | Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Command and environment that run ``script`` on all ranks of ``layout``."""
    refuse_nested_mpi()
    engine = find_engine(engine_prefix)
    directory = python_directory(engine.prefix)
    if not list(directory.glob("_petsc_ssr_session*")):
        raise ControlUnavailableError(
            f"The Python packages of the engine are missing ({directory}). "
            "Build them with `make engine-python`; see docs/python-control.md."
        )
    plan = LaunchLayout.parse(layout)
    try:
        environment = launch_environment(
            os.environ, threads=plan.threads, runtime_library_path=engine.runtime_library_path,
            binding=binding,
        )
    except LaunchError as error:
        raise EngineBackendError(
            f"{error}. Give PETSc options to the session: open_case(..., petsc_options=...)."
        ) from error
    package = Path(__file__).resolve().parents[2]
    paths = [str(directory), str(package), environment.get("PYTHONPATH", "")]
    environment["PYTHONPATH"] = os.pathsep.join(item for item in paths if item)
    environment["OPENBLAS_NUM_THREADS"] = "1"
    if binding == "core":
        environment[BOUND_VARIABLE] = "1"
    if engine_prefix is not None:
        environment["PETSC_SSR_ENGINE_PREFIX"] = str(engine.prefix)
    command = mpiexec_command(
        (sys.executable, str(script), *arguments), plan, mpiexec=mpiexec, binding=binding
    )
    return command, environment


def run_script(script: str | Path, arguments: Sequence[str] = (), **options: str) -> int:
    """Run a script and return its exit code; 2 if it could not be started.

    When the script ends well although a run in it failed, the code is that of the engine's
    executable for a failed run.
    """
    try:
        if not Path(script).is_file():
            raise EngineBackendError(f"There is no script {script}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", EngineSourceWarning)  # said when the case opens
            command, environment = script_command(script, arguments, **options)
    except (EngineBackendError, ValueError) as error:
        print(f"petsc-ssr: error: {error}", file=sys.stderr)
        return 2
    try:
        # A stop goes to the ranks, not to mpiexec, which would kill them at once.
        with exit_on_termination(), tempfile.TemporaryDirectory(prefix="petsc-ssr-") as scratch:
            failures = Path(scratch) / "failures"
            environment[FAILURES_VARIABLE] = str(failures)
            code = run_bounded_process(
                command, environment=environment, timeout_seconds=_LONGEST_SECONDS,
                termination_grace_seconds=60.0, capture_output=False,
            ).exit_code
            return EngineExit.NUMERICAL_FAILURE if code == 0 and failures.exists() else code
    except KeyboardInterrupt:
        return 128 + signal.SIGINT
