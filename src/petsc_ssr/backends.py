"""Choice of the solver backend, and stopping what a backend started.

``engine`` is the standalone C/PETSc program in ``extern/slope_stability_petsc``.
It starts its own MPI job.  ``legacy`` is the Cython extension of this
repository, which runs inside ``mpiexec -n N python``.

This module imports neither of them.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ENGINE = "engine"
LEGACY = "legacy"
BACKENDS = (ENGINE, LEGACY)
#: The backend of ``petsc-ssr run``, ``petsc-ssr suite`` and the notebooks unless one is named.
DEFAULT_BACKEND = ENGINE

#: A stopped engine gets 60 s to write its result; the process around it a little more.
_CHILD_GRACE_SECONDS = 75.0


def resolve_backend(name: str | None) -> str:
    """Return the named backend, or the default one for None."""
    if name is None:
        return DEFAULT_BACKEND
    if name not in BACKENDS:
        raise ValueError(f"Unknown backend {name!r}; choose from {', '.join(BACKENDS)}")
    return name


@contextmanager
def exit_on_termination() -> Iterator[None]:
    """Turn the first SIGTERM, SIGHUP or Ctrl-C into an exception in the main thread.

    Python's default for SIGTERM ends the process at once, and the MPI job that it
    started goes on alone.  An exception lets the ``finally`` blocks stop that job.
    Further signals are ignored meanwhile, so they cannot interrupt the stopping.
    SIGKILL cannot be handled: it still leaves the job running.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    handled = [
        number
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
        # `nohup` ignores SIGHUP on purpose.
        if signal.getsignal(number) != signal.SIG_IGN
    ]
    previous = {number: signal.getsignal(number) for number in handled}

    def stop(number: int, _frame: Any) -> None:
        for other in handled:
            signal.signal(other, signal.SIG_IGN)
        print("petsc-ssr: stopping the run", file=sys.stderr, flush=True)
        if number == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + number)

    try:
        for number in handled:
            signal.signal(number, stop)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def stop_child(process: subprocess.Popen[Any]) -> None:
    """Ask a child to stop its own MPI job, and kill it only if it does not."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=_CHILD_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_child(
    command: Sequence[str], *, cwd: Path, environment: Mapping[str, str], stdout: Any
) -> int:
    """Run ``petsc-ssr run`` as a child that is stopped whenever this process is."""
    with exit_on_termination():
        process = subprocess.Popen(
            list(command), cwd=cwd, env=dict(environment), stdout=stdout, stderr=subprocess.STDOUT
        )
        try:
            return process.wait()
        finally:
            stop_child(process)


def engine_run_command(
    case_toml: str | Path,
    output_dir: str | Path,
    *,
    layout: str,
    engine_prefix: str | Path | None = None,
    mpiexec: str | None = None,
    program: Sequence[str] = ("petsc-ssr",),
) -> list[str]:
    """Return the ``petsc-ssr run`` command of one engine run.

    It must not be wrapped in ``mpiexec``.
    """
    command = [*program, "run", str(case_toml), "--backend", ENGINE, "--layout", layout]
    command += ["--output", str(output_dir)]
    if engine_prefix is not None:
        command += ["--engine-prefix", str(engine_prefix)]
    if mpiexec is not None and mpiexec != "mpiexec":
        command += ["--mpiexec", mpiexec]
    return command


__all__ = [
    "BACKENDS",
    "DEFAULT_BACKEND",
    "ENGINE",
    "LEGACY",
    "engine_run_command",
    "exit_on_termination",
    "resolve_backend",
    "run_child",
    "stop_child",
]
