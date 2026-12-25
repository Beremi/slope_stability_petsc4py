"""Find the installed engine, then compile, resolve and run translated cases.

The engine is a standalone MPI program.  This module starts it with ``mpiexec``
from an ordinary Python process and never initializes MPI itself::

    engine = find_engine()
    run = prepare_run(translate_case(path), engine=engine, layout="2x2", directory=target)
    outcome = run.start(on_event=print)
    sys.exit(outcome.exit_code)
"""

from __future__ import annotations

import enum
import json
import os
import subprocess
import threading
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from slope_stability.catalog import import_asset_mesh
from slope_stability.compile import compile_problem
from slope_stability.launch import (
    LaunchError,
    LaunchLayout,
    engine_run_options,
    launch_environment,
    local_resource_row,
    mpiexec_command,
    reject_petsc_options,
    run_bounded_process,
)
from slope_stability.resolution import (
    BuildCapabilities,
    case_resolution_overrides,
    load_build_capabilities,
    load_compiled_problem,
    resolve_run,
    write_resolved_run,
)
from slope_stability.run import verify_run_result

from ..assets.registry import repository_root
from .documents import EngineInput
from .policies import Difference, EngineBackendError

PREFIX_VARIABLE = "PETSC_SSR_ENGINE_PREFIX"
DEFAULT_PRESET = "release-hybrid-i32"
#: Record of a prepared run, written to ``input/run.json`` of the run directory.
RUN_RECORD_KIND = "petsc_ssr_engine_run"
_SUBMODULE = Path("extern") / "slope_stability_petsc"
# Variables that Open MPI, MPICH-like launchers and PMIx set in every MPI process.
_MPI_VARIABLES = (
    "OMPI_COMM_WORLD_SIZE",
    "PMIX_RANK",
    "PMI_RANK",
    "PMI_SIZE",
    "MPI_LOCALNRANKS",
    "MV2_COMM_WORLD_SIZE",
)


class EngineNotFoundError(EngineBackendError):
    """No usable engine installation was found."""


class NestedMpiError(EngineBackendError):
    """The engine was started from inside an MPI job."""


class EngineSourceWarning(UserWarning):
    """The installed engine was not built from the committed submodule source."""


class EngineExit(enum.IntEnum):
    """Exit codes of ``slope-engine run``."""

    SUCCEEDED = 0
    INVALID_INPUT = 2
    RESOURCE_UNAVAILABLE = 3
    SETUP_FAILED = 4
    NUMERICAL_FAILURE = 5
    CANCELLED = 6
    INTERNAL_ERROR = 70


# --------------------------------------------------------------------------
# Installation


@dataclass(frozen=True)
class EngineInstallation:
    """An installed engine and the libraries it was built with."""

    prefix: Path
    runtime_library_path: str | None

    @property
    def executable(self) -> Path:
        return self.prefix / "bin" / "slope-engine"

    @cached_property
    def capabilities(self) -> BuildCapabilities:
        """Verified build features; raises when the installation is inconsistent."""
        return load_build_capabilities(self.prefix)

    @cached_property
    def manifest(self) -> dict[str, Any]:
        """The build manifest as installed."""
        path = self.prefix / "share" / "slope-stability" / "build-manifest.json"
        return dict(json.loads(path.read_text(encoding="utf-8")))

    @property
    def source(self) -> dict[str, Any]:
        """Source revision and state recorded when the engine was built."""
        return dict(self.manifest.get("source", {}))

    def source_problems(self, expected_revision: str | None) -> list[str]:
        """Say how the build differs from the engine source pinned here."""
        problems = []
        revision = self.source.get("revision")
        if expected_revision is not None and revision != expected_revision:
            problems.append(
                f"it was built from revision {revision}, but the submodule is at {expected_revision}"
            )
        if self.source.get("dirty"):
            problems.append("it was built from a source tree with uncommitted changes")
        return problems


def submodule_revision(root: Path | None = None) -> str | None:
    """Return the checked-out engine commit, or None without a submodule checkout."""
    directory = (root or repository_root()) / _SUBMODULE
    # Without .git here, git would answer for the enclosing repository.
    if not (directory / ".git").exists():
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def find_engine(
    prefix: str | Path | None = None,
    *,
    preset: str = DEFAULT_PRESET,
    environ: Mapping[str, str] | None = None,
    root: Path | None = None,
) -> EngineInstallation:
    """Find the installed engine.

    The first of these that is given decides: ``prefix`` (``--engine-prefix``), the
    variable ``PETSC_SSR_ENGINE_PREFIX``, and ``.build/engine/install/<preset>``.
    A given prefix without an engine is an error, not a reason to look further.

    Warns:
        EngineSourceWarning: The build does not come from the submodule's commit.

    Raises:
        EngineNotFoundError: There is no engine at the chosen place.
    """
    environ = os.environ if environ is None else environ
    root = root or repository_root()
    if prefix is not None:
        chosen, origin = Path(prefix), "--engine-prefix"
    elif environ.get(PREFIX_VARIABLE, "").strip():
        chosen, origin = Path(environ[PREFIX_VARIABLE]), PREFIX_VARIABLE
    else:
        chosen, origin = root / ".build" / "engine" / "install" / preset, "the default location"
    chosen = chosen.expanduser().resolve()
    if not os.access(chosen / "bin" / "slope-engine", os.X_OK):
        raise EngineNotFoundError(
            f"No engine at {chosen} (from {origin}). Build and install it with `make engine`, or "
            f"name an installation with --engine-prefix or {PREFIX_VARIABLE}. "
            "See docs/engine-backend.md."
        )
    libraries = chosen.with_name(chosen.name + ".runtime-library-path")
    installation = EngineInstallation(
        prefix=chosen,
        runtime_library_path=(
            libraries.read_text(encoding="utf-8").strip() or None if libraries.is_file() else None
        ),
    )
    try:
        problems = installation.source_problems(submodule_revision(root))
    except (OSError, ValueError) as error:
        raise EngineNotFoundError(
            f"The engine at {chosen} has no readable build manifest ({error}). Run `make engine` again."
        ) from error
    for problem in problems:
        warnings.warn(
            f"The engine at {chosen} may not match this checkout: {problem}. "
            "Run `make engine` to rebuild it.",
            EngineSourceWarning,
            stacklevel=2,
        )
    return installation


def refuse_nested_mpi(environ: Mapping[str, str] | None = None) -> None:
    """Refuse to go on inside an MPI job.

    Raises:
        NestedMpiError: The environment belongs to a process of an MPI job.
    """
    environ = os.environ if environ is None else environ
    found = next((name for name in _MPI_VARIABLES if name in environ), None)
    # An interactive `srun --pty` shell is a step with one task; that is fine.
    if found is None and environ.get("SLURM_STEP_NUM_TASKS", "1").strip() not in {"", "0", "1"}:
        found = "SLURM_STEP_NUM_TASKS"
    if found is not None:
        raise NestedMpiError(
            f"This process already belongs to an MPI job ({found}={environ[found]}). The engine "
            "backend starts its own MPI processes: run Python once, without mpiexec or srun, and "
            "give the number of ranks and threads as the layout, for example 4x1."
        )


# --------------------------------------------------------------------------
# Journal


class JournalReader:
    """Read new events of an engine journal while the engine is writing it.

    The engine replaces a large journal by a new file; the reader finishes the old
    one first.  A line that is still being written is returned by a later call.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._stream: Any = None
        self._partial = b""

    def poll(self) -> list[dict[str, Any]]:
        """Return the events written since the previous call."""
        events: list[dict[str, Any]] = []
        while True:
            if self._stream is None:
                try:
                    self._stream = self.path.open("rb")
                except FileNotFoundError:
                    return events
            # Compare before reading: after a replacement the old file is complete.
            replaced = self._replaced()
            *lines, self._partial = (self._partial + self._stream.read()).split(b"\n")
            events += [json.loads(line) for line in lines if line.strip()]
            if not replaced:
                return events
            self.close()

    def _replaced(self) -> bool:
        try:
            current = os.stat(self.path)
        except FileNotFoundError:
            return False
        opened = os.fstat(self._stream.fileno())
        return (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino)

    def close(self) -> None:
        """Release the file; a later ``poll`` opens the journal again."""
        if self._stream is not None:
            self._stream.close()
        self._stream, self._partial = None, b""


# --------------------------------------------------------------------------
# Run


def is_partial(result_directory: str | Path) -> bool:
    """Whether a result holds only the states before a failure or a stop."""
    try:
        document = json.loads((Path(result_directory) / "result.json").read_text(encoding="utf-8"))
        return document["terminal_status"].get("partial") is True
    except (OSError, ValueError, KeyError, AttributeError):
        return False


@dataclass(frozen=True)
class EngineOutcome:
    """Result of one engine process, with its exit code unchanged."""

    exit_code: int
    timed_out: bool
    cancelled: bool
    result_directory: Path
    #: Identity check of the result, or None when the engine left none.
    validation: dict[str, Any] | None

    @property
    def status(self) -> str:
        """Name of the exit code, for example ``numerical_failure``."""
        try:
            return EngineExit(self.exit_code).name.lower()
        except ValueError:
            if self.exit_code < 0:
                return f"terminated_by_signal_{-self.exit_code}"
            return f"unknown_exit_code_{self.exit_code}"

    @property
    def succeeded(self) -> bool:
        """Whether the engine succeeded and wrote a complete result of this run."""
        return (
            self.exit_code == EngineExit.SUCCEEDED
            and not self.timed_out
            and self.validation is not None
            and self.validation["status"] == "pass"
        )

    @property
    def partial(self) -> bool:
        """Whether the analysis failed, and the result holds the states accepted before."""
        return (
            self.exit_code == EngineExit.NUMERICAL_FAILURE
            and self.validation is not None
            and self.validation["status"] == "pass"
        )


@dataclass(frozen=True)
class EngineRun:
    """A compiled and resolved run that can be started once."""

    command: tuple[str, ...]
    environment: dict[str, str]
    directory: Path
    result_directory: Path
    journal_path: Path
    run_id: str
    problem_id: str
    build_id: str
    #: Differences from the case file, with the engine's values as resolved.
    differences: tuple[Difference, ...] = ()

    def start(
        self,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        timeout_seconds: float = 7 * 24 * 3600.0,
        cancellation_event: threading.Event | None = None,
        capture_output: bool = False,
    ) -> EngineOutcome:
        """Run the engine and wait for it.

        ``on_event`` receives every journal event while the engine runs, on another
        thread.  An error it raises is raised here once the engine has finished.
        With ``capture_output`` the engine's streams go to ``engine.stdout`` and
        ``engine.stderr`` in the run directory instead of the terminal.
        """
        finished = threading.Event()
        errors: list[BaseException] = []

        def follow() -> None:
            reader = JournalReader(self.journal_path)
            try:
                while True:
                    last = finished.is_set()
                    for event in reader.poll():
                        on_event(event)
                    if last:
                        return
                    finished.wait(0.2)
            except BaseException as error:  # noqa: BLE001 - raised again by start()
                errors.append(error)
            finally:
                reader.close()

        follower = threading.Thread(target=follow, daemon=True) if on_event else None
        if follower is not None:
            follower.start()
        try:
            completed = run_bounded_process(
                self.command,
                environment=self.environment,
                timeout_seconds=timeout_seconds,
                # A stopped run still ends its current solve and writes its result.
                termination_grace_seconds=60.0,
                cancellation_event=cancellation_event,
                capture_output=capture_output,
            )
        finally:
            finished.set()
            if follower is not None:
                follower.join()
        if capture_output:
            (self.directory / "engine.stdout").write_text(completed.stdout, encoding="utf-8")
            (self.directory / "engine.stderr").write_text(completed.stderr, encoding="utf-8")
        if errors:
            raise errors[0]
        validation = None
        if completed.exit_code == EngineExit.SUCCEEDED or (
            completed.exit_code == EngineExit.NUMERICAL_FAILURE and is_partial(self.result_directory)
        ):
            validation = verify_run_result(
                self.result_directory,
                run_id=self.run_id,
                problem_id=self.problem_id,
                build_id=self.build_id,
            )
        return EngineOutcome(
            exit_code=completed.exit_code,
            timed_out=completed.timed_out,
            cancelled=completed.cancelled,
            result_directory=self.result_directory,
            validation=validation,
        )


def prepare_run(
    case: EngineInput,
    *,
    engine: EngineInstallation,
    layout: str | LaunchLayout,
    directory: str | Path,
    mpiexec: str = "mpiexec",
    binding: Literal["core", "none"] = "core",
    progress: bool = True,
    environ: Mapping[str, str] | None = None,
) -> EngineRun:
    """Compile and resolve a translated case for one layout of ranks and threads.

    ``directory`` must be new or empty.  It receives the input documents, the list of
    differences, a record of the run, the compiled problem, the resolved run and later the
    result.

    Raises:
        NestedMpiError: The caller is a process of an MPI job.
        EngineBackendError: The directory is in use or the environment sets PETSc options.
    """
    environ = os.environ if environ is None else environ
    refuse_nested_mpi(environ)
    try:
        reject_petsc_options(environ)
    except LaunchError as error:
        raise EngineBackendError(
            f"{error}. The engine takes its solver settings from the case only; unset the "
            "variable, or use the legacy backend for free PETSc options."
        ) from error
    layout = LaunchLayout.parse(layout) if isinstance(layout, str) else layout
    build = engine.capabilities
    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise EngineBackendError(f"The run directory {directory} is not empty")
    _write_inputs(case, directory / "input")
    package = compile_problem(
        asset=case.asset,
        case=case.case,
        mesh=import_asset_mesh(case.asset, case.mesh_path),
        destination=directory / "package",
    ).path
    problem = load_compiled_problem(package / "problem.json")
    resolved = resolve_run(
        problem=problem,
        profiles=case.profiles,
        resource=local_resource_row(
            layout,
            petsc_threads=layout.threads if build.petsc_openmp_kernels else 1,
            binding=binding,
        ),
        build=build,
        case_overrides=case_resolution_overrides(case.case) or None,
    )
    resolved_path = write_resolved_run(resolved, directory / "resolved")
    differences = _with_resolved_values(case.differences, resolved.manifest)
    _write_differences(differences, directory / "input")
    result = directory / "result"
    live = directory / "live"
    journal = live / "journal.jsonl"
    command = mpiexec_command(
        (
            engine.executable, "run", package, resolved_path, result,
            *engine_run_options(run_directory=live, journal=journal, progress=progress),
        ),
        layout,
        mpiexec=mpiexec,
        binding=binding,
    )
    record = {
        "kind": RUN_RECORD_KIND,
        "schema_version": 1,
        "case_config": str(case.source_path),
        "catalog_case": case.catalog_case,
        "engine": {
            "prefix": str(engine.prefix),
            "build_id": build.build_id,
            "source": engine.source,
        },
        "layout": {"ranks": layout.ranks, "threads": layout.threads, "binding": binding},
        "problem_id": problem.problem_id,
        "run_id": resolved.run_id,
        "package": str(package.relative_to(directory)),
        "resolved_run": str(resolved_path.relative_to(directory)),
        "result": str(result.relative_to(directory)),
        "journal": str(journal.relative_to(directory)),
        "command": [str(item) for item in command],
    }
    (directory / "input" / "run.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return EngineRun(
        command=tuple(command),
        environment=launch_environment(
            environ,
            threads=layout.threads,
            runtime_library_path=engine.runtime_library_path,
            binding=binding,
        ),
        directory=directory,
        result_directory=result,
        journal_path=journal,
        run_id=resolved.run_id,
        problem_id=problem.problem_id,
        build_id=build.build_id,
        differences=differences,
    )


def _with_resolved_values(
    differences: tuple[Difference, ...], resolved: Mapping[str, Any]
) -> tuple[Difference, ...]:
    """Fill in the engine's defaults, which the resolved run states and no profile does."""

    def value(path: str) -> Any:
        section, _, name = path.partition(".")
        settings = resolved.get(section)
        return settings.get(name) if isinstance(settings, Mapping) else None

    return tuple(
        replace(item, engine=value(item.engine_setting)) if item.engine is None else item
        for item in differences
    )


def _write_inputs(case: EngineInput, directory: Path) -> None:
    (directory / "profiles").mkdir(parents=True)
    documents = {"asset.json": case.asset, "case.json": case.case}
    documents.update({f"profiles/{item.identity.name}.json": item for item in case.profiles})
    for name, document in documents.items():
        (directory / name).write_text(
            json.dumps(document.model_dump(mode="json", exclude_none=True), indent=2) + "\n",
            encoding="utf-8",
        )
    _write_differences(case.differences, directory)
    # The conversion of the result reads this copy: the original may change meanwhile.
    (directory / "case.toml").write_text(case.source_text, encoding="utf-8")


def _write_differences(differences: tuple[Difference, ...], directory: Path) -> None:
    (directory / "differences.json").write_text(
        json.dumps([item.as_dict() for item in differences], indent=2) + "\n", encoding="utf-8"
    )


__all__ = [
    "DEFAULT_PRESET",
    "PREFIX_VARIABLE",
    "EngineExit",
    "EngineInstallation",
    "EngineNotFoundError",
    "EngineOutcome",
    "EngineRun",
    "EngineSourceWarning",
    "JournalReader",
    "NestedMpiError",
    "find_engine",
    "prepare_run",
    "refuse_nested_mpi",
    "submodule_revision",
]
