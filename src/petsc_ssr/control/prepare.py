"""Prepare the input of a session and convert its result, outside of the MPI job.

The authoring package reads and writes HDF5 with h5py, which brings its own HDF5
library.  The ranks of a session have the parallel library of PETSc loaded.  Rank 0
therefore starts this module as a process of its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..engine.policies import EngineBackendError

_MPI_PREFIXES = ("OMPI_", "PMIX_", "PMI_", "PRTE_", "MV2_", "MPI_LOCAL", "SLURM_STEP")


class PreparationError(EngineBackendError):
    """The case could not be prepared, or the result not be converted."""


def find_case(case: str | Path) -> Path:
    """Path of ``case.toml`` for a path or for the name of a directory of benchmark cases."""
    from ..assets.registry import repository_root

    path = Path(case)
    if path.is_dir():
        path = path / "case.toml"
    if path.is_file():
        return path.resolve()
    benchmarks = repository_root() / "benchmarks"
    files = {
        file.parent.name: file
        for directory in ("cases", "matlab-v1.0.0")
        for file in (benchmarks / directory).glob("*/case.toml")
    }
    if str(case) in files:
        return files[str(case)]
    names = ", ".join(sorted(files))
    raise PreparationError(f"No case {str(case)!r}: neither a file nor one of {names}")


def call(action: str, **arguments: Any) -> dict[str, Any]:
    """Run an action of this module in a process without MPI and return its answer."""
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith(_MPI_PREFIXES)
    }
    environment["PYTHONPATH"] = os.pathsep.join(item for item in sys.path if item)
    completed = subprocess.run(
        [sys.executable, "-m", __name__, action],
        input=json.dumps(arguments), capture_output=True, text=True, env=environment, check=False,
    )
    if completed.returncode not in (0, 2) or not completed.stdout.strip():
        raise PreparationError(f"{action} ended unexpectedly:\n{completed.stderr.strip()}")
    answer = json.loads(completed.stdout.splitlines()[-1])
    if completed.stderr.strip():
        print(completed.stderr.strip(), file=sys.stderr, flush=True)
    if "error" in answer:
        raise PreparationError(answer["error"])
    return dict(answer)


def _open(case: str, output: str, layout: str, binding: str, settings: dict[str, Any],
          command: list[str], engine_prefix: str | None) -> dict[str, Any]:
    from ..engine import find_engine, prepare_run, translate_case
    from ..runners.run_case_with_engine import _clear, describe_differences

    engine = find_engine(engine_prefix)
    run = prepare_run(
        translate_case(case, settings=settings), engine=engine, layout=layout,
        directory=_clear(Path(output)), binding=binding, progress=False,
    )
    path = run.directory / "input" / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    # The process of each rank, instead of the engine's executable.
    record["command"] = command
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    problem = json.loads((run.directory / record["package"] / "problem.json").read_text(encoding="utf-8"))
    for line in describe_differences(run.differences):
        line = line.replace("--show-not-carried lists them", "engine/input/differences.json lists them")
        print(f"petsc-ssr control: {line}", file=sys.stderr)
    return {
        "directory": str(run.directory),
        "problem": str(run.directory / record["package"]),
        "resolved_run": str(run.directory / record["resolved_run"]),
        "result": str(run.result_directory),
        "live": str(run.journal_path.parent),
        "seepage": problem["physics"]["seepage"],
        "mechanics": problem["physics"]["mechanics"],
    }


def _convert(directory: str, output: str) -> dict[str, Any]:
    from ..engine.results import convert_run

    return {"run_info": str(convert_run(directory, output))}


def main() -> int:
    """Read the arguments as JSON from the input and print the answer as the last line."""
    # Rank 0 is bound to its own cores; the layout is checked against those of the machine.
    os.sched_setaffinity(0, range(os.cpu_count() or 1))
    actions = {"open": _open, "convert": _convert}
    arguments = json.load(sys.stdin)
    try:
        answer = actions[sys.argv[1]](**arguments)
    # The engine's package raises subclasses of ValueError for refused input.
    except (EngineBackendError, ValueError, OSError) as error:
        print(json.dumps({"error": str(error)}))
        return 2
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
