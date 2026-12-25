"""``petsc-ssr run --backend engine``: translate, run and convert one case."""

from __future__ import annotations

import os
import shutil
import signal
import sys
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from petsc_ssr.backends import exit_on_termination
from petsc_ssr.engine.documents import EngineInput, translate_case
from petsc_ssr.engine.launch import (
    EngineSourceWarning,
    NestedMpiError,
    find_engine,
    prepare_run,
    refuse_nested_mpi,
)
from petsc_ssr.engine.policies import NOT_CARRIED, Difference, EngineBackendError
from petsc_ssr.engine.results import convert_run, remove_artifacts

#: Exit code for a case, layout or installation that the adapter refuses.
EXIT_REFUSED = 2
#: Exit code when the engine succeeded but its result is unusable.
EXIT_UNUSABLE_RESULT = 1


@dataclass(frozen=True)
class CaseChanges:
    """Settings of the command line that replace those of the case file."""

    #: Case text with the profile, preset, work limit and step limit replaced, or None.
    text: str | None = None
    #: Engine settings that hold even where the engine would use its catalog's value.
    settings: Mapping[str, float | int] = field(default_factory=dict)


def run_case_with_engine(
    case_toml: str | Path,
    output_dir: str | Path,
    *,
    layout: str = "1x1",
    engine_prefix: str | Path | None = None,
    changes: CaseChanges | None = None,
    show_not_carried: bool = False,
    mpiexec: str = "mpiexec",
) -> int:
    """Run a case and write this repository's artifacts to ``output_dir``.

    The engine's own files are kept in ``output_dir/engine``.  An earlier run in the
    same directory is replaced.  Returns the engine's exit code, unchanged, also when the
    run failed and the artifacts hold the partial result that it left.
    """
    output = Path(output_dir).resolve()
    try:
        refuse_nested_mpi()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", EngineSourceWarning)
            engine = find_engine(engine_prefix)
        for item in caught:
            _say(f"warning: {item.message}", error=True)
        case = _translate(Path(case_toml), changes or CaseChanges())
        _say(f"backend: engine {engine.source.get('revision', 'unknown')} from {engine.prefix}")
        with exit_on_termination():
            directory = _clear(output)
            run = prepare_run(
                case, engine=engine, layout=layout, directory=directory, mpiexec=mpiexec
            )
            for line in describe_differences(run.differences, show_not_carried=show_not_carried):
                _say(line)
            outcome = run.start()
            if not outcome.succeeded and not outcome.partial:
                _say(
                    f"the engine run did not succeed: {outcome.status}"
                    f"{' (time limit)' if outcome.timed_out else ''}. "
                    f"Its files are in {directory}; no artifacts were written.",
                    error=True,
                )
                return outcome.exit_code or EXIT_UNUSABLE_RESULT
            try:
                run_info = convert_run(directory, output)
            except (EngineBackendError, OSError) as error:
                _say(f"the result cannot be converted: {error}", error=True)
                return outcome.exit_code or EXIT_UNUSABLE_RESULT
    except KeyboardInterrupt:
        return 128 + signal.SIGINT
    except NestedMpiError as error:
        if _is_first_rank():
            _say(f"{error} Or select --backend legacy.", error=True)
        return EXIT_REFUSED
    # The engine's Python package raises subclasses of ValueError for refused input.
    except (EngineBackendError, ValueError, OSError) as error:
        _say(f"error: {error}", error=True)
        return EXIT_REFUSED
    if outcome.partial:
        _say(
            f"the engine run failed: {outcome.status}. The artifacts in {output} are partial: they "
            "hold the states that were accepted before.",
            error=True,
        )
        return outcome.exit_code
    _say(f"artifacts: {run_info.parent.parent}")
    return 0


def describe_differences(
    differences: Sequence[Difference], *, show_not_carried: bool = False
) -> list[str]:
    """Say what the engine does differently from the case file and its profiles."""
    shown = [item for item in differences if show_not_carried or item.kind != NOT_CARRIED]
    hidden = len(differences) - len(shown)
    lines = [f"differences from the case file: {len(shown)}"] if shown else []
    lines += [f"  {item}" for item in shown]
    if hidden:
        lines.append(
            f"{hidden} settings without an engine equivalent are not shown; "
            "--show-not-carried lists them"
        )
    return lines


def _translate(path: Path, changes: CaseChanges) -> EngineInput:
    if changes.text is None:
        return translate_case(path, settings=changes.settings)
    with tempfile.TemporaryDirectory(prefix="petsc-ssr-") as scratch:
        changed = Path(scratch) / path.name
        changed.write_text(changes.text, encoding="utf-8")
        case = translate_case(changed, settings=changes.settings)
    return replace(case, source_path=path.resolve())


def _clear(output: Path) -> Path:
    """Remove an earlier run, so that a failure cannot leave its artifacts behind."""
    directory = output / "engine"
    if directory.exists() and any(directory.iterdir()):
        # Only delete what prepare_run made.
        if not (directory / "input" / "differences.json").is_file():
            raise EngineBackendError(f"{directory} exists and is not an earlier engine run")
        shutil.rmtree(directory)
    remove_artifacts(output)
    return directory


def _is_first_rank() -> bool:
    ranks = ("OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK", "SLURM_PROCID")
    return next((os.environ[name] for name in ranks if name in os.environ), "0") == "0"


def _say(text: str, *, error: bool = False) -> None:
    print(f"petsc-ssr: {text}", file=sys.stderr if error else sys.stdout, flush=True)
