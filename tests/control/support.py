"""Run a case with the engine and with a driver, and compare the results bit for bit."""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from petsc_ssr.control import ControlUnavailableError
from petsc_ssr.control.launch import script_command
from petsc_ssr.engine import find_engine, prepare_run, translate_case
from petsc_ssr.engine.launch import EngineNotFoundError, EngineRun

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "benchmarks" / "cases"
PROGRAMS = Path(__file__).resolve().parent / "programs"
QUALIFICATION = {"validation.qualification_mode": True}
#: Histories with times in a column.
_TIMED = ("attempt", "linear", "newton", "seepage")


def require_control() -> None:
    """Skip a test without ``make engine-python``."""
    try:
        script_command("none")
    except (ControlUnavailableError, EngineNotFoundError) as error:
        pytest.skip(str(error))


def prepare(case: str, directory: Path, *, layout: str = "1x1", steps: int = 0,
            settings: Mapping[str, Any] | None = None) -> EngineRun:
    """Prepare a benchmark case in qualification mode; ``direct:`` selects the direct method."""
    direct, _, name = case.rpartition(":")
    chosen = {**QUALIFICATION, **(settings or {})}
    if steps:
        chosen["continuation.maximum_accepted_states"] = steps
    document = translate_case(CASES / name / "case.toml", settings=chosen)
    if direct:
        document = _direct(document)
    return prepare_run(document, engine=find_engine(), layout=layout, directory=directory,
                       binding="none", progress=False)


def _direct(document: Any) -> Any:
    """The same problem with direct strength reduction, as in the tests of the engine."""
    from slope_protocol import content_id
    from slope_stability.authoring import load_document

    profile = "continuation.direct-limit-load-residual-equilibrated"
    content = document.case.model_dump(mode="json", exclude_none=True)
    content.pop("id")
    content["analysis"] = {"selector": "ssr.direct_potential"}
    content["profiles"]["continuation"] = profile
    content["id"] = content_id(content)
    catalog = ROOT / "extern" / "slope_stability_petsc" / "cases" / "catalog" / "profiles"
    profiles = [item for item in document.profiles if item.family != "continuation"]
    return dataclasses.replace(
        document, case=load_document(json.dumps(content)), catalog_case=None,
        profiles=(*profiles, load_document(catalog / f"{profile}.json")),
    )


def execute(run: EngineRun) -> Path:
    """Result of the engine's executable."""
    outcome = run.start(timeout_seconds=600, capture_output=True)
    assert outcome.succeeded, (run.directory / "engine.stderr").read_text()
    return run.result_directory


def launch(program: str, *arguments: Any, layout: str = "1x1", timeout: float = 600,
           fails: bool = False) -> subprocess.CompletedProcess[str]:
    """Run one of the programs under MPI with ``petsc-ssr control``'s command."""
    command, environment = script_command(
        PROGRAMS / program, tuple(map(str, arguments)), layout=layout, binding="none"
    )
    completed = subprocess.run(
        command, env=environment, capture_output=True, text=True, timeout=timeout, check=False
    )
    assert bool(completed.returncode) == fails, completed.stdout + completed.stderr
    return completed


def _payload(path: Path) -> dict[str, bytes]:
    """Bytes of every column of every dataset of a result, and every attribute."""
    import h5py
    import numpy as np

    contents: dict[str, bytes] = {}

    def add(name: str, item: Any) -> None:
        for key, value in item.attrs.items():
            contents[f"{name}@{key}"] = repr(np.asarray(value).tolist()).encode()
        if isinstance(item, h5py.Dataset):
            values = item[()]
            for column in item.dtype.names or ("",):
                part = np.asarray(values[column] if column else values)
                text = part.dtype.hasobject
                contents[f"{name}:{column}"] = repr(part.tolist()).encode() if text else part.tobytes()

    with h5py.File(path / "result.h5") as stream:
        add("", stream)
        stream.visititems(add)
    return contents


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict | list):
        for key, item in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _leaves(item, f"{path}.{key}")
    else:
        yield path, value


def assert_same_bits(engine: Path, driven: Path) -> None:
    """Only times differ, and the driven result says what it is."""
    left, right = _payload(engine), _payload(driven)
    assert left.keys() == right.keys()
    assert len(left) > 100
    different = {name for name in left if left[name] != right[name]}
    assert different <= {f"history/{kind}/rows:seconds" for kind in _TIMED}
    one, two = (dict(_leaves(json.loads((path / "result.json").read_text()))) for path in (engine, driven))
    names = {name for name in one.keys() | two.keys() if one.get(name) != two.get(name)}
    unexpected = {
        name for name in names
        if not name.startswith((".summary.timings.", ".summary.resource_caps.", ".extensions.session."))
        and not re.fullmatch(r"\.summary\.events\.\d\.seconds|\.artifacts\.result\.h5\.sha256", name)
    }
    assert not unexpected
