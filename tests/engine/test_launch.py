"""Engine discovery, refusals, process handling and the first full run."""

from __future__ import annotations

import json
import os
import sys
import threading
import warnings
from pathlib import Path

import pytest

pytest.importorskip("slope_stability", reason="the engine's Python package is not installed")

from petsc_ssr.engine import launch, translate_case
from petsc_ssr.engine.policies import EngineBackendError

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "benchmarks" / "cases" / "2d-homogeneous-ssr" / "case.toml"
REVISION = "a" * 40


def _install(prefix: Path, *, revision: str = REVISION, dirty: bool = False) -> Path:
    """Create the files of an installation that discovery looks at."""
    (prefix / "bin").mkdir(parents=True)
    executable = prefix / "bin" / "slope-engine"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    data = prefix / "share" / "slope-stability"
    data.mkdir(parents=True)
    (data / "build-manifest.json").write_text(
        json.dumps({"source": {"revision": revision, "dirty": dirty}}), encoding="utf-8"
    )
    return prefix


# --------------------------------------------------------------------------
# Discovery


def test_discovery_order(tmp_path: Path) -> None:
    default = _install(tmp_path / ".build" / "engine" / "install" / launch.DEFAULT_PRESET)
    named = _install(tmp_path / "named")
    given = _install(tmp_path / "given")
    environ = {launch.PREFIX_VARIABLE: str(named)}
    find = launch.find_engine
    assert find(given, environ=environ, root=tmp_path).prefix == given
    assert find(environ=environ, root=tmp_path).prefix == named
    assert find(environ={}, root=tmp_path).prefix == default


def test_runtime_library_path_is_read_next_to_the_installation(tmp_path: Path) -> None:
    prefix = _install(tmp_path / "engine")
    assert launch.find_engine(prefix, root=tmp_path).runtime_library_path is None
    (tmp_path / "engine.runtime-library-path").write_text("/petsc/lib\n", encoding="utf-8")
    assert launch.find_engine(prefix, root=tmp_path).runtime_library_path == "/petsc/lib"


def test_missing_engine_names_make_engine(tmp_path: Path) -> None:
    with pytest.raises(launch.EngineNotFoundError, match="make engine"):
        launch.find_engine(environ={}, root=tmp_path)
    # A wrong explicit choice is not replaced by another engine.
    _install(tmp_path / ".build" / "engine" / "install" / launch.DEFAULT_PRESET)
    with pytest.raises(launch.EngineNotFoundError, match="--engine-prefix"):
        launch.find_engine(tmp_path / "absent", environ={}, root=tmp_path)


@pytest.mark.parametrize(
    ("built", "dirty", "expected"),
    [(REVISION, False, []), ("b" * 40, False, ["submodule is at"]), (REVISION, True, ["uncommitted"])],
)
def test_warning_for_another_or_modified_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, built: str, dirty: bool, expected: list[str]
) -> None:
    monkeypatch.setattr(launch, "submodule_revision", lambda root: REVISION)
    prefix = _install(tmp_path / "engine", revision=built, dirty=dirty)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        launch.find_engine(prefix, root=tmp_path)
    messages = [str(item.message) for item in caught]
    assert all(issubclass(item.category, launch.EngineSourceWarning) for item in caught)
    assert len(messages) == len(expected)
    assert all(text in message for text, message in zip(expected, messages, strict=True))


# --------------------------------------------------------------------------
# Refusals


@pytest.mark.parametrize(
    "environ",
    [
        {"OMPI_COMM_WORLD_SIZE": "4"},
        {"OMPI_COMM_WORLD_SIZE": "1"},
        {"PMIX_RANK": "0"},
        {"PMI_RANK": "1"},
        {"SLURM_STEP_NUM_TASKS": "8"},
    ],
)
def test_start_inside_an_mpi_job_is_refused(tmp_path: Path, environ: dict[str, str]) -> None:
    engine = launch.EngineInstallation(_install(tmp_path / "engine"), None)
    with pytest.raises(launch.NestedMpiError, match="without mpiexec or srun.*4x1") as caught:
        launch.prepare_run(
            translate_case(CASE), engine=engine, layout="1x1", directory=tmp_path / "run",
            environ=environ,
        )
    assert next(iter(environ)) in str(caught.value)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("environ", [{}, {"SLURM_JOB_ID": "7"}, {"SLURM_STEP_NUM_TASKS": "1"}])
def test_ordinary_shells_and_batch_scripts_are_accepted(environ: dict[str, str]) -> None:
    launch.refuse_nested_mpi(environ)


@pytest.mark.parametrize("name", ["PETSC_OPTIONS", "PETSC_OPTIONS_YAML"])
def test_inherited_petsc_options_are_refused(tmp_path: Path, name: str) -> None:
    engine = launch.EngineInstallation(_install(tmp_path / "engine"), None)
    with pytest.raises(EngineBackendError, match=f"{name}.*legacy backend"):
        launch.prepare_run(
            translate_case(CASE), engine=engine, layout="1x1", directory=tmp_path / "run",
            environ={name: "-ksp_monitor"},
        )


# --------------------------------------------------------------------------
# Process handling, with a small program in place of the engine


def _run(tmp_path: Path, program: str) -> launch.EngineRun:
    (tmp_path / "live").mkdir()
    return launch.EngineRun(
        command=(sys.executable, "-c", program, str(tmp_path / "live" / "journal.jsonl")),
        environment=dict(os.environ),
        directory=tmp_path,
        result_directory=tmp_path / "result",
        journal_path=tmp_path / "live" / "journal.jsonl",
        run_id="run", problem_id="problem", build_id="build",
    )


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (2, "invalid_input"), (3, "resource_unavailable"), (4, "setup_failed"),
        (5, "numerical_failure"), (6, "cancelled"), (70, "internal_error"), (77, "unknown_exit_code_77"),
    ],
)
def test_exit_codes_pass_through_unchanged(tmp_path: Path, code: int, status: str) -> None:
    outcome = _run(tmp_path, f"raise SystemExit({code})").start(capture_output=True)
    assert (outcome.exit_code, outcome.status) == (code, status)
    assert not outcome.succeeded
    assert outcome.validation is None


def test_exit_code_zero_without_a_result_is_not_a_success(tmp_path: Path) -> None:
    outcome = _run(tmp_path, "pass").start(capture_output=True)
    assert outcome.exit_code == 0
    assert outcome.validation["status"] == "fail"
    assert not outcome.succeeded


def test_a_cancelled_run_has_time_to_write_its_result(tmp_path: Path) -> None:
    program = (
        "import json, signal, sys, time\n"
        "def stop(*_):\n    time.sleep(2.5); open(sys.argv[1] + '.done', 'w').close(); sys.exit(6)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "open(sys.argv[1], 'w').write('{\"event\": \"start\"}\\n')\n"
        "time.sleep(60)\n"
    )
    cancel = threading.Event()
    outcome = _run(tmp_path, program).start(
        on_event=lambda event: cancel.set(), cancellation_event=cancel, capture_output=True
    )
    assert (outcome.exit_code, outcome.status, outcome.cancelled) == (6, "cancelled", True)
    assert (tmp_path / "live" / "journal.jsonl.done").exists()


def test_journal_events_arrive_while_the_engine_runs(tmp_path: Path) -> None:
    acknowledged = tmp_path / "acknowledged"
    # The program ends with code 5 only after the caller has seen its first event.
    program = (
        "import pathlib, sys, time\n"
        "stream = open(sys.argv[1], 'a')\n"
        "stream.write('{\"event\": \"start\"}\\n{\"event\"'); stream.flush()\n"
        "end = time.time() + 30\n"
        f"while not pathlib.Path({str(acknowledged)!r}).exists() and time.time() < end: time.sleep(0.01)\n"
        "stream.write(': \"terminal\"}\\n'); stream.close()\n"
        "raise SystemExit(5 if time.time() < end else 1)\n"
    )
    events = []

    def seen(event: dict) -> None:
        events.append(event["event"])
        acknowledged.touch()

    outcome = _run(tmp_path, program).start(on_event=seen, capture_output=True)
    assert outcome.exit_code == 5
    assert events == ["start", "terminal"]


def test_an_error_in_the_event_callback_is_raised(tmp_path: Path) -> None:
    def fail(event: dict) -> None:
        raise RuntimeError("callback")

    program = "import sys; open(sys.argv[1], 'w').write('{\"event\": \"start\"}\\n')"
    with pytest.raises(RuntimeError, match="callback"):
        _run(tmp_path, program).start(on_event=fail, capture_output=True)


def test_journal_reader_follows_a_replaced_file(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    reader = launch.JournalReader(path)
    assert reader.poll() == []
    path.write_text('{"seq": 0}\n', encoding="utf-8")
    assert reader.poll() == [{"seq": 0}]
    with path.open("a", encoding="utf-8") as stream:
        stream.write('{"seq": 1}\n')
    path.rename(tmp_path / "journal.jsonl.1")
    path.write_text('{"seq": 2}\n', encoding="utf-8")
    assert reader.poll() == [{"seq": 1}, {"seq": 2}]
    assert reader.poll() == []
    reader.close()


# --------------------------------------------------------------------------
# Installed engine


@pytest.fixture(scope="module")
def engine() -> launch.EngineInstallation:
    try:
        return launch.find_engine()
    except launch.EngineNotFoundError as error:
        pytest.skip(f"no engine is installed: {error}")


@pytest.mark.parametrize(("layout", "binding"), [("1x1", "core"), ("2x2", "core"), ("2x1", "none")])
def test_homogeneous_slope_from_the_case_file_to_the_factor(
    tmp_path: Path, engine: launch.EngineInstallation, layout: str, binding: str
) -> None:
    """The factor history repeats the stored engine run of the catalog case."""
    h5py = pytest.importorskip("h5py")
    import numpy as np

    if any(name in os.environ for name in ("OMPI_COMM_WORLD_SIZE", "PMIX_RANK")):
        pytest.skip("the engine cannot start inside an MPI job")
    run = launch.prepare_run(
        translate_case(CASE), engine=engine, layout=layout, directory=tmp_path / "run",
        binding=binding, progress=False,
    )
    # An unbound run must not pin the threads of its ranks to the same cores.
    assert ("OMP_PLACES" in run.environment) == (binding == "core")
    (manifest,) = (tmp_path / "run" / "resolved").glob("*/resolved-run.json")
    resolved = json.loads(manifest.read_text(encoding="utf-8"))
    values = {
        (section, name): value
        for section in ("nonlinear", "continuation", "linear", "pmg", "deflation")
        for name, value in resolved[section].items()
    }
    stated = 0
    for item in run.differences:
        key = tuple(item.engine_setting.split(".", 1))
        if key in values:
            assert item.engine == values[key], item.engine_setting
            stated += 1
    assert stated > 3
    assert json.loads((tmp_path / "run" / "input" / "differences.json").read_text()) == [
        item.as_dict() for item in run.differences
    ]
    events: list[str] = []
    outcome = run.start(
        on_event=lambda event: events.append(event["event"]),
        timeout_seconds=600.0, capture_output=True,
    )
    assert outcome.succeeded, (tmp_path / "run" / "engine.stderr").read_text(encoding="utf-8")
    assert (events[0], events[-1], events.count("accepted")) == ("start", "terminal", 13)
    reference = json.loads(
        Path(__file__).with_name("case_003_history.json").read_text(encoding="utf-8")
    )
    with h5py.File(outcome.result_directory / "result.h5") as result:
        rows = result["states/index/rows"][:]
    # The reference is a 1x1 run.  Another layout sums the same terms in another
    # order, and the Newton iteration carries that difference into the factor.
    tolerance = 1e-10 if layout == "1x1" else 1e-8
    np.testing.assert_allclose(rows["work"], reference["work"], rtol=tolerance)
    np.testing.assert_allclose(rows["factor"], reference["factor"], rtol=0, atol=tolerance)


def test_engine_failure_code_survives_mpiexec(
    tmp_path: Path, engine: launch.EngineInstallation
) -> None:
    if any(name in os.environ for name in ("OMPI_COMM_WORLD_SIZE", "PMIX_RANK")):
        pytest.skip("the engine cannot start inside an MPI job")
    run = launch.prepare_run(
        translate_case(CASE), engine=engine, layout="2x1", directory=tmp_path / "run", progress=False
    )
    (resolved,) = (tmp_path / "run" / "resolved").glob("*/resolved-run.json")
    resolved.write_text("{}", encoding="utf-8")
    outcome = run.start(timeout_seconds=120.0, capture_output=True)
    assert (outcome.exit_code, outcome.status) == (2, "invalid_input")
