"""``petsc-ssr run``, ``suite`` and ``doctor`` and the notebooks with the engine backend."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib

pytest.importorskip("slope_stability", reason="the engine's Python package is not installed")

from petsc_ssr import backends
from petsc_ssr.assets import registry
from petsc_ssr.assets.registry import repository_root
from petsc_ssr.benchmarks.suites import expand_suite, load_suite
from petsc_ssr.cli import main as cli
from petsc_ssr.cli.commands import doctor
from petsc_ssr.engine import launch
from petsc_ssr.runners import run_case_with_engine as runner

sys.path.insert(0, str(repository_root() / "benchmarks" / "tools"))
import notebook_support

ROOT = repository_root()
CASES = ROOT / "benchmarks" / "cases"
FIXTURES = Path(__file__).parent / "fixtures"
CASE_2D = CASES / "2d-homogeneous-ssr" / "case.toml"
#: Starts within seconds and runs long enough to be stopped.
LONG_CASE = CASES / "2d-franz-dam-ssr" / "case.toml"

IN_MPI = any(name in os.environ for name in ("OMPI_COMM_WORLD_SIZE", "PMIX_RANK"))


@pytest.fixture
def stored_engine(monkeypatch):
    """Replace the engine by stored runs; ``result`` names the one to deliver."""
    state = SimpleNamespace(result="slope2d-p4-ssr", exit_code=0, layouts=[], step_max=None)

    def prepare(case, *, directory, layout, **_options):
        state.layouts.append(layout)
        state.step_max = tomllib.loads(case.source_text).get("continuation", {}).get("step_max")
        shutil.copytree(FIXTURES / "results" / state.result, directory)
        outcome = SimpleNamespace(
            succeeded=state.exit_code == 0, status="stored", timed_out=False, exit_code=state.exit_code,
            partial=state.exit_code == 5 and state.result.endswith("-partial"),
        )
        return SimpleNamespace(start=lambda: outcome, differences=case.differences)

    monkeypatch.setattr(registry, "meshes_root", lambda: FIXTURES / "meshes")
    monkeypatch.setattr(runner, "prepare_run", prepare)
    monkeypatch.setattr(
        runner, "find_engine", lambda prefix: SimpleNamespace(source={"revision": "f" * 40}, prefix=prefix)
    )
    for name in [name for name in os.environ if name.startswith(("OMPI_", "PMI"))]:
        monkeypatch.delenv(name)
    return state


FIXTURE_CASE = FIXTURES / "cases" / "slope2d-p4-ssr.toml"


# --------------------------------------------------------------------------
# petsc-ssr run


def test_run_writes_artifacts_and_prints_the_differences(stored_engine, tmp_path, capsys) -> None:
    arguments = ["run", str(FIXTURE_CASE), "--output", str(tmp_path), "--layout", "2x4"]
    # The default backend is the engine, and naming it changes nothing.
    assert cli.main(arguments) == 0
    default = capsys.readouterr().out
    assert cli.main([*arguments, "--backend", "engine", "--show-not-carried"]) == 0
    everything = capsys.readouterr().out
    assert stored_engine.layouts == ["2x4", "2x4"]
    assert notebook_support.load_run_artifacts(tmp_path).npz["U"].shape[0] == 2

    assert "differences from the case file" in default
    assert "[not_carried]" not in default
    assert "--show-not-carried lists them" in default
    assert "[not_carried]" in everything
    assert "--show-not-carried" not in everything


def test_the_command_record_of_a_suite_is_kept(stored_engine, tmp_path) -> None:
    arguments = ["run", str(FIXTURE_CASE), "--output", str(tmp_path)]
    command = tmp_path / "command.json"
    assert cli.main(arguments) == 0
    assert json.loads(command.read_text(encoding="utf-8"))["kind"] == "petsc_ssr_run_command"
    text = '{"kind": "petsc_ssr_suite_command"}'
    command.write_text(text, encoding="utf-8")
    assert cli.main(arguments) == 0
    assert command.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(("code", "expected"), [(5, 5), (6, 6), (None, 1)])
def test_a_failed_run_removes_the_artifacts_of_an_earlier_one(
    stored_engine, tmp_path, capsys, code, expected
) -> None:
    arguments = ["run", str(FIXTURE_CASE), "--output", str(tmp_path)]
    assert cli.main(arguments) == 0
    assert notebook_support.artifact_dir_complete(tmp_path)
    stored_engine.exit_code = code
    assert cli.main(arguments) == expected
    assert not notebook_support.artifact_dir_complete(tmp_path)
    assert not (tmp_path / "data" / "run_info.json").exists()
    assert "no artifacts were written" in capsys.readouterr().err


def test_a_failed_run_with_accepted_states_leaves_partial_artifacts(stored_engine, tmp_path, capsys) -> None:
    stored_engine.result, stored_engine.exit_code = "slope2d-p2-partial", 5
    case = FIXTURES / "cases" / "slope2d-p2-partial.toml"
    assert cli.main(["run", str(case), "--output", str(tmp_path)]) == 5
    captured = capsys.readouterr()
    assert "the engine run failed" in captured.err and "are partial" in captured.err
    assert "artifacts:" not in captured.out
    assert json.loads((tmp_path / "data" / "run_info.json").read_text())["partial"] is True


def test_a_result_that_cannot_be_converted_is_a_failure(stored_engine, tmp_path, capsys) -> None:
    stored_engine.result = "slope2d-p2-stuck"
    assert cli.main(["run", str(FIXTURE_CASE), "--output", str(tmp_path)]) == 1
    assert "cannot be converted" in capsys.readouterr().err
    assert not (tmp_path / "data").exists() or not any((tmp_path / "data").iterdir())


def test_a_foreign_engine_directory_is_not_deleted(stored_engine, tmp_path, capsys) -> None:
    precious = tmp_path / "engine" / "notes.txt"
    precious.parent.mkdir()
    precious.write_text("mine", encoding="utf-8")
    assert cli.main(["run", str(FIXTURE_CASE), "--output", str(tmp_path)]) == 2
    assert precious.read_text(encoding="utf-8") == "mine"
    assert "not an earlier engine run" in capsys.readouterr().err


def test_step_limit_of_the_command_line_reaches_the_engine(stored_engine, tmp_path) -> None:
    arguments = ["run", str(FIXTURE_CASE), "--output", str(tmp_path), "--continuation-step-max", "7"]
    assert cli.main(arguments) == 0
    assert stored_engine.step_max == 7


def test_a_step_limit_does_not_concern_a_seepage_case(stored_engine, tmp_path) -> None:
    """The validation suite gives one step limit to all of its cases."""
    stored_engine.result = "slope3d-p2-seepage"
    case = FIXTURES / "cases" / "slope3d-p2-seepage.toml"
    assert cli.main(["run", str(case), "--output", str(tmp_path), "--continuation-step-max", "5"]) == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--backend", "engine", "--petsc-opt=-log_view"], "--petsc-opt"),
        (["--backend", "engine", "--force-c-baseline"], "--force-c-baseline"),
        (["--backend", "engine", "--refine-levels", "1"], "--refine-levels"),
        (["--backend", "legacy", "--layout", "2x2"], "mpiexec -n N"),
        (["--backend", "legacy", "--engine-prefix", "/opt/engine"], "--engine-prefix"),
    ],
)
def test_options_of_the_other_backend_are_refused(tmp_path, capsys, options, message) -> None:
    assert cli.main(["run", str(CASE_2D), "--output", str(tmp_path / "out"), *options]) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("rank", ["0", "3"])
def test_run_inside_mpiexec_is_refused_once(tmp_path, capsys, monkeypatch, rank) -> None:
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", rank)
    assert cli.main(["run", str(CASE_2D), "--output", str(tmp_path / "out")]) == 2
    error = capsys.readouterr().err
    assert ("without mpiexec" in error and "--backend legacy" in error) == (rank == "0")
    assert bool(error) == (rank == "0")


def test_unknown_backend_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown backend 'petsc'"):
        backends.resolve_backend("petsc")


# --------------------------------------------------------------------------
# Suites


def _suite(tmp_path: Path, case: str, *, extra: str = "") -> Path:
    path = tmp_path / "suite.toml"
    path.write_text(
        f'[suite]\nid = "entry"\ncases = ["{case}"]\nprofiles = ["pmg-deflated-baseline"]\n'
        f"ranks = [2]\nrepeats = 1\n{extra}",
        encoding="utf-8",
    )
    return path


def test_suite_commands_leave_mpiexec_to_the_engine(tmp_path) -> None:
    spec = load_suite(_suite(tmp_path, "2d-homogeneous-ssr"))
    (engine,) = expand_suite(spec, run_root=tmp_path, backend="engine", engine_prefix="/opt/engine")
    assert not any("mpiexec" in token for token in engine.command)
    assert engine.command[engine.command.index("--layout") + 1] == "2x1"
    assert engine.command[engine.command.index("--engine-prefix") + 1] == "/opt/engine"
    layouts = expand_suite(spec, run_root=tmp_path, backend="engine", layouts=["1x4", "4x1"])
    assert [(run.ranks, run.threads) for run in layouts] == [(1, 4), (4, 1)]
    assert len({run.output_dir for run in layouts}) == 2

    (legacy,) = expand_suite(spec, run_root=tmp_path, backend="legacy")
    assert "mpiexec" in legacy.command[0]
    assert legacy.command[legacy.command.index("--backend") + 1] == "legacy"
    with pytest.raises(ValueError, match="Layouts"):
        expand_suite(spec, run_root=tmp_path, backend="legacy", layouts=["1x4"])


def test_suite_records_petsc_logs_the_engine_does_not_write(tmp_path) -> None:
    spec = load_suite(_suite(tmp_path, "2d-homogeneous-ssr", extra="[collect]\npetsc_log_view = true\n"))
    (run,) = expand_suite(spec, run_root=tmp_path, backend="engine")
    assert run.not_collected == ("petsc_log_view",)
    assert not any("log_view" in token for token in run.command)


# --------------------------------------------------------------------------
# Notebooks


def test_notebook_run_uses_the_command_line_without_mpiexec(monkeypatch, tmp_path) -> None:
    commands = []

    def record(command, **_options):
        commands.append(command)
        raise OSError("not started")

    monkeypatch.setattr(notebook_support.subprocess, "Popen", record)
    for options in ({}, {"backend": "engine", "layout": "2x4", "engine_prefix": Path("/opt/engine")}):
        with pytest.raises(OSError, match="not started"):
            notebook_support.run_parallel_case(config_path=CASE_2D, out_dir=tmp_path, mpi_ranks=4, **options)
    layouts = [command[command.index("--layout") + 1] for command in commands]
    assert layouts == ["4x1", "2x4"]
    assert all(command[0] == str(notebook_support.DEFAULT_PYTHON) for command in commands)
    assert commands[1][commands[1].index("--engine-prefix") + 1] == "/opt/engine"
    with pytest.raises(ValueError, match="backend='engine'"):
        notebook_support.run_parallel_case(config_path=CASE_2D, out_dir=tmp_path, mpi_ranks=4, backend="legacy", layout="2x4")


def test_notebooks_reuse_artifacts_of_either_backend_unless_one_is_named(stored_engine, tmp_path) -> None:
    case_dir = tmp_path / "slope2d-p4-ssr"
    case_dir.mkdir()
    case = Path(shutil.copy(FIXTURE_CASE, case_dir / "case.toml"))
    assert cli.main(["run", str(case), "--output", str(case_dir / "artifacts" / "simulation")]) == 0

    def reuse(backend):
        return notebook_support.ensure_notebook_artifacts(
            case_toml=case, sections=notebook_support.load_case_sections(case), materials=None,
            run_label="simulation", run_mode="reuse", execution_profile="benchmark", root=case_dir,
            backend=backend,
        )

    assert reuse(None).reused_existing
    assert reuse("engine").reused_existing
    with pytest.raises(Exception, match="made by the engine backend"):
        reuse("legacy")


@pytest.mark.parametrize("case", sorted(path.parent.name for path in CASES.glob("*/simulation.ipynb")))
def test_engine_accepts_the_smoke_settings_of_every_notebook(case, tmp_path) -> None:
    from petsc_ssr.engine import translate_case
    from petsc_ssr.engine.policies import EngineBackendError

    source = CASES / case / "case.toml"
    try:
        translate_case(source)
    except EngineBackendError:
        pytest.skip("the engine refuses the case itself")
    sections = notebook_support.load_case_sections(source)
    smoke = notebook_support._profile_sections(source, sections, "smoke", backend="engine")
    path = notebook_support.write_generated_case_toml(
        case_toml=source, sections=smoke, materials=None, run_label="smoke", root=tmp_path
    )
    assert tomllib.loads(path.read_text(encoding="utf-8"))
    translate_case(path)


# --------------------------------------------------------------------------
# petsc-ssr doctor


def _fake_installation(prefix: Path, *, revision: str, dirty: bool) -> Path:
    executable = prefix / "bin" / "slope-engine"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    manifest = prefix / "share" / "slope-stability" / "build-manifest.json"
    manifest.parent.mkdir(parents=True)
    source = {"revision": revision, "dirty": dirty}
    manifest.write_text(json.dumps({"source": source, "source_describe": "v1-3-g" + revision[:7]}), encoding="utf-8")
    return prefix


def test_doctor_compares_the_engine_with_the_submodule(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(launch, "submodule_revision", lambda *_: "a" * 40)
    same = _fake_installation(tmp_path / "same", revision="a" * 40, dirty=False)
    other = _fake_installation(tmp_path / "other", revision="b" * 40, dirty=True)

    monkeypatch.setenv(launch.PREFIX_VARIABLE, str(same))
    assert cli.main(["doctor"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["default_backend"] == backends.DEFAULT_BACKEND
    engine = payload["engine"]
    assert (engine["found"], engine["matches_submodule"], engine["dirty"]) == (True, True, False)
    assert (engine["prefix"], engine["revision"], engine["problems"]) == (str(same), "a" * 40, [])
    assert engine["describe"] == "v1-3-gaaaaaaa"

    monkeypatch.setenv(launch.PREFIX_VARIABLE, str(other))
    engine = doctor.engine_payload()
    assert (engine["matches_submodule"], engine["dirty"], len(engine["problems"])) == (False, True, 2)

    monkeypatch.setenv(launch.PREFIX_VARIABLE, str(tmp_path / "nothing"))
    engine = doctor.engine_payload()
    assert not engine["found"]
    assert "make engine" in engine["problems"][0]


# --------------------------------------------------------------------------
# Stopping.  A signal to the Python process must end the MPI job it started.


def _processes_naming(text: str) -> dict[int, str]:
    """Return the live processes with ``text`` in their command line."""
    found = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if text in command:
                found[int(entry.name)] = command
    return found


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_stops_the_child(tmp_path, number) -> None:
    """The same handling without an engine: the child ends in its own way first."""
    child = (
        "import signal, sys, time\n"
        "def stop(*_):\n    open(sys.argv[1], 'w').write('stopped'); sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('ready', flush=True)\ntime.sleep(60)\n"
    )
    parent = (
        "import os, sys\nfrom pathlib import Path\nfrom petsc_ssr.backends import run_child\n"
        "run_child([sys.executable, '-c', sys.argv[1], sys.argv[2]], cwd=Path('.'), "
        "environment=os.environ, stdout=None)\n"
    )
    marker = tmp_path / "marker"
    process = subprocess.Popen(
        [sys.executable, "-c", parent, child, str(marker)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout.readline().strip() == "ready"
        process.send_signal(number)
        # Python ends itself with the signal after an unhandled KeyboardInterrupt.
        expected = -number if number == signal.SIGINT else 128 + number
        assert process.wait(timeout=30) == expected
    finally:
        process.kill()
        process.stdout.close()
    assert marker.read_text(encoding="utf-8") == "stopped"
    assert _processes_naming(str(marker)) == {}


@pytest.mark.skipif(IN_MPI, reason="the engine cannot start inside an MPI job")
@pytest.mark.parametrize(
    ("command", "number"),
    [("run", signal.SIGTERM), ("run", signal.SIGINT), ("suite", signal.SIGTERM)],
)
def test_a_signal_ends_the_mpi_job_of_the_engine(tmp_path, command, number) -> None:
    try:
        launch.find_engine()
    except launch.EngineNotFoundError as error:
        pytest.skip(f"no engine is installed: {error}")
    if command == "run":
        arguments = ["run", str(LONG_CASE), "--output", str(tmp_path / "out"), "--layout", "2x1"]
    else:
        suite = _suite(tmp_path, LONG_CASE.parent.name)
        arguments = ["suite", "run", str(suite), "--run-root", str(tmp_path / "out")]
    arguments += ["--backend", "engine"]
    with (tmp_path / "log.txt").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "petsc_ssr.cli.main", *arguments], stdout=log, stderr=log
        )
    try:
        deadline = time.monotonic() + 120.0
        while not list(tmp_path.glob("out/**/live/journal.jsonl")):
            assert process.poll() is None, (tmp_path / "log.txt").read_text(encoding="utf-8")
            assert time.monotonic() < deadline
            time.sleep(0.1)
        engines = [text for text in _processes_naming(str(tmp_path)).values() if "slope-engine run" in text]
        assert len(engines) >= 2
        process.send_signal(number)
        code = process.wait(timeout=120)
    finally:
        # SIGTERM first: SIGKILL would leave the job running.
        backends.stop_child(process)
    assert code == 128 + number
    deadline = time.monotonic() + 10.0
    while _processes_naming(str(tmp_path)) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _processes_naming(str(tmp_path)) == {}
    assert not list(tmp_path.glob("out/**/data/run_info.json"))
