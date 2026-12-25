"""Conversion of engine results, tested on small stored engine runs.

``fixtures/generate.py`` says how the runs were made.  No engine is needed here.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

pytest.importorskip("slope_stability")

from petsc_ssr.assets import registry
from petsc_ssr.assets.registry import repository_root
from petsc_ssr.config import load_run_case_config
from petsc_ssr.engine import results
from petsc_ssr.engine.nodes import NodeMappingError, map_mesh, read_package_mesh
from petsc_ssr.engine.results import ResultConversionError, convert_run
from petsc_ssr.fem import assemble_strain_operator
from petsc_ssr.postprocess import rebuild_case_mesh, validate_case_mesh_alignment

sys.path.insert(0, str(repository_root() / "benchmarks" / "tools"))
import notebook_support

FIXTURES = Path(__file__).parent / "fixtures"
RUNS = ("slope2d-p4-ssr", "slope3d-p4-seepage-ssr", "slope3d-p2-seepage")
MECHANICS = RUNS[:2]


@pytest.fixture(autouse=True)
def fixture_meshes(monkeypatch):
    monkeypatch.setattr(registry, "meshes_root", lambda: FIXTURES / "meshes")


class Run:
    """A stored engine run, converted, with the engine's own arrays beside it."""

    def __init__(self, name: str, output: Path) -> None:
        self.directory = FIXTURES / "results" / name
        self.output = output
        convert_run(self.directory, output)
        self.artifacts = notebook_support.load_run_artifacts(output)
        self.config = load_run_case_config(self.directory / "input" / "case.toml", world_size=1)
        self.mesh = rebuild_case_mesh(self.config)
        record = json.loads((self.directory / "input" / "run.json").read_text())
        self.order = int(self.config.problem.elem_type[1])
        self.package = read_package_mesh(self.directory / record["package"], self.order)
        self.map = map_mesh(self.mesh.coord, self.mesh.elem, self.package)

    def engine(self, dataset: str) -> tuple[np.ndarray, np.ndarray]:
        """Return the stable ids and the terminal values of a quantity."""
        with h5py.File(self.directory / "result" / "result.h5") as handle:
            return handle[f"{dataset}/stable_ids"][:], handle[f"{dataset}/values"][-1]


@pytest.fixture
def converted(request, tmp_path) -> Run:
    return Run(request.param, tmp_path / "out")


def _strain_mismatch(run: Run, displacement: np.ndarray) -> float:
    """Compare strains of a nodal field with the engine's, relative to the largest strain.

    The engine evaluated its strains from its own nodal vector and topology, so
    they agree only if every node value belongs to the right node.
    """
    mesh = run.mesh
    cells = mesh.elem.shape[1]
    assembly = assemble_strain_operator(mesh.coord, mesh.elem, run.config.problem.elem_type, dim=mesh.dim)
    strain = (assembly.B @ displacement.reshape(-1, order="F")).reshape(assembly.n_strain, -1, cells, order="F")
    expected = run.map.cellwise(*run.engine("quadrature/strain")).transpose(2, 1, 0)
    assert strain.shape == expected.shape
    # Both use the same symmetric rule, whose points are listed in another order.
    difference = np.sort(strain, axis=1) - np.sort(expected, axis=1)
    return float(np.abs(difference).max() / np.abs(expected).max())


@pytest.mark.parametrize("converted", RUNS, indirect=True)
def test_notebook_readers_accept_the_artifacts(converted) -> None:
    artifacts = converted.artifacts
    assert notebook_support.artifact_dir_complete(converted.output)
    vtu = notebook_support.load_vtu(artifacts.vtu_path)
    np.testing.assert_allclose(vtu.points, converted.mesh.points, rtol=0, atol=1e-15)
    (cell_type, cells), = vtu.cell_blocks
    width = {("P2", 3): ("tetra10", 10), ("P4", 2): ("triangle", 3), ("P4", 3): ("tetra", 4)}
    assert (cell_type, cells.shape[1]) == width[converted.config.problem.elem_type, converted.mesh.dim]
    validate_case_mesh_alignment(converted.mesh, artifacts.npz)
    if "U" in artifacts.npz:
        exported = vtu.point_data["displacement"][:, : converted.mesh.dim].T
        np.testing.assert_allclose(exported, artifacts.npz["U"], rtol=1e-14)
    if "pore_pressure" in vtu.point_data:
        key = "pw" if "pw" in artifacts.npz else "pw_export"
        np.testing.assert_allclose(vtu.point_data["pore_pressure"], artifacts.npz[key], rtol=1e-14)
    assert artifacts.run_info["run_info"]["mpi_size"] == 1


@pytest.mark.parametrize("converted", MECHANICS, indirect=True)
def test_displacements_are_at_the_right_nodes(converted) -> None:
    displacement = converted.artifacts.npz["U"]
    assert _strain_mismatch(converted, displacement) < 1e-10
    # Exchanging two nodes, or taking the engine's order as it is, must be noticed.
    peak = int(np.linalg.norm(displacement, axis=0).argmax())
    swapped = displacement.copy()
    swapped[:, [peak, peak - 1]] = swapped[:, [peak - 1, peak]]
    assert _strain_mismatch(converted, swapped) > 1e-3
    assert _strain_mismatch(converted, converted.engine("fields/displacement")[1].T) > 1e-3


@pytest.mark.parametrize("converted", MECHANICS, indirect=True)
def test_largest_displacement_is_at_its_node(converted) -> None:
    displacement = converted.artifacts.npz["U"]
    ids, values = converted.engine("fields/displacement")
    node = int(np.linalg.norm(displacement, axis=0).argmax())
    engine_row = int(np.linalg.norm(values, axis=1).argmax())
    assert converted.map.node_ids[node] == ids[engine_row]
    np.testing.assert_array_equal(displacement[:, node], values[engine_row])
    assert np.linalg.norm(displacement[:, node]) == pytest.approx(
        converted.artifacts.npz["Umax_hist"][-1], rel=1e-14
    )


@pytest.mark.parametrize("converted", RUNS[1:], indirect=True)
def test_pressures_are_at_the_right_nodes(converted) -> None:
    from petsc_ssr.postprocess.hydro_fields import seepage_element_fields

    mesh, npz = converted.mesh, converted.artifacts.npz
    if converted.order == 2:
        # The gradient is linear in a cell, so any symmetric rule has the same mean.
        axes, reduce = [0, 1, 2], lambda values: values.mean(axis=1)
        engine = converted.map.cellwise(*converted.engine("quadrature/pressure_gradient"))
    else:
        # The engine integrates the P4 gradient with another rule.  The seepage force on
        # the soil is stored at the points used here; across gravity it is minus the gradient.
        axes, reduce = [0, 2], lambda values: np.sort(values, axis=1)
        engine = -converted.map.cellwise(*converted.engine("quadrature/coupled_body_force"))
    expected = reduce(engine.transpose(2, 1, 0)[axes])

    def mismatch(pressure: np.ndarray) -> float:
        gradient, _, _ = seepage_element_fields(
            mesh.coord, mesh.elem, converted.config.problem.elem_type, pressure
        )
        gradient = gradient.reshape(mesh.dim, -1, mesh.elem.shape[1], order="F")[axes]
        return float(np.abs(reduce(gradient) - expected).max() / np.abs(expected).max())

    pressure = npz["pw"] if "pw" in npz else npz["pw_export"]
    assert mismatch(pressure) < 1e-10
    assert mismatch(converted.engine("fields/pore_pressure")[1][:, 0]) > 1e-3


@pytest.mark.parametrize("converted", ["slope3d-p4-seepage-ssr"], indirect=True)
def test_a_wrong_position_on_an_entity_is_noticed(converted) -> None:
    """The fields prove that the published ids are at the right place on a face."""
    published = converted.package.nodes
    exchanged = {}
    for skipped in range(4):
        on_face = np.flatnonzero((published.barycentric > 0).sum(axis=1) == 3)
        on_face = on_face[published.barycentric[on_face, skipped] == 0]
        for face in np.sort(published.node_ids[:, on_face], axis=1).tolist():
            assert len(face) == 3
            exchanged.update(zip(face, (*face[1:], face[0]), strict=True))
    ids = np.vectorize(lambda item: exchanged.get(item, item), otypes=[np.uint64])(published.node_ids)
    # Every id is still used once and neighbours agree, so only the fields show it.
    package = replace(converted.package, nodes=replace(published, node_ids=ids))
    wrong = map_mesh(converted.mesh.coord, converted.mesh.elem, package)
    displacement = wrong.nodal(*converted.engine("fields/displacement")).T
    assert _strain_mismatch(converted, displacement) > 1e-3


def _package(run: Run, order: int):
    record = json.loads((run.directory / "input" / "run.json").read_text())
    return read_package_mesh(run.directory / record["package"], order)


@pytest.mark.parametrize("converted", ["slope2d-p4-ssr"], indirect=True)
def test_unmatched_meshes_are_errors(converted) -> None:
    coord, elem, package = converted.mesh.coord, converted.mesh.elem, converted.package
    moved = coord.copy()
    moved[:, elem[0, 0]] += 1e-12
    with pytest.raises(NodeMappingError, match="vertex coordinates"):
        map_mesh(moved, elem, package)
    moved = coord.copy()
    moved[:, elem[-1, 0]] += 0.01
    with pytest.raises(NodeMappingError, match="equally spaced"):
        map_mesh(moved, elem, package)
    with pytest.raises(NodeMappingError, match="have 15 nodes, P2 cells of the engine 6"):
        map_mesh(coord, elem, _package(converted, 2))
    fewer = replace(package, vertex_coordinates=package.vertex_coordinates[:-1])
    with pytest.raises(NodeMappingError, match="vertices"):
        map_mesh(coord, elem, fewer)
    cells = package.cells.copy()
    cells[0] = cells[1]
    with pytest.raises(NodeMappingError, match="cells"):
        map_mesh(coord, elem, replace(package, cells=cells))
    # One cell names another node than its neighbours do.
    shared = int(np.flatnonzero((package.nodes.barycentric == 4).any(axis=1))[0])
    ids = package.nodes.node_ids.copy()
    ids[0, shared] ^= np.uint64(1)
    with pytest.raises(NodeMappingError, match="disagree|same identity"):
        map_mesh(coord, elem, replace(package, nodes=replace(package.nodes, node_ids=ids)))
    ids, values = converted.engine("fields/displacement")
    with pytest.raises(NodeMappingError, match="field nodes"):
        converted.map.nodal(ids[:-1], values[:-1])


@pytest.mark.parametrize("converted", MECHANICS, indirect=True)
def test_histories(converted) -> None:
    npz, summary = converted.artifacts.npz, converted.artifacts.run_info["c_hotpath_summary"]
    with h5py.File(converted.directory / "result" / "result.h5") as handle:
        states = handle["states/index/rows"][:]
        history = {name: handle[f"history/{name}/rows"][:] for name in ("newton", "linear", "line_search")}
    np.testing.assert_array_equal(npz["step"], np.arange(len(states)))
    np.testing.assert_array_equal(npz["omega_hist"], states["work"])
    np.testing.assert_array_equal(npz["lambda_hist"], states["factor"])
    np.testing.assert_array_equal(npz["Umax_hist"], states["displacement_maximum"])
    # No attempt was rejected, so the accepted steps hold all mechanics iterations.
    mechanics = {name: rows[rows["role"] < 5] for name, rows in history.items()}
    # The journal counts each linear solve once.  Where an iteration solves two systems (the
    # 2D run), the history has a third row, without a time, that repeats one of them.
    journal = [
        json.loads(line) for line in (converted.directory / "live" / "journal.jsonl").read_text().splitlines()
    ]
    solves = [e for e in journal if e["event"] == "linear_end" and e["role"] < 5]
    iterations = sum(event["iterations"] for event in solves)
    recorded = mechanics["linear"]["iterations"].sum()
    assert recorded > iterations if converted.mesh.dim == 2 else recorded == iterations
    assert npz["stats_step_newton_iterations"].sum() == len(mechanics["newton"])
    assert npz["stats_step_linear_iterations"].sum() == iterations
    assert summary["total_newton_its"] == len(mechanics["newton"])
    assert summary["total_linear_its"] == iterations
    assert summary["global_dofs"] == np.count_nonzero(converted.mesh.q_mask)
    assert (npz["stats_step_solve_time"] > 0).all()
    with (converted.output / "data" / "continuation_curve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert tuple(rows[0]) == results._CURVE_COLUMNS
    assert [float(row["lambda"]) for row in rows] == npz["lambda_hist"].tolist()
    assert [float(row["omega"]) for row in rows] == npz["omega_hist"].tolist()
    assert sum(int(row["line_search_iterations"]) for row in rows) == len(mechanics["line_search"])


@pytest.mark.parametrize("converted", MECHANICS, indirect=True)
def test_missing_quantities_are_not_zero(converted) -> None:
    summary = json.loads((converted.output / "data" / "summary.json").read_text())
    missing = converted.artifacts.run_info["missing"]
    for name in results.UNAVAILABLE_MEASUREMENTS:
        assert summary[name] is None
        assert name in missing
    for name in ("stats_step_assembly_time", "stats_step_line_search_time"):
        assert name in missing
        assert name not in converted.artifacts.npz
    with (converted.output / "data" / "continuation_curve.csv").open() as stream:
        assert {row["assembly_time"] for row in csv.DictReader(stream)} == {""}
    assert "continuation_curve.csv:assembly_time" in missing


@pytest.mark.parametrize("converted", RUNS, indirect=True)
def test_times_agree_with_the_journal(converted) -> None:
    """The journal is an independent record of the same solves and phases."""
    events = [
        json.loads(line) for line in (converted.directory / "live" / "journal.jsonl").read_text().splitlines()
    ]
    phases = {event["phase"]: event["elapsed"] for event in events if event["event"] == "phase"}
    info = converted.artifacts.run_info
    # The journal has a line of its own to write between the measurements.
    margin = 1e-3 * len(events)
    assert info["run_info"]["runtime_seconds"] == pytest.approx(phases["publication"], abs=margin)
    if "analysis" not in phases:
        assert 0 < info["timings"]["linear"]["solve_time"] < phases["publication"]
        return
    summary, npz = info["c_hotpath_summary"], converted.artifacts.npz
    continuation = phases["publication"] - phases["analysis"]
    assert summary["continuation_wall_time"] == pytest.approx(continuation, abs=margin)
    with (converted.output / "data" / "continuation_curve.csv").open() as stream:
        steps = [float(row["step_wall_time"]) for row in csv.DictReader(stream)]
    assert (np.asarray(steps) > npz["stats_step_solve_time"]).all()
    assert 0.5 * continuation < sum(steps) <= continuation + margin
    assert npz["stats_step_solve_time"].sum() == pytest.approx(summary["linear_solve_time"], rel=1e-12)


def test_rejected_attempts_count_to_the_next_state() -> None:
    kinds = [("attempt_id", "u8"), ("role", "u4"), ("seconds", "f8")]
    tables = {
        "accepted": np.array([(0, 0, np.nan), (2, 0, np.nan), (3, 0, np.nan)], dtype=kinds),
        "attempt": np.array([(1, 0, 1.0), (2, 0, 2.0), (3, 0, 4.0), (4, 0, 8.0)], dtype=kinds),
        "linear": np.array(
            [(0, 5, 9.0), (1, 3, 0.1), (1, 4, 0.2), (1, 1, np.nan), (3, 1, 0.4), (4, 1, 0.8)], dtype=kinds
        ),
    }
    result = SimpleNamespace(
        timings={"setup_seconds": 0.5, "analysis_seconds": 15.0, "linear_solve_seconds": 10.5},
        history=lambda name: SimpleNamespace(rows=lambda: tables[name]),
    )
    timings = results._read_timings(result)
    assert (timings.wall, timings.continuation) == (15.5, 15.0)
    # The unloaded state of a limit-load path has no attempt; attempt 4 reached no state.
    np.testing.assert_allclose(timings.step_wall, [0.0, 3.0, 4.0])
    np.testing.assert_allclose(timings.step_linear_solve, [0.0, 0.3, 0.4])
    assert timings.analysis_linear_solve == pytest.approx(1.5)


def _seepage_history(ordinals: list[int], parents: list[int]) -> SimpleNamespace:
    kinds = [("row_id", "u8"), ("parent_row_id", "u8"), ("role", "u4"), ("ordinal", "u8"), ("residual", "f8")]
    tables = {
        # The row without a role is the solution as the mechanics used it.
        "seepage": np.array([(10 + n, 0, 6, n, 0.0) for n in ordinals] + [(99, 0, 0, 1, 0.0)], dtype=kinds),
        "newton": np.array(
            [(20 + i, parent, 6, 0, float(i)) for i, parent in enumerate(parents)] + [(50, 7, 1, 0, 0.0)],
            dtype=kinds,
        ),
    }
    return SimpleNamespace(history=lambda name: SimpleNamespace(rows=lambda: tables[name]))


def test_iterations_of_the_seepage_solve_belong_to_their_start() -> None:
    # Rows are linked by parent, so their order in the file does not matter.
    starts = results._seepage_starts(_seepage_history([1, 0, 2], [10, 12, 11, 10, 12, 12]))
    assert [rows["residual"].tolist() for rows in starts] == [[0.0, 3.0], [2.0], [1.0, 4.0, 5.0]]


@pytest.mark.parametrize("ordinals, parents", [([], []), ([0], [10, 11]), ([0, 1], [10])])
def test_seepage_iterations_without_a_start_are_refused(ordinals, parents) -> None:
    with pytest.raises(results.ResultConversionError, match="starts"):
        results._seepage_starts(_seepage_history(ordinals, parents))


def test_a_result_without_times_has_none(tmp_path, monkeypatch) -> None:
    opened = results.open_result

    def without_times(path):
        result = opened(path)
        result.timings = {}
        return result

    monkeypatch.setattr(results, "open_result", without_times)
    convert_run(FIXTURES / "results" / "slope2d-p4-ssr", tmp_path / "out")
    artifacts = notebook_support.load_run_artifacts(tmp_path / "out")
    assert artifacts.run_info["c_hotpath_summary"]["wall_time"] is None
    assert "runtime_seconds" not in artifacts.run_info["run_info"]
    assert "stats_step_solve_time" not in artifacts.npz
    assert {"wall_time", "linear_solve_time", "stats_step_solve_time"} <= set(artifacts.run_info["missing"])


def test_values_that_the_engine_did_not_obtain_are_missing(tmp_path, monkeypatch) -> None:
    """The engine writes NaN for a diagnostic without a value; that is not an error."""
    read = results._read_steps

    def without_values(result):
        steps = read(result)
        for column in (steps.convergence, steps.correction):
            column[-1] = np.nan
        return steps

    monkeypatch.setattr(results, "_read_steps", without_values)
    convert_run(FIXTURES / "results" / "slope2d-p4-ssr", tmp_path)
    summary = json.loads((tmp_path / "data" / "summary.json").read_text())
    assert summary["final_rel"] is None and summary["final_rel_correction"] is None
    with (tmp_path / "data" / "continuation_curve.csv").open() as stream:
        last = list(csv.DictReader(stream))[-1]
    assert (last["rel_residual"], last["rel_correction"]) == ("", "")


@pytest.mark.parametrize("converted", RUNS, indirect=True)
def test_manifest_names_the_engine_and_the_differences(converted) -> None:
    manifest = json.loads((converted.output / "data" / "resolved_run_manifest.json").read_text())
    record = json.loads((converted.directory / "input" / "run.json").read_text())
    assert manifest["backend"] == "engine"
    assert manifest["engine"]["source"]["revision"] == record["engine"]["source"]["revision"]
    assert manifest["catalog_case"] is None
    assert Path(manifest["differences"]) == converted.directory / "input" / "differences.json"
    assert json.loads(Path(manifest["differences"]).read_text()) is not None
    assert manifest["result"]["status"] == "succeeded"
    assert manifest["result"]["partial"] is False


@pytest.mark.parametrize("converted", ["slope2d-p4-ssr"], indirect=True)
def test_notebooks_recognise_the_case(converted) -> None:
    case = converted.directory / "input" / "case.toml"
    assert notebook_support._artifact_matches_case(converted.output, case) == (True, "ok")


def _put_finished_run(output: Path) -> None:
    convert_run(FIXTURES / "results" / "slope2d-p4-ssr", output)
    assert notebook_support.artifact_dir_complete(output)


def test_a_failed_run_leaves_no_artifacts(tmp_path) -> None:
    _put_finished_run(tmp_path)
    with pytest.raises(ResultConversionError):
        convert_run(FIXTURES / "results" / "slope2d-p2-stuck", tmp_path)
    # Notebooks write the case there before the run; it is not a result.
    assert [path.name for path in tmp_path.rglob("*") if path.is_file()] == ["generated_case.toml"]


def test_a_partial_result_keeps_the_states_before_the_failure(tmp_path) -> None:
    source = FIXTURES / "results" / "slope2d-p2-partial"
    convert_run(source, tmp_path)
    journal = [json.loads(line) for line in next(source.glob("live/*.jsonl")).read_text().splitlines()]
    accepted = [event for event in journal if event["event"] == "accepted"]
    artifacts = notebook_support.load_run_artifacts(tmp_path)
    assert list(artifacts.npz["lambda_hist"]) == [event["factor"] for event in accepted]
    # The fields are those of the last state.
    largest = np.linalg.norm(artifacts.npz["U"], axis=0).max()
    assert largest == pytest.approx(accepted[-1]["displacement_maximum"], rel=1e-12)
    summary = json.loads((tmp_path / "data" / "summary.json").read_text())
    info = json.loads((tmp_path / "data" / "run_info.json").read_text())
    manifest = json.loads((tmp_path / "data" / "resolved_run_manifest.json").read_text())
    assert summary["partial"] is info["partial"] is manifest["result"]["partial"] is True
    assert manifest["result"]["status"] == "failed_numerical"
    assert summary["stop_reason"] == "minimum_step_reached"
    assert (tmp_path / "exports" / "final_solution.vtu").is_file()
    # A notebook must not take it for the finished run of the case.
    assert not notebook_support.artifact_dir_complete(tmp_path)


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        ("cancelled", "cancelled"),
        ("failed_numerical", "failed"),
        ("succeeded", "accepted_relaxed"),
        ("succeeded", "some_new_outcome"),
    ],
)
def test_only_a_converged_result_is_converted(tmp_path, monkeypatch, status, outcome) -> None:
    opened = results.open_result

    def other_outcome(path):
        result = opened(path)
        result.status = status
        result.analysis = replace(result.analysis, outcome=outcome)
        return result

    _put_finished_run(tmp_path)
    monkeypatch.setattr(results, "open_result", other_outcome)
    with pytest.raises(ResultConversionError, match="not a converged, finished run"):
        convert_run(FIXTURES / "results" / "slope2d-p4-ssr", tmp_path)
    assert not notebook_support.artifact_dir_complete(tmp_path)
    assert not (tmp_path / "data" / "summary.json").exists()


def test_relaxed_states_are_converted_when_the_case_allows_them(tmp_path, monkeypatch) -> None:
    source = tmp_path / "run"
    shutil.copytree(FIXTURES / "results" / "slope2d-p4-ssr", source)
    path = source / json.loads((source / "input" / "run.json").read_text())["resolved_run"]
    resolved = json.loads(path.read_text())
    resolved["nonlinear"]["allow_relaxed"] = True
    path.write_text(json.dumps(resolved))
    opened = results.open_result

    def relaxed(path):
        result = opened(path)
        result.analysis = replace(result.analysis, outcome="accepted_relaxed")
        return result

    monkeypatch.setattr(results, "open_result", relaxed)
    convert_run(source, tmp_path / "out")
    assert "accepted_relaxed" in (tmp_path / "out" / "data" / "summary.json").read_text()


def test_a_result_of_another_run_is_refused(tmp_path) -> None:
    source = tmp_path / "run"
    shutil.copytree(FIXTURES / "results" / "slope2d-p4-ssr", source)
    path = source / "input" / "run.json"
    record = json.loads(path.read_text())
    record["run_id"] = "sha256:" + "0" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(ResultConversionError, match="run_id"):
        convert_run(source, tmp_path / "out")


def test_an_error_while_writing_leaves_no_artifacts(tmp_path, monkeypatch) -> None:
    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(results, "build_native_problem_manifest", fail)
    with pytest.raises(OSError, match="disk full"):
        convert_run(FIXTURES / "results" / "slope2d-p4-ssr", tmp_path)
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []
