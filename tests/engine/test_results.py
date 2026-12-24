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

import h5py
import numpy as np
import pytest

pytest.importorskip("slope_stability")

from petsc_ssr.assets import registry
from petsc_ssr.assets.registry import repository_root
from petsc_ssr.config import load_run_case_config
from petsc_ssr.engine import nodes, results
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
        self.package = read_package_mesh(self.directory / record["package"] / "problem.h5")
        self.order = int(self.config.problem.elem_type[1])
        self.map = map_mesh(self.mesh.coord, self.mesh.elem, self.order, self.package)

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
def test_a_wrong_position_on_an_entity_is_noticed(converted, monkeypatch) -> None:
    """The ids themselves guard the order of the nodes on edges, faces and cells."""
    numbering = nodes._slot_table

    def reversed_edges(order: int, vertices: int):
        table = numbering(order, vertices)
        return {key[::-1]: slot for key, slot in table.items()} if vertices == 3 else table

    # Reversed face nodes still use every id once, so only the fields show it.
    monkeypatch.setattr(nodes, "_slot_table", reversed_edges)
    wrong = map_mesh(converted.mesh.coord, converted.mesh.elem, 4, converted.package)
    displacement = wrong.nodal(*converted.engine("fields/displacement")).T
    assert _strain_mismatch(converted, displacement) > 1e-3


@pytest.mark.parametrize("converted", ["slope2d-p4-ssr"], indirect=True)
def test_unmatched_meshes_are_errors(converted) -> None:
    coord, elem, package = converted.mesh.coord, converted.mesh.elem, converted.package
    moved = coord.copy()
    moved[:, elem[0, 0]] += 1e-12
    with pytest.raises(NodeMappingError, match="vertex coordinates"):
        map_mesh(moved, elem, 4, package)
    with pytest.raises(NodeMappingError, match="equally spaced"):
        map_mesh(coord, elem[:, :], 2, package)
    fewer = replace(package, vertex_ids=package.vertex_ids[:-1])
    with pytest.raises(NodeMappingError, match="vertices"):
        map_mesh(coord, elem, 4, fewer)
    edge_ids, edge_vertices = package.entities[1]
    entities = {**package.entities, 1: (edge_ids[1:], edge_vertices[1:])}
    with pytest.raises(NodeMappingError, match="2-vertex entities"):
        map_mesh(coord, elem, 4, replace(package, entities=entities))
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
    assert npz["stats_step_newton_iterations"].sum() == len(mechanics["newton"])
    assert npz["stats_step_linear_iterations"].sum() == mechanics["linear"]["iterations"].sum()
    assert summary["total_newton_its"] == len(mechanics["newton"])
    assert summary["total_linear_its"] == mechanics["linear"]["iterations"].sum()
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


def test_times_need_the_whole_journal(tmp_path) -> None:
    source = tmp_path / "run"
    shutil.copytree(FIXTURES / "results" / "slope2d-p4-ssr", source)
    journal = source / "live" / "journal.jsonl"
    # The engine replaces a large journal by a new one that lacks the first events.
    journal.write_text("".join(journal.read_text().splitlines(keepends=True)[3:]))
    convert_run(source, tmp_path / "out")
    artifacts = notebook_support.load_run_artifacts(tmp_path / "out")
    assert artifacts.run_info["c_hotpath_summary"]["wall_time"] is None
    assert "runtime_seconds" not in artifacts.run_info["run_info"]
    assert "stats_step_solve_time" not in artifacts.npz
    assert {"wall_time", "linear_solve_time", "stats_step_solve_time"} <= set(artifacts.run_info["missing"])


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
