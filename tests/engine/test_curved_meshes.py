"""Meshes with quadratic cells: their shape, and the identification of their nodes."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

pytest.importorskip("slope_stability", reason="the engine's Python package is not installed")
meshio = pytest.importorskip("meshio")

from slope_stability.compile import compile_problem

from petsc_ssr.assets.registry import repository_root
from petsc_ssr.assets.support.canonical_gmsh import (
    build_solver_mesh,
    load_canonical_gmsh_mesh,
)
from petsc_ssr.engine import documents, translate_case
from petsc_ssr.engine.launch import import_asset_mesh
from petsc_ssr.engine.nodes import NodeMappingError, map_mesh, read_package_mesh

MESHES = repository_root() / "meshes"
CURVED = [(MESHES / "2d_homo_slope/structured_h1.0.msh", 2), (MESHES / "3d_homo_slope/structured_h1.0.msh", 3)]


def _solver_mesh(path: Path, dim: int, element: str):
    canonical = load_canonical_gmsh_mesh(path, dimension=dim)
    sides = {name: number for number, name in enumerate(canonical.boundary_groups)}
    return build_solver_mesh(
        canonical, elem_type=element, region_id_by_name={"slope_mass": 0}, boundary_id_by_name=sides
    )


def _sorted_rows(points: np.ndarray) -> np.ndarray:
    points = np.round(points, 9) + 0.0
    return points[np.lexsort(points.T)]


@pytest.mark.parametrize(("path", "dim"), CURVED)
def test_p2_nodes_are_the_nodes_of_the_file(path: Path, dim: int) -> None:
    mesh = _solver_mesh(path, dim, "P2")
    points = _sorted_rows(meshio.read(path).points[:, :dim])
    np.testing.assert_array_equal(_sorted_rows(mesh.coord.T), points)
    # The meshes are really curved: some edge nodes are not in the middle of their edge.
    assert np.abs(load_canonical_gmsh_mesh(path, dimension=dim).edge_offsets).max() > 0.01


@pytest.mark.parametrize("element", ["P2", "P4"])
def test_nodes_follow_the_quadratic_shape(element: str) -> None:
    """P4 nodes lie where the quadratic map of the file's cell takes them."""
    path, dim = CURVED[0]
    p2, mesh = _solver_mesh(path, dim, "P2"), _solver_mesh(path, dim, element)
    np.testing.assert_array_equal(p2.elem[:3], mesh.elem[:3])
    corners = mesh.coord[:, mesh.elem[:3]]
    canonical = load_canonical_gmsh_mesh(path, dimension=dim)
    offset = {
        tuple(pair): way for pair, way in zip(canonical.edge_nodes.T.tolist(), canonical.edge_offsets.T, strict=True)
    }
    order = int(element[1])
    for cell in range(0, mesh.elem.shape[1], 97):
        a, b, c = corners[:, :, cell].T
        bends = [
            offset.get(tuple(sorted(mesh.elem[list(edge), cell].tolist())))
            for edge in ((0, 1), (1, 2), (0, 2))
        ]
        expected = []
        for i in range(order + 1):
            for j in range(order + 1 - i):
                l1, l2 = i / order, j / order
                l0 = 1.0 - l1 - l2
                shape = (4 * l0 * l1, 4 * l1 * l2, 4 * l0 * l2)
                point = l0 * a + l1 * b + l2 * c
                expected.append(point + sum(s * w for s, w in zip(shape, bends, strict=True)))
        found = mesh.coord[:, mesh.elem[:, cell]].T
        np.testing.assert_allclose(_sorted_rows(found), _sorted_rows(np.array(expected)), atol=2e-9)


def test_a_node_gets_the_id_that_the_engine_has_at_its_place(tmp_path: Path) -> None:
    case = translate_case(repository_root() / "benchmarks/matlab-v1.0.0/v1-2d-homo-ssr-direct/case.toml")
    package = compile_problem(
        asset=case.asset, case=case.case, destination=tmp_path / "packages",
        mesh=import_asset_mesh(case.asset, case.mesh_path),
    ).path  # fmt: skip
    path, dim = CURVED[0]
    mesh = _solver_mesh(path, dim, "P2")
    published = read_package_mesh(package, 2)
    mapped = map_mesh(mesh.coord, mesh.elem, published, curved=True)
    # The package has the coordinates of its quadratic cells, node by node.
    with h5py.File(package / "problem.h5", "r") as handle:
        nodes = handle["mesh/coordinates/connectivity"][:]
        positions = handle["mesh/coordinates/barycentric_functionals"][:]
        ids = handle["mesh/coordinates/functional_ids"][:]
        values = handle["mesh/coordinates/values"][:]
    if nodes.max() >= len(ids):  # The connectivity holds ids, not rows.
        nodes = np.argsort(ids)[np.searchsorted(np.sort(ids), nodes)]
    place = {}
    for local, position in enumerate(published.nodes.barycentric):
        column = int(np.flatnonzero((positions == position).all(axis=1) | (2 * positions == position).all(axis=1))[0])
        place.update(zip(published.nodes.node_ids[:, local].tolist(), values[nodes[:, column]], strict=True))
    engine = np.array([place[item] for item in mapped.node_ids.tolist()])
    np.testing.assert_allclose(engine, mesh.coord.T, rtol=0, atol=1e-12)
    with pytest.raises(NodeMappingError, match="equally spaced"):
        map_mesh(mesh.coord, mesh.elem, published)


def test_the_asset_document_has_the_order_of_the_mesh(tmp_path: Path) -> None:
    for variant, order in (("structured_h1.0", 2), ("h1.0", 1)):
        document, _ = documents.translate_asset("2d_homo_slope", variant, catalog_directory=tmp_path)
        assert document.coordinate_order == order
        assert document.identity.name == f"asset.2d_homo_slope.{variant}.g{order}"
