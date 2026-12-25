"""Exact map from the engine's field nodes and cells to a mesh of this repository.

The engine stores a stable id with every node value and publishes the ids of the
nodes of each cell (``slope_stability.results.field_nodes``).  This module finds
the same cells and nodes in a rebuilt case mesh.  Coordinates are used once, to
identify the *vertices*: both sides read them from the same mesh file, so they
must agree bit for bit.  Cells follow from their vertices, and every other node
from its barycentric position in its cell.  Anything that does not match exactly
is an error.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
from slope_stability.results import FieldNodes, field_nodes

from .policies import EngineBackendError

_CHUNK = 65536

IntArray = npt.NDArray[np.int64]


class NodeMappingError(EngineBackendError):
    """The nodes or cells of the engine and of this repository do not match."""


@dataclass(frozen=True)
class PackageMesh:
    """Mesh of a compiled engine problem with the ids of its cells and field nodes."""

    vertex_coordinates: npt.NDArray[np.float64]
    #: Vertices of each cell, as rows of ``vertex_coordinates``.
    cells: IntArray
    nodes: FieldNodes

    @property
    def dimension(self) -> int:
        return int(self.vertex_coordinates.shape[1])


def read_package_mesh(package: str | Path, order: int) -> PackageMesh:
    """Read the mesh of a compiled problem and the ids of its nodes of ``order``."""
    with h5py.File(Path(package) / "problem.h5", "r") as handle:
        topology = handle["mesh/topology"]
        coordinates = topology["vertex_coordinates"][:]
        cells = topology["cells"][:].astype(np.int64)
    return PackageMesh(coordinates, cells, field_nodes(package, order))


def _match_rows(table: np.ndarray, query: np.ndarray, what: str) -> IntArray:
    """Return for each query row the index of the equal table row."""
    _, inverse = np.unique(np.concatenate((table, query)), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    position = np.full(int(inverse.max(initial=-1)) + 1, -1, dtype=np.int64)
    position[inverse[: len(table)]] = np.arange(len(table))
    if np.count_nonzero(position >= 0) != len(table):
        raise NodeMappingError(f"The engine's mesh has duplicate {what}")
    found = position[inverse[len(table) :]]
    if (found < 0).any():
        raise NodeMappingError(
            f"{np.count_nonzero(found < 0)} of {len(query)} {what} of the case mesh "
            "are not in the engine's mesh"
        )
    return found


def _barycentric_indices(
    coord: np.ndarray, elem: np.ndarray, order: int, tolerance: float
) -> IntArray:
    """Return the integer barycentric indices ``(local nodes, dim + 1)`` of the elements.

    They are derived from the geometry of every element instead of being
    assumed, and must be the same in all elements.
    """
    dim = coord.shape[0]
    reference: IntArray | None = None
    for start in range(0, elem.shape[1], _CHUNK):
        points = coord[:, elem[:, start : start + _CHUNK]].transpose(2, 1, 0)
        origin = points[:, :1, :]
        edges = (points[:, 1 : dim + 1, :] - origin).transpose(0, 2, 1)
        try:
            local = np.linalg.solve(edges, (points - origin).transpose(0, 2, 1))
        except np.linalg.LinAlgError as error:
            raise NodeMappingError("The case mesh has a degenerate element") from error
        scaled = np.concatenate((1.0 - local.sum(axis=1, keepdims=True), local), axis=1) * order
        rounded = np.rint(scaled)
        if not np.allclose(scaled, rounded, rtol=0.0, atol=tolerance):
            raise NodeMappingError(
                f"The nodes of the case mesh are not at the equally spaced P{order} positions"
            )
        indices = rounded.astype(np.int64).transpose(0, 2, 1)
        if reference is None:
            reference = indices[0]
        if (indices != reference).any():
            raise NodeMappingError("The local node order differs between elements of the case mesh")
    if reference is None:
        raise NodeMappingError("The case mesh has no elements")
    return reference


@dataclass(frozen=True)
class MeshMap:
    """Stable engine ids of the nodes and elements of a case mesh."""

    node_ids: npt.NDArray[np.uint64]
    cell_ids: npt.NDArray[np.uint64]

    def nodal(self, stable_ids: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Reorder engine values, one row per node, to the case mesh's nodes."""
        return values[_positions(self.node_ids, stable_ids, "field nodes")]

    def cellwise(self, stable_ids: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Reorder engine values, one row per cell, to the case mesh's elements."""
        return values[_positions(self.cell_ids, stable_ids, "cells")]


def _positions(wanted: np.ndarray, available: np.ndarray, what: str) -> IntArray:
    available = np.asarray(available, dtype=np.uint64)
    order = np.argsort(available, kind="stable")
    if wanted.shape != available.shape or not np.array_equal(np.sort(wanted), available[order]):
        raise NodeMappingError(
            f"The engine's {len(available)} {what} are not the {len(wanted)} {what} of the "
            "case mesh; the field cannot be converted"
        )
    return order[np.searchsorted(available, wanted, sorter=order)]


def map_mesh(
    coord: np.ndarray, elem: np.ndarray, package: PackageMesh, *, curved: bool = False
) -> MeshMap:
    """Identify the nodes ``coord[dim, node]`` and cells ``elem[local, cell]``.

    With ``curved`` the nodes of a cell may lie up to a fifth of their spacing off the
    positions that they have in a straight cell.

    Raises:
        NodeMappingError: A vertex, cell or node has no unique counterpart.
    """
    coord = np.asarray(coord, dtype=np.float64)
    elem = np.asarray(elem, dtype=np.int64)
    dim, node_count = coord.shape
    if dim != package.dimension:
        raise NodeMappingError(f"The case mesh is {dim}D, the engine's is {package.dimension}D")
    vertices = np.unique(elem[: dim + 1])
    if len(vertices) != len(package.vertex_coordinates):
        raise NodeMappingError(
            f"The case mesh has {len(vertices)} vertices, "
            f"the engine's {len(package.vertex_coordinates)}"
        )
    # Adding zero turns -0.0 into 0.0; the comparison is exact.
    match = _match_rows(
        package.vertex_coordinates + 0.0, coord[:, vertices].T + 0.0, "vertex coordinates"
    )
    if len(np.unique(match)) != len(match):
        raise NodeMappingError("Two vertices of the case mesh have the same coordinates")
    engine_vertex = np.full(node_count, -1, dtype=np.int64)
    engine_vertex[vertices] = match
    corners = engine_vertex[elem[: dim + 1]].T

    cell = _match_rows(np.sort(package.cells, axis=1), np.sort(corners, axis=1), "cells")
    if len(cell) != len(package.cells) or len(np.unique(cell)) != len(package.cells):
        raise NodeMappingError(
            f"The case mesh has {len(cell)} elements, the engine's {len(package.cells)}"
        )
    # Corner of the case element that is corner k of the engine's cell.
    corner = np.argmax(corners[:, None, :] == package.cells[cell][:, :, None], axis=2)

    order = package.nodes.order
    local_node = {tuple(row): local for local, row in enumerate(package.nodes.barycentric.tolist())}
    if len(local_node) != elem.shape[0]:
        raise NodeMappingError(
            f"The elements of the case mesh have {elem.shape[0]} nodes, "
            f"P{order} cells of the engine {len(local_node)}"
        )
    table = np.full((order + 1,) * (dim + 1), -1, dtype=np.int64)
    for index, local in local_node.items():
        table[index] = local
    ids = np.zeros(elem.shape, dtype=np.uint64)
    for local, position in enumerate(_barycentric_indices(coord, elem, order, 0.2 if curved else 1e-3)):
        if (position < 0).any():
            raise NodeMappingError("A node of the case mesh lies outside its element")
        ids[local] = package.nodes.node_ids[cell, table[tuple(position[corner].T)]]
    node_ids = np.zeros(node_count, dtype=np.uint64)
    node_ids[elem] = ids
    if (node_ids[elem] != ids).any():
        raise NodeMappingError("Elements of the case mesh disagree about a shared node")
    if len(np.unique(elem)) != node_count:
        raise NodeMappingError("The case mesh has nodes that belong to no element")
    if len(np.unique(node_ids)) != node_count:
        raise NodeMappingError("Two nodes of the case mesh have the same identity")
    return MeshMap(node_ids, package.nodes.cell_ids[cell])
