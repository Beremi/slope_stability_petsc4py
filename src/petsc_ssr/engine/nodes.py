"""Exact map from the engine's field nodes and cells to a mesh of this repository.

The engine publishes a stable id with every node value.  The id is a hash of
the mesh entity that owns the node (vertex, edge, face or cell) and of the
node's position on that entity.  This module computes the same ids for the
nodes of a rebuilt case mesh, so values are matched by identity.  Coordinates
are used once, to identify the *vertices*: both sides read them from the same
mesh file, so they must agree bit for bit.  Edge, face and interior nodes
follow from connectivity.  Anything that does not match exactly is an error.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from .policies import EngineBackendError

_FIELD_NODE_DOMAIN = b"slope-field-node-v1"
_FIELD_NODE_TAIL = struct.Struct(">IIQI")
_CHUNK = 65536

IntArray = npt.NDArray[np.int64]


class NodeMappingError(EngineBackendError):
    """The nodes or cells of the engine and of this repository do not match."""


@dataclass(frozen=True)
class PackageMesh:
    """Topology and stable ids of the mesh in a compiled engine problem."""

    vertex_ids: npt.NDArray[np.uint64]
    vertex_coordinates: npt.NDArray[np.float64]
    #: Per entity dimension k: entity ids and their k+1 sorted vertex ids.
    entities: Mapping[int, tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64]]]

    @property
    def dimension(self) -> int:
        return int(self.vertex_coordinates.shape[1])


def read_package_mesh(problem_h5: str | Path) -> PackageMesh:
    """Read the mesh identities of a compiled problem."""
    with h5py.File(problem_h5, "r") as handle:
        mesh = handle["mesh"]
        coordinates = mesh["topology/vertex_coordinates"][:]
        entities = {
            k: (
                mesh[f"entities/dimension_{k}"][:],
                mesh[f"entities/dimension_{k}_vertex_ids"][:],
            )
            for k in range(1, coordinates.shape[1] + 1)
        }
        return PackageMesh(mesh["topology/vertex_ids"][:], coordinates, entities)


def field_node_id(dimension: int, order: int, entity_id: int, slot: int) -> int:
    """Return the engine's stable id of one field node (``ss_solver_field_node_id``)."""
    payload = _FIELD_NODE_DOMAIN + _FIELD_NODE_TAIL.pack(dimension, order, entity_id, slot)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _slot_table(order: int, vertices: int) -> dict[tuple[int, ...], int]:
    """Number the interior nodes of an entity as ``ss_mesh_oriented_slot`` does.

    Keys are barycentric indices ordered by ascending stable vertex id.  An
    edge counts its second index upwards; faces and cells count the leading
    indices downwards.
    """
    if vertices == 1:
        return {(order,): 0}
    if vertices == 2:
        return {(order - b, b): b - 1 for b in range(1, order)}

    def compositions(total: int, parts: int):
        if parts == 1:
            yield (total,)
            return
        for first in range(total - parts + 1, 0, -1):
            for rest in compositions(total - first, parts - 1):
                yield (first, *rest)

    return {alpha: slot for slot, alpha in enumerate(compositions(order, vertices))}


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


def _barycentric_indices(coord: np.ndarray, elem: np.ndarray, order: int) -> IntArray:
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
        if not np.allclose(scaled, rounded, rtol=0.0, atol=1e-3):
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


def map_mesh(coord: np.ndarray, elem: np.ndarray, order: int, package: PackageMesh) -> MeshMap:
    """Identify the nodes ``coord[dim, node]`` and cells ``elem[local, cell]``.

    Raises:
        NodeMappingError: A vertex, cell or node has no unique counterpart.
    """
    coord = np.asarray(coord, dtype=np.float64)
    elem = np.asarray(elem, dtype=np.int64)
    dim, node_count = coord.shape
    if dim != package.dimension:
        raise NodeMappingError(f"The case mesh is {dim}D, the engine's is {package.dimension}D")
    vertices = np.unique(elem[: dim + 1])
    if len(vertices) != len(package.vertex_ids):
        raise NodeMappingError(
            f"The case mesh has {len(vertices)} vertices, the engine's {len(package.vertex_ids)}"
        )
    # Adding zero turns -0.0 into 0.0; the comparison is exact.
    match = _match_rows(
        package.vertex_coordinates + 0.0, coord[:, vertices].T + 0.0, "vertex coordinates"
    )
    if len(np.unique(match)) != len(match):
        raise NodeMappingError("Two vertices of the case mesh have the same coordinates")
    vertex_id = np.zeros(node_count, dtype=np.uint64)
    vertex_id[vertices] = package.vertex_ids[match]
    corner_ids = vertex_id[elem[: dim + 1]]

    owners = np.zeros(elem.shape, dtype=np.uint64)
    slots = np.zeros(elem.shape, dtype=np.int64)
    cell_ids, cell_vertices = package.entities[dim]
    cell_match = _match_rows(cell_vertices, np.sort(corner_ids, axis=0).T, "cells")
    if len(cell_match) != len(cell_ids) or len(np.unique(cell_match)) != len(cell_ids):
        raise NodeMappingError(
            f"The case mesh has {len(cell_match)} elements, the engine's {len(cell_ids)}"
        )
    entity_cache: dict[tuple[int, ...], np.ndarray] = {}
    for local, alpha in enumerate(_barycentric_indices(coord, elem, order)):
        support = tuple(int(item) for item in np.flatnonzero(alpha))
        if (alpha < 0).any():
            raise NodeMappingError("A node of the case mesh lies outside its element")
        ids = corner_ids[list(support)]
        ranks = np.argsort(ids, axis=0)
        if support not in entity_cache:
            if len(support) == 1:
                entity_cache[support] = ids[0]
            else:
                entity_ids, entity_vertices = package.entities[len(support) - 1]
                rows = np.take_along_axis(ids, ranks, axis=0).T
                entity_cache[support] = entity_ids[
                    _match_rows(entity_vertices, rows, f"{len(support)}-vertex entities")
                ]
        base = order + 1
        table = np.full(base ** len(support), -1, dtype=np.int64)
        for key, value in _slot_table(order, len(support)).items():
            table[np.ravel_multi_index(key, (base,) * len(support))] = value
        by_id = alpha[list(support)][ranks]
        owners[local] = entity_cache[support]
        slots[local] = table[np.ravel_multi_index(tuple(by_id), (base,) * len(support))]
    owner = np.zeros(node_count, dtype=np.uint64)
    slot = np.full(node_count, -1, dtype=np.int64)
    owner[elem], slot[elem] = owners, slots
    if (owner[elem] != owners).any() or (slot[elem] != slots).any():
        raise NodeMappingError("Elements of the case mesh disagree about a shared node")
    if (slot < 0).any():
        raise NodeMappingError("The case mesh has nodes that belong to no element")
    node_ids = np.fromiter(
        (
            field_node_id(dim, order, entity_id, index)
            for entity_id, index in zip(owner.tolist(), slot.tolist(), strict=True)
        ),
        dtype=np.uint64,
        count=node_count,
    )
    if len(np.unique(node_ids)) != node_count:
        raise NodeMappingError("Two nodes of the case mesh have the same identity")
    return MeshMap(node_ids, cell_ids[cell_match])
