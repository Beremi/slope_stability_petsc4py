"""Make the small meshes and the stored engine runs of ``tests/engine``.

    make engine                                   # once
    python tests/engine/fixtures/generate.py      # rewrites meshes/ and results/
    python tests/engine/fixtures/generate.py NAME...   # rewrites these runs only

The runs are real engine runs (one MPI rank, one thread) of the case files in
``cases/`` on meshes of 12 triangles and 12 tetrahedra.  They exist so that the
conversion of results can be tested without an engine.  The stored files are the
engine's own output; only the machine's paths in ``input/run.json`` are replaced.
The engine that was used is recorded there, under ``engine.source``.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from itertools import permutations, product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = ("slope2d-p4-ssr", "slope3d-p4-seepage-ssr", "slope3d-p2-seepage", "slope2d-p2-stuck",
        "slope2d-p2-partial")
#: Engine settings of single runs.  So few Newton iterations fail near the limit of the strength.
SETTINGS = {"slope2d-p2-partial": {"nonlinear.maximum_iterations": 2}}


def _mesh(cells: tuple[int, ...], size: tuple[float, ...], seed: int):
    """Return vertices and simplices of a slanted box, numbered irregularly."""
    dim = len(cells)
    rng = np.random.default_rng(seed)
    shape = tuple(n + 1 for n in cells)
    grid = np.stack(np.meshgrid(*(np.linspace(0, s, n) for s, n in zip(size, shape, strict=True)),
                                indexing="ij"), axis=-1).reshape(-1, dim)  # fmt: skip
    grid[:, 0] *= 1.0 - 0.4 * grid[:, 1] / size[1]
    simplices = []
    for corner in product(*(range(n) for n in cells)):
        for path in permutations(range(dim)):
            position = np.array(corner)
            nodes = [np.ravel_multi_index(position, shape)]
            for axis in path:
                position[axis] += 1
                nodes.append(np.ravel_multi_index(position, shape))
            simplices.append(nodes)
    number = rng.permutation(len(grid))
    points = np.empty_like(grid)
    points[number] = grid
    elements = []
    for nodes in rng.permutation(np.asarray(simplices)):
        nodes = number[rng.permutation(nodes)]
        if np.linalg.det(points[nodes[1:]] - points[nodes[0]]) < 0:
            nodes[[0, 1]] = nodes[[1, 0]]
        elements.append(nodes)
    return points, np.asarray(elements)


def _write_msh(path: Path, points: np.ndarray, elements: np.ndarray, sides: dict, sets: dict) -> None:
    dim = points.shape[1]
    faces: dict[tuple[int, ...], int] = {}
    for element in elements:
        for skip in range(dim + 1):
            face = tuple(sorted(np.delete(element, skip).tolist()))
            faces[face] = faces.get(face, 0) + 1
    outer = [face for face, count in faces.items() if count == 1]
    # (dimension, name, element type, elements), one mesh entity each
    blocks = [
        (0, f"nodeset:{name}", 15, [(int(n),) for n in np.flatnonzero(rule(points))])
        for name, rule in sets.items()
    ]
    left = set(outer)
    for name, rule in sides.items():
        chosen = [face for face in outer if face in left and rule(points[list(face)]).all()]
        left -= set(chosen)
        blocks.append((dim - 1, f"boundary:{name}", {2: 1, 3: 2}[dim], chosen))
    assert not left
    blocks.append((dim, "region:soil", {2: 2, 3: 4}[dim], [tuple(e) for e in elements.tolist()]))
    tags = [sum(b[0] == block[0] for b in blocks[: i + 1]) for i, block in enumerate(blocks)]
    full = np.zeros((len(points), 3))
    full[:, :dim] = points
    box = " ".join(repr(float(v)) for v in (*full.min(axis=0), *full.max(axis=0)))
    lines = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(blocks))]
    lines += [f'{b[0]} {tag} "{b[1]}"' for b, tag in zip(blocks, tags, strict=True)]
    lines += ["$EndPhysicalNames", "$Entities", " ".join(str(sum(b[0] == k for b in blocks)) for k in range(4))]
    for block, tag in zip(blocks, tags, strict=True):
        lines.append(f"{tag} 0 0 0 1 {tag}" if block[0] == 0 else f"{tag} {box} 1 {tag} 0")
    count = len(points)
    lines += ["$EndEntities", "$Nodes", f"1 {count} 1 {count}", f"{dim} 1 0 {count}"]
    lines += [str(i + 1) for i in range(count)]
    lines += [" ".join(repr(float(v)) for v in row) for row in full]
    total = sum(len(b[3]) for b in blocks)
    lines += ["$EndNodes", "$Elements", f"{len(blocks)} {total} 1 {total}"]
    element_tag = 0
    for block, tag in zip(blocks, tags, strict=True):
        lines.append(f"{block[0]} {tag} {block[2]} {len(block[3])}")
        for nodes in block[3]:
            element_tag += 1
            lines.append(" ".join(str(v) for v in (element_tag, *(n + 1 for n in nodes))))
    lines += ["$EndElements", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_meshes() -> None:
    def at(axis: int, value: float):
        return lambda p: np.isclose(p[:, axis], value)

    points, elements = _mesh((3, 2), (3.0, 2.0), seed=2)
    _write_msh(
        HERE / "meshes" / "tiny_slope_2d" / "default.msh", points, elements,
        sides={"base": at(1, 0.0), "left": at(0, 0.0), "surface": lambda p: np.full(len(p), True)},
        sets={"left": at(0, 0.0), "base": at(1, 0.0)},
    )  # fmt: skip
    points, elements = _mesh((2, 1, 1), (3.0, 2.0, 1.5), seed=3)
    _write_msh(
        HERE / "meshes" / "tiny_slope_3d" / "default.msh", points, elements,
        sides={
            "base": at(1, 0.0), "x_min": at(0, 0.0), "z_min": at(2, 0.0), "z_max": at(2, 1.5),
            "surface": lambda p: np.full(len(p), True),
        },
        sets={
            "x_lock": at(0, 0.0), "base": at(1, 0.0),
            "z_lock": lambda p: np.isclose(p[:, 2], 0.0) | np.isclose(p[:, 2], 1.5),
            "head_dry": lambda p: np.isclose(p[:, 0], 3.0 * (1 - 0.2 * p[:, 1])),
            "head_wet": at(0, 0.0),
        },
    )  # fmt: skip


def write_runs(names: Sequence[str] = RUNS) -> None:
    from petsc_ssr.assets import registry
    from petsc_ssr.engine import find_engine, prepare_run, translate_case

    registry.meshes_root = lambda: HERE / "meshes"
    engine = find_engine()
    for name in names:
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch) / name
            run = prepare_run(
                translate_case(HERE / "cases" / f"{name}.toml", settings=SETTINGS.get(name)),
                engine=engine, layout="1x1", directory=directory, progress=False,
            )  # fmt: skip
            outcome = run.start()
            # The stuck run fails without a result, the partial one leaves its accepted states.
            if (outcome.succeeded, outcome.partial) != (
                not name.endswith(("-stuck", "-partial")), name.endswith("-partial")
            ):
                raise SystemExit(f"{name}: {outcome.status}")
            record_path = directory / "input" / "run.json"
            text = json.dumps(json.loads(record_path.read_text(encoding="utf-8")), indent=2) + "\n"
            for old, new in (
                (str(directory), "<run>"),
                (str(engine.prefix), "<engine>"),
                (str(HERE), "tests/engine/fixtures"),
            ):
                text = text.replace(old, new)
            record_path.write_text(text, encoding="utf-8")
            target = HERE / "results" / name
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(directory, target)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        write_meshes()
    write_runs(sys.argv[1:] or RUNS)
