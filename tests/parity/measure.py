#!/usr/bin/env python3
"""Measure the parity of finished runs and write the record and the table.

    python tests/parity/measure.py measure --runs DIR [--stored DIR]
    python tests/parity/measure.py table

``measure`` reads runs that ``petsc-ssr run`` left below ``--runs``:

    legacy/<case>          the legacy backend
    engine/<case>          the engine with the same ``--omega-max`` as the legacy run
    engine-main/<case>     the engine with a work reached by the stored run of ``main``
    engine-catalog/<case>  the engine with the unchanged case file
    engine-ranks/<RxT>/<case>  the same with another number of MPI ranks
    engine-smoke/<case>    the engine with a step limit, a smoke run
    main/<case>.npz        ``data/petsc_run.npz`` as committed on the branch ``main``

It compares ``engine`` (or ``engine-catalog``, if there is no ``engine`` run) with
``legacy``, ``engine-main`` (or one of the others) with ``main``, and
``engine-catalog`` with the engine results of November 2026 below ``--stored`` and
with ``engine-ranks``.  The ends of the limit loads in ``engine-catalog`` and
``engine-ranks`` go to the section ``limit_loads``.  Differences go to ``record.json``;
rows of cases without a run stay.  Limits and causes are written there by hand; a new row has neither and fails the tests until someone has
explained it.

``table`` renders the record into ``docs/engine-parity.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from comparison import (
    SAME_WORK,
    Curve,
    artifact_curve,
    artifact_field,
    compare_engine_fields,
    compare_factors,
    compare_states,
    engine_curve,
    relative_l2,
)

RECORD = HERE / "record.json"
DOCUMENT = HERE.parents[1] / "docs" / "engine-parity.md"
BEGIN, END = "<!-- table: {} -->", "<!-- end of table: {} -->"

#: Names of the quantities in the record and in the document.
FACTOR_END = "factor, last state"
FACTOR_CURVE = "factor, along the curve"
DISPLACEMENT_END = "displacement, last state"
PRESSURE = "pore pressure"
LARGEST_DISPLACEMENT = "largest displacement, last state"
FLUX = "Darcy velocity, saturated cells"
STATES_FACTOR = "factor, every state"
STATES_WORK = "work, every state"
STATES_DISPLACEMENT = "displacement, every state"

PRESSURE_SORTED = "pore pressure, sorted values"

SECONDS_PER_DAY = 86400.0

#: Cases for which ``main`` kept the node order of the mesh file (``node_ordering = "original"``).
MAIN_KEEPS_NODES = {"2d-franz-dam-ssr", "2d-luzec-ssr"}

#: Benchmark cases and their numbers in the engine's catalog.
CATALOG_CASES = {
    "2d-franz-dam-ssr": "CASE-001",
    "2d-homogeneous-ll": "CASE-002",
    "2d-homogeneous-ssr": "CASE-003",
    "2d-kozinec-ll": "CASE-004",
    "2d-kozinec-ssr": "CASE-005",
    "2d-luzec-ssr": "CASE-006",
    "2d-sloan2013-seepage": "CASE-007",
    "3d-heterogeneous-ll": "CASE-008",
    "3d-heterogeneous-seepage": "CASE-009",
    "3d-heterogeneous-seepage-ssr-comsol": "CASE-010",
    "3d-heterogeneous-ssr-p2": "CASE-011",
    "3d-heterogeneous-ssr-p4": "CASE-012",
    "3d-heterogeneous-ssr-p4-legacy-rollers": "CASE-013",
    "3d-homogeneous-ll": "CASE-014",
    "3d-homogeneous-seepage-ssr-concave": "CASE-015",
    "3d-homogeneous-ssr-default": "CASE-016",
    "3d-homogeneous-ssr-p2": "CASE-017",
    "3d-homogeneous-ssr-p2-legacy-rollers": "CASE-018",
    "3d-homogeneous-ssr-p4": "CASE-019",
    "3d-siopt-ll": "CASE-020",
    "3d-siopt-ssr": "CASE-021",
}


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _finished(directory: Path) -> bool:
    path = directory / "data" / "run_info.json"
    return path.is_file() and _json(path).get("partial") is not True


def _pressure(directory: Path) -> np.ndarray | None:
    for path in (directory, directory / "hydro_prepass"):
        file = path / "data" / "petsc_run.npz"
        if not file.is_file():
            continue
        with np.load(file, allow_pickle=True) as arrays:
            for key in ("pore_pressure_export", "pw_export", "pw"):
                if key in arrays.files and arrays[key].size:
                    return np.array(arrays[key], dtype=float)
    return None


def compare_with_legacy(engine: Path, legacy: Path) -> dict[str, dict[str, Any]]:
    """Compare two runs of one case by their converted artifacts."""
    found: dict[str, dict[str, Any]] = {}
    with np.load(engine / "data" / "petsc_run.npz", allow_pickle=True) as arrays:
        mechanics = "omega_hist" in arrays.files
    if mechanics:
        ours, theirs = artifact_curve(engine), artifact_curve(legacy)
        factors = compare_factors(ours, theirs)
        found[FACTOR_CURVE] = {
            "difference": factors.largest,
            "at_work": factors.at_work,
            "interpolation": factors.interpolation,
        }
        if factors.end is not None:
            found[FACTOR_END] = {"difference": factors.end, "at_work": factors.common[1]}
            found[DISPLACEMENT_END] = {
                "difference": relative_l2(artifact_field(engine, "U"), artifact_field(legacy, "U")),
                "at_work": factors.common[1],
            }
    pressures = _pressure(engine), _pressure(legacy)
    if all(item is not None for item in pressures):
        found[PRESSURE] = {"difference": relative_l2(*pressures)}
    return found


def compare_with_main(engine: Path, stored: Path) -> dict[str, dict[str, Any]]:
    """Compare a run with a committed result of ``main``.

    The nodes of most of those files are permuted and the files have no coordinates.
    Then only the size of the largest displacement and sorted pressures can be compared.
    """
    found: dict[str, dict[str, Any]] = {}
    with np.load(stored, allow_pickle=True) as arrays:
        reference = {name: arrays[name] for name in arrays.files}
    with np.load(engine / "data" / "petsc_run.npz", allow_pickle=True) as arrays:
        displacement = np.array(arrays["U"]) if "U" in arrays.files else None
    if displacement is not None:
        ours = artifact_curve(engine)
        theirs = Curve.of(reference["omega_hist"], reference["lambda_hist"])
        factors = compare_factors(ours, theirs)
        work = factors.common[1]
        found[FACTOR_CURVE] = {
            "difference": factors.largest,
            "at_work": factors.at_work,
            "interpolation": factors.interpolation,
        }
        ends = [float(np.interp(work, curve.work, curve.factor)) for curve in (ours, theirs)]
        found[FACTOR_END] = {"difference": abs(ends[0] - ends[1]) / ends[1], "at_work": work}
        state = int(np.abs(theirs.work - ours.work[-1]).argmin())
        if abs(theirs.work[state] - ours.work[-1]) <= SAME_WORK * work:
            field = reference["step_U"][state]
            if engine.name in MAIN_KEEPS_NODES:
                name, difference = DISPLACEMENT_END, relative_l2(displacement, field)
            else:
                largest = [float(np.linalg.norm(item, axis=0).max()) for item in (displacement, field)]
                name, difference = LARGEST_DISPLACEMENT, abs(largest[0] / largest[1] - 1)
            found[name] = {"difference": difference, "at_work": work}
    pressure = _pressure(engine)
    for key in ("pw", "seepage_pw"):
        if pressure is not None and key in reference:
            other = np.asarray(reference[key], dtype=float).reshape(-1)
            if not np.allclose(pressure == 0, other == 0):  # permuted: compare the sorted values
                pressure, other = np.sort(pressure), np.sort(other)
                found[PRESSURE_SORTED] = {"difference": relative_l2(pressure, other)}
            else:
                found[PRESSURE] = {"difference": relative_l2(pressure, other)}
            break
    return found


def compare_velocity(engine: Path, stored: Path, water_unit_weight: float) -> float:
    """Compare cell averages of the Darcy velocity where every point is saturated.

    ``main`` stores the pressure gradient but no velocity.  It follows with the
    conductivity of the mesh asset, which is in m/day in the Luzec case; the engine
    works in m/s.
    """
    import h5py

    from petsc_ssr.assets import load_problem_asset
    from petsc_ssr.config.case_schema import load_run_case_config
    from petsc_ssr.engine.nodes import map_mesh, read_package_mesh
    from petsc_ssr.engine.results import rebuild_case_mesh
    from petsc_ssr.fem import quadrature_volume_2d

    config = load_run_case_config(engine / "engine" / "input" / "case.toml", world_size=1)
    mesh = rebuild_case_mesh(config, mpi_size=1)
    conductivity = np.asarray(load_problem_asset(config.problem.asset).hydraulic_conductivity())
    with np.load(stored, allow_pickle=True) as arrays:
        gradient, pressure = arrays["grad_p"], np.asarray(arrays["pw"]).reshape(-1)
    cells = mesh.elem.shape[1]
    weights = quadrature_volume_2d(config.problem.elem_type)[1]
    weights = weights / weights.sum()
    driving = gradient.reshape(2, cells, len(weights)) @ weights / water_unit_weight
    driving[1] += 1.0
    theirs = (-conductivity[mesh.material_id] * driving).T / SECONDS_PER_DAY

    package = engine / "engine" / _json(engine / "engine" / "input" / "run.json")["package"]
    order = int(config.problem.elem_type[1:])
    ids = map_mesh(mesh.coord, mesh.elem, read_package_mesh(package, order))
    with h5py.File(engine / "engine" / "result" / "result.h5") as handle:
        group = handle["quadrature/darcy_velocity"]
        # Points of one rule may be numbered differently; compare cell averages.
        ours = ids.cellwise(group["stable_ids"][:], np.einsum("cqk,q->ck", group["values"][-1], weights))
    corners = mesh.coord[:, mesh.elem[:3]]
    shortest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=0).min(axis=0)
    # Below this pressure both solvers reduce the conductivity.
    saturated = (pressure[mesh.elem] >= water_unit_weight * shortest / 2).all(axis=0)
    return relative_l2(ours[saturated], theirs[saturated])


def compare_with_stored(result: Path, stored: Path, *, smoke: bool = False) -> dict[str, dict[str, Any]]:
    """Compare two engine results of one catalog case state by state.

    A smoke run ends early; it is compared with the first states of the other one.
    If the runs accepted different states, their curves and last states are compared.
    """
    import h5py

    found: dict[str, dict[str, Any]] = {}
    with h5py.File(result) as handle:
        fields = set(handle["fields"])
        states = len(handle["states/index/rows"])
    if states > 1:
        reference = engine_curve(stored)
        if smoke:
            reference = Curve.of(reference.work[:states], reference.factor[:states])
        ours = engine_curve(result)
        if ours.work.size != reference.work.size:
            return _compare_paths(result, stored, ours, reference)
        work, factor = compare_states(ours, reference)
        found[STATES_WORK] = {"difference": work}
        found[STATES_FACTOR] = {"difference": factor}
    for name, quantity in ((STATES_DISPLACEMENT, "displacement"), (PRESSURE, "pore_pressure")):
        if quantity in fields:
            found[name] = {"difference": compare_engine_fields(result, stored, quantity)}
    return found


def _compare_paths(result: Path, stored: Path, ours: Curve, reference: Curve) -> dict[str, dict[str, Any]]:
    """Compare two paths with different states: the curves, and the last states at equal work."""
    factors = compare_factors(ours, reference)
    found: dict[str, dict[str, Any]] = {
        FACTOR_CURVE: {
            "difference": factors.largest,
            "at_work": factors.at_work,
            "interpolation": factors.interpolation,
        }
    }
    if factors.end is not None:
        found[FACTOR_END] = {"difference": factors.end, "at_work": factors.common[1]}
        found[DISPLACEMENT_END] = {"difference": compare_engine_fields(result, stored, "displacement", last=True)}
    return found


def limit_load_end(run: Path) -> dict[str, Any]:
    """Return where a limit load ended, and why."""
    engine = run / "engine"
    curve, result = engine_curve(engine / "result" / "result.h5"), _json(engine / "result" / "result.json")
    launched = _json(engine / "input" / "run.json")
    return {
        "factor": float(curve.factor[-1]), "work": float(curve.work[-1]), "states": int(curve.work.size),
        "stop_reason": result["terminal_status"]["stop_reason"],
        "layout": f"{launched['layout']['ranks']}x{launched['layout']['threads']}",
        "revision": launched["engine"]["source"]["revision"],
    }  # fmt: skip


def compare_rank_counts(run: Path, others: list[Path]) -> dict[str, dict[str, Any]]:
    """Return for each quantity the largest difference between ``run`` and the others."""
    result = Path("engine") / "result" / "result.h5"
    each = [compare_with_stored(other / result, run / result) for other in others]
    return {name: max((found[name] for found in each), key=lambda item: item["difference"]) for name in each[0]}


def _stored_result(root: Path, catalog_case: str) -> Path | None:
    name = catalog_case.lower()
    found = [
        path
        for path in sorted(root.glob("*/results/*/result.h5")) + sorted(root.glob(".runs*/results/*/result.h5"))
        if path.parent.name.startswith(name) and not path.parent.name.endswith("-p4")
    ]
    return found[0] if found else None


def _curve(curve: Any) -> dict[str, list[float]]:
    return {"work": curve.work.tolist(), "factor": curve.factor.tolist()}


def _run(runs: Path, sources: tuple[str, ...], case: str) -> Path | None:
    return next((runs / name / case for name in sources if _finished(runs / name / case)), None)


def measure(runs: Path, stored: Path | None, record: dict[str, Any]) -> None:
    """Replace the measured values of the record; keep its limits and causes."""
    old = {(row["comparison"], row["case"], row["quantity"]): row for row in record["rows"]}
    excluded = {(item["comparison"], item["case"]) for item in record["exclusions"]}
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    measured: set[tuple[str, str]] = set()

    def put(comparison: str, directory: Path, values: dict[str, dict[str, Any]], layouts: str | None = None) -> None:
        manifest = _json(directory / "data" / "resolved_run_manifest.json")
        layout = _json(directory / "engine" / "input" / "run.json")["layout"]
        measured.add((comparison, directory.name))
        for quantity, value in values.items():
            key = (comparison, directory.name, quantity)
            kept = old.get(key, {})
            rows[key] = {
                "comparison": comparison,
                "case": directory.name,
                "catalog_case": manifest["catalog_case"] or CATALOG_CASES[directory.name],
                "element": _json(directory / "data" / "run_info.json")["params"]["elem_type"],
                "layout": layouts or f"{layout['ranks']}x{layout['threads']}",
                "quantity": quantity,
                **value,
                "limit": kept.get("limit"),
                "cause": kept.get("cause"),
                "open": kept.get("open", False),
                "smoke": directory.parent.name == "engine-smoke",
            }

    for case, stored_name in CATALOG_CASES.items():
        curves: dict[str, Any] = {}
        run, legacy = _run(runs, ("engine", "engine-catalog"), case), runs / "legacy" / case
        if ("legacy", case) not in excluded and run is not None and _finished(legacy):
            put("legacy", run, compare_with_legacy(run, legacy))
            # Both runs were given this limit; None is the limit of the case file.
            curves["omega_max"] = None
            if run.parent.name == "engine":
                curves["omega_max"] = float(artifact_curve(run).work[-1])
        run, reference = _run(runs, ("engine-main", "engine-catalog", "engine"), case), runs / "main" / f"{case}.npz"
        if ("main", case) not in excluded and run is not None and reference.is_file():
            values = compare_with_main(run, reference)
            if case == "2d-luzec-ssr":
                values[FLUX] = {"difference": compare_velocity(run, reference, 9.81)}
            put("main", run, values)
        run = _run(runs, ("engine-catalog", "engine-smoke"), case)
        reference = _stored_result(stored, stored_name) if stored is not None else None
        if ("stored", case) not in excluded and run is not None and reference is not None:
            smoke = run.parent.name == "engine-smoke"
            values = compare_with_stored(run / "engine" / "result" / "result.h5", reference, smoke=smoke)
            put("stored", run, values)
            if STATES_FACTOR in values and not smoke:
                curves["stored"] = _curve(engine_curve(reference))
        others = [path for path in sorted((runs / "engine-ranks").glob(f"*/{case}")) if _finished(path)]
        if case in record["limit_loads"] and _finished(runs / "engine-catalog" / case):
            item = record["limit_loads"][case]
            item |= limit_load_end(runs / "engine-catalog" / case)
            item["other_layouts"] = [limit_load_end(path) for path in others]
        elif run is not None and others:
            put("ranks", run, compare_rank_counts(run, others), ", ".join(path.parent.name for path in others))
        if curves:
            record["curves"][case] = curves
    rows |= {key: row for key, row in old.items() if key[:2] not in measured | excluded}
    order = {"legacy": 0, "main": 1, "stored": 2, "ranks": 3}
    cases = list(CATALOG_CASES)
    record["rows"] = [rows[key] for key in sorted(rows, key=lambda key: (order[key[0]], cases.index(key[1]), key[2]))]


# --------------------------------------------------------------------------
# Document


def _number(value: float) -> str:
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


def render(record: dict[str, Any], comparison: str) -> str:
    """Return the table of one comparison."""
    lines = [
        "| Case | Order | Layout | Quantity | Difference | Limit | Cause |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    previous = None
    for row in record["rows"]:
        if row["comparison"] != comparison:
            continue
        name = f"`{row['case']}`" + (f" ({row['catalog_case']})" if row["catalog_case"] else "")
        first = name if name != previous else ""
        previous = name
        limit = "open" if row["open"] else _number(row["limit"])
        quantity = row["quantity"] + (" (smoke run)" if row["smoke"] else "")
        causes = ", ".join(f"[{key}](#{key})" for key in row["cause"] or ()) or "not known"
        lines.append(
            f"| {first} | {row['element'] if first else ''} | {row['layout'] if first else ''} "
            f"| {quantity} | {_number(row['difference'])} | {limit} | {causes} |"
        )
    return "\n".join(lines)


def render_limit_loads(record: dict[str, Any]) -> str:
    lines = [
        "| Case | Factor before | Factor now | Work | States | Layout | Ends by | The factor now is |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    ends = {"scaled_slope_reached": "relative slope", "work_horizon_reached": "largest work"}
    meanings = {
        "scaled_slope_reached": "a limit factor",
        "work_horizon_reached": "the factor at this work, **not** a limit factor",
    }
    for case, item in record["limit_loads"].items():
        reason = item["stop_reason"]
        lines.append(
            f"| `{case}` ({CATALOG_CASES[case]}) | {item['before']['factor']:.4f} | {item['factor']:.4f} "
            f"| {item['work']:.4g} | {item['states']} | {item['layout']} | {ends[reason]} | {meanings[reason]} |"
        )
    return "\n".join(lines)


def render_exclusions(record: dict[str, Any]) -> str:
    lines = ["| Case | Not compared with | Reason |", "| --- | --- | --- |"]
    names = {"legacy": "legacy backend", "main": "`main`", "stored": "stored engine run"}
    lines += [
        f"| `{item['case']}` ({item['catalog_case']}) | {names[item['comparison']]} | {item['reason']} |"
        for item in record["exclusions"]
    ]
    return "\n".join(lines)


def with_tables(text: str, record: dict[str, Any]) -> str:
    """Return the document with all its generated tables replaced."""
    tables = {
        "legacy": render(record, "legacy"),
        "main": render(record, "main"),
        "stored": render(record, "stored"),
        "ranks": render(record, "ranks"),
        "limit-loads": render_limit_loads(record),
        "exclusions": render_exclusions(record),
    }
    for name, table in tables.items():
        begin, end = BEGIN.format(name), END.format(name)
        head, rest = text.split(begin)
        _, tail = rest.split(end)
        text = f"{head}{begin}\n{table}\n{end}{tail}"
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure", help="Compare finished runs and update the record.")
    run.add_argument("--runs", type=Path, required=True)
    run.add_argument("--stored", type=Path, default=None)
    commands.add_parser("table", help="Render the record into docs/engine-parity.md.")
    args = parser.parse_args(argv)
    record = _json(RECORD)
    if args.command == "measure":
        measure(args.runs, args.stored, record)
        RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        for row in record["rows"]:
            if row["limit"] is None and not row["open"]:
                print(f"to explain: {row['comparison']} {row['case']} {row['quantity']}: {row['difference']:.1e}")
    else:
        DOCUMENT.write_text(with_tables(DOCUMENT.read_text(encoding="utf-8"), record), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
