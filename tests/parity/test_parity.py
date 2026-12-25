"""Parity of the C engine with the legacy backend and with its own stored results.

Three tiers:

1. Always: the comparison functions, and the record of the last measurement
   (``record.json``) with its table in ``docs/engine-parity.md``.  Needs no solver.
2. ``PETSC_SSR_PARITY=engine``: solve cases with the built engine and compare
   them with the stored engine results of November 2026.
3. ``PETSC_SSR_PARITY=engine,legacy``: also solve cases with both backends.
   ``PETSC_SSR_LEGACY_PYTHON`` names a Python that can import the legacy extension.

``PETSC_SSR_PARITY_LAYOUT`` sets the engine's layout (default 4x2); the legacy
backend gets as many ranks as the engine has cores.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy", reason="scipy is not installed")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure
from comparison import Curve, compare_engine_fields, compare_factors, compare_states, relative_l2

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "benchmarks" / "cases"
RECORD = json.loads(measure.RECORD.read_text(encoding="utf-8"))
ROWS = RECORD["rows"]
TIERS = {item.strip() for item in os.environ.get("PETSC_SSR_PARITY", "").split(",") if item.strip()}
LAYOUT = os.environ.get("PETSC_SSR_PARITY_LAYOUT", "4x2")


def _row_name(row: dict) -> str:
    return f"{row['comparison']}-{row['case']}-{row['quantity']}".replace(" ", "_")


# --------------------------------------------------------------------------
# Tier 1: comparison functions


def test_factors_are_compared_at_equal_work() -> None:
    first = Curve.of([0.0, 1.0, 2.0, 4.0], [1.0, 1.1, 1.2, 1.4])
    # The same line, sampled at other states and ending earlier.
    second = Curve.of([0.5, 1.5, 3.0], [1.05, 1.15, 1.3])
    found = compare_factors(first, second)
    assert found.common == (0.5, 3.0)
    assert found.largest < 1e-15 and found.interpolation < 1e-15
    assert found.end is None


def test_a_difference_of_the_factor_is_found_at_its_work() -> None:
    first = Curve.of([0.0, 1.0, 2.0], [1.0, 2.0, 2.0])
    second = Curve.of([0.0, 1.0, 2.0], [1.0, 1.9, 2.0])
    found = compare_factors(first, second)
    assert found.largest == pytest.approx(0.05)
    assert found.at_work == 1.0
    assert found.end == 0.0


def test_coarse_steps_show_as_interpolation() -> None:
    work = np.linspace(0.0, 3.0, 61)
    fine = Curve.of(work, 1.0 - np.exp(-work))
    coarse = Curve.of(work[::20], 1.0 - np.exp(-work[::20]))
    found = compare_factors(fine, coarse)
    assert found.largest > 0.05
    assert found.interpolation > 0.5 * found.largest


@pytest.mark.parametrize(
    ("work", "factor"), [([1.0], [1.0]), ([1.0, 1.0], [1.0, 1.0]), ([1.0, 2.0], [1.0, np.nan]), ([1.0, 2.0], [1.0])]
)
def test_a_bad_curve_is_refused(work, factor) -> None:
    with pytest.raises(ValueError):
        Curve.of(work, factor)


def test_disjoint_curves_are_refused() -> None:
    with pytest.raises(ValueError, match="common work"):
        compare_factors(Curve.of([0, 1], [1, 1]), Curve.of([2, 3], [1, 1]))


def test_states_are_compared_one_by_one() -> None:
    stored = Curve.of([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    assert compare_states(stored, stored) == (0.0, 0.0)
    work, factor = compare_states(Curve.of([0.0, 1.0, 2.0 + 2e-6], [0.0, 1.0, 2.0 + 4e-6]), stored)
    assert (work, factor) == (pytest.approx(1e-6, rel=1e-3), pytest.approx(2e-6, rel=1e-3))
    with pytest.raises(ValueError, match="accepted states"):
        compare_states(Curve.of([0.0, 1.0], [0.0, 1.0]), stored)


def test_exchanged_nodes_change_the_field_difference() -> None:
    field = np.arange(6.0).reshape(2, 3)
    assert relative_l2(field, field) == 0.0
    assert relative_l2(field[:, [1, 0, 2]], field) > 0.1
    with pytest.raises(ValueError):
        relative_l2(field, field.T)


def _displacements(path: Path, work: list[float], values: list[float]) -> Path:
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as handle:
        rows = np.array([(item, item) for item in work], dtype=[("work", "f8"), ("factor", "f8")])
        handle["states/index/rows"] = rows
        handle["fields/displacement/stable_ids"] = np.arange(2)
        handle["fields/displacement/values"] = np.array([[[value], [value]] for value in values])
    return path


def test_paths_with_other_states_are_compared_by_their_curves(tmp_path) -> None:
    old = _displacements(tmp_path / "old.h5", [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    new = _displacements(tmp_path / "new.h5", [0.0, 2.0], [0.0, 3.0])
    found = measure.compare_with_stored(new, old)
    assert set(found) == {measure.FACTOR_CURVE, measure.FACTOR_END, measure.DISPLACEMENT_END}
    assert found[measure.DISPLACEMENT_END]["difference"] == pytest.approx(0.5)
    assert found[measure.FACTOR_END]["difference"] == 0.0


def test_the_unloaded_state_must_be_zero_and_is_not_compared(tmp_path) -> None:
    old = _displacements(tmp_path / "old.h5", [0.0, 1.0], [0.5, 1.0])
    new = _displacements(tmp_path / "new.h5", [0.0, 1.0], [0.0, 1.5])
    assert compare_engine_fields(new, old, "displacement") == pytest.approx(0.5)
    with pytest.raises(ValueError, match="unloaded"):
        compare_engine_fields(old, new, "displacement")


# --------------------------------------------------------------------------
# Tier 1: the record


@pytest.mark.parametrize("row", ROWS, ids=_row_name)
def test_recorded_difference_is_explained_and_within_its_limit(row) -> None:
    if row["open"]:
        assert row["limit"] is None, "an open difference has no limit"
        return
    assert row["cause"], "a limit needs a cause; mark the row open if there is none"
    assert row["difference"] <= row["limit"]
    # A limit far above the measurement would hide a change.
    assert row["difference"] == 0 or row["cause"] == ["rounding"] or row["limit"] <= 10 * row["difference"]


def test_every_cause_is_a_section_of_the_document() -> None:
    headings = {
        re.sub(r"[^a-z0-9 -]", "", line.lstrip("# ").lower()).strip().replace(" ", "-")
        for line in measure.DOCUMENT.read_text(encoding="utf-8").splitlines()
        if line.startswith("#")
    }
    assert {cause for row in ROWS for cause in row["cause"] or ()} <= headings


def test_document_shows_the_record() -> None:
    text = measure.DOCUMENT.read_text(encoding="utf-8")
    assert measure.with_tables(text, RECORD) == text, "run `python tests/parity/measure.py table`"


def test_limit_loads_are_recorded_with_their_end() -> None:
    items = RECORD["limit_loads"]
    assert set(items) == {path.parent.name for path in CASES.glob("*-ll/case.toml")}
    for case, item in items.items():
        assert item["stop_reason"] in {"scaled_slope_reached", "work_horizon_reached"}, case
        for other in item["other_layouts"]:
            assert other["stop_reason"] == item["stop_reason"]
            assert other["factor"] == pytest.approx(item["factor"], rel=item["limit"])
    # Only these two reach a limit factor; the others end at the prescribed work.
    ends = {case for case, item in items.items() if item["stop_reason"] == "scaled_slope_reached"}
    assert ends == {"2d-homogeneous-ll", "2d-kozinec-ll"}


@pytest.mark.parametrize("comparison", ["legacy", "main", "stored"])
def test_every_case_is_compared_or_excluded_with_a_reason(comparison) -> None:
    compared = {row["case"] for row in ROWS if row["comparison"] == comparison}
    excluded = {item["case"]: item["reason"] for item in RECORD["exclusions"] if item["comparison"] == comparison}
    assert not compared & set(excluded)
    assert compared | set(excluded) == {path.parent.name for path in CASES.glob("*/case.toml")}
    assert all(excluded.values())


# --------------------------------------------------------------------------
# Tiers 2 and 3: solve


def _need(tier: str) -> None:
    if tier not in TIERS:
        pytest.skip(f"solves the case; set PETSC_SSR_PARITY={'engine' if tier == 'engine' else 'engine,legacy'}")


def _solve(
    case: str,
    output: Path,
    *,
    omega_max: float | None = None,
    legacy_python: str | None = None,
    layout: str = LAYOUT,
) -> Path:
    arguments = ["-m", "petsc_ssr.cli.main", "run", str(CASES / case / "case.toml"), "--output", str(output)]
    if omega_max is not None:
        arguments += ["--omega-max", repr(omega_max)]
    environment = dict(os.environ)
    if legacy_python is None:
        command = [sys.executable, *arguments, "--backend", "engine", "--layout", layout]
    else:
        ranks, threads = map(int, LAYOUT.split("x"))
        command = ["mpiexec", "-n", str(ranks * threads), legacy_python, *arguments, "--backend", "legacy"]
        environment["OMP_NUM_THREADS"] = "1"
    done = subprocess.run(
        command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return output


@pytest.fixture(scope="module")
def engine() -> None:
    pytest.importorskip("slope_stability", reason="the engine's Python package is not installed")
    from petsc_ssr.engine import find_engine
    from petsc_ssr.engine.launch import EngineNotFoundError

    try:
        find_engine()
    except EngineNotFoundError as error:
        pytest.skip(f"no built engine: {error}")


@pytest.fixture(scope="module")
def legacy_python() -> str:
    python = os.environ.get("PETSC_SSR_LEGACY_PYTHON", "")
    if not python:
        pytest.skip("no legacy backend: PETSC_SSR_LEGACY_PYTHON names no Python that has it")
    probe = subprocess.run(
        [python, "-c", "import petsc_ssr.native._core"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if probe.returncode:
        pytest.skip(f"no legacy backend: {python} cannot import petsc_ssr.native._core")
    return python


def _limits(comparison: str, case: str) -> dict[str, float]:
    return {
        row["quantity"]: row["limit"]
        for row in ROWS
        if (row["comparison"], row["case"]) == (comparison, case) and not row["open"] and not row["smoke"]
    }


@pytest.mark.parametrize("case", RECORD["repeated_cases"]["engine"])
def test_engine_repeats_its_stored_curve(case, tmp_path, request) -> None:
    _need("engine")
    request.getfixturevalue("engine")
    limits = _limits("stored", case)
    run = _solve(case, tmp_path / case)
    curve = measure.engine_curve(run / "engine" / "result" / "result.h5")
    stored = Curve.of(**RECORD["curves"][case]["stored"])
    work, factor = compare_states(curve, stored)
    assert work <= limits[measure.STATES_WORK]
    assert factor <= limits[measure.STATES_FACTOR]


def _two_ranks() -> str:
    ranks, threads = map(int, LAYOUT.split("x"))
    return f"2x{ranks * threads // 2}"


@pytest.mark.parametrize("layout", [LAYOUT, _two_ranks()])
@pytest.mark.parametrize("case", RECORD["repeated_cases"]["limit_load"])
def test_limit_load_ends_at_its_recorded_factor(case, layout, tmp_path, request) -> None:
    _need("engine")
    request.getfixturevalue("engine")
    expected = RECORD["limit_loads"][case]
    found = measure.limit_load_end(_solve(case, tmp_path / case, layout=layout))
    assert found["stop_reason"] == expected["stop_reason"]
    assert found["factor"] == pytest.approx(expected["factor"], rel=expected["limit"])


@pytest.mark.parametrize("case", ["2d-homogeneous-ssr"])
def test_rank_count_changes_the_curve_within_its_limit(case, tmp_path, request) -> None:
    _need("engine")
    request.getfixturevalue("engine")
    limits = _limits("ranks", case)
    run = _solve(case, tmp_path / case, layout=_two_ranks())
    curve = measure.engine_curve(run / "engine" / "result" / "result.h5")
    work, factor = compare_states(curve, Curve.of(**RECORD["curves"][case]["stored"]))
    assert work <= limits[measure.STATES_WORK]
    assert factor <= limits[measure.STATES_FACTOR]


@pytest.mark.parametrize("case", RECORD["repeated_cases"]["legacy"])
def test_backends_agree(case, tmp_path, request) -> None:
    _need("legacy")
    request.getfixturevalue("engine")
    python = request.getfixturevalue("legacy_python")
    omega_max = RECORD["curves"].get(case, {}).get("omega_max")
    engine = _solve(case, tmp_path / "engine", omega_max=omega_max)
    legacy = _solve(case, tmp_path / "legacy", omega_max=omega_max, legacy_python=python)
    found = measure.compare_with_legacy(engine, legacy)
    limits = _limits("legacy", case)
    assert limits and set(limits) <= set(found)
    assert {name: found[name]["difference"] for name in limits if found[name]["difference"] > limits[name]} == {}
