"""The reference pieces leave the result of the engine, bit for bit."""

from __future__ import annotations

import json

import pytest
from support import assert_same_bits, execute, launch, prepare, require_control

LAYOUTS = ("1x1", "4x1", "2x4")
#: Case and limit of accepted states; zero keeps the limit of the case.
CASES = {
    "limit": ("2d-homogeneous-ll", 6),
    "work": ("2d-homogeneous-ssr", 0),
    "potential": ("v1-2d-homo-ssr-direct", 4),
    "seepage": ("2d-sloan2013-seepage", 0),
    "coupled": ("2d-luzec-ssr", 8),
}


@pytest.fixture(scope="module", autouse=True)
def control():
    require_control()


@pytest.fixture(scope="module", params=LAYOUTS)
def layout(request):
    return request.param


@pytest.fixture(scope="module", params=CASES)
def reference(request, layout, tmp_path_factory):
    """A result of the executable, and a function that prepares the same run again."""
    case, steps = CASES[request.param]
    root = tmp_path_factory.mktemp(f"{request.param}-{layout}")
    engine = execute(prepare(case, root / "engine", layout=layout, steps=steps))
    return engine, lambda name: prepare(case, root / name, layout=layout, steps=steps)


@pytest.mark.parametrize("level", ["1", "2", "3"])
def test_bits_of_the_engine(reference, layout, level) -> None:
    engine, again = reference
    run = again(f"driven-{level}")
    launch("solve.py", level, run.directory, layout=layout)
    assert_same_bits(engine, run.result_directory)
    pieces = json.loads((run.result_directory / "result.json").read_text())["extensions"]["session"]["pieces"]
    assert pieces["driver"] == "petsc_ssr.control"


@pytest.mark.parametrize(
    ("case", "steps", "settings"),
    [
        ("v1-2d-homo-ssr-direct", 0, {"continuation.minimum_step": 0.02}),
        ("2d-homogeneous-ssr", 0, {"continuation.work_step_controller": "predictor_error"}),
        ("2d-homogeneous-ssr", 0, {"continuation.work_step_controller": "work_efficiency"}),
        ("2d-franz-dam-ssr", 7, {"continuation.work_step_controller": "predictor_error"}),
        ("2d-franz-dam-ssr", 7, {"continuation.work_step_controller": "work_efficiency"}),
        ("3d-homogeneous-ssr-p2", 3, {}),
        ("v1-2d-homo-ssr-surface-load-indirect", 6, {}),
    ],
    ids=["rejected", "error", "efficiency", "dam-error", "dam-efficiency", "3d", "surface"],
)
def test_other_continuations(tmp_path, case, steps, settings) -> None:
    """Settings that no benchmark case selects, and one case in three dimensions."""
    options = {"layout": "4x1", "steps": steps, "settings": settings}
    engine = execute(prepare(case, tmp_path / "engine", **options))
    run = prepare(case, tmp_path / "driven", **options)
    launch("solve.py", "1", run.directory, layout="4x1")
    assert_same_bits(engine, run.result_directory)


@pytest.mark.parametrize(
    ("case", "steps", "settings"),
    [
        ("2d-franz-dam-ssr", 7, {}),
        (
            "2d-franz-dam-ssr", 7,
            {"nonlinear.indirect_sensitivity": "stable_central", "nonlinear.indirect_legacy_alg5_line_search": True},
        ),
        (
            "2d-franz-dam-ssr", 7,
            {
                "nonlinear.indirect_progress_guard": "adaptive",
                "nonlinear.indirect_adaptive_linear_tolerance": True,
                "nonlinear.indirect_adaptive_linear_iteration_threshold": 100,
                "nonlinear.indirect_adaptive_linear_alpha_threshold": 1.0,
                "nonlinear.indirect_adaptive_linear_minimum_relative_tolerance": 1e-9,
            },
        ),
        (
            "2d-franz-dam-ssr", 7,
            {
                "nonlinear.indirect_progress_guard": "fixed",
                "nonlinear.indirect_progress_guard_maximum": 1e-3,
                "nonlinear.fixed_line_search": "residual_monotone",
            },
        ),
        ("2d-homogeneous-ssr", 5, {"pmg.mechanics_matrix_free": True}),
        ("3d-homogeneous-ssr-p2", 3, {}),
    ],
    ids=["dam", "central", "adaptive", "fixed", "free", "3d-p2"],
)
def test_other_newton_solves(tmp_path, case, steps, settings) -> None:
    """Rejected attempts, settings that no benchmark case selects, matrix-free operators."""
    options = {"layout": "4x1", "steps": steps, "settings": settings}
    engine = execute(prepare(case, tmp_path / "engine", **options))
    run = prepare(case, tmp_path / "driven", **options)
    launch("solve.py", "3", run.directory, layout="4x1")
    assert_same_bits(engine, run.result_directory)
