"""Translation of solver settings: what is carried, reported or refused."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

pytest.importorskip("slope_stability", reason="the engine's Python package is not installed")

from petsc_ssr.config import profiles as profile_files
from petsc_ssr.config.case_schema import (
    ContinuationConfig,
    LinearSolverConfig,
    NewtonConfig,
    SeepageConfig,
    load_run_case_config,
)
from petsc_ssr.engine.documents import default_catalog_directory
from petsc_ssr.engine.policies import (
    ENGINE_POLICY,
    NOT_CARRIED,
    EngineBackendError,
    UnsupportedSettingError,
    translate_policies,
)

ROOT = Path(__file__).resolve().parents[2]
PROFILES = default_catalog_directory() / "profiles"
if not PROFILES.is_dir():
    pytest.skip("the engine submodule is not checked out", allow_module_level=True)


def _config(case: str = "2d-homogeneous-ssr"):
    return load_run_case_config(ROOT / "benchmarks" / "cases" / case / "case.toml", world_size=1)


def _changed(config, section: str, **values):
    return dataclasses.replace(
        config, **{section: dataclasses.replace(getattr(config, section), **values)}
    )


def _translate(config, catalog_case=None):
    return translate_policies(config, profiles_directory=PROFILES, catalog_case=catalog_case)


def _catalog_case(number: int):
    path = default_catalog_directory() / "cases" / f"CASE-{number:03d}-canonical.json"
    return json.loads(path.read_text(encoding="utf-8"))


# Names and values derived from other fields; changing them alone asks for nothing.
_INERT = {
    "profile",
    "profile_description",
    "resolved_world_size",
    "solver_type",
    "pmg_shell_p2_active_ranks",
    "pmg_shell_p1_active_ranks",
}


def _other(value, field: dataclasses.Field):
    """Return a value different from the current one."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 3
    if isinstance(value, float):
        return value * 0.5 if value else 0.25
    if isinstance(value, list):
        return ["-ksp_monitor"]
    if value is None:
        kind = str(field.type)
        return True if "bool" in kind else 3 if "int" in kind else 0.25 if "float" in kind else "other"
    if isinstance(value, Path):
        return None
    return "other"


_VALID_CHOICES = {
    "stopping_criterion": "relative_correction",
    "init_newton_stopping_criterion": "relative_residual",
    "fine_newton_stopping_criterion": "relative_correction",
    "line_search": "armijo_residual",
    "method": "direct",
    "algorithm": "direct",
    "d_lambda_init": 0.05,
}


@pytest.mark.parametrize(
    ("section", "name"),
    [
        (section, field.name)
        for section, config in (
            ("continuation", ContinuationConfig),
            ("newton", NewtonConfig),
            ("linear_solver", LinearSolverConfig),
        )
        for field in dataclasses.fields(config)
        if field.name not in _INERT and not field.name.partition("_telescope_")[2]
        and not (section != "linear_solver" and field.name == "algorithm")
    ],
)
def test_no_changed_setting_is_dropped_silently(section: str, name: str) -> None:
    """Every setting that a user can change reaches the engine or is refused."""
    config = _config()
    current = getattr(config, section)
    field = next(item for item in dataclasses.fields(current) if item.name == name)
    value = _VALID_CHOICES.get(name) if section != "linear_solver" else None
    if value is None:
        value = _other(getattr(current, name), field)
    assert value != getattr(current, name)
    before = _translate(config)
    try:
        after = _translate(_changed(config, section, **{name: value}))
    except EngineBackendError as error:
        # The relative slope exists for limit load only, and the legacy backend has none.
        assert "legacy backend" in str(error) or name == "relative_slope_tol"
        return
    assert after != before


def test_maintained_values_yield_to_the_catalog_and_are_reported() -> None:
    result = _translate(_config("3d-homogeneous-ssr-p2"))
    assert "linear.relative_tolerance" not in result.overrides
    reported = {item.setting: item for item in result.differences}
    tolerance = reported["linear.rtol"]
    assert (tolerance.kind, tolerance.requested, tolerance.engine) == (ENGINE_POLICY, 0.1, 0.01)
    assert reported["pmg.rank_policy"].kind == NOT_CARRIED


def test_user_values_become_overrides() -> None:
    config = _changed(
        _config(), "linear_solver",
        tolerance=1e-3, max_iterations=321, max_deflation_basis_vectors=20, pmg_smoother_max_it=3,
    )
    config = _changed(config, "newton", it_max=33, tol=1e-6, it_damp_max=15)
    config = _changed(config, "continuation", step_max=12, d_lambda_init=0.2)
    result = _translate(config, _catalog_case(3))
    expected = {
        "linear.relative_tolerance": 1e-3,
        "linear.maximum_iterations": 321,
        "deflation.maximum_dimension": 20,
        "pmg.pre_smoothing_steps": 3,
        "pmg.post_smoothing_steps": 3,
        "nonlinear.maximum_iterations": 33,
        "nonlinear.relative_tolerance": 1e-6,
        "nonlinear.absolute_tolerance": 1e-6,
        "nonlinear.stopping_tolerance": 1e-6,
        "nonlinear.maximum_line_search_trials": 15,
        "continuation.maximum_accepted_states": 12,
        "continuation.initial_step": 0.2,
        "continuation.maximum_step": 0.2,
    }
    assert {key: result.overrides.get(key) for key in expected} == expected
    # The catalog's tuned solver belongs to the maintained profile only.
    assert result.selections["pmg"] == "pmg.pmg-deflated-baseline"
    assert "linear.use_mdot_gemv" not in result.overrides


def test_catalog_tuning_applies_to_the_maintained_profile() -> None:
    result = _translate(_config(), _catalog_case(3))
    assert result.selections["pmg"] == "pmg.block-fgmres-p2"
    assert result.overrides["linear.use_mdot_gemv"] is True


@pytest.mark.parametrize(
    ("section", "values", "setting"),
    [
        ("linear_solver", {"pc_backend": "hypre"}, "[pc].type"),
        ("linear_solver", {"pc_backend": "bddc"}, "[pc].type"),
        ("linear_solver", {"petsc_opt": ["-ksp_monitor"]}, "[petsc].extra"),
        ("linear_solver", {"ksp_type": "gmres"}, "[linear].ksp_type"),
        ("linear_solver", {"pmg_coarse_telescope_active_ranks": 1}, "[pmg.coarse.telescope].active_ranks"),
        ("continuation", {"omega_step_controller": "adaptive"}, "[continuation].omega_step_controller"),
        ("continuation", {"step_length_cap_mode": "absolute"}, "[continuation].step_length_cap_mode"),
        ("continuation", {"fine_switch_mode": "distance"}, "[continuation].fine_switch_mode"),
        ("continuation", {"lambda_ell": 1.2}, "[continuation].lambda_ell"),
        ("continuation", {"step_max": 257}, "[continuation].step_max"),
        ("newton", {"line_search": "armijo_residual"}, "[newton].line_search"),
    ],
)
def test_unsupported_settings_name_the_setting_and_the_legacy_backend(
    section: str, values: dict, setting: str
) -> None:
    with pytest.raises(UnsupportedSettingError, match="legacy backend") as caught:
        _translate(_changed(_config(), section, **values))
    assert caught.value.setting == setting
    assert setting in str(caught.value)


@pytest.mark.parametrize("name", ["direct-debug", "gamg-p1-baseline"])
def test_solver_profiles_without_an_engine_equivalent_are_refused(name: str) -> None:
    from petsc_ssr.config.profiles import load_solver_profile

    data = load_solver_profile(name, world_size=1).data
    fields = {item.name for item in dataclasses.fields(LinearSolverConfig)}
    values = {key: value for key, value in data.items() if key in fields}
    with pytest.raises(UnsupportedSettingError, match="legacy backend"):
        _translate(_changed(_config(), "linear_solver", **values))


@pytest.mark.parametrize(
    ("old", "new", "setting"),
    [
        ('recycle = "accepted_steps"', 'recycle = "none"', "[deflation].recycle"),
        ("max_active_ranks = 64\nksp_max_it", "max_active_ranks = 8\nksp_max_it", "[pmg.p2].max_active_ranks"),
        ("fraction = 0.5", "fraction = 0.25", "[pmg.p1].fraction"),
    ],
)
def test_profile_entries_that_the_legacy_loader_hides_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str, setting: str
) -> None:
    text = (profile_files.SOLVER_PROFILE_DIR / "pmg-deflated-baseline.toml").read_text(encoding="utf-8")
    assert text.count(old) == 1
    (tmp_path / "pmg-deflated-baseline.toml").write_text(text.replace(old, new), encoding="utf-8")
    config = _config()
    monkeypatch.setattr(profile_files, "SOLVER_PROFILE_DIR", tmp_path)
    with pytest.raises(UnsupportedSettingError) as caught:
        _translate(config)
    assert caught.value.setting == setting


def test_options_file_may_hold_only_known_options(tmp_path: Path) -> None:
    options = tmp_path / "custom.opts"
    options.write_text("-ksp_converged_reason\n-mat_type aij\n", encoding="utf-8")
    with pytest.raises(UnsupportedSettingError, match="-mat_type"):
        _translate(_changed(_config(), "linear_solver", pmg_options_file=options))


def test_new_seepage_limits_become_overrides() -> None:
    config = _config("2d-sloan2013-seepage")
    unchanged = _translate(config)
    assert unchanged.selections["seepage"] == "seepage.sloan2013-steady"
    assert not any(path.startswith("seepage.") for path in unchanged.overrides)
    changed = dataclasses.replace(
        config, seepage=SeepageConfig(profile="mine", linear_tolerance=1e-8, linear_max_iter=20)
    )
    result = _translate(changed)
    # The first catalog profile already has 50 nonlinear iterations.
    assert result.selections["seepage"] == "seepage.darcy-tight"
    assert {path: value for path, value in result.overrides.items() if path.startswith("seepage.")} == {
        "seepage.linear_tolerance": 1e-8, "seepage.linear_max_iter": 20,
    }
