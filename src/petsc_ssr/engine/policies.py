"""Translate this repository's solver settings into engine profiles and overrides.

One rule decides every setting that both sides know:

- the engine's value equals the requested value: nothing to report;
- the requested value is the one this repository's maintained profiles carry:
  the engine catalog's policy stands, and the change is reported;
- any other requested value was chosen by the user: it is passed on as an engine
  override, or refused with :class:`UnsupportedSettingError`.

A setting without an engine counterpart is reported when it has its maintained
value and refused otherwise, so nothing is dropped silently.
"""

from __future__ import annotations

import dataclasses
import json
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib

from ..config import profiles as profile_files
from ..config.case_schema import (
    ContinuationConfig,
    LinearSolverConfig,
    NewtonConfig,
    RunCaseConfig,
)

LEGACY_HINT = (
    "Run this case with the legacy backend, `--backend legacy` "
    "(the Cython extension `petsc_ssr.native._core`)"
)

#: The engine catalog replaces the value from a maintained profile.
ENGINE_POLICY = "engine_policy"
#: The setting describes the legacy solver's internals; the engine has its own.
NOT_CARRIED = "not_carried"
#: The engine catalog adds a setting that the case file does not mention.
ENGINE_ADDITION = "engine_addition"
#: The input is passed on unchanged, but the legacy solver treats it differently.
LEGACY_BEHAVIOUR = "legacy_behaviour"
#: The case file differs from the catalog case of the same name; the file wins.
CATALOG_CASE = "catalog_case"
DIFFERENCE_KINDS = (
    ENGINE_POLICY,
    NOT_CARRIED,
    ENGINE_ADDITION,
    LEGACY_BEHAVIOUR,
    CATALOG_CASE,
)


class EngineBackendError(ValueError):
    """The engine backend cannot take this input or cannot start."""


class UnsupportedSettingError(EngineBackendError):
    """A setting has no engine equivalent; only the legacy backend honours it."""

    def __init__(self, setting: str, value: Any, reason: str) -> None:
        super().__init__(
            f"{setting} = {value!r} has no equivalent in the C engine: {reason}. "
            f"{LEGACY_HINT}."
        )
        self.setting = setting
        self.value = value


@dataclass(frozen=True)
class Difference:
    """One difference between the case file or its profiles and the engine run.

    ``requested`` is what the case file, profile or asset definition says and
    ``engine`` is the engine's side: the value it runs with, or, for the kind
    ``catalog_case``, the value of the catalog case that is *not* run.
    """

    kind: str
    setting: str
    requested: Any
    engine_setting: str
    engine: Any
    reason: str

    def as_dict(self) -> dict[str, Any]:
        """Return the difference as JSON-compatible data."""
        return dataclasses.asdict(self)

    def __str__(self) -> str:
        # An addition of the engine has no setting in the case file.
        requested = f"{self.setting} = {json.dumps(self.requested)}; " if self.setting else ""
        unstated = self.kind == ENGINE_POLICY and self.engine is None
        engine = "its default" if unstated else json.dumps(self.engine)
        return (
            f"[{self.kind}] {requested}"
            f"engine {self.engine_setting} = {engine}: {self.reason}"
        )


@dataclass(frozen=True)
class PolicyTranslation:
    """Selected engine profiles and overrides."""

    selections: dict[str, str]
    overrides: dict[str, Any]
    differences: tuple[Difference, ...]

    def with_settings(self, settings: Mapping[str, Any]) -> PolicyTranslation:
        """Replace engine settings by values that the caller asked for explicitly."""
        return dataclasses.replace(
            self,
            overrides={**self.overrides, **settings},
            differences=tuple(
                item for item in self.differences if item.engine_setting not in settings
            ),
        )


# --------------------------------------------------------------------------
# Setting tables

_CRITERIA = {
    "residual": "relative_residual",
    "rel_residual": "relative_residual",
    "relative_residual": "relative_residual",
    "correction": "relative_correction",
    "rel_correction": "relative_correction",
    "relative_correction": "relative_correction",
    "relative_newton_correction": "relative_correction",
    "delta_lambda": "absolute_delta_lambda",
    "abs_delta_lambda": "absolute_delta_lambda",
    "absolute_delta_lambda": "absolute_delta_lambda",
}

# Case-file or continuation-profile field -> engine setting with the same meaning.
_CONTINUATION = {
    "lambda_init": "initial_factor",
    "d_lambda_init": "initial_step",
    "d_lambda_min": "minimum_step",
    "d_lambda_diff_scaled_min": "scaled_slope_tolerance",
    "omega_max": "maximum_work",
    "d_omega_ini_scale": "initial_work_scale",
    "d_t_min": "factor_increment_stop",
    "step_max": "maximum_accepted_states",
}
_CONTINUATION_HANDLED = {
    "profile",
    "profile_description",
    "algorithm",
    "method",
    "init_newton_stopping_criterion",
    "init_newton_stopping_tol",
    "relative_slope_tol",
    *_CONTINUATION,
}
_NEWTON_HANDLED = {
    "profile",
    "profile_description",
    "algorithm",
    "it_max",
    "it_damp_max",
    "tol",
    "r_min",
    "stopping_criterion",
    "stopping_tol",
    "accept_relaxed",
}

_LAYOUT = "the engine chooses its own rank layout for the coarse levels"
_CYCLE = "the engine's V-cycle has no such setting; its smoothing steps are listed separately"


@dataclass(frozen=True)
class _Rule:
    """How one linear-solver field is carried over.

    ``maintained`` holds the value(s) of this repository's PMG profiles.  With an
    ``engine`` setting the field follows the module's general rule; ``convert``
    maps a requested value to the engine's, or returns None when it cannot.
    ``report`` is the reason given when the maintained value is not carried;
    None means that the maintained value asks for nothing the engine lacks.
    """

    path: str
    maintained: tuple[Any, ...]
    engine: str | None = None
    convert: Mapping[Any, Any] | None = None
    report: str | None = None


_LINEAR: dict[str, _Rule] = {
    "algorithm": _Rule("linear.algorithm", ("ksp_deflated", "fgmres")),
    "ksp_type": _Rule("linear.ksp_type", ("fgmres",)),
    "norm_type": _Rule("linear.norm_type", ("unpreconditioned",)),
    "tolerance": _Rule(
        "linear.rtol", (0.1,), "linear.relative_tolerance",
        report="the engine catalog solves the Newton systems to a tighter tolerance",
    ),
    "max_iterations": _Rule(
        "linear.max_it", (200,), "linear.maximum_iterations",
        report="the engine catalog allows more iterations for its tighter tolerance",
    ),
    "recycle_preconditioner": _Rule(
        "linear.recycle_preconditioner", (True,),
        report="the engine decides itself when to rebuild the preconditioner",
    ),
    "deflation": _Rule("deflation.enabled", (True,), "deflation.enabled"),
    "deflation_basis_tolerance": _Rule(
        "deflation.basis_tolerance", (1e-3,), "deflation.admission_tolerance"
    ),
    "max_deflation_basis_vectors": _Rule(
        "deflation.max_vectors", (48,), "deflation.maximum_dimension"
    ),
    "pc_backend": _Rule("pc.type", ("pmg_shell", "pmg")),
    "pmg_smoother_ksp_type": _Rule(
        "pmg.smoother_ksp_type", ("chebyshev",), "pmg.smoother",
        report="the engine catalog tuned the smoother for this case",
    ),
    "pmg_smoother_pc_type": _Rule("pmg.smoother_pc_type", ("jacobi",)),
    "pmg_smoother_max_it": _Rule(
        "pmg.smoother_max_it", (2,), "pmg.smoothing_steps",
        report="the engine catalog tuned the smoother for this case",
    ),
    "pmg_coarse_pc_type": _Rule(
        "pmg.coarse.pc_type", ("gamg",), "pmg.coarse_solver",
        convert={"gamg": "gamg", "lu": "preonly_lu"},
        report="the engine catalog solves the P1 level directly for this case",
    ),
    "pmg_coarse_lu_max_dofs": _Rule(
        "pmg.coarse.lu_max_dofs", (50000,), "pmg.coarse_direct_maximum_dofs"
    ),
    "pmg_coarse_redundant_group_size": _Rule("pmg.coarse.redundant_group_size", (0,)),
    "pmg_coarse_gamg_aggressive_square_graph": _Rule(
        "pmg.coarse.gamg_aggressive_square_graph", (False,)
    ),
    "pmg_apply_backend": _Rule("pmg.apply_backend", ("shell_vcycle",)),
    "pmg_rank_policy": _Rule("pmg.rank_policy", ("adaptive",), report=_LAYOUT),
    "pmg_shell_subcomm_type": _Rule("pmg.subcomm_type", ("interlaced",), report=_LAYOUT),
    "pmg_shell_p2_rank_policy": _Rule("pmg.p2.active_rank_policy", ("cap",), report=_LAYOUT),
    "pmg_shell_p1_rank_policy": _Rule("pmg.p1.active_rank_policy", ("fraction",), report=_LAYOUT),
    "pmg_shell_fine_ksp_max_it": _Rule("pmg.fine_ksp_max_it", (5,), report=_CYCLE),
    "pmg_shell_p2_ksp_max_it": _Rule("pmg.p2.ksp_max_it", (10,), report=_CYCLE),
    "pmg_coarse_telescope_active_ranks": _Rule("pmg.coarse.telescope.active_ranks", (0,)),
    "pmg_p2_telescope_active_ranks": _Rule("pmg.p2.telescope.active_ranks", (0,)),
    "deflation_solver": _Rule("deflation.solver", ("fgmres", "matlab_dfgmres")),
}
# Fields that need no rule: names, values derived from others, and the details of
# a telescope that `active_ranks` (checked above) switches off.
_LINEAR_DERIVED = {
    "profile",
    "profile_description",
    "resolved_world_size",
    "solver_type",
    "pmg_shell_p2_active_ranks",
    "pmg_shell_p1_active_ranks",
    "pmg_options_file",
    "petsc_opt",
    *(
        f"pmg_{level}_telescope_{name}"
        for level in ("coarse", "p2")
        for name in ("subcomm_type", "ksp_type", "ksp_rtol", "ksp_max_it", "pc_type")
    ),
}
# Profile entries that LinearSolverConfig does not show, with their maintained value.
_UNREAD = {
    "deflation.recycle": "accepted_steps",
    "pmg.p2.max_active_ranks": 64,
    "pmg.p2.fraction": None,
    "pmg.p1.max_active_ranks": 64,
    "pmg.p1.fraction": 0.5,
    "pmg.p1.ksp_max_it": None,
}
_OPTIONS_WITHOUT_EFFECT = {
    ("-dm_plex_partition_balance", "true"): "the engine balances its partition itself",
    ("-ksp_converged_reason", None): "the engine journal records every linear solve",
}


# --------------------------------------------------------------------------
# Translation


class _Translation:
    """State while one case's settings are compared with the engine's."""

    def __init__(self, engine: dict[str, dict[str, Any]]) -> None:
        self.engine = engine
        self.overrides: dict[str, Any] = {}
        self.differences: list[Difference] = []

    def value(self, path: str) -> Any:
        if path in self.overrides:
            return self.overrides[path]
        family, _, name = path.partition(".")
        return self.engine[family].get(name)

    def report(self, kind: str, setting: str, requested: Any, path: str, reason: str) -> None:
        engine = self.value(path) if path else None
        self.differences.append(Difference(kind, setting, requested, path, engine, reason))

    def honour(self, path: str, value: Any) -> None:
        if not _same(self.value(path), value):
            self.overrides[path] = value

    def settle(
        self,
        setting: str,
        requested: Any,
        path: str,
        *,
        maintained: tuple[Any, ...],
        reason: str,
    ) -> None:
        """Apply the module's rule to one setting known to both sides."""
        if _same(requested, self.value(path)):
            return
        if any(_same(requested, item) for item in maintained):
            self.report(ENGINE_POLICY, setting, requested, path, reason)
        else:
            self.honour(path, requested)


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    return left == right


def translate_policies(
    config: RunCaseConfig,
    *,
    profiles_directory: Path,
    catalog_case: Mapping[str, Any] | None,
) -> PolicyTranslation:
    """Select engine profiles for ``config`` and carry its settings over.

    Args:
        config: The loaded case file with its profiles resolved.
        profiles_directory: Profile documents of the engine catalog.
        catalog_case: The catalog case whose tuned policy applies, or None.

    Raises:
        UnsupportedSettingError: A setting has no engine equivalent.
    """
    mechanics = config.problem.analysis != "seepage"
    seepage = config.problem.seepage_coupled or not mechanics
    _check_linear(config.linear_solver)
    _check_unread_settings(config.linear_solver.profile)
    selections, tuning = _select(config, profiles_directory, catalog_case, mechanics)
    limits: dict[str, Any] = {}
    if seepage:
        selections["seepage"], limits = _seepage(config, profiles_directory)
    translation = _Translation(
        {family: _policy(profiles_directory, name) for family, name in selections.items()}
    )
    translation.overrides.update(limits)
    for path, value in tuning.items():
        translation.overrides[path] = value
    if mechanics:
        _continuation(config.continuation, config.newton, translation, config.problem.analysis)
        _newton(config.newton, translation)
    _linear(config.linear_solver, translation, mechanics=mechanics)
    solver = selections["deflation"].partition(".")[2]
    if selections["pmg"] != f"pmg.{solver}":
        translation.differences.append(
            Difference(
                ENGINE_ADDITION, "", None, "profiles.pmg", selections["pmg"],
                "the engine catalog tuned this case",
            )
        )
    for path in sorted(tuning):
        asked = path == "linear.relative_tolerance" and _same(config.linear_solver.tolerance, tuning[path])
        if path != "linear.maximum_iterations" and not asked:
            translation.report(
                ENGINE_ADDITION, "", None, path, "the engine catalog tuned this case"
            )
    return PolicyTranslation(
        selections=selections,
        overrides=translation.overrides,
        differences=tuple(translation.differences),
    )


def _policy(directory: Path, name: str) -> dict[str, Any]:
    document = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    return dict(document["policy"])


def _exists(directory: Path, name: str) -> bool:
    return (directory / f"{name}.json").is_file()


def _select(
    config: RunCaseConfig,
    directory: Path,
    catalog_case: Mapping[str, Any] | None,
    mechanics: bool,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Return the selected profile names and the catalog's tuned overrides."""
    if mechanics:
        direct = config.continuation.method == "direct"
        continuation = (
            "continuation.direct-limit-load" if direct else "continuation.indirect-classic"
        ) + "-residual-equilibrated"
        named = f"nonlinear.{config.newton.profile}"
        fallback = (
            "nonlinear.limit-load-regularized" if direct else "nonlinear.indirect-regularized"
        )
        nonlinear = next(
            name
            for name in (f"{named}-residual-equilibrated", named, fallback)
            if _exists(directory, name)
        )
    else:
        # A seepage run uses neither profile, but the engine's format asks for both.
        continuation = "continuation.indirect-classic"
        nonlinear = "nonlinear.indirect-regularized-it50"
    solver = config.linear_solver.profile
    if not _exists(directory, f"pmg.{solver}"):
        solver = "pmg-deflated-baseline"
    selections = {
        "continuation": continuation,
        "nonlinear": nonlinear,
        "linear": "linear.pmg-deflated",
        "pmg": f"pmg.{solver}",
        "deflation": f"deflation.{solver}",
        "validation": "validation.default",
    }
    # The catalog solves its limit loads with the tolerance 1e-6 for Newton's method and this
    # linear one, also for meshes that it does not have.
    own: dict[str, Any] = {}
    if config.problem.analysis == "ll" and config.newton.tol <= 1e-6 and _same(config.linear_solver.tolerance, 0.1):
        own["linear.relative_tolerance"] = 0.1
    if (
        catalog_case is None
        or catalog_case["profiles"]["deflation"] != selections["deflation"]
        or not _is_maintained(config.linear_solver)
    ):
        return selections, own
    for family in ("linear", "pmg"):
        selections[family] = catalog_case["profiles"][family]
    overrides = catalog_case["case_overrides"].get("resolution_overrides", {})
    tuning = {
        path: value for path, value in overrides.items() if path.startswith(("linear.", "pmg."))
    }
    # The catalog chooses the linear tolerance together with the tolerance of Newton's method.
    # A case with another one keeps the linear tolerance of the profile.
    if mechanics and overrides.get("nonlinear.relative_tolerance", config.newton.tol) != config.newton.tol:
        tuning.pop("linear.relative_tolerance", None)
    return selections, tuning


def _is_maintained(linear: LinearSolverConfig) -> bool:
    """Whether every linear setting has the value of a maintained PMG profile."""
    return all(
        any(_same(getattr(linear, name), item) for item in rule.maintained)
        for name, rule in _LINEAR.items()
    )


def _reject_changed(
    section: str, config: Any, handled: set[str], reason: str
) -> None:
    defaults = type(config)()
    for item in dataclasses.fields(config):
        if item.name in handled:
            continue
        value = getattr(config, item.name)
        # None asks for nothing, also where the dataclass default is a value.
        if value is not None and not _same(value, getattr(defaults, item.name)):
            raise UnsupportedSettingError(f"[{section}].{item.name}", value, reason)


def _criterion(value: str) -> str:
    return _CRITERIA[str(value).strip().lower()]


def _continuation(
    config: ContinuationConfig,
    newton: NewtonConfig,
    translation: _Translation,
    analysis: str,
) -> None:
    if config.lambda_ell != 1.0:
        raise UnsupportedSettingError(
            "[continuation].lambda_ell",
            config.lambda_ell,
            "its limit-load analysis uses the unreduced strength",
        )
    _reject_changed(
        "continuation",
        config,
        _CONTINUATION_HANDLED | {"lambda_ell"},
        "its step control, secant predictor and stopping rules have no such option",
    )
    if config.d_lambda_init > translation.value("continuation.maximum_step"):
        translation.honour("continuation.maximum_step", float(config.d_lambda_init))
    for name, target in _CONTINUATION.items():
        requested = getattr(config, name)
        if name == "step_max":
            limit = 255 if analysis == "ll" else 256
            if not 1 <= requested <= limit:
                raise UnsupportedSettingError(
                    "[continuation].step_max", requested,
                    f"it stores at most {limit} accepted states of this analysis",
                )
        elif requested <= 0 and name not in {"d_lambda_diff_scaled_min", "d_t_min"}:
            raise EngineBackendError(f"[continuation].{name} = {requested!r} must be positive")
        else:
            requested = float(requested)
        translation.honour(f"continuation.{target}", requested)
    slope = config.relative_slope_tol
    if slope != 0.0:
        if analysis != "ll":
            raise EngineBackendError(
                f"[continuation].relative_slope_tol = {slope!r} ends a limit load only; "
                "strength reduction has d_lambda_diff_scaled_min"
            )
        if not 0.0 < slope < 1.0:
            raise EngineBackendError(
                f"[continuation].relative_slope_tol = {slope!r} must be at least 0 and below 1"
            )
        # A run states this setting only when it uses it.
        translation.honour("continuation.relative_slope_tolerance", slope)
    if analysis == "ssr" and config.d_t_min != 0.0:
        translation.report(
            LEGACY_BEHAVIOUR,
            "continuation.d_t_min",
            config.d_t_min,
            "continuation.factor_increment_stop",
            "the engine also ends an SSR run when the factor grows by less than this; "
            "the legacy solver uses it for limit load only",
        )
    initial = config.init_newton_stopping_criterion
    criterion = _criterion(newton.stopping_criterion if initial is None else initial)
    if criterion == "absolute_delta_lambda":
        if initial is not None:
            raise UnsupportedSettingError(
                "[continuation].init_newton_stopping_criterion",
                initial,
                "the initial states accept a residual or a correction criterion",
            )
        criterion = "relative_residual"
    tolerance = config.init_newton_stopping_tol
    if tolerance is None:
        tolerance = newton.tol if newton.stopping_tol is None else newton.stopping_tol
    # The two belong together: a tolerance has no meaning under the other criterion.
    maintained = criterion == "relative_correction" and tolerance == 1e-3
    reason = "the engine catalog brings the initial states to residual equilibrium"
    translation.settle(
        "continuation.init_newton_stopping_criterion",
        criterion,
        "continuation.initial_nonlinear_stopping_criterion",
        maintained=(criterion,) if maintained else (),
        reason=reason,
    )
    translation.settle(
        "continuation.init_newton_stopping_tol",
        float(tolerance),
        "continuation.initial_nonlinear_stopping_tolerance",
        maintained=(tolerance,) if maintained else (),
        reason=reason,
    )


def _newton(config: NewtonConfig, translation: _Translation) -> None:
    _reject_changed(
        "newton",
        config,
        _NEWTON_HANDLED,
        "the engine's line search has no equivalent of the residual-based Armijo search",
    )
    if not 1 <= config.it_damp_max <= 64:
        raise UnsupportedSettingError(
            "[newton].it_damp_max", config.it_damp_max, "it takes 1 to 64 halvings"
        )
    translation.settle(
        "newton.it_damp_max",
        config.it_damp_max,
        "nonlinear.maximum_line_search_trials",
        maintained=(10,),
        reason="the engine catalog allows more halvings of a Newton step",
    )
    if config.accept_relaxed:
        translation.honour("nonlinear.allow_relaxed", True)
    translation.honour("nonlinear.maximum_iterations", config.it_max)
    translation.honour("nonlinear.regularization_minimum", float(config.r_min))
    for name in ("relative_tolerance", "absolute_tolerance"):
        translation.honour(f"nonlinear.{name}", float(config.tol))
    tolerance = float(config.tol if config.stopping_tol is None else config.stopping_tol)
    translation.honour("nonlinear.stopping_tolerance", tolerance)
    translation.settle(
        "newton.stopping_criterion",
        _criterion(config.stopping_criterion),
        "nonlinear.stopping_criterion",
        maintained=("absolute_delta_lambda",),
        reason="the engine catalog accepts a state on its residual, not on a small factor change",
    )


def _check_linear(config: LinearSolverConfig) -> None:
    """Refuse solver settings that the engine cannot express."""
    if config.algorithm == "direct_debug":
        raise UnsupportedSettingError(
            "[linear].algorithm", config.algorithm, "it has no direct solver for the full system"
        )
    if config.pc_backend not in _LINEAR["pc_backend"].maintained:
        raise UnsupportedSettingError(
            "[pc].type", config.pc_backend, "its only preconditioner is p-multigrid"
        )
    _reject_changed(
        "linear",
        config,
        set(_LINEAR) | _LINEAR_DERIVED,
        "it belongs to a preconditioner or a debug path that the engine does not have",
    )
    for name, rule in _LINEAR.items():
        value = getattr(config, name)
        # A profile may leave a setting out; it then asks for nothing.
        if value is None or rule.engine is not None:
            continue
        if not any(_same(value, item) for item in rule.maintained):
            section, _, field = rule.path.rpartition(".")
            raise UnsupportedSettingError(
                f"[{section}].{field}",
                value,
                rule.report or "the engine supports only " + " or ".join(map(repr, rule.maintained)),
            )
    if config.petsc_opt:
        raise UnsupportedSettingError(
            "[petsc].extra", list(config.petsc_opt), "it takes no free PETSc options"
        )


def _linear(config: LinearSolverConfig, translation: _Translation, *, mechanics: bool) -> None:
    for name, rule in _LINEAR.items():
        requested = getattr(config, name)
        if requested is None:
            continue
        if not mechanics and name in {"tolerance", "max_iterations"}:
            continue  # Both sides take these from the seepage profile.
        if rule.engine is None:
            if rule.report is not None:
                translation.report(NOT_CARRIED, rule.path, requested, "", rule.report)
            elif name == "deflation_solver" and requested != "fgmres":
                translation.report(
                    NOT_CARRIED, rule.path, requested, "", "the engine has one deflated FGMRES"
                )
            continue
        if name == "pmg_smoother_max_it":
            _smoothing(requested, rule, translation)
            continue
        if name == "pmg_smoother_ksp_type" and requested != "chebyshev":
            raise UnsupportedSettingError(
                "[pmg].smoother_ksp_type",
                requested,
                "a legacy smoother name does not identify an engine smoother",
            )
        if rule.convert is not None:
            converted = rule.convert.get(requested)
            if converted is None:
                raise UnsupportedSettingError(
                    f"[{rule.path.rpartition('.')[0]}].{rule.path.rpartition('.')[2]}",
                    requested,
                    "the engine offers " + " and ".join(map(repr, rule.convert)),
                )
            requested = converted
        translation.settle(
            rule.path,
            requested,
            rule.engine,
            maintained=rule.maintained,
            reason=rule.report or "the engine catalog changed this value",
        )
    if config.pmg_options_file is not None:
        _options_file(Path(config.pmg_options_file), translation)


def _smoothing(requested: int, rule: _Rule, translation: _Translation) -> None:
    """One legacy smoothing count covers the engine's pre- and post-smoothing."""
    steps = [translation.value(f"pmg.{name}_smoothing_steps") for name in ("pre", "post")]
    if steps == [requested, requested]:
        return
    if requested in rule.maintained:
        translation.differences.append(
            Difference(
                ENGINE_POLICY,
                rule.path,
                requested,
                "pmg.pre_smoothing_steps, pmg.post_smoothing_steps",
                steps,
                rule.report or "",
            )
        )
        return
    for name in ("pre", "post"):
        translation.honour(f"pmg.{name}_smoothing_steps", requested)


def _options_file(path: Path, translation: _Translation) -> None:
    if not path.is_file():
        raise EngineBackendError(f"[petsc].options_file {path} does not exist")
    tokens = shlex.split(path.read_text(encoding="utf-8"), comments=True)
    index = 0
    while index < len(tokens):
        name = tokens[index]
        index += 1
        value = None
        if index < len(tokens) and not tokens[index].startswith("-"):
            value = tokens[index]
            index += 1
        reason = _OPTIONS_WITHOUT_EFFECT.get((name, value))
        if reason is None:
            raise UnsupportedSettingError(
                f"[petsc].options_file {path.name}: {name}",
                value,
                "it takes no free PETSc options",
            )
        translation.report(NOT_CARRIED, f"petsc.options_file: {name}", value, "", reason)


def _seepage(config: RunCaseConfig, directory: Path) -> tuple[str, dict[str, Any]]:
    """Return a catalog profile and the requested limits that it does not have."""
    requested = {
        "linear_tolerance": float(config.seepage.linear_tolerance),
        "linear_max_iter": int(config.seepage.linear_max_iter),
        "nonlinear_max_iter": int(config.seepage.nonlinear_max_iter),
    }
    if config.seepage.extra:
        name, value = min(config.seepage.extra.items())
        raise UnsupportedSettingError(f"[seepage].{name}", value, "it has no such setting")
    names = [f"seepage.{config.seepage.profile}"] if config.seepage.profile else []
    names += sorted(path.stem for path in directory.glob("seepage.*.json"))
    policies = {name: _policy(directory, name) for name in names if _exists(directory, name)}
    for name, policy in policies.items():
        if policy == requested:
            return name, {}
    name, policy = next(iter(policies.items()))
    return name, {
        f"seepage.{key}": value for key, value in requested.items() if not _same(policy[key], value)
    }


def _check_unread_settings(profile: str) -> None:
    """Refuse changed profile entries that the legacy loader ignores or reduces.

    The loader resolves rank limits for the current MPI size and never reads the
    other entries, so ``LinearSolverConfig`` does not show a change to them.
    """
    path = profile_files.SOLVER_PROFILE_DIR / f"{profile}.toml"
    if not path.is_file():
        return
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for setting, maintained in _UNREAD.items():
        section: Any = data
        *parents, name = setting.split(".")
        for parent in parents:
            section = section.get(parent, {})
        if name in section and not _same(section[name], maintained):
            raise UnsupportedSettingError(
                f"[{'.'.join(parents)}].{name}",
                section[name],
                "the engine keeps the vectors of accepted steps"
                if name == "recycle"
                else _LAYOUT,
            )


__all__ = [
    "CATALOG_CASE",
    "DIFFERENCE_KINDS",
    "ENGINE_ADDITION",
    "ENGINE_POLICY",
    "LEGACY_BEHAVIOUR",
    "LEGACY_HINT",
    "NOT_CARRIED",
    "Difference",
    "EngineBackendError",
    "PolicyTranslation",
    "UnsupportedSettingError",
    "translate_policies",
]
