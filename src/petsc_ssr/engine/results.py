"""Convert a finished engine run into this repository's run artifacts.

The converted directory has the layout of a legacy run (``data/petsc_run.npz``,
``data/run_info.json``, ``data/summary.json``, ``data/continuation_curve.csv``,
``exports/final_solution.vtu``), so the reports, the VTU reader and the
notebooks read it unchanged.  Five rules hold throughout:

* Fields are matched by the engine's stable ids (see ``nodes``), never by
  position or by nearest coordinate.
* A quantity that the engine does not report is recorded as missing: ``null``
  in JSON, an empty cell in CSV, no array in the ``.npz``, and its name in the
  list ``missing``.  It is never written as zero.
* A finished, converged run is converted.  States that were accepted at ten
  times the tolerance count as converged only when the case allows them
  (``accept_relaxed``); the summary then has the outcome ``accepted_relaxed``.
* A run that ended before its goal is converted if the engine marked its result as
  partial.  The artifacts then describe the states accepted before, the fields
  are those of the last one, and ``run_info.json``, ``summary.json`` and the
  manifest say ``"partial": true``.
* Files appear in the output directory after everything was built,
  ``data/run_info.json`` last.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from slope_stability.resolution import load_compiled_problem
from slope_stability.results import ResultValidationError, open_result
from slope_stability.results.views import Result

from ..config import load_run_case_config
from ..config.manifest import build_environment_manifest
from ..core.run_config import RunCaseConfig
from ..export import write_vtu
from ..postprocess import CaseMesh, build_field_exports, rebuild_case_mesh
from ..postprocess.hydro_fields import build_seepage_case_arrays, seepage_element_fields
from ..problem_asset_runtime import (
    build_mesh_for_resolved_asset,
    build_native_problem_manifest,
    resolve_problem_asset_from_config,
)
from .launch import RUN_RECORD_KIND
from .nodes import MeshMap, map_mesh, read_package_mesh
from .policies import EngineBackendError

BACKEND = "engine"
#: Name reported where the legacy backend writes ``PETSC_DMPLEX_C_PMG``.
SOLVER_TYPE = "SLOPE_ENGINE"

_FINISHED_OUTCOMES = frozenset(
    {"converged_criterion", "completed_control_horizon", "completed_requested_step_horizon"}
)
#: A finished path with at least one state accepted at ten times the tolerance.
_RELAXED_OUTCOME = "accepted_relaxed"
# Solve roles of the engine's history rows (SsResultRole).
_ROLE_ELASTIC, _ROLE_SEEPAGE = 5, 6
# Phases of ``summary.timings``; they follow one another.
_PHASES = ("setup", "restore", "seepage", "elastic_predictor", "analysis")

#: Measurements of the legacy ``summary.json`` that the engine does not report.
UNAVAILABLE_MEASUREMENTS = (
    "elastic_assembly_time",
    "assembly_time",
    "tangent_assembly_time",
    "residual_assembly_time",
    "operator_build_time",
    "ksp_setup_time",
    "preconditioner_setup_time",
    "line_search_time",
    "linear_operator_matvec_time",
    "krylov_orthogonalization_time",
    "krylov_least_squares_time",
    "krylov_solution_update_time",
    "pmg_apply_calls",
    "pmg_operator_updates",
    "pmg_operator_update_time",
    "pmg_fine_smooth_time",
    "pmg_p2_smooth_time",
    "pmg_restrict_time",
    "pmg_prolong_time",
    "pmg_transfer_time",
    "pmg_coarse_solve_time",
    "pmg_residual_time",
    "deflation_orthogonalization_time",
    "deflation_coarse_initial_time",
    "deflation_coarse_initial_calls",
    "deflation_pc_apply_time",
    "deflation_base_pc_apply_time",
    "deflation_projector_time",
    "deflation_projected_pc_calls",
)
_CURVE_COLUMNS = (
    "step", "phase", "omega", "lambda", "d_omega", "d_lambda", "u_max", "attempts",
    "newton_iterations", "linear_iterations", "line_search_iterations", "rel_residual",
    "rel_correction", "step_wall_time", "assembly_time", "solve_time", "line_search_time",
    "stop_reason",
)  # fmt: skip

_RUN_INFO = Path("data") / "run_info.json"
_CASE_COPY = Path("generated_case.toml")
_COMMAND = Path("command.json")
#: Files of a converted run, in the order in which they appear.
ARTIFACT_FILES = (
    _CASE_COPY,
    _COMMAND,
    Path("data") / "environment.json",
    Path("data") / "native_problem_manifest.json",
    Path("data") / "resolved_run_manifest.json",
    Path("data") / "summary.json",
    Path("data") / "continuation_curve.csv",
    Path("data") / "petsc_run.npz",
    Path("exports") / "final_solution.vtu",
    _RUN_INFO,
)
_STAGING = ".engine-artifacts.partial"


class ResultConversionError(EngineBackendError):
    """The engine run is not finished, or its result does not fit the case."""


def remove_artifacts(output_directory: str | Path) -> None:
    """Delete the files of an earlier converted or legacy run, ``run_info.json`` first.

    Two files that are written before the run stay: ``generated_case.toml``, where the
    notebooks put the case, and the ``command.json`` of ``petsc-ssr suite run``.
    """
    output = Path(output_directory)
    for name in reversed(ARTIFACT_FILES):
        if name != _CASE_COPY and not (name == _COMMAND and _is_suite_command(output)):
            (output / name).unlink(missing_ok=True)
    shutil.rmtree(output / _STAGING, ignore_errors=True)


def _is_suite_command(output: Path) -> bool:
    try:
        command = json.loads((output / _COMMAND).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(command, dict) and command.get("kind") == "petsc_ssr_suite_command"


def convert_run(run_directory: str | Path, output_directory: str | Path) -> Path:
    """Write the artifacts of an engine run and return ``run_info.json``.

    Args:
        run_directory: Directory made by ``prepare_run`` after a successful run, or
            after one with a partial result.
        output_directory: Receives the artifacts.  Artifacts of an earlier run are
            deleted first, also when the conversion then fails.

    Raises:
        ResultConversionError: The run did not finish successfully and has no partial
            result, or the result belongs to another run.
        NodeMappingError: A field cannot be mapped to the case mesh.
    """
    output = Path(output_directory).resolve()
    remove_artifacts(output)
    source = _RunFiles.open(Path(run_directory).resolve())
    try:
        staging = output / _STAGING
        for name in ARTIFACT_FILES:
            (staging / name).parent.mkdir(parents=True, exist_ok=True)
        try:
            _Conversion(source, output).write(staging)
            if _is_suite_command(output):
                (staging / _COMMAND).unlink()
            for name in ARTIFACT_FILES:
                if (staging / name).exists():
                    (output / name).parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staging / name, output / name)
        except BaseException:
            remove_artifacts(output)
            raise
        shutil.rmtree(staging)
    finally:
        source.result.close()
    return output / _RUN_INFO


# --------------------------------------------------------------------------
# Input


@dataclass(frozen=True)
class _RunFiles:
    """The verified files of one engine run."""

    directory: Path
    record: dict[str, Any]
    result: Result
    resolved: dict[str, Any]
    package: Path

    @classmethod
    def open(cls, directory: Path) -> _RunFiles:
        path = directory / "input" / "run.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ResultConversionError(f"{directory} is not an engine run: {error}") from error
        if record.get("kind") != RUN_RECORD_KIND:
            raise ResultConversionError(f"{path} does not describe an engine run")
        if not (directory / record["result"]).is_dir():
            raise ResultConversionError(f"The engine run in {directory} wrote no result")
        try:
            result = open_result(directory / record["result"])
        except ResultValidationError as error:
            # A run that failed early has no fields, so its result cannot be opened either.
            raise ResultConversionError(
                f"The engine run in {directory} has no usable result: {error}"
            ) from error
        if not isinstance(result, Result):
            raise ResultConversionError(f"The result of the engine run in {directory} is incomplete")
        try:
            resolved = json.loads((directory / record["resolved_run"]).read_text(encoding="utf-8"))
            _require_finished(result, relaxed=resolved["nonlinear"]["allow_relaxed"])
            package = directory / record["package"]
            problem = load_compiled_problem(package / "problem.json")
            expected = {
                "run_id": record["run_id"],
                "problem_id": record["problem_id"],
                "build_id": record["engine"]["build_id"],
            }
            for name, value in expected.items():
                if getattr(result, name) != value:
                    raise ResultConversionError(
                        f"The result has {name} {getattr(result, name)}, but the run is {value}"
                    )
            if problem.problem_id != record["problem_id"]:
                raise ResultConversionError(f"{package} is not the problem of this run")
        except BaseException:
            result.close()
            raise
        return cls(directory, record, result, resolved, package)


def _require_finished(result: Result, *, relaxed: bool) -> None:
    """Refuse an unfinished run without the mark, and relaxed states that are not allowed."""
    outcome = result.analysis.outcome
    finished = outcome in _FINISHED_OUTCOMES or (relaxed and outcome == _RELAXED_OUTCOME)
    if result.status == "succeeded" and result.complete and finished:
        return
    if _marked_partial(result) and result.status != "succeeded" and len(_state_index(result)):
        return
    raise ResultConversionError(
        f"The engine run is not a converged, finished run (status {result.status}, outcome "
        f"{outcome}) and has no partial result; its files stay in {result.path}"
    )


def _marked_partial(result: Result) -> bool:
    return result.envelope["terminal_status"].get("partial") is True


# --------------------------------------------------------------------------
# Histories


@dataclass(frozen=True)
class _Steps:
    """Per accepted state: the path and the work of its accepted attempt."""

    step: np.ndarray
    omega: np.ndarray
    factor: np.ndarray
    displacement: np.ndarray
    attempts: np.ndarray
    newton: np.ndarray
    linear: np.ndarray
    line_search: np.ndarray
    convergence: np.ndarray
    correction: np.ndarray


def _read_steps(result: Result) -> _Steps:
    states = result.history("accepted").rows()
    index = _state_index(result)
    if not np.array_equal(states["state_id"], index["state_id"]):
        raise ResultConversionError("The history and the state index of the result disagree")
    # A limit-load path starts at the unloaded state, which belongs to no attempt.  The
    # seepage and elastic solves before the path belong to none either, nor to that state.
    newton, linear, search = (
        _mechanics_rows(result, name) for name in ("newton", "linear", "line_search")
    )
    attempts = states["attempt_id"].astype(np.int64)

    def total(rows: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        counts = np.bincount(
            rows["attempt_id"].astype(np.int64),
            weights=weights,
            minlength=int(attempts.max(initial=0)) + 1,
        )
        return np.rint(counts[attempts]).astype(np.int64)

    correction = np.full(len(attempts), np.nan)
    for position, attempt in enumerate(attempts):
        rows = newton[newton["attempt_id"] == attempt]
        if len(rows):
            correction[position] = rows["auxiliary"][-1]
    return _Steps(
        step=index["accepted_ordinal"].astype(np.int64),
        omega=index["work"].astype(np.float64),
        factor=index["factor"].astype(np.float64),
        displacement=index["displacement_maximum"].astype(np.float64),
        attempts=attempts,
        newton=total(newton),
        linear=total(linear, linear["iterations"].astype(np.float64)),
        line_search=total(search),
        convergence=states["residual"].astype(np.float64),
        correction=correction,
    )


def _mechanics_rows(result: Result, table: str) -> np.ndarray:
    rows = result.history(table).rows()
    rows = rows[~np.isin(rows["role"], (_ROLE_ELASTIC, _ROLE_SEEPAGE))]
    if table == "linear":
        # An iteration with two systems has a third row that repeats one of the two
        # solves.  Only rows of a solve have a time.
        rows = rows[np.isfinite(rows["seconds"])]
    return rows


def _seepage_starts(result: Result) -> list[np.ndarray]:
    """Return the Newton rows of every start of the seepage solve, in order.

    The iteration number begins again with each start, so a row is assigned by its
    parent, the row of its start.  The last start gave the solution.
    """
    starts = result.history("seepage").rows()
    starts = starts[starts["role"] == _ROLE_SEEPAGE]
    newton = result.history("newton").rows()
    newton = newton[newton["role"] == _ROLE_SEEPAGE]
    groups = [
        newton[newton["parent_row_id"] == start["row_id"]] for start in np.sort(starts, order="ordinal")
    ]
    if not groups or not len(groups[-1]) or sum(map(len, groups)) != len(newton):
        raise ResultConversionError("The iterations of the seepage solve do not belong to its starts")
    return groups


def _state_index(result: Result) -> np.ndarray:
    import h5py

    with h5py.File(result.path / "result.h5", "r") as handle:
        return handle["states/index/rows"][:]


@dataclass(frozen=True)
class _Timings:
    """Wall times that the engine measured, in seconds on the slowest rank."""

    #: From the start of the solver to the start of writing the result.
    wall: float
    continuation: float | None
    #: All linear solves, and those of the continuation.
    linear_solve: float
    analysis_linear_solve: float
    #: Per accepted state: its attempts, including the rejected ones before it.
    step_wall: np.ndarray
    step_linear_solve: np.ndarray


def _read_timings(result: Result) -> _Timings | None:
    """Return the times stated in a result, or None if it states none."""
    timings = result.timings
    if not timings:
        return None
    accepted = result.history("accepted").rows()["attempt_id"].astype(np.int64)
    linear = _mechanics_rows(result, "linear")

    def per_state(rows: np.ndarray) -> np.ndarray:
        # Accepted attempts ascend; an attempt belongs to the next accepted state.
        attempts = rows["attempt_id"].astype(np.int64)
        state = np.searchsorted(accepted, attempts)
        kept = state < len(accepted)
        return np.bincount(state[kept], weights=rows["seconds"][kept], minlength=len(accepted))

    return _Timings(
        wall=float(sum(timings.get(f"{phase}_seconds", 0.0) for phase in _PHASES)),
        continuation=timings.get("analysis_seconds"),
        linear_solve=float(timings["linear_solve_seconds"]),
        analysis_linear_solve=float(linear["seconds"].sum()),
        step_wall=per_state(result.history("attempt").rows()),
        step_linear_solve=per_state(linear),
    )


# --------------------------------------------------------------------------
# Output


class _Conversion:
    def __init__(self, source: _RunFiles, output: Path) -> None:
        self.source, self.output = source, output
        self.result, self.record = source.result, source.record
        self.config: RunCaseConfig = load_run_case_config(
            source.directory / "input" / "case.toml", world_size=1
        )
        self.ranks = int(self.record["layout"]["ranks"])
        self.case_mesh: CaseMesh = rebuild_case_mesh(self.config, mpi_size=self.ranks)
        self.order = int(self.result.envelope["summary"]["field_order"])
        if self.config.problem.elem_type != f"P{self.order}":
            raise ResultConversionError(
                f"The result is P{self.order}, but the case is {self.config.problem.elem_type}"
            )
        self.resolved = resolve_problem_asset_from_config(self.config)
        self.mesh_map: MeshMap = map_mesh(
            self.case_mesh.coord,
            self.case_mesh.elem,
            read_package_mesh(source.package, self.order),
            curved=self.resolved.variant.get("geometry_order", 1) != 1,
        )
        self.timings = _read_timings(self.result)
        self.missing: list[str] = []
        self.partial = _marked_partial(self.result)
        # Such a result has no terminal state; its fields are those of the last one.
        self.state: int | Literal["terminal"] = (
            int(_state_index(self.result)["state_id"][-1]) if self.partial else "terminal"
        )

    @property
    def is_seepage(self) -> bool:
        return self.config.problem.analysis.lower() == "seepage"

    def write(self, target: Path) -> None:
        """Write every artifact below ``target``."""
        arrays, summary, details = self._seepage() if self.is_seepage else self._mechanics(target)
        self._write_vtu(target / "exports" / "final_solution.vtu", arrays)
        np.savez_compressed(target / "data" / "petsc_run.npz", **arrays)
        self.missing += [name for name, value in summary.items() if value is None]
        missing = list(dict.fromkeys(self.missing))
        manifest = self._manifest(missing)
        for name, document in (
            ("command.json", self._command()),
            ("data/environment.json", build_environment_manifest(mpi_size=self.ranks)),
            ("data/native_problem_manifest.json", self._problem_manifest()),
            ("data/resolved_run_manifest.json", manifest),
            ("data/summary.json", summary),
            (
                "data/run_info.json",
                {**details, "partial": self.partial, "backend": manifest["backend"], "engine": manifest["engine"],
                 **self._driver(), "missing": missing},
            ),
        ):  # fmt: skip
            (target / name).write_text(
                json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        shutil.copyfile(
            self.source.directory / "input" / "case.toml", target / _CASE_COPY
        )

    # Fields

    def _nodal(self, quantity: str, components: Sequence[str]) -> np.ndarray:
        field = self.result.field(quantity, state=self.state)
        selection = field.read()
        if selection.component_ids != tuple(components):
            raise ResultConversionError(
                f"The field {quantity} has the components {selection.component_ids}, "
                f"expected {tuple(components)}"
            )
        return self.mesh_map.nodal(selection.stable_ids, selection.values)

    def _pressure(self) -> np.ndarray:
        return self._nodal("pore_pressure", ("pressure",))[:, 0]

    # Mechanics

    def _mechanics(self, target: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        steps = _read_steps(self.result)
        displacement = self._nodal("displacement", ("x", "y", "z")[: self.case_mesh.dim]).T
        arrays: dict[str, Any] = {
            "step": steps.step,
            "omega_hist": steps.omega,
            "lambda_hist": steps.factor,
            "load_factor_hist": steps.factor,
            "Umax_hist": steps.displacement,
            "U": displacement,
            "step_U": np.empty((0, *displacement.shape)),
            "stats_step_index": steps.step,
            "stats_step_omega": steps.omega,
            "stats_step_lambda": steps.factor,
            "stats_step_newton_iterations": steps.newton,
            "stats_step_linear_iterations": steps.linear,
        }
        self.missing += ["stats_step_assembly_time", "stats_step_line_search_time"]
        timings = self.timings
        if timings is not None:
            arrays["stats_step_solve_time"] = timings.step_linear_solve
        else:
            self.missing.append("stats_step_solve_time")
        if "pore_pressure" in self.result.quantities:
            pressure = self._pressure()
            _, saturated, _ = seepage_element_fields(
                self.case_mesh.coord, self.case_mesh.elem, f"P{self.order}", pressure
            )
            arrays.update(dict.fromkeys(("pore_pressure_export", "pw_export", "seepage_pw_reordered"), pressure))
            arrays.update(dict.fromkeys(("mater_sat", "seepage_mater_sat", "saturation"), saturated.astype(np.float64)))
        criteria = {
            self.source.resolved["nonlinear"]["stopping_criterion"],
            self.source.resolved["continuation"].get(
                "initial_nonlinear_stopping_criterion",
                self.source.resolved["nonlinear"]["stopping_criterion"],
            ),
        }
        # The engine records the measure that stopped Newton; only that one is known.
        residual_known = criteria == {"relative_residual"}
        self._write_curve(target / "data" / "continuation_curve.csv", steps, timings, residual_known)
        summary = self._mechanics_summary(steps, timings, residual_known)
        details = {
            "run_info": {
                "python_version": "slope-stability engine",
                "mpi_size": self.ranks,
                "omp_threads": int(self.record["layout"]["threads"]),
                "analysis": self.config.problem.analysis,
                "mechanics_backend": "slope_stability_engine",
                "solver_type": SOLVER_TYPE,
                "unknowns": summary["global_dofs"],
                "step_count": summary["accepted_steps"],
                **({} if timings is None else {"runtime_seconds": timings.wall}),
            },
            "params": self._params(),
            "timings": {
                "continuation_total_wall_time": summary["continuation_wall_time"],
                "wall_time": summary["wall_time"],
                "linear": {
                    "attempt_linear_iterations_total": summary["total_linear_its"],
                    "attempt_linear_solve_time_total": summary["linear_solve_time"],
                },
            },
            "c_hotpath_summary": summary,
            "lambda_last": summary["lambda_last"],
            "omega_last": summary["omega_last"],
            "final_rel": summary["final_rel"],
            "final_rel_correction": summary["final_rel_correction"],
            "newton_iterations_total": summary["total_newton_its"],
        }
        return arrays, summary, details

    def _mechanics_summary(
        self, steps: _Steps, timings: _Timings | None, residual_known: bool
    ) -> dict[str, Any]:
        newton, linear, search = (
            _mechanics_rows(self.result, name) for name in ("newton", "linear", "line_search")
        )
        seepage = self.result.history("linear").rows()
        seepage = seepage[seepage["role"] == _ROLE_SEEPAGE]
        deflation = self.result.history("deflation").rows()
        assert self.case_mesh.q_mask is not None
        return {
            **self._common_summary(),
            "global_dofs": int(np.count_nonzero(self.case_mesh.q_mask)),
            "accepted_steps": len(steps.step),
            "attempts": len(self.result.history("attempt").rows()),
            "total_newton_its": len(newton),
            "total_linear_its": int(linear["iterations"].sum()),
            "total_line_search_its": len(search),
            "seepage_linear_its": int(seepage["iterations"].sum()),
            "omega_last": float(steps.omega[-1]),
            "lambda_last": float(steps.factor[-1]),
            "u_max_last": float(steps.displacement[-1]),
            "final_rel": _finite(steps.convergence[-1]) if residual_known else None,
            "final_rel_correction": _finite(steps.correction[-1]),
            "linear_algorithm": self.source.resolved["linear"]["ksp_type"],
            "pc_variant": "pmg" if self.source.resolved["pmg"]["enabled"] else None,
            "deflation": bool(self.source.resolved["deflation"]["enabled"]),
            "deflation_max_vectors": self.source.resolved["deflation"].get("maximum_dimension"),
            "deflation_basis_cols": int(deflation["control"][-1]) if len(deflation) else None,
            "wall_time": None if timings is None else timings.wall,
            "continuation_wall_time": None if timings is None else timings.continuation,
            "linear_solve_time": None if timings is None else timings.analysis_linear_solve,
            **dict.fromkeys(UNAVAILABLE_MEASUREMENTS),
        }

    def _write_curve(
        self, path: Path, steps: _Steps, timings: _Timings | None, residual_known: bool
    ) -> None:
        columns: dict[str, Sequence[Any]] = {
            "step": steps.step.tolist(),
            "omega": steps.omega.tolist(),
            "lambda": steps.factor.tolist(),
            "d_omega": np.diff(steps.omega, prepend=steps.omega[:1]).tolist(),
            "d_lambda": np.diff(steps.factor, prepend=steps.factor[:1]).tolist(),
            "u_max": steps.displacement.tolist(),
            "attempts": steps.attempts.tolist(),
            "newton_iterations": steps.newton.tolist(),
            "linear_iterations": steps.linear.tolist(),
            "line_search_iterations": steps.line_search.tolist(),
            "rel_correction": [_finite(value) for value in steps.correction],
            "stop_reason": ["accepted"] * len(steps.step),
        }
        if residual_known:
            columns["rel_residual"] = [_finite(value) for value in steps.convergence]
        if timings is not None:
            columns["step_wall_time"] = timings.step_wall.tolist()
            columns["solve_time"] = timings.step_linear_solve.tolist()
        self.missing += [
            f"continuation_curve.csv:{name}" for name in _CURVE_COLUMNS if name not in columns
        ]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(_CURVE_COLUMNS)
            for row in range(len(steps.step)):
                values = (columns[name][row] if name in columns else None for name in _CURVE_COLUMNS)
                writer.writerow(["" if value is None else _number(value) for value in values])

    # Seepage

    def _seepage(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        mesh = self.case_mesh
        built = build_mesh_for_resolved_asset(self.resolved, elem_type=f"P{self.order}")
        starts = _seepage_starts(self.result)
        newton = starts[-1]
        newton_total = sum(map(len, starts))
        linear = self.result.history("linear").rows()
        iterations = int(linear["iterations"][linear["role"] == _ROLE_SEEPAGE].sum())
        criterion = float(newton["residual"][-1])
        arrays = build_seepage_case_arrays(
            self.resolved,
            elem_type=f"P{self.order}",
            coord=mesh.coord,
            elem=mesh.elem,
            surf=np.asarray(mesh.surf, dtype=np.int64),
            material_id=mesh.material_id,
            boundary_labels=np.asarray(built.boundary_labels, dtype=np.int64),
            pressure=self._pressure(),
        )
        arrays["criterion"] = np.asarray([criterion])
        arrays["linear_iterations"] = np.asarray([iterations], dtype=np.int64)
        timings = self.timings
        summary = {
            **self._common_summary(),
            "global_dofs": int(mesh.coord.shape[1]),
            "cells": int(mesh.elem.shape[1]),
            "newton_iterations": newton_total,
            "newton_iterations_per_start": [len(rows) for rows in starts],
            "linear_iterations": iterations,
            "final_criterion": _finite(criterion),
            "wall_time": None if timings is None else timings.wall,
            "solve_time": None if timings is None else timings.linear_solve,
            "assembly_time": None,
        }
        seepage = self.config.seepage
        details = {
            "run_info": {
                **({} if timings is None else {"runtime_seconds": timings.wall}),
                "mpi_size": self.ranks,
                "omp_threads": int(self.record["layout"]["threads"]),
                "mpi_mode": "distributed_petsc",
                "analysis": "seepage",
                "mesh_file": str(self.resolved.mesh_path),
                "mesh_nodes": summary["global_dofs"],
                "mesh_elements": summary["cells"],
                "solver_type": SOLVER_TYPE,
            },
            "params": {
                **self._params(),
                "asset_name": str(self.resolved.asset_name),
                "mesh_variant": str(self.resolved.variant_name),
                "seepage_profile": str(seepage.profile),
            },
            "history": {
                "criterion": [_finite(value) for value in newton["residual"]],
                "iterations": len(newton),
                "converged": True,
            },
            "timings": {
                "linear": {
                    "total_linear_iterations": iterations,
                    **({} if timings is None else {"solve_time": timings.linear_solve}),
                }
            },
            "c_hydro_summary": summary,
        }
        return arrays, summary, details

    # Shared documents

    def _common_summary(self) -> dict[str, Any]:
        terminal = self.result.envelope["terminal_status"]
        return {
            "engine": "slope_stability_engine",
            "backend": BACKEND,
            "engine_revision": self.record["engine"]["source"].get("revision"),
            "analysis": self.config.problem.analysis,
            "method": self.result.analysis.method,
            "outcome": self.result.analysis.outcome,
            "stop_reason": terminal["stop_reason"],
            "partial": self.partial,
            "ranks": self.ranks,
            "threads": int(self.record["layout"]["threads"]),
        }

    def _driver(self) -> dict[str, Any]:
        """What a Python script replaced in the engine; nothing for the executable."""
        session = self.result.envelope["extensions"].get("session")
        return {} if session is None else {"session": session}

    def _params(self) -> dict[str, Any]:
        return {
            "case_config": self.record["case_config"],
            "mesh_file": str(self.resolved.mesh_path),
            "elem_type": f"P{self.order}",
        }

    def _manifest(self, missing: list[str]) -> dict[str, Any]:
        directory, record = self.source.directory, self.record
        return {
            "kind": "petsc_ssr_resolved_run_manifest",
            "schema_version": 1,
            "backend": BACKEND,
            "case": self.config.problem.name,
            "catalog_case": record["catalog_case"],
            "engine": record["engine"],
            "layout": record["layout"],
            "mpi": {"size": self.ranks},
            "mesh": {
                "path": str(self.resolved.mesh_path),
                "dimension": int(self.case_mesh.dim),
                "element_degree": self.order,
                "refine_levels": 0,
            },
            "result": {
                "status": self.result.status,
                "partial": self.partial,
                "outcome": self.result.analysis.outcome,
                "stop_reason": self.result.envelope["terminal_status"]["stop_reason"],
                "result_id": self.result.result_id,
                "run_id": self.result.run_id,
                "problem_id": self.result.problem_id,
            },
            # Settings of the case file that the engine treats differently.
            "differences": str(directory / "input" / "differences.json"),
            **self._driver(),
            "artifacts": {
                "output_dir": str(self.output),
                "engine_run_directory": str(directory),
                "engine_result": str(directory / record["result"]),
                "engine_resolved_run": str(directory / record["resolved_run"]),
                "engine_journal": str(directory / record["journal"]),
            },
            "missing": missing,
        }

    def _command(self) -> dict[str, Any]:
        return {
            "kind": "petsc_ssr_run_command",
            "schema_version": 1,
            "backend": BACKEND,
            "case": self.config.problem.name,
            "ranks": self.ranks,
            "threads": int(self.record["layout"]["threads"]),
            "command": self.record["command"],
            "output_dir": str(self.output),
        }

    def _problem_manifest(self) -> dict[str, Any]:
        return build_native_problem_manifest(
            self.resolved,
            case_id=self.config.problem.name,
            case_path=self.record["case_config"],
            analysis=self.config.problem.analysis,
            elem_type=self.config.problem.elem_type,
            solver_profile=self.config.linear_solver.profile,
            world_size=self.ranks,
            compatibility={
                "seepage_coupled": not self.is_seepage and "pore_pressure" in self.result.quantities
            },
        )

    def _write_vtu(self, path: Path, arrays: Mapping[str, Any]) -> None:
        if not self.config.export.write_solution_vtu:
            return
        mesh, elem_type = self.case_mesh, f"P{self.order}"
        cells = int(mesh.elem.shape[1])
        limit = int(os.environ.get("SSR_ROOT_STRAIN_EXPORT_MAX_CELLS", "50000"))
        with_strain = cells <= limit
        if not with_strain and mesh.dim == 3 and "U" in arrays:
            self.missing.append("final_solution.vtu:deviatoric_strain")
        point_data, cell_data = build_field_exports(
            arrays,
            n_cells=cells,
            coord=mesh.coord if with_strain else None,
            elem=mesh.elem if with_strain else None,
            elem_type=elem_type,
            dim=mesh.dim,
        )
        if self.is_seepage:
            cell_data["material_id"] = mesh.material_id
        # Like the legacy export: P4 keeps all points and fields on straight vertex cells.
        nodes = {1: mesh.dim + 1, 2: mesh.elem.shape[0], 4: mesh.dim + 1}[self.order]
        name = ("triangle6" if mesh.dim == 2 else "tetra10") if self.order == 2 else (
            "triangle" if mesh.dim == 2 else "tetra"
        )
        write_vtu(
            path,
            points=mesh.points,
            cell_blocks=[(name, mesh.elem[:nodes].T)],
            point_data=point_data,
            cell_data=cell_data,
        )


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _number(value: Any) -> str:
    return f"{value:.16e}" if isinstance(value, float) else str(value)
