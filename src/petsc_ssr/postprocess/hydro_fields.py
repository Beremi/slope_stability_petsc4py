"""Arrays derived from a pore-pressure field in the node order of a case mesh."""

from __future__ import annotations

from typing import Any

import numpy as np

from petsc_ssr.problem_asset_runtime import (
    build_seepage_boundary_for_resolved_asset,
    load_seepage_problem_spec,
)
from petsc_ssr.seepage.flow import (
    _finalize_seepage_outputs,
    assemble_auxiliary_matrices,
    heter_conduct,
    penalty_parameters_2d,
    penalty_parameters_3d,
)


def seepage_element_fields(
    coord: np.ndarray, elem: np.ndarray, elem_type: str, pressure: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the pressure gradient, the saturated elements and the points per element."""

    assembly = assemble_auxiliary_matrices(coord, elem, elem_type)
    eps = penalty_parameters_2d(coord, elem) if coord.shape[0] == 2 else penalty_parameters_3d(coord, elem)
    _, grad_p, mater_sat = _finalize_seepage_outputs(assembly, pressure, eps)
    return grad_p, mater_sat, int(assembly.n_q)


def build_seepage_case_arrays(
    resolved: Any,
    *,
    elem_type: str,
    coord: np.ndarray,
    elem: np.ndarray,
    surf: np.ndarray,
    material_id: np.ndarray,
    boundary_labels: np.ndarray,
    pressure: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build the ``petsc_run.npz`` arrays of a seepage case."""

    seepage_spec = load_seepage_problem_spec(resolved)
    grho = float(seepage_spec.seepage.water_unit_weight)
    q_w, pw_d = build_seepage_boundary_for_resolved_asset(resolved, coord, surf, boundary_labels, grho=grho)
    pw = np.asarray(pressure, dtype=np.float64)
    grad_p, mater_sat, n_q = seepage_element_fields(coord, elem, elem_type, pw)
    conductivity = np.asarray(seepage_spec.conductivity, dtype=np.float64).ravel()
    required = int(material_id.max()) + 1 if material_id.size else 1
    if conductivity.size == 1 and required > 1:
        conductivity = np.repeat(conductivity, required)
    return {
        "coord": coord,
        "elem": elem,
        "surf": surf,
        "material_identifier": material_id,
        "q_w": np.asarray(q_w, dtype=bool),
        "pw_d": np.asarray(pw_d, dtype=np.float64),
        "conduct0": np.asarray(heter_conduct(material_id, n_q, conductivity), dtype=np.float64),
        "pw": pw,
        "pressure": pw,
        "grad_p": np.asarray(grad_p, dtype=np.float64),
        "mater_sat": np.asarray(mater_sat, dtype=bool),
    }
