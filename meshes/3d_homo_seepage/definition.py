"""The homogeneous 3D slope with a water level, from slope_stability_3D_homo_seepage_SSR.m.

This is the problem of CASE-015 in the engine's catalog.  The case file
``3d-homogeneous-seepage-ssr-concave`` names the asset ``3d_hetero_seepage_transition``
instead, which is another problem.
"""

from pathlib import Path

from petsc_ssr.assets.factories import build_problem_asset_3d, build_seepage_spec

ASSET_DIR = Path(__file__).resolve().parent

#: The level falls from 18 m at x = 0 to 12 m at x = 23 m and is constant after that.
WATER_LEVEL = {
    "kind": "piecewise_linear_level",
    "axis": "x",
    "points": [[0.0, 18.0], [23.0, 12.0]],
    "left_mode": "constant",
    "right_mode": "constant",
}

ASSET = build_problem_asset_3d(
    asset_id="3d_homo_seepage",
    asset_dir=ASSET_DIR,
    default_variant="structured_h1.0.msh",
    mesh_variants={
        "structured_h1.0.msh": {
            "source": {"path": "../3d_homo_slope/structured_h1.0.msh"},
            "geometry_order": 2,
        },
    },
    materials={
        "homogeneous_slope": {"c0": 6.0, "phi": 45.0, "psi": 0.0, "young": 40000.0, "poisson": 0.30, "gamma_sat": 20.0, "gamma_unsat": 20.0, "hydraulic_conductivity": 1.0},
    },
    region_assignment={
        "slope_mass": "homogeneous_slope",
    },
    mechanics={
        "dirichlet": [
            {"target": "x_lock", "components": ["x"]},
            {"target": "base", "components": ["x", "y", "z"]},
            {"target": "z_lock", "components": ["z"]},
        ],
    },
    seepage=build_seepage_spec(
        water_unit_weight=9.81,
        conductivity_mode="by_material",
        head_bcs=[
            {"target": target, **WATER_LEVEL} for target in ("x_min", "x_max", "crest", "slope_surface")
        ],
    ),
)
