"""The homogeneous slope with a dilatancy angle of 40 degrees, to exercise Davis C.

It is not data of a MATLAB script.  The reduced friction angle falls below 40 degrees at a
factor of 1.19, so the reduction of Davis C changes its rule along the path.
"""

from pathlib import Path

from petsc_ssr.assets.factories import build_problem_asset_2d

ASSET_DIR = Path(__file__).resolve().parent

ASSET = build_problem_asset_2d(
    asset_id="2d_homo_slope_dilatant",
    asset_dir=ASSET_DIR,
    default_variant="structured_h1.0.msh",
    mesh_variants={
        "structured_h1.0.msh": {
            "source": {"path": "../2d_homo_slope/structured_h1.0.msh"},
            "geometry_order": 2,
        },
    },
    materials={
        "homogeneous_slope": {"c0": 6.0, "phi": 45.0, "psi": 40.0, "young": 40000.0, "poisson": 0.30, "gamma_sat": 20.0, "gamma_unsat": 20.0},
    },
    region_assignment={
        "slope_mass": "homogeneous_slope",
    },
    mechanics={
        "dirichlet": [
            {"target": "left", "components": ["x"]},
            {"target": "right", "components": ["x"]},
            {"target": "base", "components": ["x", "y"]},
        ],
    },
)
