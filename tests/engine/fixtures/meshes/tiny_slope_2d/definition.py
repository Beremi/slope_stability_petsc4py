from pathlib import Path

from petsc_ssr.assets.factories import build_problem_asset_2d

ASSET = build_problem_asset_2d(
    asset_id="tiny_slope_2d",
    asset_dir=Path(__file__).resolve().parent,
    default_variant="default.msh",
    mesh_variants={"default.msh": {"source": {"path": "default.msh"}}},
    materials={
        "soil": {"c0": 3.0, "phi": 30.0, "psi": 0.0, "young": 10000.0, "poisson": 0.3, "gamma_sat": 20.0, "gamma_unsat": 20.0},
    },
    region_assignment={"soil": "soil"},
    mechanics={
        "dirichlet": [
            {"target": "left", "components": ["x"]},
            {"target": "base", "components": ["x", "y"]},
        ],
    },
)
