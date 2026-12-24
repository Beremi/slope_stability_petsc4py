from pathlib import Path

from petsc_ssr.assets.factories import build_problem_asset_3d, build_seepage_spec

ASSET = build_problem_asset_3d(
    asset_id="tiny_slope_3d",
    asset_dir=Path(__file__).resolve().parent,
    default_variant="default.msh",
    mesh_variants={"default.msh": {"source": {"path": "default.msh"}}},
    materials={
        "soil": {"c0": 3.0, "phi": 30.0, "psi": 0.0, "young": 10000.0, "poisson": 0.3, "gamma_sat": 20.0, "gamma_unsat": 18.0},
    },
    region_assignment={"soil": "soil"},
    mechanics={
        "dirichlet": [
            {"target": "x_lock", "components": ["x"]},
            {"target": "z_lock", "components": ["z"]},
            {"target": "base", "components": ["x", "y", "z"]},
        ],
    },
    seepage=build_seepage_spec(
        water_unit_weight=9.81,
        conductivity_mode="uniform",
        conductivity=[1.0e-6],
        head_bcs=[
            {"target": "head_dry", "kind": "dry"},
            {"target": "head_wet", "kind": "constant_level", "level": 1.5},
        ],
    ),
)
