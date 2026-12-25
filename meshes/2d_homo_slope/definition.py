from pathlib import Path

from petsc_ssr.assets.factories import build_problem_asset_2d


ASSET_DIR = Path(__file__).resolve().parent

ASSET = build_problem_asset_2d(
    asset_id="2d_homo_slope",
    asset_dir=ASSET_DIR,
    default_variant="h1.0.msh",
    mesh_variants={
        "h1.0.msh": {"source": {"path": "h1.0.msh"}},
        "h0.5.msh": {"source": {"path": "h0.5.msh"}},
        # The P2 meshes of MATLAB v1.0.0 (+MESH/mesh_P2_2D.m): the same vertices, and edge
        # nodes that lie off the middle of the diagonals above the foundation.
        "structured_h1.0.msh": {"source": {"path": "structured_h1.0.msh"}, "geometry_order": 2},
        "structured_h0.5.msh": {"source": {"path": "structured_h0.5.msh"}, "geometry_order": 2},
    },
    materials={
        "homogeneous_slope": {"c0": 6.0, "phi": 45.0, "psi": 0.0, "young": 40000.0, "poisson": 0.30, "gamma_sat": 20.0, "gamma_unsat": 20.0},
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
        "profiles": {
            "default": {},
            # slope_stability_2D_homo_SSR_surface_load.m: 50 kPa on the crest, base free to slide.
            "surface_load": {
                "dirichlet": [
                    {"target": "left", "components": ["x"]},
                    {"target": "right", "components": ["x"]},
                    {"target": "base", "components": ["y"]},
                ],
                "neumann": [
                    {
                        "target": "crest",
                        "kind": "traction",
                        "value_model": {"type": "normal-pressure", "value": -50.0},
                    },
                ],
            },
        },
    },
)
