from pathlib import Path

from petsc_ssr.assets.factories import build_problem_asset_3d


ASSET_DIR = Path(__file__).resolve().parent

GLUED_BOTTOM_DIRICHLET = [
    {"target": "x_lock", "components": ["x"]},
    {"target": "base", "components": ["x", "y", "z"]},
    {"target": "z_lock", "components": ["z"]},
]

LEGACY_ROLLER_DIRICHLET = [
    {"target": "x_lock", "components": ["x"]},
    {"target": "base", "components": ["y"]},
    {"target": "z_lock", "components": ["z"]},
]

# slope_stability_3D_homo_SSR_surface_load.m: 50 kPa on the crest.
CREST_PRESSURE = [
    {"target": "crest", "kind": "traction", "value_model": {"type": "normal-pressure", "value": -50.0}},
]

ASSET = build_problem_asset_3d(
    asset_id="3d_homo_slope",
    asset_dir=ASSET_DIR,
    default_variant="adaptive_family_a_l1.msh",
    mesh_variants={
        name: {"source": {"path": name}}
        for name in (
            "adaptive_family_a_l1.msh",
            "adaptive_family_a_l2.msh",
            "adaptive_family_a_l3.msh",
            "adaptive_family_a_l4.msh",
            "adaptive_family_a_l5.msh",
            "uniform_family_a.msh",
            "adaptive_family_b_l1.msh",
            "adaptive_family_b_l2.msh",
            "adaptive_family_b_l3.msh",
            "adaptive_family_b_l4.msh",
            "adaptive_family_b_l5.msh",
            "uniform_family_b.msh",
        )
    }
    # The P2 mesh of MATLAB v1.0.0 (+MESH/mesh_P2_3D.m), whose diagonals above the
    # foundation are curved.
    | {"structured_h1.0.msh": {"source": {"path": "structured_h1.0.msh"}, "geometry_order": 2}},
    materials={
        "homogeneous_slope": {"c0": 6.0, "phi": 45.0, "psi": 0.0, "young": 40000.0, "poisson": 0.30, "gamma_sat": 20.0, "gamma_unsat": 20.0},
    },
    region_assignment={
        "slope_mass": "homogeneous_slope",
    },
    mechanics={
        "dirichlet": GLUED_BOTTOM_DIRICHLET,
        "profiles": {
            "default": {"dirichlet": GLUED_BOTTOM_DIRICHLET},
            "glued_bottom": {"dirichlet": GLUED_BOTTOM_DIRICHLET},
            "legacy_rollers": {"dirichlet": LEGACY_ROLLER_DIRICHLET},
            "surface_load": {"dirichlet": GLUED_BOTTOM_DIRICHLET, "neumann": CREST_PRESSURE},
        },
    },
)
