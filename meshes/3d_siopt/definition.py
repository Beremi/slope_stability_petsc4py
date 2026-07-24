from pathlib import Path

from petsc_ssr.assets.factories import build_problem_asset_3d


ASSET_DIR = Path(__file__).resolve().parent

GLUED_BOTTOM_DIRICHLET = [
    {"target": "x_lock", "components": ["x"]},
    {"target": "base", "components": ["x", "y", "z"]},
    {"target": "z_lock", "components": ["z"]},
]

ROLLER_BASE_DIRICHLET = [
    {"target": "x_lock", "components": ["x"]},
    {"target": "base", "components": ["y"]},
    {"target": "z_lock", "components": ["z"]},
]

ASSET = build_problem_asset_3d(
    asset_id="3d_siopt",
    asset_dir=ASSET_DIR,
    default_variant="reference_l0.msh",
    mesh_variants={
        name: {"source": {"path": name}}
        for name in (
            "reference_l0.msh",
            "reference_l1.msh",
            "reference_l5.msh",
        )
    },
    materials={
        "siopt_reference": {"c0": 15.0, "phi": 20.0, "psi": 20.0, "young": 40000.0, "poisson": 0.30, "gamma_sat": 20.0, "gamma_unsat": 20.0},
    },
    region_assignment={
        "reference_mass": "siopt_reference",
    },
    mechanics={
        "default_profile": "glued_bottom",
        "dirichlet": GLUED_BOTTOM_DIRICHLET,
        "profiles": {
            "default": {"dirichlet": GLUED_BOTTOM_DIRICHLET},
            "glued_bottom": {"dirichlet": GLUED_BOTTOM_DIRICHLET},
            "fixed_base": {"dirichlet": GLUED_BOTTOM_DIRICHLET},
            "roller_base": {"dirichlet": ROLLER_BASE_DIRICHLET},
        },
    },
)
