"""Doctor command helpers."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any

from petsc_ssr.assets import available_problem_assets
from petsc_ssr.backends import DEFAULT_BACKEND
from petsc_ssr.config.profiles import (
    CONTINUATION_PROFILE_DIR,
    NEWTON_PROFILE_DIR,
    SEEPAGE_PROFILE_DIR,
    SOLVER_PROFILE_DIR,
)


def engine_payload() -> dict[str, Any]:
    """Describe the engine that ``petsc-ssr run --backend engine`` would use."""
    payload: dict[str, Any] = {
        "python_package": importlib.util.find_spec("slope_stability") is not None,
        "found": False,
        "prefix": None,
        "revision": None,
        "submodule_revision": None,
        "matches_submodule": None,
        "dirty": None,
        "problems": [],
    }
    if not payload["python_package"]:
        payload["problems"].append(
            "the engine's Python package is not installed; see docs/engine-backend.md"
        )
        return payload

    from petsc_ssr.engine.launch import (
        EngineSourceWarning,
        find_engine,
        submodule_revision,
    )
    from petsc_ssr.engine.policies import EngineBackendError

    expected = payload["submodule_revision"] = submodule_revision()
    try:
        with warnings.catch_warnings():
            # The same problems are listed below.
            warnings.simplefilter("ignore", EngineSourceWarning)
            engine = find_engine()
    except EngineBackendError as error:
        payload["problems"].append(str(error))
        return payload
    revision = engine.source.get("revision")
    payload |= {
        "found": True,
        "prefix": str(engine.prefix),
        "revision": revision,
        "describe": engine.manifest.get("source_describe"),
        "matches_submodule": None if expected is None else revision == expected,
        "dirty": engine.source.get("dirty"),
        "problems": engine.source_problems(expected),
    }
    return payload


def doctor_payload(engine_root: Path) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "modules": {
            name: importlib.util.find_spec(name) is not None
            for name in ("numpy", "mpi4py", "petsc4py", "meshio", "scipy", "h5py", "matplotlib", "nbformat")
        },
        "native_extension": importlib.util.find_spec("petsc_ssr.native._core") is not None,
        "default_backend": DEFAULT_BACKEND,
        "engine": engine_payload(),
        "assets": available_problem_assets(),
        "continuation_profiles": sorted(path.stem for path in CONTINUATION_PROFILE_DIR.glob("*.toml")),
        "newton_profiles": sorted(path.stem for path in NEWTON_PROFILE_DIR.glob("*.toml")),
        "seepage_profiles": sorted(path.stem for path in SEEPAGE_PROFILE_DIR.glob("*.toml")),
        "solver_profiles": sorted(path.stem for path in SOLVER_PROFILE_DIR.glob("*.toml")),
        "suites": sorted(path.name for path in (engine_root / "benchmarks" / "suites").glob("*.toml")),
    }
