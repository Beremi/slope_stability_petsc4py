"""Adapter between this repository's cases and the standalone C/PETSc engine.

``documents`` translates a benchmark case into the engine's input documents,
``policies`` translates solver and continuation profiles, and ``launch`` runs
the installed engine.  The names below load on first use.  Nothing in this
package may import ``petsc4py`` or ``mpi4py``: the engine starts its own MPI job.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "Difference": "policies",
    "EngineBackendError": "policies",
    "UnsupportedSettingError": "policies",
    "EngineInput": "documents",
    "translate_case": "documents",
    "translate_asset": "documents",
    "EngineInstallation": "launch",
    "EngineRun": "launch",
    "find_engine": "launch",
    "prepare_run": "launch",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return getattr(import_module(f"{__name__}.{module}"), name)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] in {"slope_stability", "slope_protocol"}:
            raise ModuleNotFoundError(
                "The engine backend needs the engine's Python package (Python 3.12 or newer): "
                "pip install ./extern/slope_stability_petsc/python. See docs/engine-backend.md.",
                name=error.name,
            ) from error
        raise
