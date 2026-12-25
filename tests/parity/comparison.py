"""Comparisons between two runs of one case.

Two continuation runs accept states at different work, and their last states
depend on the stopping rule.  Factors are therefore compared at equal work, and
fields between two runs that end at exactly the same work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

#: Two works closer than this (relative) are the same work.
SAME_WORK = 1e-10


@dataclass(frozen=True)
class Curve:
    """Accepted states of a continuation run, ordered by work."""

    work: np.ndarray
    factor: np.ndarray

    @classmethod
    def of(cls, work: Any, factor: Any) -> Curve:
        work, factor = np.asarray(work, float), np.asarray(factor, float)
        if work.ndim != 1 or work.shape != factor.shape or work.size < 2:
            raise ValueError("a curve needs two equally long lists of at least two states")
        if not (np.all(np.diff(work) > 0) and np.all(np.isfinite(factor))):
            raise ValueError("the work of a curve must grow from state to state")
        return cls(work, factor)


@dataclass(frozen=True)
class FactorComparison:
    """Relative difference of the factor on the common work range."""

    #: Work range covered by both runs.
    common: tuple[float, float]
    #: Largest difference over the accepted states of both runs in the common range.
    largest: float
    #: Work where it occurs.
    at_work: float
    #: Largest change of the difference when a monotone cubic replaces linear
    #: interpolation: the part of ``largest`` that may come from interpolation.
    interpolation: float
    #: Difference at the last common work, or None unless both runs end there.
    end: float | None


def compare_factors(first: Curve, second: Curve) -> FactorComparison:
    """Compare two curves at the accepted states of both.

    Between its accepted states a curve is interpolated linearly in the work.
    Differences are relative to the largest factor in the common range.
    """
    low = max(first.work[0], second.work[0])
    high = min(first.work[-1], second.work[-1])
    if not high > low:
        raise ValueError("the runs have no common work range")
    at = np.unique(np.concatenate([first.work, second.work]))
    at = at[(at >= low) & (at <= high)]
    values = [np.interp(at, curve.work, curve.factor) for curve in (first, second)]
    smooth = [PchipInterpolator(curve.work, curve.factor)(at) for curve in (first, second)]
    scale = max(np.abs(values[0]).max(), np.abs(values[1]).max())
    difference = np.abs(values[0] - values[1]) / scale
    cubic = np.abs(smooth[0] - smooth[1]) / scale
    worst = int(difference.argmax())
    same_end = abs(first.work[-1] - second.work[-1]) <= SAME_WORK * high
    return FactorComparison(
        common=(float(low), float(high)),
        largest=float(difference[worst]),
        at_work=float(at[worst]),
        interpolation=float(np.abs(difference - cubic).max()),
        end=float(abs(first.factor[-1] - second.factor[-1]) / scale) if same_end else None,
    )


def compare_states(first: Curve, second: Curve) -> tuple[float, float]:
    """Return the largest relative differences of work and factor, state by state."""
    if first.work.shape != second.work.shape:
        raise ValueError(f"{first.work.size} and {second.work.size} accepted states")
    return (
        float(np.abs(first.work / np.where(second.work == 0, 1, second.work) - (second.work != 0)).max()),
        float((np.abs(first.factor - second.factor) / np.abs(second.factor).max()).max()),
    )


def relative_l2(values: np.ndarray, reference: np.ndarray) -> float:
    """Return ``|values - reference| / |reference|`` in the Euclidean norm of the nodal values."""
    if values.shape != reference.shape:
        raise ValueError(f"fields of shape {values.shape} and {reference.shape}")
    return float(np.linalg.norm(values - reference) / np.linalg.norm(reference))


def artifact_curve(directory: Path) -> Curve:
    """Read the curve of a run from this repository's artifacts."""
    with np.load(directory / "data" / "petsc_run.npz") as arrays:
        return Curve.of(arrays["omega_hist"], arrays["lambda_hist"])


def artifact_field(directory: Path, name: str) -> np.ndarray:
    """Read a nodal field, in the node order of the case mesh."""
    with np.load(directory / "data" / "petsc_run.npz") as arrays:
        return np.array(arrays[name], dtype=float)


def engine_curve(result: Path) -> Curve:
    """Read the curve of an engine ``result.h5``."""
    import h5py

    with h5py.File(result) as handle:
        rows = handle["states/index/rows"][:]
    return Curve.of(rows["work"], rows["factor"])


def compare_engine_fields(first: Path, second: Path, quantity: str, *, last: bool = False) -> float:
    """Return the largest relative L2 difference over all states of two engine results.

    Values are paired by the engine's stable node ids; the layouts may differ.  If the
    first run has fewer states, only these are compared.  With ``last`` only the last
    states are compared, whatever their number.

    A limit-load path starts from the unloaded body.  Its displacement must be zero in
    the first result and is not compared: results older than the engine commit
    ``28337ea`` hold the elastic solution there.
    """
    import h5py

    with h5py.File(first) as one, h5py.File(second) as two:
        a, b = (handle[f"fields/{quantity}"] for handle in (one, two))
        order_a, order_b = (np.argsort(field["stable_ids"][:]) for field in (a, b))
        if not np.array_equal(a["stable_ids"][:][order_a], b["stable_ids"][:][order_b]):
            raise ValueError("the results are on different meshes")
        if last and a["values"].shape[1:] == b["values"].shape[1:]:
            return relative_l2(a["values"][-1][order_a], b["values"][-1][order_b])
        if a["values"].shape[1:] != b["values"].shape[1:] or len(a["values"]) > len(b["values"]):
            raise ValueError("the results have different states")
        unloaded = quantity == "displacement" and one["states/index/rows"]["work"][0] == 0
        if unloaded and np.any(a["values"][0]):
            raise ValueError("the unloaded state has a displacement")
        worst = 0.0
        for state in range(int(unloaded), a["values"].shape[0]):
            reference = b["values"][state][order_b]
            if np.any(reference):
                worst = max(worst, relative_l2(a["values"][state][order_a], reference))
        return worst
