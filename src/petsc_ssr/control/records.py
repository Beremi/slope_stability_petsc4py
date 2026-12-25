"""Records and constants of the session interface.

The names and values are those of ``slope/session.h`` without the prefix; a test compares
them with the header.  This module needs neither PETSc nor MPI.
"""

from __future__ import annotations

from enum import IntEnum
from types import SimpleNamespace

#: Version of ``slope/session.h`` that this package is written for.
API_VERSION = 6


class Record(SimpleNamespace):
    """Named numbers, with the field names of the C structure."""


class SessionError(RuntimeError):
    """A call of the session library failed, with the same status on all ranks.

    Attributes:
        status: Value of :class:`Status`.
        code: Stable identifier, such as ``SESSION_ATTEMPT_LIMIT``.
        rank: Rank that saw the failure, or None.
    """

    def __init__(self, status: int, code: str, message: str, rank: int | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.status, self.code, self.rank = status, code, rank


class Status(IntEnum):
    """Status of a call; only the values that a driver may want to test."""

    INVALID_ARGUMENT = 1
    INVALID_STATE = 7
    LIMIT = 11
    CANCELLED = 16
    NUMERICAL = 20


class Field(IntEnum):
    """Field of the problem."""

    MECHANICS = 0
    SEEPAGE = 1


class Control(IntEnum):
    """What a Newton solve moves."""

    FIXED = 0
    WORK = 1


class Moves(IntEnum):
    """What a solve at a given work moves in ``F(u) = load * f``."""

    NOTHING = 0
    LOAD = 1
    STRENGTH = 2


class System(IntEnum):
    """Role of a linear system in a Newton iteration."""

    FIXED = 0
    CONTROL = 1
    RESIDUAL = 2


class Outcome(IntEnum):
    """How a Newton solve ended."""

    CONVERGED = 0
    RELAXED = 1
    LINE_SEARCH = 2
    REGULARIZATION = 3
    LINEAR = 4
    SINGULAR = 5
    NONFINITE = 6
    ITERATION_LIMIT = 7
    CANCELLED = 8


class Criterion(IntEnum):
    """Stopping test of a Newton solve."""

    RESIDUAL = 1
    CORRECTION = 2
    CONTROL = 3
    RESIDUAL_AND_CORRECTION = 4


class Verdict(IntEnum):
    """What a convergence test says."""

    CONTINUE = 0
    CONVERGED = 1
    GUARD = 2


class Line(IntEnum):
    """Merit test of the line search."""

    DIRECTIONAL = 1
    RESIDUAL = 2
    FULL_STEP = 3


class Method(IntEnum):
    """Continuation method of a run."""

    LIMIT_LOAD = 1
    SSR_DIRECT = 2
    SSR_INDIRECT = 3


class Role(IntEnum):
    """Role of a Newton solve in an attempt."""

    PRIMARY = 1
    SENSITIVITY = 2


class Guess(IntEnum):
    """How a guess was formed; for the record only."""

    CURRENT_STATE = 1
    SECANT = 2
    PAIRED = 3
    SECANT_ANCHORED = 4


class Step(IntEnum):
    """Step controller of a run."""

    CLASSIC = 0
    PREDICTOR_ERROR = 1
    WORK_EFFICIENCY = 2


class End(IntEnum):
    """Why a run ended."""

    SCALED_SLOPE = 1
    MINIMUM_STEP = 2
    WORK_HORIZON = 3
    CONTROL_HORIZON = 4
    STEP_LIMIT = 5
    RETRY_LIMIT = 6
    NEWTON = 7
    LINEAR = 8
    SINGULAR = 9
    NONFINITE = 10
    CANCELLED = 11
    DRIVER = 12


class Side(IntEnum):
    """Side of a projector: ``P_L = I - A Q`` or ``P_R = I - Q A``."""

    LEFT = 0
    RIGHT = 1


class Projector(IntEnum):
    """How the engine uses the deflation space."""

    NONE = 0
    GENERAL = 1
    A_ORTHOGONAL = 2
