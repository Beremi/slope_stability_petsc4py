"""Agreement between ranks about failures and about the numbers that pieces return.

A piece runs on all ranks.  When it raises on one of them, the others learn it at the end
of the call, and all ranks leave their loops together.  This works if the failing rank did
not miss a collective operation.  Otherwise the others wait inside it; the failing rank
then gives up after a grace period and ends the job with ``MPI_Abort``.
"""

from __future__ import annotations

import math
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np

_VALUES = 4
_NAN = -math.nextafter(math.inf, 0.0)


class PeerError(RuntimeError):
    """Another rank failed; its own message has the cause."""


class DifferentValuesError(RuntimeError):
    """A piece did not return the same number on all ranks."""


def is_agreed(error: BaseException) -> bool:
    """Whether all ranks leave their loops because of this error."""
    from .records import SessionError

    return isinstance(error, SessionError) or getattr(error, "_petsc_ssr_agreed", False)


class Agreement:
    """Exchange of failures and numbers over the communicator of a session."""

    def __init__(self, communicator: Any, grace_seconds: float = 10.0) -> None:
        self._communicator = communicator.Dup()
        self._grace = grace_seconds

    def call(self, name: str, function: Callable[..., Any], *arguments: Any) -> Any:
        """Call a piece on all ranks and return its result.

        Raises:
            PeerError: It raised on another rank only.
            DifferentValuesError: Its numbers differ between the ranks.
        """
        if self._communicator.size == 1:
            return function(*arguments)
        result, error = None, None
        try:
            result = function(*arguments)
        except Exception as raised:  # noqa: BLE001 - raised again after the exchange
            error = raised
        self.settle(name, error, numbers(result))
        return result

    def settle(self, name: str, error: BaseException | None, values: tuple[float, ...] = ()) -> None:
        """Compare failures and numbers; returns when no rank has an objection."""
        if self._communicator.size == 1:
            if error is not None:
                raise error
            return
        send = np.zeros(1 + 2 * (_VALUES + 1))
        send[0] = 0 if error is None else self._communicator.rank + 1
        padded = [len(values), *(_NAN if math.isnan(item) else item for item in values)]
        send[1 : 1 + len(padded)] = padded
        send[2 + _VALUES : 2 + _VALUES + len(padded)] = [-item for item in padded]
        receive = self._maximum(send, error)
        if receive[0]:
            if error is None:
                error = PeerError(f"{name} failed on rank {int(receive[0]) - 1}")
        elif not np.array_equal(receive[1 : 2 + _VALUES], -receive[2 + _VALUES :]):
            error = DifferentValuesError(
                f"{name} returned different numbers on the ranks; here {values}"
            )
        if error is not None:
            error._petsc_ssr_agreed = True  # type: ignore[attr-defined]
            raise error

    def _maximum(self, send: np.ndarray, error: BaseException | None) -> np.ndarray:
        from mpi4py import MPI

        receive = np.empty_like(send)
        request = self._communicator.Iallreduce(send, receive, MPI.MAX)
        if error is None:
            request.Wait()
            return receive
        deadline = time.monotonic() + self._grace
        while not request.Test():
            if time.monotonic() > deadline:
                abort(error, "the other ranks wait inside a collective operation")
            time.sleep(0.001)
        return receive

    def free(self) -> None:
        """Release the communicator."""
        self._communicator.Free()


def numbers(result: Any) -> tuple[float, ...]:
    """The numbers of a result that must be the same on all ranks."""
    items = result if isinstance(result, tuple) else (result,)
    found = [float(item) for item in items if isinstance(item, (bool, int, float, np.number))]
    return tuple(found[:_VALUES])


def abort(error: BaseException, reason: str) -> None:
    """Print the error of this rank and end the job."""
    from mpi4py import MPI

    traceback.print_exception(error)
    print(
        f"petsc-ssr control: rank {MPI.COMM_WORLD.rank} ends the job: {reason}",
        file=sys.stderr, flush=True,
    )
    sys.stdout.flush()
    MPI.COMM_WORLD.Abort(1)


def install_hook() -> None:
    """End the whole job after an error that only some ranks have.

    Python would otherwise wait for the others in ``MPI_Finalize``.  An error that all
    ranks agreed on leaves the program as usual, and is printed once.
    """
    from mpi4py import MPI

    if MPI.COMM_WORLD.size == 1 or getattr(sys.excepthook, "_petsc_ssr", False):
        return
    previous = sys.excepthook

    def hook(kind: type[BaseException], error: BaseException, trace: Any) -> None:
        from .records import SessionError

        if not is_agreed(error):
            abort(error, "an error outside of a piece")
        elif isinstance(error, SessionError):
            if MPI.COMM_WORLD.rank == 0:
                previous(kind, error, trace)
        elif not isinstance(error, PeerError):
            previous(kind, error, trace)

    hook._petsc_ssr = True  # type: ignore[attr-defined]
    sys.excepthook = hook
