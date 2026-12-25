"""The linear solves of a Newton step in Python, built from replaceable pieces.

:class:`LinearSolver` takes the place of the engine's linear solver in
:class:`petsc_ssr.control.Newton`.  The engine still sets up its preconditioner and its
deflation space, and it tests the solution.  The pieces are

- a Krylov method: the KSP of the engine, a KSP of the program or a method in Python;
- a preconditioner ``M``;
- a deflation: a start and a projector.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from .records import Record, Side, System

#: Values of ``KSPNormType`` and ``KSPConvergedReason`` in PETSc.
_CONVERGED_RTOL, _CONVERGED_ATOL = 2, 3
_DIVERGED_ITS, _DIVERGED_BREAKDOWN, _DIVERGED_CANCELLED, _DIVERGED_NAN = -3, -5, -3, -9


class EngineLinear:
    """The linear solver of the engine."""

    def setup(self, iteration: Any) -> Record:
        """Set up for ``iteration.tangent``; the record has the tolerance ``rtol``."""
        return iteration.session.linear_setup()

    def solve(self, iteration: Any, system: System, b: Any, x: Any, rtol: float) -> Record:
        """Solve ``A x = b`` to a relative tolerance; zero stands for the one of the run.

        The record has ``converged``, ``cancelled`` and ``iterations``.
        """
        return iteration.session.linear_solve(system, b, x, rtol)

    def tolerance(self, iteration: Any, rtol: float, iterations: int, alpha: float) -> float:
        """Tolerance of the next solve of the same system, in indirect strength reduction."""
        from .session import rule_linear_tolerance

        return rule_linear_tolerance(iteration.policy, rtol, iterations, alpha)


class LinearSystem:
    """What a Krylov method gets.

    It solves ``operator x = rhs`` from the start ``solution`` with ``preconditioner`` as right
    preconditioner, and leaves the result in ``solution``.  It has converged when the
    residual norm is at most the larger one of ``atol`` and ``rtol`` times the norm of ``rhs``.

    Attributes:
        session: The open session.
        iteration: The Newton iteration, or whatever the caller passed.
        role: Role of the system, :class:`petsc_ssr.control.System`.
        operator: PETSc matrix.  It contains the projector of the engine if the run uses the
            general one and no piece is replaced.
        tangent: The matrix ``A`` without a projector.
        preconditioner: PETSc PC.
        rhs, solution: Vectors of the solve.  The seepage solves with ``b / scale``, so its
            solution is ``x / scale``; the engine multiplies it at the end.
        rtol, atol, dtol: Tolerances.
        maximum_iterations, minimum_iterations: Limits.
        restart: Restart length of the run.
        norm: ``KSPNormType`` of the engine's own method.
        scale: Scale of the right-hand side.
    """

    def __init__(self, iteration: Any, role: System, prepared: Record, restart: int) -> None:
        self.iteration, self.session, self.role = iteration, iteration.session, role
        self.tangent = iteration.tangent
        self.__dict__.update(vars(prepared))
        self.restart = restart
        self.operator, self.preconditioner = self.session.krylov_system()

    def apply(self, v: Any, out: Any) -> None:
        """``out = operator v``."""
        self.operator.mult(v, out)

    def precondition(self, r: Any, z: Any) -> None:
        """``z = preconditioner r``."""
        self.preconditioner.apply(r, z)

    def stop_requested(self) -> bool:
        """Whether the run is to stop; collective."""
        return self.session.stop_requested()


class EngineKSP:
    """The Krylov method of the engine, called from Python."""

    def solve(self, system: LinearSystem) -> Record | None:
        """Solve and return ``reason``, ``iterations``, ``reported_norm`` and ``initial_norm``.

        None stands for the KSP of the engine, which knows them itself.
        """
        system.session.krylov_ksp().solve(system.rhs, system.solution)
        return None


class PetscKSP:
    """A petsc4py KSP: FGMRES with the engine's tolerances, or what ``configure`` makes of it.

    The KSP measures the norm of the unpreconditioned residual, on which the engine decides,
    also after ``configure`` chose another type.  Types such as GMRES then precondition from the
    right.  The preconditioner of the engine is in general not a fixed linear operator, and the
    type must allow for that, as FGMRES and GCR do; see docs/python-control.md.

    Args:
        configure: Called with the KSP before each solve, for example
            ``lambda ksp: ksp.setType("gcr")``.
    """

    def __init__(self, configure: Callable[[Any], None] | None = None) -> None:
        self.replaced = {"configure": configure}
        self._configure = configure

    def solve(self, system: LinearSystem) -> Record:
        from petsc4py import PETSc

        ksp = PETSc.KSP().create(system.operator.getComm())
        ksp.setOperators(system.operator)
        ksp.setPC(system.preconditioner)
        # A later setType keeps it. The default of most types is the preconditioned norm.
        ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        ksp.setType(PETSc.KSP.Type.FGMRES)
        ksp.setGMRESRestart(system.restart)
        ksp.setTolerances(system.rtol, system.atol, system.dtol, system.maximum_iterations)
        ksp.setInitialGuessNonzero(True)
        if self._configure is not None:
            self._configure(ksp)
        ksp.solve(system.rhs, system.solution)
        norm = ksp.getResidualNorm()
        result = Record(
            reason=int(ksp.getConvergedReason()), iterations=ksp.getIterationNumber(),
            reported_norm=norm, initial_norm=system.rhs.norm(), method=ksp.getType(),
        )
        ksp.destroy()
        return result


class FGMRES:
    """Restarted flexible GMRES in Python, with classical Gram-Schmidt done twice.

    Args:
        restart: Restart length; by default the one of the run.
        monitor: Called with the iteration and the residual norm.
    """

    def __init__(self, restart: int | None = None,
                 monitor: Callable[[int, float], None] | None = None) -> None:
        self.replaced = {"monitor": monitor}
        self.restart, self.monitor = restart, monitor

    def solve(self, system: LinearSystem) -> Record:
        x, count = system.solution, 0
        restart = self.restart or system.restart
        target = max(system.atol, system.rtol * system.rhs.norm())
        basis = [x.duplicate()]
        directions: list[Any] = []
        initial, reason = math.nan, 0
        while True:
            system.apply(x, basis[0])
            basis[0].aypx(-1.0, system.rhs)
            norm = basis[0].norm()
            if count == 0:
                initial = norm
            reason = self._reason(system, norm, target, count)
            if reason:
                break
            basis[0].scale(1.0 / norm)
            columns: list[list[float]] = []
            rotations: list[tuple[float, float]] = []
            right = [norm]
            while len(columns) < restart and not reason:
                index = len(columns)
                if len(directions) == index:
                    directions.append(x.duplicate())
                    basis.append(x.duplicate())
                system.precondition(basis[index], directions[index])
                system.apply(directions[index], basis[index + 1])
                column = self._orthogonalize(basis[: index + 1], basis[index + 1])
                last = basis[index + 1].norm()
                if last > 0.0:
                    basis[index + 1].scale(1.0 / last)
                for row, (cosine, sine) in enumerate(rotations):
                    upper, lower = column[row], column[row + 1]
                    column[row] = cosine * upper + sine * lower
                    column[row + 1] = cosine * lower - sine * upper
                length = math.hypot(column[index], last)
                if not length > 0.0:
                    reason = _DIVERGED_NAN if math.isnan(length) else _DIVERGED_BREAKDOWN
                    break
                cosine, sine = column[index] / length, last / length
                column[index] = length
                rotations.append((cosine, sine))
                columns.append(column)
                right.append(-sine * right[index])
                right[index] *= cosine
                norm, count = abs(right[-1]), count + 1
                if self.monitor is not None:
                    self.monitor(count, norm)
                reason = self._reason(system, norm, target, count)
            self._correct(x, columns, right, directions)
            if reason:
                break
        for vector in (*basis, *directions):
            vector.destroy()
        return Record(reason=reason, iterations=count, reported_norm=norm, initial_norm=initial)

    @staticmethod
    def _reason(system: LinearSystem, norm: float, target: float, count: int) -> int:
        if not math.isfinite(norm):
            return _DIVERGED_NAN
        if norm <= target and (count >= system.minimum_iterations or norm == 0.0):
            return _CONVERGED_ATOL if norm <= system.atol else _CONVERGED_RTOL
        if count >= system.maximum_iterations:
            return _DIVERGED_ITS
        return _DIVERGED_CANCELLED if count % 10 == 9 and system.stop_requested() else 0

    @staticmethod
    def _orthogonalize(basis: list[Any], vector: Any) -> list[float]:
        total = [0.0] * len(basis)
        for _ in range(2):
            products = [float(value) for value in vector.mDot(basis)]
            vector.maxpy([-value for value in products], basis)
            total = [old + new for old, new in zip(total, products, strict=True)]
        return total

    @staticmethod
    def _correct(x: Any, columns: list[list[float]], right: list[float], directions: list[Any]) -> None:
        size = len(columns)
        weights = [0.0] * size
        for row in range(size - 1, -1, -1):
            known = sum(columns[col][row] * weights[col] for col in range(row + 1, size))
            weights[row] = (right[row] - known) / columns[row][row]
        if size:
            x.maxpy(weights, directions[:size])


class Preconditioner:
    """The engine's preconditioner ``M``, without deflation."""

    def apply(self, system: LinearSystem, r: Any, z: Any) -> None:
        """``z = M r``."""
        system.session.pc_apply(r, z)


class Deflation:
    """The engine's deflation space ``W``, with ``Q = W (W^T A W)^-1 W^T``.

    The preconditioner of the Krylov method is ``P_R M`` with ``P_R = I - Q A``, and its
    start is ``Q b``.  Both are needed together: the start solves the system in ``W``, and
    the projector keeps the corrections out of it.
    """

    def start(self, system: LinearSystem, b: Any, x: Any) -> None:
        """``x = Q b``."""
        system.session.deflation_initial_guess(b, x)

    def project(self, system: LinearSystem, v: Any, out: Any) -> None:
        """``out = P_R v``."""
        system.session.deflation_project(Side.RIGHT, v, out)


class NoDeflation(Deflation):
    """No deflation: a zero start and no projector.

    With the general projector of the engine a solve can then be refused: the engine
    applies ``Q b + P_R x`` to every solution, which can enlarge the residual of one that was
    found without the projector.  The setting ``deflation.enabled = False`` avoids that.
    """

    def start(self, system: LinearSystem, b: Any, x: Any) -> None:
        x.set(0.0)

    def project(self, system: LinearSystem, v: Any, out: Any) -> None:
        v.copy(out)


class LinearSolver(EngineLinear):
    """Linear solves with a Krylov method of the program; ``linear`` of :class:`Newton`.

    Without a replaced preconditioner or deflation the method gets the system of the
    engine.  Otherwise it gets the matrix ``A`` with the right preconditioner ``P_R M``.

    Args:
        krylov: Object with a method ``solve(system)`` as in :class:`EngineKSP`.  The default is
            the KSP of the engine, or a :class:`PetscKSP` with another preconditioner.
        preconditioner: A :class:`Preconditioner`.
        deflation: A :class:`Deflation`.
    """

    def __init__(self, *, krylov: Any = None, preconditioner: Any = None,
                 deflation: Any = None) -> None:
        self.replaced = {"krylov": krylov, "preconditioner": preconditioner, "deflation": deflation}
        self._own = preconditioner is not None or deflation is not None
        self.krylov = krylov or (PetscKSP() if self._own else EngineKSP())
        self.preconditioner = preconditioner or Preconditioner()
        self.deflation = deflation or Deflation()
        self._restart = 30
        if self._own and isinstance(self.krylov, EngineKSP):
            raise TypeError("the KSP of the engine takes no other preconditioner or deflation")

    def setup(self, iteration: Any) -> Record:
        setup = super().setup(iteration)
        self._restart = setup.restart
        return setup

    def solve(self, iteration: Any, system: System, b: Any, x: Any, rtol: float) -> Record:
        session = iteration.session
        problem = LinearSystem(iteration, system, session.krylov_prepare(system, b, x, rtol), self._restart)
        if not self._own:
            return self._finish(session, system, self.krylov.solve(problem))
        shell = _Projected(self, problem)
        problem.operator = problem.tangent
        problem.preconditioner = shell.make(problem.tangent)
        problem.precondition = shell.multiply  # type: ignore[method-assign]
        problem.rhs = b.copy()
        problem.rhs.scale(1.0 / problem.scale)
        self.deflation.start(problem, problem.rhs, problem.solution)
        solve = self._finish(session, system, self.krylov.solve(problem))
        shell.release()
        problem.rhs.destroy()
        return solve

    def _finish(self, session: Any, system: System, result: Record | None) -> Record:
        """Let the engine test the solution, and tell the user if it refuses it."""
        solve: Record = session.krylov_finish(result)
        if result is not None and not solve.converged and not solve.cancelled:
            name = type(self.krylov).__name__
            method = getattr(result, "method", None)
            session.note_refusal(_refusal(f"{name} ({method})" if method else name, system, solve))
        return solve


def _refusal(name: str, system: System, solve: Record) -> str:
    text = (
        f"{name} for the system {System(system).name} ended after {solve.iterations} iterations "
        f"with reason {solve.reason}, reported residual norm {solve.reported_norm:.4g}, "
        f"true residual norm {solve.true_residual_norm:.4g}, limit {solve.acceptance_threshold:.4g}"
    )
    if solve.reason > 0 and solve.reported_norm <= solve.acceptance_threshold:
        text += (
            ". The method took a wrong norm for that of the residual: it must measure the "
            "unpreconditioned residual and allow a preconditioner that is not a fixed linear "
            "operator (docs/python-control.md, level 3)"
        )
    return text


class _Projected:
    """The product ``P_R M`` as a PETSc PC."""

    def __init__(self, solver: LinearSolver, system: LinearSystem) -> None:
        self._solver, self._system = solver, system
        self._work = system.solution.duplicate()

    # PETSc calls methods of this object by names such as create and destroy.
    def make(self, matrix: Any) -> Any:
        from petsc4py import PETSc

        self._pc = PETSc.PC().createPython(self, matrix.getComm())
        self._pc.setOperators(matrix)
        return self._pc

    def apply(self, pc: Any, r: Any, z: Any) -> None:
        self.multiply(r, z)

    def multiply(self, r: Any, z: Any) -> None:
        self._solver.preconditioner.apply(self._system, r, self._work)
        self._solver.deflation.project(self._system, self._work, z)

    def release(self) -> None:
        self._pc.destroy()
        self._work.destroy()
