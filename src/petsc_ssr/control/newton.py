"""The Newton loops of the engine in Python, built from replaceable pieces.

:class:`Newton` takes the place of the engine's solver in a continuation and in the
seepage.  Its iterations take the decisions of the engine with the same arithmetic.  The
pieces are

- a convergence test;
- a line search, which tries step lengths and chooses one;
- a regularization, the share ``r`` of the elastic operator ``K_e`` in ``(1 - r) K + r K_e``;
- a linear solver, see :mod:`petsc_ssr.control.linear`.

Every piece gets the :class:`Iteration`.  It runs on all ranks and must return the same
number on each.
"""

from __future__ import annotations

import math
from typing import Any

from .continuation import EngineNewton, fmax
from .linear import EngineLinear
from .records import (
    Control,
    Criterion,
    Line,
    Moves,
    Outcome,
    Record,
    Role,
    SessionError,
    Status,
    System,
    Verdict,
)

_TRIALS = 64
NAN = math.nan


class _Leave(Exception):
    """End of a solve inside an iteration."""

    def __init__(self, outcome: Outcome) -> None:
        super().__init__(outcome.name)
        self.outcome = outcome


class Iteration:
    """A Newton solve at its current iteration; the argument of every piece.

    The equation is ``F(u) = load * f``.  The solve can move a factor besides ``u``: the
    load factor of limit load, or the strength reduction of indirect strength reduction.
    The step then keeps the work ``f . u``.

    Attributes:
        session: The open session.
        policy: Settings of the engine for the solve, ``SsSessionNewtonPolicy``.
        number: Iterations before this one.
        state: Displacement, or pressure, before the step.
        control: Factor before the step.
        work: Work that the solve keeps, or NaN at a given factor.
        load: Load vector ``f``.
        load_norm: Its norm.
        residual: Residual at ``state``.
        residual_norm: Its norm.
        initial_residual_norm: Norm of the first residual of the solve.
        directions: The only direction, or those of the factor and of the residual.
        direction: The one that the step follows.
        direction_norm, state_norm: Norms of ``direction`` and ``state``.
        control_increment: Increment of the factor at the full step, or NaN.
        regularization: Share of the elastic operator in the operator of the step.
        tangent: The operator ``A`` of the step, without deflation.
        trials: Trials of the line search, with ``alpha``, ``admissible``,
            ``residual_norm`` and ``directional``, the product of the residual, or of
            ``F(u)`` in limit load, with the direction.
        alpha: Accepted step length; zero before the search and after a failed one.
        stepped: Whether the step was taken; then ``state`` and ``control`` are the new ones.
        relative_correction: Norm of the last step relative to the state, or NaN.
    """

    def __init__(self, session: Any, policy: Record, control: float, work: float) -> None:
        self.session, self.policy, self.control, self.work = session, policy, control, work
        self.number = 0
        self.load = session.reference_load()
        self.load_norm = self.load.norm()
        self.residual_norm = self.initial_residual_norm = NAN
        self.direction_norm = self.state_norm = self.control_increment = 0.0
        self.regularization = policy.regularization
        self.tangent: Any = None
        self.trials: list[Record] = []
        self.alpha = 0.0
        self.stepped = False
        self.relative_correction = NAN
        self.state = self.residual = self.direction = None
        self.directions: tuple[Any, ...] = ()

    @property
    def moves(self) -> bool:
        """Whether the solve moves a factor."""
        return self.policy.moves != Moves.NOTHING

    @property
    def moves_strength(self) -> bool:
        """Whether that factor is the strength reduction."""
        return self.policy.moves == Moves.STRENGTH

    def measures(self) -> Record:
        """The numbers that the rules of the engine take, ``SsSessionMeasures``."""
        return Record(
            iteration=self.number, stepped=int(self.stepped), load_norm=self.load_norm,
            initial_residual_norm=self.initial_residual_norm, residual_norm=self.residual_norm,
            direction_norm=self.direction_norm, state_norm=self.state_norm, alpha=self.alpha,
            control_increment=self.control_increment,
        )

    def evaluate(self, state: Any, control: float, residual: Any, *, with_tangent: bool = False,
                 test: bool = False) -> bool:
        """Residual at a state and a factor.

        Returns False if ``test`` finds that the state is not finite.  A residual that is not
        finite ends the solve.
        """
        load = self.policy.moves == Moves.LOAD
        reduction, factor = (1.0, control) if load else (control, 1.0)
        try:
            return self.session.evaluate(state, reduction, factor, with_tangent, residual, test)
        except SessionError as error:
            raise _numerical(error) from None

    def try_step(self, alpha: float) -> Record:
        """Evaluate a step length; the numbers of the trial.

        A trial that cannot be accepted has ``usable`` False.  A step length can be tried again.
        At most 64 trials belong to one search.
        """
        if len(self.trials) >= _TRIALS:
            raise ValueError(f"a line search can have {_TRIALS} trials at most")
        trial = Record(
            alpha=float(alpha), directional=NAN, residual_norm=NAN, admissible=False,
            accepted=False, usable=False,
        )
        self.trials.append(trial)
        control, work = self.control, NAN
        if self.moves:
            control = self.control + alpha * self.control_increment
            if not math.isfinite(control) or (self.moves_strength and control <= 0.0):
                return trial
        if self.moves and not (self.moves_strength and self.policy.line_legacy):
            work = self._update(alpha)
        else:
            self._trial.waxpy(alpha, self.direction, self.state)
        self._trial_control, self._trial_work = control, work
        trial.admissible = self.evaluate(self._trial, control, self._trial_residual, test=True)
        if not trial.admissible:
            return trial
        trial.residual_norm = self._trial_residual.norm()
        if self.policy.moves == Moves.LOAD:
            self._trial_residual.axpy(control, self.load)
        trial.directional = self._trial_residual.dot(self.direction)
        trial.usable = math.isfinite(trial.directional) and math.isfinite(trial.residual_norm)
        return trial

    # -- the loop

    def _update(self, alpha: float) -> float:
        try:
            return self.session.apply_update(self.state, self.direction, self.work, alpha, self._trial)
        except SessionError as error:
            raise _numerical(error) from None

    def _run(self, pieces: Newton, guess: Any) -> Outcome:
        self._pieces = pieces
        vectors = [guess.duplicate() for _ in range(8)]
        for vector in vectors:
            vector.set(0.0)
        self._vectors = vectors
        (self.state, self.residual, self._rhs, first, second, self._combined, self._trial,
         self._trial_residual) = vectors
        self.directions = (first, second) if self.moves else (first,)
        self._rtol = [NAN] * len(self.directions)
        self._krylov = [0] * len(self.directions)
        self._row: Record | None = None
        guess.copy(self.state)
        if self.moves:
            self.session.scale_to_work(self.work, self.state)
        try:
            self._iterate()
        except _Leave as end:
            if self._row is not None:
                self.session.newton_iteration(self._row, self.trials)
            return end.outcome
        return self._exhausted()

    def _iterate(self) -> None:
        reuse = False
        while self.number < self.policy.maximum_iterations:
            self._start(reuse)
            self._row = Record(
                completed=0, residual_norm=self.residual_norm, control=self.control,
                regularization=self.regularization, alpha=0.0, next_residual_norm=0.0,
                next_control=0.0, next_regularization=0.0, control_increment=0.0, work=0.0,
                relative_correction=0.0,
            )
            self._direction()
            self._search()
            self._finish()
            reuse = self.alpha == 0.0

    def _call(self, name: str, function: Any, *arguments: Any) -> Any:
        return self.session.agreement.call(name, function, *arguments)

    def _verdict(self) -> Verdict:
        value = self._call("the convergence test", self._pieces.convergence.test, self)
        return Verdict(int(value))

    def _start(self, reuse: bool) -> None:
        """Residual, convergence test and progress guard."""
        if self.session.stop_requested():
            raise _Leave(Outcome.CANCELLED)
        if not reuse:
            self.evaluate(self.state, self.control, self.residual, with_tangent=True)
        self.residual_norm = self.residual.norm()
        if not math.isfinite(self.residual_norm):
            raise _Leave(Outcome.NONFINITE)
        self.stepped = False
        if self.number == 0:
            self.initial_residual_norm = self.residual_norm
        self.trials, self.alpha = [], 0.0
        verdict = self._verdict()
        if verdict == Verdict.CONVERGED:
            if self.residual_norm == 0.0 and self.policy.stopping != Criterion.RESIDUAL:
                self.relative_correction = 0.0
            raise _Leave(Outcome.CONVERGED)
        if verdict != Verdict.CONTINUE:
            raise _Leave(Outcome.ITERATION_LIMIT)

    def _setup(self) -> Record:
        setup: Record = self._call("the setup of the linear solver", self._pieces.linear.setup, self)
        return setup

    def _direction(self) -> None:
        """Operator, linear solves and the direction of the step."""
        session = self.session
        load = self.policy.moves == Moves.LOAD
        self.tangent, _ = session.tangent(
            self.state, 1.0 if load else self.control, self.control if load else 1.0,
            self.regularization,
        )
        setup = self._setup()
        self._rtol = [setup.rtol if math.isnan(value) else value for value in self._rtol]
        if self.moves:
            try:
                session.control_derivative(self.state, self.control, self.residual, self._rhs)
            except SessionError as error:
                raise _numerical(error) from None
            self._solve(System.CONTROL, 0)
            self.residual.copy(self._rhs)
            self._rhs.scale(-1.0)
            self._solve(System.RESIDUAL, 1)
            combination = session.combine_direction(*self.directions, self._combined)
            if combination.outcome != Outcome.CONVERGED:
                raise _Leave(Outcome(combination.outcome))
            self.direction = self._combined
            self.control_increment = combination.control_increment
        else:
            self.residual.copy(self._rhs)
            self._rhs.scale(-1.0)
            self._solve(System.FIXED, 0)
            self.direction = self.directions[0]
            self.control_increment = NAN
        self._row.control_increment = self.control_increment
        self.direction_norm = self.direction.norm()
        self.state_norm = self.state.norm()
        if not (math.isfinite(self.direction_norm) and math.isfinite(self.state_norm)):
            raise _Leave(Outcome.NONFINITE)

    def _solve(self, system: System, slot: int) -> None:
        """One linear solve, and what it leaves in the deflation space."""
        solution = self.directions[slot]
        rtol = self._rtol[slot] if self.moves else 0.0
        solve = self._call(
            "the linear solver", self._pieces.linear.solve, self, system, self._rhs, solution, rtol
        )
        self._krylov[slot] = solve.iterations
        if solve.cancelled:
            raise _Leave(Outcome.CANCELLED)
        if not solve.converged:
            raise _Leave(Outcome.LINEAR)
        if self.session.linear_promote(system, solution) and system == System.CONTROL:
            self._setup()

    def _search(self) -> None:
        self._row.next_residual_norm = self.residual_norm
        alpha = float(self._call("the line search", self._pieces.line_search.search, self))
        if alpha == 0.0:
            return
        chosen = next((item for item in reversed(self.trials) if item.alpha == alpha), None)
        if chosen is None:
            chosen = self.try_step(alpha)
        if not chosen.usable:
            raise _Leave(Outcome.NONFINITE)
        chosen.accepted = True
        self.alpha, self._chosen = alpha, chosen

    def _finish(self) -> None:
        """Take the step, or stiffen the operator after a failed search."""
        row, alpha = self._row, self.alpha
        self._row = None
        if self.moves_strength:
            self._rtol = [
                self._pieces.linear.tolerance(self, rtol, iterations, alpha)
                for rtol, iterations in zip(self._rtol, self._krylov, strict=True)
            ]
        following = float(self._call(
            "the regularization", self._pieces.regularization.following, self, alpha
        ))
        row.alpha, row.next_regularization = alpha, following
        if alpha == 0.0:
            row.next_residual_norm = self.residual_norm
            row.next_control, row.work = self.control, self.work
            self.regularization = following
            self._record(row)
            if following > 1.0:
                raise _Leave(Outcome.REGULARIZATION)
            return
        row.next_residual_norm = self._chosen.residual_norm
        if self.trials[-1] is not self._chosen or (self.moves and not math.isfinite(self._trial_work)):
            # The last trial is not the accepted one, or is not scaled yet.
            if self.moves:
                self._trial_work = self._update(alpha)
                self._trial_control = self.control + alpha * self.control_increment
            else:
                self._trial.waxpy(alpha, self.direction, self.state)
        if self.moves_strength and self._trial_control <= 0.0:
            raise _Leave(Outcome.LINE_SEARCH)
        row.next_control = self._trial_control if self.moves else self.control
        row.work = self._trial_work
        row.relative_correction = alpha * self.direction_norm / fmax(self.state_norm, 1.0e-30)
        if not math.isfinite(row.relative_correction):
            raise _Leave(Outcome.NONFINITE)
        self.regularization = following
        if following > 1.0:
            raise _Leave(Outcome.REGULARIZATION)
        self.session.newton_offer(alpha, self.directions)
        self._trial.copy(self.state)
        self.control = row.next_control
        self.relative_correction = row.relative_correction
        self._record(row)
        self.stepped = True
        if self._verdict() == Verdict.CONVERGED:
            raise _Leave(Outcome.CONVERGED)

    def _record(self, row: Record) -> None:
        row.completed = 1
        self.session.newton_iteration(row, self.trials)
        self.residual_norm = row.next_residual_norm
        self.number += 1

    def _exhausted(self) -> Outcome:
        """The state that the last allowed iteration left."""
        policy = self.policy
        try:
            self.evaluate(self.state, self.control, self.residual)
        except _Leave as end:
            return end.outcome
        self.residual_norm, self.stepped = self.residual.norm(), False
        if not math.isfinite(self.residual_norm):
            return Outcome.NONFINITE
        if self._verdict() == Verdict.CONVERGED:
            if self.residual_norm == 0.0:
                self.relative_correction = 0.0
            return Outcome.CONVERGED
        own = policy.stopping == Criterion.RESIDUAL
        relaxed = policy.relaxed_factor * (policy.stopping_tolerance if own else policy.tolerance)
        if policy.allow_relaxed and self.residual_norm / self.load_norm <= relaxed:
            return Outcome.RELAXED
        return Outcome.ITERATION_LIMIT


def _numerical(error: SessionError) -> Exception:
    """What the engine does after a value that is not finite; other failures go on."""
    return _Leave(Outcome.NONFINITE) if error.status == Status.NUMERICAL else error


# --------------------------------------------------------------------------
# Pieces


class Convergence:
    """The engine's stopping test and progress guard."""

    def test(self, iteration: Iteration) -> Verdict | bool:
        """Decide at the start of an iteration and, with ``iteration.stepped``, after its step.

        True, or :attr:`Verdict.CONVERGED`, ends the solve as converged.  At the start
        :attr:`Verdict.GUARD` ends it as not converged.
        """
        from .session import rule_stopping

        return Verdict(rule_stopping(iteration.policy, iteration.measures()))


class LineSearch:
    """The engine's line search, by the rule that the run selects."""

    def search(self, iteration: Iteration) -> float:
        """Try steps with ``iteration.try_step(alpha)`` and return the accepted length.

        Zero rejects the direction; the regularization then stiffens the operator.
        """
        from .session import rule_line_search

        line, floor, keep_last = rule_line_search(iteration.policy, iteration.measures())
        if line == Line.DIRECTIONAL:
            return self._bisection(iteration)
        if line == Line.RESIDUAL:
            return self._halving(iteration, floor, keep_last)
        return 1.0

    @staticmethod
    def _bisection(iteration: Iteration) -> float:
        """Zero of the directional value."""
        start = iteration.try_step(0.0)
        if not start.admissible:
            return 0.0
        if not start.usable:
            raise _Leave(Outcome.NONFINITE)
        if start.directional >= 0.0:
            return 0.0
        full = iteration.try_step(1.0)
        if full.usable and full.directional <= 0.0:
            return 1.0
        lower, upper = 0.0, 1.0
        for _ in range(iteration.policy.line_search_trials):
            middle = 0.5 * (lower + upper)
            trial = iteration.try_step(middle)
            if trial.usable and trial.directional <= 0.0:
                lower = middle
            else:
                upper = middle
        return lower if lower >= iteration.policy.minimum_alpha else 0.0

    @staticmethod
    def _halving(iteration: Iteration, floor: float, keep_last: bool) -> float:
        """Halve until the residual decreases."""
        alpha, last = 1.0, 0.0
        for _ in range(iteration.policy.line_search_trials):
            trial = iteration.try_step(alpha)
            if trial.usable:
                last = alpha
                if trial.residual_norm < iteration.residual_norm or 0.0 < trial.residual_norm <= floor:
                    return alpha
            alpha *= 0.5
            if alpha < iteration.policy.minimum_alpha:
                break
        return last if keep_last else 0.0


class Regularization:
    """The engine's rule for the share of the elastic operator."""

    def first(self, policy: Record) -> float:
        """Share in the first iteration of a solve."""
        return policy.regularization

    def following(self, iteration: Iteration, alpha: float) -> float:
        """Share in the next iteration, after a step ``alpha`` or, with zero, a failed search.

        A share above one ends the solve as not converged.
        """
        from .session import rule_regularization

        return rule_regularization(iteration.policy, iteration.regularization, alpha)


class Newton(EngineNewton):
    """The engine's Newton iterations in Python; ``newton`` of a continuation.

    Args:
        convergence: A :class:`Convergence`.
        line_search: A :class:`LineSearch`.
        regularization: A :class:`Regularization`.
        linear: A :class:`petsc_ssr.control.EngineLinear`.
    """

    def __init__(self, *, convergence: Any = None, line_search: Any = None,
                 regularization: Any = None, linear: Any = None) -> None:
        self.replaced = {
            "convergence": convergence, "line_search": line_search,
            "regularization": regularization, "linear": linear,
        }
        self.convergence = convergence or Convergence()
        self.line_search = line_search or LineSearch()
        self.regularization = regularization or Regularization()
        self.linear = linear or EngineLinear()

    def solve_fixed(self, session: Any, role: Role, factor: float, guess: Any, solution: Any) -> Record:
        policy = session.newton_begin(Control.FIXED, role, factor)
        return self._solve(session, policy, factor, NAN, guess, solution)

    def solve_work(self, session: Any, work: float, factor: float, guess: Any, solution: Any) -> Record:
        policy = session.newton_begin(Control.WORK, Role.PRIMARY, work)
        return self._solve(session, policy, factor, work, guess, solution)

    def solve_seepage(self, session: Any, pressure: Any) -> Record:
        """Solve the seepage from the starts of the engine, until it opens no further one."""
        guess = pressure.duplicate()
        solve, start = Record(outcome=Outcome.NONFINITE, iterations=0), 0
        while (policy := session.seepage_begin(start, guess)) is not None:
            solve = self._solve(session, policy, 1.0, NAN, guess, pressure)
            start += 1
        guess.destroy()
        return solve

    def _solve(self, session: Any, policy: Record, control: float, work: float, guess: Any,
               solution: Any) -> Record:
        iteration = Iteration(session, policy, control, work)
        iteration.regularization = float(session.agreement.call(
            "the regularization", self.regularization.first, policy
        ))
        outcome = iteration._run(self, guess)
        succeeded = outcome in (Outcome.CONVERGED, Outcome.RELAXED)
        session.newton_end(Record(
            outcome=outcome, control=iteration.control, residual_norm=iteration.residual_norm,
            relative_correction=iteration.relative_correction,
            regularization=iteration.regularization,
        ), iteration.state)
        if succeeded:
            iteration.state.copy(solution)
        for vector in iteration._vectors:
            vector.destroy()
        return Record(
            outcome=outcome, iterations=iteration.number, factor=iteration.control if succeeded else NAN,
        )
