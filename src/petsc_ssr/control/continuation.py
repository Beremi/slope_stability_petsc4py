"""The continuation loops of the engine in Python, built from replaceable pieces.

Each loop takes the decisions of the engine's own loop with the same arithmetic, so a run
that replaces nothing has the bits of the engine.  Its pieces are

- a predictor, the guess of the next solve;
- a step control, the length of the next step;
- a stopping rule;
- a Newton solver, see :mod:`petsc_ssr.control.newton`.

A piece is an object with the methods of its base class here.  It runs on all ranks and
must return the same number on each.  Vectors in its arguments belong to the loop; a
piece that keeps one needs a copy.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .records import (
    End,
    Guess,
    Method,
    Outcome,
    Record,
    Role,
    SessionError,
    Status,
    Step,
)

_TINY = sys.float_info.min
_EPSILON = sys.float_info.epsilon
NAN = math.nan


def fmin(left: float, right: float) -> float:
    """Minimum as in C: a NaN argument is ignored."""
    return right if math.isnan(left) else left if math.isnan(right) else min(left, right)


def fmax(left: float, right: float) -> float:
    """Maximum as in C: a NaN argument is ignored."""
    return right if math.isnan(left) else left if math.isnan(right) else max(left, right)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return fmin(maximum, fmax(minimum, value))


def _divide(numerator: float, denominator: float) -> float:
    """Division as in C, for a zero denominator."""
    if denominator != 0.0:
        return numerator / denominator
    if numerator == 0.0 or math.isnan(numerator):
        return NAN
    return math.copysign(math.inf, numerator) * math.copysign(1.0, denominator)


# --------------------------------------------------------------------------
# What the pieces see


@dataclass
class Path:
    """State of a continuation; the argument of every piece.

    Attributes:
        session: The open session.
        info: Settings of the run, as ``SsSessionRunInfo`` in ``slope/session.h``.
        load: Load vector ``f``; the work of a displacement is ``load.dot(u)``.
        elastic: Elastic solution that starts the first solve.
        previous: Accepted displacement before the current one.
        current: Accepted displacement.
        factor: Factor of the current state.
        work: Work of the current state.
        previous_work: Work of the state before it.
        control: Control of the current state: the work, or the slope of the potential in
            direct strength reduction.
        step: Step that the step control chose last.
        previous_increment: Increment of the last step but one accepted: of the factor, or of the
            control in direct strength reduction.  NaN at first.
        accepted: Accepted steps, without the unloaded state of a limit load.
        retries: Rejected attempts since the last accepted state.
        points: The accepted points.
    """

    session: Any
    info: Record
    load: Any
    elastic: Any
    previous: Any
    current: Any
    factor: float = NAN
    work: float = NAN
    previous_work: float = NAN
    control: float = NAN
    step: float = NAN
    previous_increment: float = NAN
    accepted: int = 0
    retries: int = 0
    points: list[Record] = field(default_factory=list)


@dataclass
class Attempt:
    """One attempt to reach a new state.

    Attributes:
        target: Work of the new state, or its factor in direct strength reduction.
        requested_step: Step of the step control.
        actual_step: Step after the limits of the run.
        guess: Guess of the displacement; changes after the solve.
        solution: Displacement of the solve; after an accepted attempt it is ``path.current``.
        outcome: How the Newton solve ended.
        iterations: Its Newton iterations.
        factor: Factor of the new state.
        increment: Increment of the factor, or of the control in direct strength reduction.
        scaled_slope: Scaled slope of the path; NaN when it has none.
        ready: Whether the path has two distinct states.
        note: Numbers for the record of the attempt.
    """

    target: float
    requested_step: float
    actual_step: float
    guess: Any
    solution: Any
    outcome: Outcome = Outcome.CONVERGED
    iterations: int = 0
    factor: float = NAN
    increment: float = NAN
    scaled_slope: float = NAN
    ready: bool = True
    note: dict[str, float] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        """Whether the Newton solve converged."""
        return self.outcome in (Outcome.CONVERGED, Outcome.RELAXED)


@dataclass(frozen=True)
class Finish:
    """Decision to end a run.

    Attributes:
        reason: One of the engine's reasons, or :attr:`End.DRIVER` for an own one.
        success: A run without success is not published.
        text: Words for the result.
    """

    reason: End = End.DRIVER
    success: bool = True
    text: str | None = None


# --------------------------------------------------------------------------
# Pieces


class Predictor:
    """Guess of the next solve."""

    #: How the record calls the guess.
    guess = Guess.SECANT

    def predict(self, path: Path, attempt: Attempt) -> float:
        """Fill ``attempt.guess`` and return the guess of the factor.

        A solve at a given work scales the displacement to that work itself.
        """
        raise NotImplementedError


class CurrentState(Predictor):
    """The last accepted state."""

    guess = Guess.CURRENT_STATE

    def predict(self, path: Path, attempt: Attempt) -> float:
        path.current.copy(attempt.guess)
        return path.factor


class Secant(Predictor):
    """The engine's guess: the line through the last two states, and the last factor."""

    guess = Guess.SECANT_ANCHORED

    def predict(self, path: Path, attempt: Attempt) -> float:
        ratio = _divide(attempt.actual_step, path.work - path.previous_work)
        path.current.copy(attempt.guess)
        attempt.guess.axpy(ratio, path.current)
        attempt.guess.axpy(-ratio, path.previous)
        return path.factor


class StepControl:
    """Length of the next step.  The base class doubles and halves nothing."""

    def accepted(self, path: Path, attempt: Attempt) -> float:
        """Step after an accepted attempt; ``path`` is already at the new state."""
        return path.step

    def rejected(self, path: Path, attempt: Attempt) -> float:
        """Step after a rejected attempt."""
        return 0.5 * path.step


class EngineSteps(StepControl):
    """The engine's rule for the method of the run.

    With the classic controller a step doubles when the increment of the factor falls below 0.9 of the
    previous one, and is halved after a rejected attempt.  Limit load also needs fewer
    than 20 Newton iterations.  Direct strength reduction never doubles; it halves the
    step when the increment of the control grows by more than half.  Indirect strength
    reduction has two adaptive controllers besides, which ``info.step_controller`` selects.
    """

    def __init__(self) -> None:
        self._forget()

    def _forget(self) -> None:
        self._step, self._iterations, self._elasticity, self._ready = NAN, 0, 0.0, False

    def accepted(self, path: Path, attempt: Attempt) -> float:
        info, step = path.info, path.step
        if info.method == Method.SSR_DIRECT:
            grew = math.isfinite(path.previous_increment) and (
                attempt.increment > 1.5 * path.previous_increment
            )
            return 0.5 * step if grew else step
        if info.method == Method.LIMIT_LOAD:
            quick = attempt.iterations < 20 and math.isfinite(path.previous_increment)
        elif info.step_controller != Step.CLASSIC:
            return self._adapted(path, attempt)
        else:
            limit = info.growth_iteration_limit
            quick = limit == 0 or attempt.iterations < limit
        return 2.0 * step if quick and attempt.increment < 0.9 * path.previous_increment else step

    def rejected(self, path: Path, attempt: Attempt) -> float:
        info = path.info
        if info.method != Method.SSR_INDIRECT or info.step_controller == Step.CLASSIC:
            return 0.5 * path.step
        self._forget()
        step = self._retry(info, attempt, path.work - path.previous_work)
        attempt.note["step_scale"] = step / attempt.actual_step
        return step

    @staticmethod
    def _retry(info: Record, attempt: Attempt, accepted: float) -> float:
        attempted = attempt.actual_step
        bounded = attempt.outcome in (Outcome.ITERATION_LIMIT, Outcome.LINE_SEARCH)
        step = 0.5 * attempted
        if (
            bounded
            and (
                info.step_controller == Step.PREDICTOR_ERROR
                or attempt.iterations >= info.growth_iteration_limit
            )
            and math.isfinite(accepted)
            and 0.0 < accepted < attempted
        ):
            step = _clamp(math.sqrt(accepted * attempted), 0.5 * attempted, attempted)
        elif math.isfinite(accepted) and step < accepted < attempted:
            step = accepted
        return fmax(step, info.work_step_minimum)

    def _adapted(self, path: Path, attempt: Attempt) -> float:
        info, note, actual = path.info, attempt.note, attempt.actual_step
        error = note["predictor_error"]
        scale = info.step_scale_maximum
        if math.isfinite(error) and error > _TINY:
            scale = math.sqrt(info.predictor_error_target / error)
        scale = _clamp(scale, info.step_scale_minimum, info.step_scale_maximum)
        if not attempt.increment < 0.9 * path.previous_increment and scale > 1.0:
            scale = 1.0
        if info.step_controller == Step.WORK_EFFICIENCY:
            budget = self._budget(info, actual, attempt.iterations)
            if attempt.iterations > 0:
                scale = fmin(scale, budget / attempt.iterations)
            note["elasticity"] = self._elasticity if self._ready else NAN
            note["iteration_budget"] = budget
        scale = _clamp(scale, info.step_scale_minimum, info.step_scale_maximum)
        step = fmax(actual * scale, info.work_step_minimum)
        note["step_scale"] = step / actual
        return step

    def _budget(self, info: Record, actual: float, iterations: int) -> float:
        """Newton iterations that the next step may take."""
        budget = float(info.growth_iteration_limit)
        if (
            self._iterations > 0 and iterations > 0 and math.isfinite(self._step)
            and self._step > 0.0 and actual > 0.0
        ):
            ratio = math.log(actual / self._step)
            if math.isfinite(ratio) and abs(ratio) > 32.0 * _EPSILON:
                slope = math.log(iterations / self._iterations) / ratio
                if math.isfinite(slope):
                    slope = _clamp(slope, -1.0, 2.0)
                    self._elasticity = 0.5 * (self._elasticity + slope) if self._ready else slope
                    self._ready = True
        if self._ready:
            budget += _clamp(1.0 - self._elasticity, 0.0, 1.0) * float(
                info.efficiency_iteration_maximum - info.growth_iteration_limit
            )
        self._step, self._iterations = actual, iterations
        return budget


class Stopping:
    """When a run ends.  Besides, it ends at the largest work and number of steps."""

    def converged(self, path: Path, attempt: Attempt) -> Finish | None:
        """Decide after a converged solve, before its state is accepted.

        An end here drops the new state: the run ends at the last accepted one, which
        ``path`` still describes.  The loop asks once the path has a state to end at.
        """
        return None

    def accepted(self, path: Path, attempt: Attempt) -> Finish | None:
        """Decide after an accepted attempt; the loop calls it once the path has two
        distinct states.  ``path`` is already at the new state."""
        return None

    def rejected(self, path: Path, attempt: Attempt) -> Finish | None:
        """Decide after a rejected attempt; ``path.step`` is already the next step."""
        info = path.info
        if path.retries >= info.retry_limit:
            return Finish(End.RETRY_LIMIT, False)
        direct = info.method == Method.SSR_DIRECT
        if path.step < (info.factor_step_minimum if direct else info.work_step_minimum):
            return Finish(End.MINIMUM_STEP, direct and attempt.ready)
        return None


class EngineStopping(Stopping):
    """The engine's rules: a small increment of the factor, a small slope, and the limits.

    A limit load can also end at a small relative slope.  It is the relative increment of the
    factor over the relative increment of the work.  A factor that falls shows that the path has
    passed its peak; the run then ends at the peak.  Neither rule applies to the first loaded
    state, whose relative slope is 1 on every path.
    """

    @staticmethod
    def _relative_slope_tolerance(info: Record) -> float:
        """The tolerance, or 0 without the rule.  Interfaces before version 7 do not have it."""
        if info.method != Method.LIMIT_LOAD:
            return 0.0
        return getattr(info, "relative_slope_tolerance", 0.0)

    def converged(self, path: Path, attempt: Attempt) -> Finish | None:
        rule = self._relative_slope_tolerance(path.info) > 0.0 and path.work > 0.0
        return Finish(End.SCALED_SLOPE) if rule and attempt.increment < 0.0 else None

    def accepted(self, path: Path, attempt: Attempt) -> Finish | None:
        info, slope = path.info, attempt.scaled_slope
        flat = 0.0 < info.scaled_slope_tolerance and math.isfinite(slope) and (
            slope <= info.scaled_slope_tolerance
        )
        if info.method == Method.SSR_DIRECT:
            if 0.0 < info.control_maximum <= path.control:
                return Finish(End.CONTROL_HORIZON)
            if flat:
                return Finish(End.SCALED_SLOPE)
            return Finish(End.MINIMUM_STEP) if path.step < info.factor_step_minimum else None
        if info.factor_increment_stop > 0.0 and attempt.increment < info.factor_increment_stop:
            return Finish(End.MINIMUM_STEP)
        if flat and info.method == Method.SSR_INDIRECT:
            return Finish(End.SCALED_SLOPE)
        relative = self._relative_slope_tolerance(info)
        if relative > 0.0 and path.previous_work > 0.0 and path.factor > 0.0 and (
            slope / path.factor <= relative
        ):
            return Finish(End.SCALED_SLOPE)
        return Finish(End.WORK_HORIZON) if path.work >= info.work_maximum else None


class EngineNewton:
    """The Newton solver of the engine."""

    def solve_fixed(self, session: Any, role: Role, factor: float, guess: Any, solution: Any) -> Record:
        """Solve at a factor; returns ``outcome`` and ``iterations`` at least."""
        return session.solve_fixed(role, factor, guess, solution)

    def solve_work(self, session: Any, work: float, factor: float, guess: Any, solution: Any) -> Record:
        """Solve at a work from the guess ``factor``; the record also has ``factor``."""
        return session.solve_work(work, factor, guess, solution)

    def solve_seepage(self, session: Any, pressure: Any) -> Record:
        """Solve the seepage."""
        return session.seepage_solve(pressure)


# --------------------------------------------------------------------------
# Loops


@dataclass(frozen=True)
class Run:
    """Outcome of a continuation.

    Attributes:
        factor: Factor of the last accepted state.
        work: Its work.
        reason: Why the run ended.
        success: Whether it reached its goal.
        text: Words of an own stopping rule.
        points: Accepted points with ``factor``, ``control``, ``work`` and ``scaled_slope``.
        published: Whether the engine's result was written.
        state: Last accepted displacement, or None for a problem with seepage only.
        pressure: Accepted pressure of :func:`petsc_ssr.control.solve_case`, or None.
    """

    factor: float
    work: float
    reason: End
    success: bool
    text: str | None
    points: tuple[Record, ...]
    published: bool
    state: Any
    pressure: Any = None


class _Cancelled(Exception):
    pass


class Continuation:
    """A continuation run.  Use the class of the method, or :func:`continuation`.

    Args:
        session: Open session; its pressure must be accepted.
        predictor: Guess of the next solve.
        step_control: Length of the next step.
        stopping: When the run ends.
        newton: Solver, by default the engine's.
        monitor: Called with the path and the attempt after each accepted state.
    """

    method: Method
    default_predictor: type[Predictor] = Secant

    def __init__(
        self,
        session: Any,
        *,
        predictor: Predictor | None = None,
        step_control: StepControl | None = None,
        stopping: Stopping | None = None,
        newton: Any = None,
        monitor: Callable[[Path, Attempt], None] | None = None,
    ) -> None:
        self.session = session
        self._replaced = {
            "predictor": predictor, "step_control": step_control, "stopping": stopping,
            "newton": newton, "monitor": monitor,
        }
        self.predictor = self.default_predictor() if predictor is None else predictor
        self.step_control = EngineSteps() if step_control is None else step_control
        self.stopping = EngineStopping() if stopping is None else stopping
        self.newton = EngineNewton() if newton is None else newton
        self.monitor = monitor

    def solve(self, info: Record | None = None, elastic: Any = None) -> Run:
        """Run from the elastic solution to the end, and publish the result.

        ``info`` and ``elastic`` are the outcome of ``run_begin`` if it was called already.
        """
        session = self.session
        if info is None:
            elastic = session.create_state()
            info = session.run_begin(elastic)
        if info.method != self.method:
            raise ValueError(f"the run is one of {Method(info.method).name}, not {self.method.name}")
        session.describe_pieces(self._replaced, type(self).__name__)
        self.path = Path(
            session=session, info=info, load=session.reference_load(), elastic=elastic,
            previous=session.create_state(), current=session.create_state(),
        )
        self._guess, self._solution = session.create_state(), session.create_state()
        try:
            end = self._loop()
        except _Cancelled:
            end = Finish(End.CANCELLED, False)
        path, text = self.path, end.text
        if text is None and not end.success and end.reason != End.CANCELLED:
            text = session.describe_refusals()
        try:
            published = session.finish(end.reason, end.success, path.step, text).published
        except SessionError as error:
            if end.reason != End.CANCELLED or error.code != "SESSION_RUN_EMPTY":
                raise
            published = False  # stopped before the first state
        for vector in (self._guess, self._solution, path.previous):
            vector.destroy()
        return Run(
            factor=path.factor, work=path.work, reason=End(end.reason), success=end.success,
            text=text, points=tuple(path.points), published=published, state=path.current,
        )

    def _loop(self) -> Finish:
        raise NotImplementedError

    # -- parts of all loops

    def _call(self, name: str, function: Callable[..., Any], *arguments: Any) -> Any:
        return self.session.agreement.call(name, function, *arguments)

    def _attempt(self, target: float, actual: float) -> Attempt:
        return Attempt(
            target=target, requested_step=self.path.step, actual_step=actual,
            guess=self._guess, solution=self._solution,
        )

    def _predict(self, predictor: Predictor, attempt: Attempt) -> tuple[float, Guess]:
        factor = self._call("the predictor", predictor.predict, self.path, attempt)
        return float(factor), predictor.guess

    def _begin(self, attempt: Attempt, guess: Guess, factor: float) -> None:
        path = self.path
        try:
            self.session.attempt_begin(Record(
                guess=guess, retry=path.retries, target=attempt.target, factor=factor,
                control=path.control, work=path.work, requested_step=attempt.requested_step,
                actual_step=attempt.actual_step,
            ))
        except SessionError as error:
            if error.status == Status.CANCELLED:
                raise _Cancelled from None
            raise

    def _newton(self, attempt: Attempt, name: str, *arguments: Any) -> Record:
        solve = self._call("the Newton solver", getattr(self.newton, name), self.session, *arguments)
        attempt.outcome = Outcome(solve.outcome)
        if attempt.outcome == Outcome.CANCELLED:
            self.session.attempt_rollback()
            raise _Cancelled
        return solve

    def _reject(self, attempt: Attempt) -> Finish | None:
        """Roll back; the outcome of the rules for the next attempt."""
        path = self.path
        self.session.attempt_rollback()
        path.retries += 1
        path.step = float(self._call("the step control", self.step_control.rejected, path, attempt))
        self._note(attempt)
        return self._decide(self.stopping.rejected, attempt)

    def _converged(self, attempt: Attempt, factor: float) -> Finish | None:
        """Ask the stopping rule before the commit; an end rolls the attempt back."""
        attempt.factor = factor
        end = self._decide(self.stopping.converged, attempt)
        if end is not None:
            self.session.attempt_rollback()
        return end

    def _commit(self, attempt: Attempt, factor: float, control: float, work: float) -> None:
        """Accept the solution; the path moves to the new state."""
        path = self.path
        point = Record(factor=factor, control=control, work=work, scaled_slope=attempt.scaled_slope)
        self.session.attempt_commit(self._solution, point)
        path.previous, path.current, self._solution = path.current, self._solution, path.previous
        path.factor, path.control = factor, control
        path.previous_work, path.work = path.work, work
        path.accepted += 1
        path.retries = 0
        path.points.append(point)
        attempt.factor = factor
        # Python only marks the PETSc objects that it drops; this frees them.
        self.session.garbage_cleanup()

    def _watch(self, attempt: Attempt) -> None:
        if self.monitor is not None:
            self._call("the monitor", self.monitor, self.path, attempt)

    def _decide(self, rule: Callable[..., Any], attempt: Attempt) -> Finish | None:
        def decide() -> tuple[float, float]:
            nonlocal end
            end = rule(self.path, attempt)
            if isinstance(end, str):
                end = Finish(text=end)
            return (0.0, 0.0) if end is None else (float(end.reason), float(end.success))

        end: Finish | None = None
        self._call("the stopping rule", decide)
        return end

    def _note(self, attempt: Attempt) -> None:
        """Only indirect strength reduction records its steps."""


class LimitLoad(Continuation):
    """The load grows at a prescribed work."""

    method = Method.LIMIT_LOAD

    def _loop(self) -> Finish:
        path, info = self.path, self.path.info
        path.factor = path.work = path.control = path.previous_work = 0.0
        path.step = info.work_step_initial
        while path.accepted < info.accepted_step_limit:
            target = fmin(path.work + path.step, info.work_maximum)
            actual = target - path.work
            if not actual > 0.0:
                return Finish(End.WORK_HORIZON)
            attempt = self._attempt(target, actual)
            if path.accepted == 0:
                path.elastic.copy(attempt.guess)
                factor, guess = path.factor, Guess.CURRENT_STATE
            else:
                factor, guess = self._predict(self.predictor, attempt)
                guess = Guess.SECANT if guess == Guess.SECANT_ANCHORED else guess
            self._begin(attempt, guess, factor)
            solve = self._newton(attempt, "solve_work", target, factor, attempt.guess, self._solution)
            attempt.iterations = solve.iterations
            if not attempt.succeeded:
                end = self._reject(attempt)
                if end is not None:
                    return end
                continue
            attempt.increment = solve.factor - path.factor
            attempt.scaled_slope = attempt.increment / actual * target
            if path.accepted > 0:
                end = self._converged(attempt, solve.factor)
                if end is not None:
                    return end
            self._commit(attempt, solve.factor, target, target)
            end = self._decide(self.stopping.accepted, attempt)
            self._watch(attempt)
            if end is not None:
                return end
            path.step = float(self._call("the step control", self.step_control.accepted, path, attempt))
            path.previous_increment = attempt.increment
        return Finish(End.STEP_LIMIT)


class DirectSSR(Continuation):
    """The strength is reduced by given factors.

    A point needs two solves, at its factor and at a slightly smaller one.  Their potentials give its
    control.  The predictor makes the guess of the first solve only.
    """

    method = Method.SSR_DIRECT
    default_predictor = CurrentState

    def _loop(self) -> Finish:
        path, info = self.path, self.path.info
        path.elastic.copy(path.current)
        self._second = self.session.create_state()
        path.step = info.factor_step_initial
        first_control, ready = NAN, False
        path.factor = info.factor_initial
        while path.accepted < info.accepted_step_limit:
            first = path.accepted == 0
            target = path.factor if first else fmin(path.factor + path.step, info.factor_maximum)
            actual = path.step if first else target - path.factor
            if not first and actual <= 0.0:
                return Finish(End.MINIMUM_STEP, ready)
            attempt = self._attempt(target, actual)
            attempt.ready = ready
            self._predict(self.predictor, attempt)
            self._begin(attempt, Guess.PAIRED, target if first else path.factor)
            control, work = self._point(attempt, info.sensitivity_first_step if first else actual)
            usable = attempt.succeeded and math.isfinite(control)
            shifted = False
            if usable and not first:
                attempt.increment = increment = control - path.control
                shifted = (
                    math.isfinite(increment) and not ready
                    and increment / fmax(1.0, path.control) < 1.0e-5
                )
                usable = math.isfinite(increment) and (increment >= 0.0 or shifted)
                if usable and not shifted and increment > _TINY:
                    attempt.scaled_slope = actual / increment * (control - first_control)
            if not usable:
                if first:
                    self.session.attempt_rollback()
                    return Finish(End.NEWTON, False)
                end = self._reject(attempt)
                if end is not None:
                    return end
                continue
            if ready:
                end = self._converged(attempt, target)
                if end is not None:
                    return end
            self._commit(attempt, target, control, work)
            if first or shifted:
                first_control = control
                self._watch(attempt)
                continue
            path.step = float(self._call("the step control", self.step_control.accepted, path, attempt))
            attempt.ready = ready = True
            path.previous_increment = attempt.increment
            end = self._decide(self.stopping.accepted, attempt)
            self._watch(attempt)
            if end is not None:
                return end
        return Finish(End.STEP_LIMIT, ready)

    def _point(self, attempt: Attempt, step: float) -> tuple[float, float]:
        """Solve at the factor and at the perturbed one; returns the control and the work."""
        path, session, target = self.path, self.session, attempt.target
        epsilon = path.info.sensitivity_epsilon
        beta = fmin(1.0, epsilon / step)
        potential = perturbed = numerator = NAN
        work = 0.0
        solve = self._newton(
            attempt, "solve_fixed", Role.PRIMARY, target, attempt.guess, self._solution
        )
        attempt.iterations = solve.iterations
        if attempt.succeeded:
            potential = session.potential(target, self._solution)
            work = path.load.dot(self._solution)
            self._solution.copy(attempt.guess)
            attempt.guess.scale(1.0 - beta)
            attempt.guess.axpy(beta, path.current)
            solve = self._newton(
                attempt, "solve_fixed", Role.SENSITIVITY, target - epsilon, attempt.guess, self._second
            )
            attempt.iterations += solve.iterations
        if attempt.succeeded:
            perturbed = session.potential(target - epsilon, self._second)
            numerator = perturbed - potential
        session.attempt_note(_note(
            has_sensitivity=1, sensitivity_epsilon=epsilon, sensitivity_numerator=numerator,
            sensitivity_denominator=epsilon, beta=beta,
        ))
        return (perturbed - potential) / epsilon, work


class IndirectSSR(Continuation):
    """The strength is reduced at a prescribed work.

    The first two states come from solves at given factors, with steps that only halve.
    The pieces take part after them.
    """

    method = Method.SSR_INDIRECT

    def _loop(self) -> Finish:
        path, info = self.path, self.path.info
        if info.scaled_guess:
            raise NotImplementedError("the scaled guess of the engine has no Python form")
        path.elastic.copy(path.current)
        end = self._seeds()
        if end is not None:
            return end
        while path.accepted < info.accepted_step_limit:
            target = fmin(path.work + path.step, info.work_maximum)
            actual = target - path.work
            if actual <= 0.0:
                return Finish(End.WORK_HORIZON)
            attempt = self._attempt(target, actual)
            factor, guess = self._predict(self.predictor, attempt)
            self._begin(attempt, guess, factor)
            solve = self._newton(attempt, "solve_work", target, factor, attempt.guess, self._solution)
            attempt.iterations = solve.iterations
            if not attempt.succeeded:
                end = self._reject(attempt)
                if end is not None:
                    return end
                continue
            attempt.increment = solve.factor - path.factor
            attempt.scaled_slope = attempt.increment / actual * (target - self._first_work)
            if info.step_controller != Step.CLASSIC:
                self._prediction(attempt)
            end = self._converged(attempt, solve.factor)
            if end is not None:
                return end
            self._commit(attempt, solve.factor, target, target)
            end = self._decide(self.stopping.accepted, attempt)
            self._watch(attempt)
            if end is not None:
                return end
            path.step = float(self._call("the step control", self.step_control.accepted, path, attempt))
            self._note(attempt)
            path.previous_increment = attempt.increment
        return Finish(End.STEP_LIMIT)

    def _seeds(self) -> Finish | None:
        """Two states with different work."""
        path, info = self.path, self.path.info
        first_factor, path.step = info.factor_initial, info.factor_step_initial
        while path.accepted < info.accepted_step_limit:
            first = path.accepted == 0
            target = first_factor if first else fmin(path.factor + path.step, info.factor_maximum)
            actual = path.step if first else target - path.factor
            if not first and actual <= 0.0:
                return Finish(End.MINIMUM_STEP, False)
            attempt = self._attempt(target, actual)
            attempt.ready = False
            self._begin(attempt, Guess.CURRENT_STATE, target if first else path.factor)
            solve = self._newton(
                attempt, "solve_fixed", Role.PRIMARY, target, path.current, self._solution
            )
            attempt.iterations = solve.iterations
            if not attempt.succeeded:
                self.session.attempt_rollback()
                path.retries += 1
                path.step *= 0.5
                if first:
                    first_factor *= 0.5
                if path.step < info.factor_step_minimum:
                    return Finish(End.MINIMUM_STEP, False)
                continue
            work, old_work, old_factor = path.load.dot(self._solution), path.work, path.factor
            self._commit(attempt, target, work, work)
            if first or (work - old_work) / fmax(1.0, old_work) < 1.0e-5:
                self._first_work = work
                self._watch(attempt)
                continue
            path.previous_increment = attempt.increment = target - old_factor
            path.step = fmax(work - old_work, info.work_step_minimum)
            self._watch(attempt)
            return None
        return Finish(End.STEP_LIMIT, False)

    def _prediction(self, attempt: Attempt) -> None:
        """Error of the guess relative to the increment of the displacement."""
        guess, solution = attempt.guess, self._solution
        guess.aypx(-1.0, solution)
        correction = guess.norm()
        solution.copy(guess)
        guess.axpy(-1.0, self.path.current)
        increment = guess.norm()
        nothing = correction <= _TINY and increment <= _TINY
        error = 0.0 if nothing else correction / fmax(increment, _TINY)
        attempt.note["predictor_error"] = error
        self.session.attempt_note(_note(
            has_prediction=1, correction_norm=correction, increment_norm=increment,
            predictor_error=error,
        ))

    def _note(self, attempt: Attempt) -> None:
        step = self.path.step
        numbers = {"step_scale": step / attempt.requested_step, **attempt.note}
        numbers.pop("predictor_error", None)
        self.session.attempt_note(_note(has_step=1, next_step=step, **numbers))


def _note(**numbers: float) -> Record:
    names = (
        "sensitivity_epsilon", "sensitivity_numerator", "sensitivity_denominator", "beta",
        "correction_norm", "increment_norm", "predictor_error", "step_scale", "next_step",
        "elasticity", "iteration_budget",
    )
    flags = {"has_sensitivity": 0, "has_prediction": 0, "has_step": 0}
    return Record(**{**dict.fromkeys(names, NAN), **flags, **numbers})


_LOOPS = {loop.method: loop for loop in (LimitLoad, DirectSSR, IndirectSSR)}


def solve_continuation(session: Any, **pieces: Any) -> Run:
    """Run the continuation that the case asks for; ``pieces`` as in :class:`Continuation`."""
    elastic = session.create_state()
    info = session.run_begin(elastic)
    return _LOOPS[Method(info.method)](session, **pieces).solve(info, elastic)
