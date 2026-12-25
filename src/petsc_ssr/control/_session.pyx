# cython: language_level=3, freethreading_compatible=False
"""Binding of the engine's session library, ``slope/session.h``.

``make engine-python`` compiles this file to the module ``_petsc_ssr_session``.  It adds
nothing to the C interface: names are those of the header without ``ss_session_``, and
structures become :class:`~petsc_ssr.control.records.Record` objects with the fields of
the header.  Use :class:`petsc_ssr.control.session.Session`, which builds on it.
"""
import gc
import json
import os

from libc.signal cimport SIGINT, SIGTERM, SIG_DFL, SIG_ERR, signal, sighandler_t
from libc.stddef cimport size_t
from libc.stdint cimport int32_t, int64_t, uint32_t, uint64_t
from libc.string cimport memset
from mpi4py cimport MPI as cMPI
from mpi4py.libmpi cimport MPI_Comm
from petsc4py.PETSc cimport KSP, PC, Mat, Vec
from petsc4py.PETSc cimport PetscKSP, PetscMat, PetscPC, PetscVec

import numpy as np
from petsc4py import PETSc

from petsc_ssr.control.records import API_VERSION, Record, SessionError


cdef extern from *:
    """
    #include <petscksp.h>
    #include <slope/session.h>
    #if SS_SESSION_API_VERSION != 7
    #error "this binding is written for version 7 of slope/session.h"
    #endif
    #define ZERO(x) do { memset(&(x), 0, sizeof(x)); (x).struct_size = sizeof(x); } while (0)
    """
    ctypedef int PetscInt
    ctypedef double PetscReal
    int PetscObjectReference(void *) nogil

cdef extern from "<slope/session.h>" nogil:
    int SS_SESSION_API_VERSION
    ctypedef enum SsSessionStatus: pass
    ctypedef enum SsSessionField: pass
    ctypedef enum SsSessionControl: pass
    ctypedef enum SsSessionMoves: pass
    ctypedef enum SsSessionSystem: pass
    ctypedef enum SsSessionOutcome: pass
    ctypedef enum SsSessionStopping: pass
    ctypedef enum SsSessionVerdict: pass
    ctypedef enum SsSessionLineSearch: pass
    ctypedef enum SsSessionMethod: pass
    ctypedef enum SsSessionRole: pass
    ctypedef enum SsSessionGuess: pass
    ctypedef enum SsSessionStepController: pass
    ctypedef enum SsSessionReason: pass
    ctypedef enum SsSessionSide: pass
    ctypedef enum SsSessionProjector: pass
    ctypedef enum KSPConvergedReason: pass
    ctypedef enum KSPNormType: pass
    ctypedef struct SsSession: pass
    ctypedef struct SsSessionError:
        size_t struct_size
        SsSessionStatus status
        int32_t rank
        char code[64]
        char message[256]
    ctypedef struct SsSessionOptions:
        size_t struct_size
        const char *run_directory
        const char *journal_path
        const char *petsc_options
        int32_t defer_seepage
    ctypedef struct SsSessionLayout:
        size_t struct_size
        PetscInt local_size
        PetscInt global_size
        PetscInt first
        int32_t dimension
        int32_t components
        const uint64_t *node_ids
        const int32_t *component
        const double *coordinates
    ctypedef struct SsSessionRunInfo:
        size_t struct_size
        SsSessionMethod method
        SsSessionStepController step_controller
        double reference_work
        double tolerance
        double factor_initial
        double factor_step_initial
        double factor_step_minimum
        double factor_maximum
        double work_step_initial
        double work_step_minimum
        double work_maximum
        double control_maximum
        double scaled_slope_tolerance
        double factor_increment_stop
        double sensitivity_epsilon
        double sensitivity_first_step
        double predictor_error_target
        double step_scale_minimum
        double step_scale_maximum
        int32_t accepted_step_limit
        int32_t retry_limit
        int32_t growth_iteration_limit
        int32_t efficiency_iteration_maximum
        int32_t scaled_guess
        double relative_slope_tolerance
    ctypedef struct SsSessionAttempt:
        size_t struct_size
        SsSessionGuess guess
        int32_t retry
        double target
        double factor
        double control
        double work
        double requested_step
        double actual_step
    ctypedef struct SsSessionPoint:
        size_t struct_size
        double factor
        double control
        double work
        double scaled_slope
    ctypedef struct SsSessionNote:
        size_t struct_size
        int32_t has_sensitivity
        int32_t has_prediction
        int32_t has_step
        double sensitivity_epsilon
        double sensitivity_numerator
        double sensitivity_denominator
        double beta
        double correction_norm
        double increment_norm
        double predictor_error
        double step_scale
        double next_step
        double elasticity
        double iteration_budget
    ctypedef struct SsSessionSolve:
        size_t struct_size
        SsSessionOutcome outcome
        int32_t iterations
        double factor
        double load_norm
        double initial_residual_norm
        double final_residual_norm
        double initial_convergence
        double final_convergence
        double final_relative_correction
        double final_regularization
        int64_t linear_solves
        int64_t linear_iterations
    ctypedef struct SsSessionNewtonKind:
        size_t struct_size
        SsSessionControl control
        SsSessionRole role
        double target
    ctypedef struct SsSessionNewtonPolicy:
        size_t struct_size
        SsSessionStopping stopping
        SsSessionLineSearch line
        double stopping_tolerance
        double tolerance
        double relaxed_factor
        double minimum_alpha
        double regularization
        double singular_tolerance
        double linear_rtol
        double linear_rtol_smallest
        double tighten_alpha
        double tighten_factor
        double guard_convergence
        double guard_ratio
        double sensitivity_step
        int32_t maximum_iterations
        int32_t line_search_trials
        int32_t allow_relaxed
        int32_t line_legacy
        int32_t tighten
        int32_t tighten_iterations
        int32_t guard_iteration
        int32_t sensitivity_central
        SsSessionMoves moves
        double tighten_minimum
    ctypedef struct SsSessionMeasures:
        size_t struct_size
        int32_t iteration
        int32_t stepped
        double load_norm
        double initial_residual_norm
        double residual_norm
        double direction_norm
        double state_norm
        double alpha
        double control_increment
    ctypedef struct SsSessionCombination:
        size_t struct_size
        SsSessionOutcome outcome
        double control_increment
        double numerator
        double denominator
        double threshold
    ctypedef struct SsSessionTrial:
        double alpha
        double directional
        double residual_norm
        int32_t admissible
        int32_t accepted
    ctypedef struct SsSessionIteration:
        size_t struct_size
        int32_t completed
        double residual_norm
        double control
        double regularization
        double alpha
        double next_residual_norm
        double next_control
        double next_regularization
        double control_increment
        double work
        double relative_correction
        int32_t trial_count
        const SsSessionTrial *trials
    ctypedef struct SsSessionNewtonResult:
        size_t struct_size
        SsSessionOutcome outcome
        double control
        double residual_norm
        double relative_correction
        double regularization
    ctypedef struct SsSessionLinearSetup:
        size_t struct_size
        double rtol
        double atol
        int32_t maximum_iterations
        int32_t restart
        int32_t reused
        int32_t deflation_columns
        char method[64]
        char preconditioner[64]
    ctypedef struct SsSessionLinearSolve:
        size_t struct_size
        int32_t converged
        int32_t cancelled
        int32_t iterations
        KSPConvergedReason reason
        double rtol
        double reported_norm
        double true_residual_norm
        double rhs_norm
        double acceptance_threshold
    ctypedef struct SsSessionKrylov:
        size_t struct_size
        PetscVec rhs
        PetscVec solution
        KSPNormType norm
        double rtol
        double atol
        double dtol
        int32_t maximum_iterations
        int32_t minimum_iterations
        double scale
    ctypedef struct SsSessionKrylovResult:
        size_t struct_size
        KSPConvergedReason reason
        int32_t iterations
        double reported_norm
        double initial_norm
        int32_t original_system
    ctypedef struct SsSessionDeflation:
        size_t struct_size
        SsSessionProjector projector
        int32_t columns
        int32_t persistent
        int32_t provisional
        double condition_estimate
    ctypedef struct SsSessionPointFields:
        size_t struct_size
        int64_t cells
        int32_t points
        int32_t dimension
        int32_t stress_components
        int32_t strain_components
        const uint64_t *cell_ids
        const double *coordinates
        const double *stress
        const double *strain
        const double *yield_ "yield"
        const uint32_t *branch
    ctypedef struct SsSessionFinish:
        size_t struct_size
        SsSessionReason reason
        int32_t success
        double next_step
        const char *text
    ctypedef struct SsSessionSummary:
        size_t struct_size
        int32_t published
        uint64_t accepted_states
        double factor
        char result_id[80]
    int ss_session_api_version()
    SsSessionStatus ss_session_library_identity(char *, size_t)
    SsSessionStatus ss_session_open(MPI_Comm, const char *, const char *, const char *, const SsSessionOptions *, SsSession **, SsSessionError *)
    SsSessionStatus ss_session_close(SsSession **)
    SsSessionStatus ss_session_error(const SsSession *, SsSessionError *)
    SsSessionStatus ss_session_create_state(SsSession *, SsSessionField, PetscVec *)
    SsSessionStatus ss_session_reference_load(SsSession *, PetscVec *)
    SsSessionStatus ss_session_request_stop(SsSession *)
    SsSessionStatus ss_session_stop_requested(SsSession *, int *)
    SsSessionStatus ss_session_seepage_solve(SsSession *, PetscVec, PetscVec, SsSessionSolve *)
    SsSessionStatus ss_session_seepage_begin(SsSession *, int, PetscVec, PetscVec, SsSessionNewtonPolicy *, int *)
    SsSessionStatus ss_session_seepage_accept(SsSession *, PetscVec)
    SsSessionStatus ss_session_run_begin(SsSession *, PetscVec, SsSessionRunInfo *)
    SsSessionStatus ss_session_layout(SsSession *, SsSessionField, SsSessionLayout *)
    SsSessionStatus ss_session_attempt_begin(SsSession *, const SsSessionAttempt *)
    SsSessionStatus ss_session_attempt_commit(SsSession *, PetscVec, const SsSessionPoint *)
    SsSessionStatus ss_session_attempt_note(SsSession *, const SsSessionNote *)
    SsSessionStatus ss_session_attempt_rollback(SsSession *)
    SsSessionStatus ss_session_solve_fixed(SsSession *, SsSessionRole, PetscReal, PetscVec, PetscVec, SsSessionSolve *)
    SsSessionStatus ss_session_solve_work(SsSession *, PetscReal, PetscReal, PetscVec, PetscVec, PetscReal *, SsSessionSolve *)
    SsSessionStatus ss_session_potential(SsSession *, PetscReal, PetscVec, PetscReal *)
    SsSessionStatus ss_session_displacement_maximum(SsSession *, PetscVec, PetscReal *)
    SsSessionStatus ss_session_newton_begin(SsSession *, const SsSessionNewtonKind *, SsSessionNewtonPolicy *)
    SsSessionStatus ss_session_evaluate(SsSession *, PetscVec, PetscReal, PetscReal, int, PetscVec, int *)
    SsSessionStatus ss_session_tangent(SsSession *, PetscVec, PetscReal, PetscReal, PetscReal, PetscMat *, PetscMat *)
    SsSessionStatus ss_session_scale_to_work(SsSession *, PetscReal, PetscVec)
    SsSessionStatus ss_session_control_derivative(SsSession *, PetscVec, PetscReal, PetscVec, PetscVec, PetscReal *)
    SsSessionStatus ss_session_combine_direction(SsSession *, PetscVec, PetscVec, PetscVec, SsSessionCombination *)
    SsSessionStatus ss_session_apply_update(SsSession *, PetscVec, PetscVec, PetscReal, PetscReal, PetscVec, PetscReal *)
    SsSessionStatus ss_session_newton_offer(SsSession *, PetscReal, int, const PetscVec *)
    SsSessionStatus ss_session_newton_iteration(SsSession *, const SsSessionIteration *)
    SsSessionStatus ss_session_newton_end(SsSession *, const SsSessionNewtonResult *, PetscVec)
    SsSessionStatus ss_session_rule_stopping(const SsSessionNewtonPolicy *, const SsSessionMeasures *, SsSessionVerdict *)
    SsSessionStatus ss_session_rule_line_search(const SsSessionNewtonPolicy *, const SsSessionMeasures *, SsSessionLineSearch *, PetscReal *, int *)
    SsSessionStatus ss_session_rule_regularization(const SsSessionNewtonPolicy *, PetscReal, PetscReal, PetscReal *)
    SsSessionStatus ss_session_rule_linear_tolerance(const SsSessionNewtonPolicy *, PetscReal, int, PetscReal, PetscReal *)
    SsSessionStatus ss_session_linear_setup(SsSession *, PetscReal, SsSessionLinearSetup *)
    SsSessionStatus ss_session_linear_solve(SsSession *, SsSessionSystem, PetscVec, PetscVec, PetscReal, SsSessionLinearSolve *)
    SsSessionStatus ss_session_linear_promote(SsSession *, SsSessionSystem, PetscVec, int *)
    SsSessionStatus ss_session_krylov_prepare(SsSession *, SsSessionSystem, PetscVec, PetscVec, PetscReal, SsSessionKrylov *)
    SsSessionStatus ss_session_krylov_system(SsSession *, PetscMat *, PetscPC *)
    SsSessionStatus ss_session_krylov_ksp(SsSession *, PetscKSP *)
    SsSessionStatus ss_session_krylov_finish(SsSession *, const SsSessionKrylovResult *, SsSessionLinearSolve *)
    SsSessionStatus ss_session_pc_apply(SsSession *, PetscVec, PetscVec)
    SsSessionStatus ss_session_pc_configure(SsSession *, PetscPC, int)
    SsSessionStatus ss_session_deflation_initial_guess(SsSession *, PetscVec, PetscVec)
    SsSessionStatus ss_session_deflation_project(SsSession *, SsSessionSide, PetscVec, PetscVec)
    SsSessionStatus ss_session_deflation_correction(SsSession *, PetscVec, PetscVec, PetscVec)
    SsSessionStatus ss_session_deflation_info(const SsSession *, SsSessionDeflation *)
    SsSessionStatus ss_session_point_fields(SsSession *, PetscVec, PetscReal, SsSessionPointFields *)
    SsSessionStatus ss_session_set_pieces(SsSession *, const char *)
    SsSessionStatus ss_session_finish(SsSession *, const SsSessionFinish *, SsSessionSummary *)

cdef extern from *:
    void ZERO(...) nogil


# --------------------------------------------------------------------------
# Library

def api_version():
    """Version of the interface of the loaded library."""
    return ss_session_api_version()


def library_identity():
    """Build, paths, PETSc and MPI of the loaded library."""
    cdef char text[16384]
    if <int>ss_session_library_identity(text, sizeof(text)) != 0:
        raise SessionError(11, "SESSION_IDENTITY", "the description of the library is too long")
    return json.loads(text.decode())


def _check_version():
    version = ss_session_api_version()
    if version != API_VERSION:
        raise ImportError(
            f"The session library has interface version {version}, this package needs "
            f"{API_VERSION}. Run `make engine-python` to rebuild both."
        )


_check_version()

#: The open session, for the signal handler; a process has at most one.
cdef SsSession *_active = NULL
cdef sighandler_t _old_interrupt = SIG_ERR
cdef sighandler_t _old_terminate = SIG_ERR


cdef void _request_stop(int number) noexcept nogil:
    # The first signal asks the engine to stop at its next safe point, the second one ends
    # the process as usual.
    signal(number, SIG_DFL)
    if _active != NULL:
        ss_session_request_stop(_active)


# --------------------------------------------------------------------------
# Structures

cdef _raise(SsSessionError *error):
    raise SessionError(<int>error.status, error.code.decode(), error.message.decode(), error.rank)


cdef _from_solve(const SsSessionSolve *t):
    return Record(
        outcome=<int>t.outcome, iterations=t.iterations, factor=t.factor, load_norm=t.load_norm,
        initial_residual_norm=t.initial_residual_norm, final_residual_norm=t.final_residual_norm,
        initial_convergence=t.initial_convergence, final_convergence=t.final_convergence,
        final_relative_correction=t.final_relative_correction,
        final_regularization=t.final_regularization, linear_solves=t.linear_solves,
        linear_iterations=t.linear_iterations,
    )


cdef _from_newton_policy(const SsSessionNewtonPolicy *t):
    return Record(
        stopping=<int>t.stopping, line=<int>t.line, stopping_tolerance=t.stopping_tolerance,
        tolerance=t.tolerance, relaxed_factor=t.relaxed_factor, minimum_alpha=t.minimum_alpha,
        regularization=t.regularization, singular_tolerance=t.singular_tolerance,
        linear_rtol=t.linear_rtol, linear_rtol_smallest=t.linear_rtol_smallest,
        tighten_alpha=t.tighten_alpha, tighten_factor=t.tighten_factor,
        guard_convergence=t.guard_convergence, guard_ratio=t.guard_ratio,
        sensitivity_step=t.sensitivity_step, maximum_iterations=t.maximum_iterations,
        line_search_trials=t.line_search_trials, allow_relaxed=t.allow_relaxed,
        line_legacy=t.line_legacy, tighten=t.tighten, tighten_iterations=t.tighten_iterations,
        guard_iteration=t.guard_iteration, sensitivity_central=t.sensitivity_central,
        moves=<int>t.moves, tighten_minimum=t.tighten_minimum,
    )


cdef _from_run_info(const SsSessionRunInfo *t):
    return Record(
        method=<int>t.method, step_controller=<int>t.step_controller,
        reference_work=t.reference_work, tolerance=t.tolerance, factor_initial=t.factor_initial,
        factor_step_initial=t.factor_step_initial, factor_step_minimum=t.factor_step_minimum,
        factor_maximum=t.factor_maximum, work_step_initial=t.work_step_initial,
        work_step_minimum=t.work_step_minimum, work_maximum=t.work_maximum,
        control_maximum=t.control_maximum, scaled_slope_tolerance=t.scaled_slope_tolerance,
        factor_increment_stop=t.factor_increment_stop, sensitivity_epsilon=t.sensitivity_epsilon,
        sensitivity_first_step=t.sensitivity_first_step,
        predictor_error_target=t.predictor_error_target, step_scale_minimum=t.step_scale_minimum,
        step_scale_maximum=t.step_scale_maximum, accepted_step_limit=t.accepted_step_limit,
        retry_limit=t.retry_limit, growth_iteration_limit=t.growth_iteration_limit,
        efficiency_iteration_maximum=t.efficiency_iteration_maximum, scaled_guess=t.scaled_guess,
        relative_slope_tolerance=t.relative_slope_tolerance,
    )


cdef _from_combination(const SsSessionCombination *t):
    return Record(
        outcome=<int>t.outcome, control_increment=t.control_increment, numerator=t.numerator,
        denominator=t.denominator, threshold=t.threshold,
    )


cdef _from_linear_solve(const SsSessionLinearSolve *t):
    return Record(
        converged=t.converged, cancelled=t.cancelled, iterations=t.iterations,
        reason=<int>t.reason, rtol=t.rtol, reported_norm=t.reported_norm,
        true_residual_norm=t.true_residual_norm, rhs_norm=t.rhs_norm,
        acceptance_threshold=t.acceptance_threshold,
    )


cdef _from_deflation(const SsSessionDeflation *t):
    return Record(
        projector=<int>t.projector, columns=t.columns, persistent=t.persistent,
        provisional=t.provisional, condition_estimate=t.condition_estimate,
    )


cdef SsSessionNewtonPolicy _to_newton_policy(record) except *:
    cdef SsSessionNewtonPolicy t
    ZERO(t)
    t.stopping = <SsSessionStopping><int>record.stopping
    t.line = <SsSessionLineSearch><int>record.line
    t.stopping_tolerance = record.stopping_tolerance
    t.tolerance = record.tolerance
    t.relaxed_factor = record.relaxed_factor
    t.minimum_alpha = record.minimum_alpha
    t.regularization = record.regularization
    t.singular_tolerance = record.singular_tolerance
    t.linear_rtol = record.linear_rtol
    t.linear_rtol_smallest = record.linear_rtol_smallest
    t.tighten_alpha = record.tighten_alpha
    t.tighten_factor = record.tighten_factor
    t.guard_convergence = record.guard_convergence
    t.guard_ratio = record.guard_ratio
    t.sensitivity_step = record.sensitivity_step
    t.maximum_iterations = record.maximum_iterations
    t.line_search_trials = record.line_search_trials
    t.allow_relaxed = record.allow_relaxed
    t.line_legacy = record.line_legacy
    t.tighten = record.tighten
    t.tighten_iterations = record.tighten_iterations
    t.guard_iteration = record.guard_iteration
    t.sensitivity_central = record.sensitivity_central
    t.moves = <SsSessionMoves><int>record.moves
    t.tighten_minimum = record.tighten_minimum
    return t


cdef SsSessionMeasures _to_measures(record) except *:
    cdef SsSessionMeasures t
    ZERO(t)
    t.iteration = record.iteration
    t.stepped = record.stepped
    t.load_norm = record.load_norm
    t.initial_residual_norm = record.initial_residual_norm
    t.residual_norm = record.residual_norm
    t.direction_norm = record.direction_norm
    t.state_norm = record.state_norm
    t.alpha = record.alpha
    t.control_increment = record.control_increment
    return t


cdef SsSessionAttempt _to_attempt(record) except *:
    cdef SsSessionAttempt t
    ZERO(t)
    t.guess = <SsSessionGuess><int>record.guess
    t.retry = record.retry
    t.target = record.target
    t.factor = record.factor
    t.control = record.control
    t.work = record.work
    t.requested_step = record.requested_step
    t.actual_step = record.actual_step
    return t


cdef SsSessionPoint _to_point(record) except *:
    cdef SsSessionPoint t
    ZERO(t)
    t.factor = record.factor
    t.control = record.control
    t.work = record.work
    t.scaled_slope = record.scaled_slope
    return t


cdef SsSessionNote _to_note(record) except *:
    cdef SsSessionNote t
    ZERO(t)
    t.has_sensitivity = record.has_sensitivity
    t.has_prediction = record.has_prediction
    t.has_step = record.has_step
    t.sensitivity_epsilon = record.sensitivity_epsilon
    t.sensitivity_numerator = record.sensitivity_numerator
    t.sensitivity_denominator = record.sensitivity_denominator
    t.beta = record.beta
    t.correction_norm = record.correction_norm
    t.increment_norm = record.increment_norm
    t.predictor_error = record.predictor_error
    t.step_scale = record.step_scale
    t.next_step = record.next_step
    t.elasticity = record.elasticity
    t.iteration_budget = record.iteration_budget
    return t


cdef SsSessionIteration _to_iteration(record) except *:
    cdef SsSessionIteration t
    ZERO(t)
    t.completed = record.completed
    t.residual_norm = record.residual_norm
    t.control = record.control
    t.regularization = record.regularization
    t.alpha = record.alpha
    t.next_residual_norm = record.next_residual_norm
    t.next_control = record.next_control
    t.next_regularization = record.next_regularization
    t.control_increment = record.control_increment
    t.work = record.work
    t.relative_correction = record.relative_correction
    return t


cdef SsSessionNewtonResult _to_newton_result(record) except *:
    cdef SsSessionNewtonResult t
    ZERO(t)
    t.outcome = <SsSessionOutcome><int>record.outcome
    t.control = record.control
    t.residual_norm = record.residual_norm
    t.relative_correction = record.relative_correction
    t.regularization = record.regularization
    return t


cdef SsSessionKrylovResult _to_krylov_result(record) except *:
    cdef SsSessionKrylovResult t
    ZERO(t)
    t.reason = <KSPConvergedReason><int>record.reason
    t.iterations = record.iterations
    t.reported_norm = record.reported_norm
    t.initial_norm = record.initial_norm
    t.original_system = getattr(record, "original_system", 0)
    return t


cdef Mat _matrix(PetscMat matrix):
    if matrix == NULL:
        return None
    cdef Mat result = Mat()
    PetscObjectReference(<void *>matrix)
    result.mat = matrix
    return result


cdef Vec _vector(PetscVec vector):
    cdef Vec result = Vec()
    PetscObjectReference(<void *>vector)
    result.vec = vector
    return result


# --------------------------------------------------------------------------
# Rules; they need no session

cdef _rule(int status, str name):
    if status:
        raise SessionError(status, "SESSION_ARGUMENT", f"invalid arguments of {name}")


def rule_stopping(policy, measures):
    """Verdict of the stopping test and of the progress guard."""
    cdef SsSessionNewtonPolicy p = _to_newton_policy(policy)
    cdef SsSessionMeasures m = _to_measures(measures)
    cdef SsSessionVerdict verdict
    _rule(<int>ss_session_rule_stopping(&p, &m, &verdict), "rule_stopping")
    return <int>verdict


def rule_line_search(policy, measures):
    """Merit test of the line search: ``(line, floor, keep_last)``."""
    cdef SsSessionNewtonPolicy p = _to_newton_policy(policy)
    cdef SsSessionMeasures m = _to_measures(measures)
    cdef SsSessionLineSearch line
    cdef PetscReal floor = 0.0
    cdef int keep = 0
    _rule(<int>ss_session_rule_line_search(&p, &m, &line, &floor, &keep), "rule_line_search")
    return <int>line, floor, bool(keep)


def rule_regularization(policy, double r, double alpha):
    """Blend of the next operator."""
    cdef SsSessionNewtonPolicy p = _to_newton_policy(policy)
    cdef PetscReal value = 0.0
    _rule(<int>ss_session_rule_regularization(&p, r, alpha, &value), "rule_regularization")
    return value


def rule_linear_tolerance(policy, double rtol, int iterations, double alpha):
    """Relative tolerance of the next solve of the same system."""
    cdef SsSessionNewtonPolicy p = _to_newton_policy(policy)
    cdef PetscReal value = 0.0
    _rule(<int>ss_session_rule_linear_tolerance(&p, rtol, iterations, alpha, &value), "rule_linear_tolerance")
    return value


# --------------------------------------------------------------------------
# Session

cdef class Session:
    """One open session.  Every method is collective unless it says otherwise."""

    cdef SsSession *s
    cdef Vec _keeper
    cdef object __weakref__

    def __cinit__(self, *args, **kwargs):
        self.s = NULL

    def __init__(self, comm, problem, resolved_run, result, *, run_directory=None, journal=None,
                 petsc_options=None, bint defer_seepage=False, bint handle_signals=True):
        global _active, _old_interrupt, _old_terminate
        cdef SsSessionError error
        cdef SsSessionOptions options
        cdef MPI_Comm communicator = (<cMPI.Comm?>comm).ob_mpi
        cdef bytes b_problem = os.fsencode(problem), b_run = os.fsencode(resolved_run)
        cdef bytes b_result = os.fsencode(result)
        cdef bytes b_directory = os.fsencode(run_directory or ""), b_journal = os.fsencode(journal or "")
        cdef bytes b_options = (petsc_options or "").encode()
        cdef const char *c_problem = b_problem
        cdef const char *c_run = b_run
        cdef const char *c_result = b_result
        cdef const char *c_directory = b_directory
        cdef const char *c_journal = b_journal
        cdef const char *c_options = b_options
        cdef int status
        if self.s != NULL:
            raise SessionError(7, "SESSION_OPEN", "the session is open")
        ZERO(error)
        ZERO(options)
        options.run_directory = c_directory if run_directory is not None else NULL
        options.journal_path = c_journal if journal is not None else NULL
        options.petsc_options = c_options if petsc_options else NULL
        options.defer_seepage = defer_seepage
        with nogil:
            status = <int>ss_session_open(communicator, c_problem, c_run, c_result, &options, &self.s, &error)
        if status:
            _raise(&error)
        _active = self.s
        if handle_signals:
            _old_interrupt = signal(SIGINT, _request_stop)
            _old_terminate = signal(SIGTERM, _request_stop)

    cdef int _check(self, SsSessionStatus status) except -1:
        cdef SsSessionError error
        if <int>status == 0:
            return 0
        self._opened()
        ZERO(error)
        ss_session_error(self.s, &error)
        _raise(&error)

    cdef int _opened(self) except -1:
        if self.s == NULL:
            raise SessionError(7, "SESSION_CLOSED", "the session is closed")
        return 0

    @property
    def is_open(self):
        """Whether the session is open; local."""
        return self.s != NULL

    def close(self):
        """Roll back an open attempt and release the session.  A second call does nothing."""
        global _active, _old_interrupt, _old_terminate
        cdef int status
        if self.s == NULL:
            return
        # petsc4py keeps destroyed objects until a collective cleanup.  Those of the
        # session's communicator must go before it.
        gc.collect()
        if self._keeper is not None:
            PETSc.garbage_cleanup(self._keeper.getComm())
            self._keeper = None
        PETSc.garbage_cleanup()
        _active = NULL
        if _old_interrupt != SIG_ERR:
            signal(SIGINT, _old_interrupt)
            signal(SIGTERM, _old_terminate)
            _old_interrupt = _old_terminate = SIG_ERR
        with nogil:
            status = <int>ss_session_close(&self.s)
        self.s = NULL
        if status:
            raise SessionError(status, "SESSION_CLOSE", "the session did not close")

    def garbage_cleanup(self):
        """Free the PETSc objects that Python has dropped."""
        self._opened()
        if self._keeper is not None:
            PETSc.garbage_cleanup(self._keeper.getComm())

    # -- fields

    def create_state(self, int field=0):
        """New zero vector of a field."""
        cdef Vec state = Vec()
        self._opened()
        self._check(ss_session_create_state(self.s, <SsSessionField>field, &state.vec))
        if self._keeper is None:
            self._keeper = _vector(state.vec)
        return state

    def reference_load(self):
        """Load vector ``f``; read only."""
        cdef PetscVec load = NULL
        self._opened()
        self._check(ss_session_reference_load(self.s, &load))
        return _vector(load)

    def layout(self, int field=0):
        """Meaning of the entries of the vectors of one field on this rank."""
        cdef SsSessionLayout t
        self._opened()
        ZERO(t)
        self._check(ss_session_layout(self.s, <SsSessionField>field, &t))
        n = t.local_size
        empty = n == 0
        return Record(
            local_size=n, global_size=t.global_size, first=t.first, dimension=t.dimension,
            components=t.components,
            node_ids=np.empty(0, np.uint64) if empty else np.array(<uint64_t[:n]>t.node_ids),
            component=np.empty(0, np.int32) if empty else np.array(<int32_t[:n]>t.component),
            coordinates=np.empty((0, t.dimension)) if empty
            else np.array(<double[:n, :t.dimension]>t.coordinates),
        )

    def point_fields(self, Vec state, double reduction):
        """Stress, strain, yield value and branch at the quadrature points of this rank."""
        cdef SsSessionPointFields t
        self._opened()
        ZERO(t)
        self._check(ss_session_point_fields(self.s, state.vec, reduction, &t))
        n, p, d = t.cells, t.points, t.dimension
        a, b = t.stress_components, t.strain_components
        if n == 0:
            return Record(cells=0, points=p, dimension=d, cell_ids=np.empty(0, np.uint64),
                          coordinates=np.empty((0, p, d)), stress=np.empty((0, p, a)),
                          strain=np.empty((0, p, b)), yield_value=np.empty((0, p)),
                          branch=np.empty((0, p), np.uint32))
        return Record(
            cells=n, points=p, dimension=d, cell_ids=np.array(<uint64_t[:n]>t.cell_ids),
            coordinates=np.array(<double[:n, :p, :d]>t.coordinates),
            stress=np.array(<double[:n, :p, :a]>t.stress),
            strain=np.array(<double[:n, :p, :b]>t.strain),
            yield_value=np.array(<double[:n, :p]>t.yield_),
            branch=np.array(<uint32_t[:n, :p]>t.branch),
        )

    # -- stop

    def request_stop(self):
        """Ask the session to stop; local."""
        self._opened()
        ss_session_request_stop(self.s)

    def stop_requested(self):
        """Whether any rank asked for a stop."""
        cdef int requested = 0
        self._opened()
        self._check(ss_session_stop_requested(self.s, &requested))
        return bool(requested)

    # -- seepage

    def seepage_solve(self, Vec pressure, Vec guess=None):
        """Solve the seepage as the engine does."""
        cdef SsSessionSolve t
        cdef PetscVec g = guess.vec if guess is not None else NULL
        cdef SsSessionStatus status
        self._opened()
        ZERO(t)
        with nogil:
            status = ss_session_seepage_solve(self.s, g, pressure.vec, &t)
        self._check(status)
        return _from_solve(&t)

    def seepage_begin(self, int start, Vec state, Vec guess=None):
        """Open the Newton solve of one start; None when the sequence has ended."""
        cdef SsSessionNewtonPolicy t
        cdef PetscVec g = guess.vec if guess is not None else NULL
        cdef int opened = 0
        self._opened()
        ZERO(t)
        self._check(ss_session_seepage_begin(self.s, start, g, state.vec, &t, &opened))
        return _from_newton_policy(&t) if opened else None

    def seepage_accept(self, Vec pressure):
        """Fix the pressure and build the mechanics."""
        cdef SsSessionStatus status
        self._opened()
        with nogil:
            status = ss_session_seepage_accept(self.s, pressure.vec)
        self._check(status)

    # -- run and attempts

    def run_begin(self, Vec guess):
        """Solve the elastic problem, start the record; returns the settings."""
        cdef SsSessionRunInfo t
        cdef SsSessionStatus status
        self._opened()
        ZERO(t)
        with nogil:
            status = ss_session_run_begin(self.s, guess.vec, &t)
        self._check(status)
        return _from_run_info(&t)

    def attempt_begin(self, attempt=None):
        """Open an attempt; without a run there is no description."""
        cdef SsSessionAttempt t
        self._opened()
        if attempt is None:
            self._check(ss_session_attempt_begin(self.s, NULL))
        else:
            t = _to_attempt(attempt)
            self._check(ss_session_attempt_begin(self.s, &t))

    def attempt_commit(self, Vec state, point):
        """Accept the open attempt."""
        cdef SsSessionPoint t = _to_point(point)
        self._opened()
        self._check(ss_session_attempt_commit(self.s, state.vec, &t))

    def attempt_note(self, note):
        """Add numbers of the driver to the last attempt."""
        cdef SsSessionNote t = _to_note(note)
        self._opened()
        self._check(ss_session_attempt_note(self.s, &t))

    def attempt_rollback(self):
        """Discard the open attempt."""
        self._opened()
        self._check(ss_session_attempt_rollback(self.s))

    def solve_fixed(self, int role, double factor, Vec guess, Vec solution):
        """Newton solve of the engine at a given factor."""
        cdef SsSessionSolve t
        cdef SsSessionStatus status
        self._opened()
        ZERO(t)
        with nogil:
            status = ss_session_solve_fixed(self.s, <SsSessionRole>role, factor, guess.vec, solution.vec, &t)
        self._check(status)
        return _from_solve(&t)

    def solve_work(self, double work, double factor_guess, Vec guess, Vec solution):
        """Newton solve of the engine at a given work."""
        cdef SsSessionSolve t
        cdef PetscReal factor = 0.0
        cdef SsSessionStatus status
        self._opened()
        ZERO(t)
        with nogil:
            status = ss_session_solve_work(self.s, work, factor_guess, guess.vec, solution.vec, &factor, &t)
        self._check(status)
        result = _from_solve(&t)
        result.factor = factor
        return result

    def potential(self, double factor, Vec state):
        """Total potential of a displacement."""
        cdef PetscReal value = 0.0
        self._opened()
        self._check(ss_session_potential(self.s, factor, state.vec, &value))
        return value

    def displacement_maximum(self, Vec state):
        """Largest length of the displacement at a node."""
        cdef PetscReal value = 0.0
        self._opened()
        self._check(ss_session_displacement_maximum(self.s, state.vec, &value))
        return value

    # -- Newton

    def newton_begin(self, int control, int role, double target):
        """Start a Newton solve; returns the engine's settings for it."""
        cdef SsSessionNewtonKind k
        cdef SsSessionNewtonPolicy t
        self._opened()
        ZERO(k)
        ZERO(t)
        k.control, k.role, k.target = <SsSessionControl>control, <SsSessionRole>role, target
        self._check(ss_session_newton_begin(self.s, &k, &t))
        return _from_newton_policy(&t)

    def evaluate(self, Vec state, double reduction, double load, bint with_tangent, Vec residual, bint test=True):
        """Residual; False when ``test`` finds the state not finite."""
        cdef int admissible = 1
        cdef SsSessionStatus status
        cdef int *p = &admissible if test else NULL
        self._opened()
        with nogil:
            status = ss_session_evaluate(self.s, state.vec, reduction, load, with_tangent, residual.vec, p)
        self._check(status)
        return bool(admissible)

    def tangent(self, Vec state, double reduction, double load, double r):
        """Operator and matrix of the preconditioner of a Newton step."""
        cdef PetscMat a = NULL
        cdef PetscMat p = NULL
        cdef SsSessionStatus status
        self._opened()
        with nogil:
            status = ss_session_tangent(self.s, state.vec, reduction, load, r, &a, &p)
        self._check(status)
        return _matrix(a), _matrix(p)

    def scale_to_work(self, double work, Vec state):
        """Scale a displacement to a work."""
        self._opened()
        self._check(ss_session_scale_to_work(self.s, work, state.vec))

    def control_derivative(self, Vec state, double control, Vec residual, Vec derivative):
        """Right-hand side of the control direction; returns the perturbation."""
        cdef PetscReal epsilon = 0.0
        self._opened()
        self._check(ss_session_control_derivative(self.s, state.vec, control, residual.vec, derivative.vec, &epsilon))
        return epsilon

    def combine_direction(self, Vec control, Vec residual, Vec direction):
        """Combine the two directions so that the step keeps the work."""
        cdef SsSessionCombination t
        self._opened()
        ZERO(t)
        self._check(ss_session_combine_direction(self.s, control.vec, residual.vec, direction.vec, &t))
        return _from_combination(&t)

    def apply_update(self, Vec state, Vec direction, double work, double alpha, Vec trial):
        """Step at a given work; returns the work of ``trial``."""
        cdef PetscReal after = 0.0
        self._opened()
        self._check(ss_session_apply_update(self.s, state.vec, direction.vec, work, alpha, trial.vec, &after))
        return after

    def newton_offer(self, double alpha, directions):
        """Offer the directions of an accepted step to the deflation space."""
        cdef PetscVec pointers[2]
        cdef int count = len(directions)
        cdef Vec item
        self._opened()
        if not 1 <= count <= 2:
            raise ValueError("one or two directions")
        for i in range(count):
            item = directions[i]
            pointers[i] = item.vec
        self._check(ss_session_newton_offer(self.s, alpha, count, pointers))

    def newton_iteration(self, row, trials=()):
        """Record an iteration."""
        cdef SsSessionIteration t = _to_iteration(row)
        cdef SsSessionTrial items[64]
        cdef int count = len(trials)
        self._opened()
        if count > 64:
            raise ValueError("at most 64 trials of a line search can be recorded")
        for i, trial in enumerate(trials):
            items[i].alpha = trial.alpha
            items[i].directional = trial.directional
            items[i].residual_norm = trial.residual_norm
            items[i].admissible = trial.admissible
            items[i].accepted = trial.accepted
        t.trial_count = count
        t.trials = items if count else NULL
        self._check(ss_session_newton_iteration(self.s, &t))

    def newton_end(self, result, Vec state=None):
        """End a Newton solve, also a failed one."""
        cdef SsSessionNewtonResult t = _to_newton_result(result)
        self._opened()
        self._check(ss_session_newton_end(self.s, &t, state.vec if state is not None else NULL))

    # -- linear solver

    def linear_setup(self, double smallest_rtol=0.0):
        """Set up the engine's linear solver for the last operator."""
        cdef SsSessionLinearSetup t
        cdef SsSessionStatus status
        self._opened()
        ZERO(t)
        with nogil:
            status = ss_session_linear_setup(self.s, smallest_rtol, &t)
        self._check(status)
        return Record(rtol=t.rtol, atol=t.atol, maximum_iterations=t.maximum_iterations, restart=t.restart,
                      reused=bool(t.reused), deflation_columns=t.deflation_columns,
                      method=t.method.decode(), preconditioner=t.preconditioner.decode())

    def linear_solve(self, int system, Vec b, Vec x, double rtol=0.0):
        """Solve ``A x = b`` with the engine's linear solver."""
        cdef SsSessionLinearSolve t
        cdef SsSessionStatus status
        self._opened()
        ZERO(t)
        with nogil:
            status = ss_session_linear_solve(self.s, <SsSessionSystem>system, b.vec, x.vec, rtol, &t)
        self._check(status)
        return _from_linear_solve(&t)

    def linear_promote(self, int system, Vec x):
        """Offer a solution to the deflation space; True when a new setup is needed."""
        cdef int changed = 0
        self._opened()
        self._check(ss_session_linear_promote(self.s, <SsSessionSystem>system, x.vec, &changed))
        return bool(changed)

    def krylov_prepare(self, int system, Vec b, Vec x, double rtol=0.0):
        """Start a linear solve whose Krylov method the program runs."""
        cdef SsSessionKrylov t
        self._opened()
        ZERO(t)
        self._check(ss_session_krylov_prepare(self.s, <SsSessionSystem>system, b.vec, x.vec, rtol, &t))
        return Record(rhs=_vector(t.rhs), solution=_vector(t.solution), norm=<int>t.norm, rtol=t.rtol,
                      atol=t.atol, dtol=t.dtol, maximum_iterations=t.maximum_iterations,
                      minimum_iterations=t.minimum_iterations, scale=t.scale)

    def krylov_system(self):
        """Operator and preconditioner of the engine's Krylov method."""
        cdef PetscMat a = NULL
        cdef PC m = PC()
        cdef PetscPC pc = NULL
        self._opened()
        self._check(ss_session_krylov_system(self.s, &a, &pc))
        PetscObjectReference(<void *>pc)
        m.pc = pc
        return _matrix(a), m

    def krylov_ksp(self):
        """The engine's KSP."""
        cdef KSP result = KSP()
        cdef PetscKSP ksp = NULL
        self._opened()
        self._check(ss_session_krylov_ksp(self.s, &ksp))
        PetscObjectReference(<void *>ksp)
        result.ksp = ksp
        return result

    def krylov_finish(self, result=None):
        """End the linear solve.  ``result`` is None after the engine's KSP."""
        cdef SsSessionKrylovResult r
        cdef SsSessionLinearSolve t
        cdef const SsSessionKrylovResult *p = NULL
        self._opened()
        ZERO(t)
        if result is not None:
            r = _to_krylov_result(result)
            p = &r
        self._check(ss_session_krylov_finish(self.s, p, &t))
        return _from_linear_solve(&t)

    def pc_apply(self, Vec r, Vec z):
        """``z = M r`` with the engine's preconditioner, without deflation."""
        cdef SsSessionStatus status
        self._opened()
        with nogil:
            status = ss_session_pc_apply(self.s, r.vec, z.vec)
        self._check(status)

    def pc_configure(self, PC pc, bint projected):
        """Make a PC of the program apply ``M`` or ``P_R M``."""
        self._opened()
        self._check(ss_session_pc_configure(self.s, pc.pc, projected))

    def deflation_initial_guess(self, Vec b, Vec x):
        """``x = Q b``."""
        self._opened()
        self._check(ss_session_deflation_initial_guess(self.s, b.vec, x.vec))

    def deflation_project(self, int side, Vec v, Vec out):
        """Apply a projector of the deflation space."""
        self._opened()
        self._check(ss_session_deflation_project(self.s, <SsSessionSide>side, v.vec, out.vec))

    def deflation_correction(self, Vec b, Vec y, Vec x):
        """``x = Q b + P_R y``."""
        self._opened()
        self._check(ss_session_deflation_correction(self.s, b.vec, y.vec, x.vec))

    def deflation_info(self):
        """Description of the deflation space; local."""
        cdef SsSessionDeflation t
        self._opened()
        ZERO(t)
        self._check(ss_session_deflation_info(self.s, &t))
        return _from_deflation(&t)

    # -- end

    def set_pieces(self, str text):
        """JSON object that describes the replaced parts."""
        cdef bytes b = text.encode()
        self._opened()
        self._check(ss_session_set_pieces(self.s, b))

    def finish(self, int reason, bint success, double next_step=float("nan"), text=None):
        """End the run and publish it."""
        cdef SsSessionFinish end
        cdef SsSessionSummary t
        cdef bytes b = (text or "").encode()
        cdef const char *words = b
        cdef SsSessionStatus status
        self._opened()
        ZERO(end)
        ZERO(t)
        end.reason, end.success, end.next_step = <SsSessionReason>reason, success, next_step
        end.text = words if text else NULL
        with nogil:
            status = ss_session_finish(self.s, &end, &t)
        self._check(status)
        return Record(published=bool(t.published), accepted_states=t.accepted_states, factor=t.factor,
                      result_id=t.result_id.decode())
