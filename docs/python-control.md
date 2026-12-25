# Python Control of the Engine

`petsc_ssr.control` drives the C engine from a Python script. A script can solve a case
with one call, or replace one part of the solution at a time: a continuation step, a line
search, a Krylov method. Everything that is not replaced works as in `petsc-ssr run`.

| Level | Python runs | Pieces that can be replaced |
| --- | --- | --- |
| 0 | the continuation, with the rules of the engine | none |
| 1 | the continuation | `predictor`, `step_control`, `stopping`, `monitor`, `newton` |
| 2 | also the Newton iterations | `convergence`, `line_search`, `regularization`, `linear` |
| 3 | also the linear solves | `krylov`, `preconditioner`, `deflation` |

A script never has to choose a level. The first replaced piece moves the loops around it
into Python; the others stay in C. The session has no single call for a whole run, so
even a script without a piece runs the continuation in Python, with the same result.

The interface of the engine underneath has version 0 and can still change. This package
refuses another version than the one it was written for.

## Build

```bash
export PKG_CONFIG_PATH=/path/to/petsc/lib/pkgconfig
make engine-python
```

This builds the engine as `make engine` does, with its session library, and three Python
packages beside it: mpi4py, petsc4py for the PETSc of the engine, and the binding. They
go to `.build/engine/install/<preset>-python`, not into the environment. The first build
takes about five minutes, most of it for petsc4py. petsc4py is built from the PETSc source
tree that PETSc was configured in; `PETSC4PY_SOURCE` names another
`src/binding/petsc4py`.

## Run

```bash
petsc-ssr control --layout 4x2 script.py [arguments]
```

starts the script on 4 MPI ranks with 2 OpenMP threads each and binds them to cores, like
`petsc-ssr run`. `--binding none` leaves the placement to the system. A script that is
started without the command runs on one rank.

The scripts of this page are in `examples/python-control/`.

## Level 0: one call

```python
from petsc_ssr import control

run = control.solve_case("2d-homogeneous-ssr", output="out/level0")
if control.is_root():
    print(run.factor)
```

The case is the name of a benchmark case or the path of a `case.toml`. `settings` changes
engine settings by path, for example `settings={"linear.relative_tolerance": 1e-3}`. The
output directory gets the same artifacts as with `petsc-ssr run`; the files of the engine
are in its subdirectory `engine`.

## Level 1: continuation

```python
class SteadySteps(control.StepControl):
    def accepted(self, path, attempt):
        return 1.5 * path.step if attempt.iterations <= 6 else path.step

run = control.solve_case("2d-homogeneous-ssr", output="out/level1", step_control=SteadySteps())
```

| Keyword | Base class | Methods |
| --- | --- | --- |
| `predictor` | `Predictor` | `predict(path, attempt)` fills `attempt.guess`, returns the guess of the factor |
| `step_control` | `StepControl` | `accepted(path, attempt)` and `rejected(path, attempt)` return the next step |
| `stopping` | `Stopping` | `converged`, `accepted` and `rejected` return None, a text, or a `Finish` |
| `monitor` | a function | `monitor(path, attempt)` after each accepted state |
| `newton` | `EngineNewton` | `solve_fixed`, `solve_work`, `solve_seepage` |

`EngineSteps`, `EngineStopping` and `Secant` are the rules of the engine; derive from them
to change one case only. A run also ends at the largest work and the largest number of
steps of the case, whatever the stopping rule says.

`path` is the state of the continuation: `path.factor`, `path.work`, `path.step`,
`path.current` and more. `attempt` describes the last solve. The docstrings of `Path` and
`Attempt` list all fields.

A stopping rule is asked at three places. `accepted` follows an accepted state, and `rejected`
an attempt that failed. `converged` comes after a solve and before its state is accepted; an
end there drops the new state, and the run ends at the last accepted one. With it a limit load
can end at its peak:

```python
class Peak(control.EngineStopping):
    def converged(self, path, attempt):
        if attempt.increment < 0.0:
            return control.Finish(control.End.SCALED_SLOPE)
        return super().converged(path, attempt)
```

A few properties of the methods matter for own pieces.

- In limit load and in indirect strength reduction the step is one of the work. In direct
  strength reduction it is one of the factor.
- Indirect strength reduction needs two different states first. It solves them at given
  factors, and the predictor and the step control take part after that.
- A solve at a given work scales the guess to that work.
- The scaled guess, an option of the engine for indirect strength reduction, has no
  Python loop. A run with it raises `NotImplementedError`.

## Level 2: Newton iterations

```python
class Backtracking(control.LineSearch):
    def search(self, iteration):
        alpha = 1.0
        while alpha > 1.0e-3:
            trial = iteration.try_step(alpha)
            if trial.usable and trial.residual_norm < iteration.residual_norm:
                return alpha
            alpha *= 0.5
        return 0.0

run = control.solve_case("2d-homogeneous-ssr", output="out/level2", line_search=Backtracking())
```

| Keyword | Base class | Methods |
| --- | --- | --- |
| `convergence` | `Convergence` | `test(iteration)` returns whether the solve has converged |
| `line_search` | `LineSearch` | `search(iteration)` returns the step length, 0 to reject the direction |
| `regularization` | `Regularization` | `first(policy)` and `following(iteration, alpha)` return the share `r` |
| `linear` | `EngineLinear` | `setup`, `solve`, `tolerance` |

The operator of a step is `(1 - r) K + r K_e` with the tangent `K` and the elastic operator
`K_e`. A rejected direction repeats the step with a larger `r`. The solve fails when `r`
exceeds one.

The convergence test is called twice in an iteration: at its start, and with
`iteration.stepped` after the step. The pieces are also used for the seepage of a coupled
problem and of a problem with seepage only.

`newton=control.Newton()` runs the iterations in Python without another change.

## Level 3: linear solves

```python
run = control.solve_case("2d-homogeneous-ssr", output="out/level3",
                         krylov=control.PetscKSP(lambda ksp: ksp.setType("gcr")))
```

| Keyword | Choices | Method |
| --- | --- | --- |
| `krylov` | `EngineKSP`, `PetscKSP`, `FGMRES`, or an own object | `solve(system)` |
| `preconditioner` | `Preconditioner` | `apply(system, r, z)`: `z = M r` |
| `deflation` | `Deflation`, `NoDeflation` | `start(system, b, x)`, `project(system, v, out)` |

An own Krylov method solves `system.operator x = system.rhs` from the start
`system.solution` with `system.preconditioner` as right preconditioner. It works with
`system.apply(v, out)` and `system.precondition(r, z)`, writes into `system.solution` and
returns a record with `reason`, `iterations`, `reported_norm` and `initial_norm`; see
`level3_linear.py`. With the general projector `system.operator` is a projected matrix, and the
engine forms the solution as `Q b + P_R x`. A method that solves with the matrix `system.tangent`
instead must add `original_system=1` to its record; the engine then takes `x` as it is. The engine then computes the true residual and accepts or refuses the
solution. A refused solution ends the Newton solve as failed, and the continuation
shortens its step.

### Which Krylov methods are valid

The engine tests the residual `b - A x` itself, without a preconditioner. A Krylov method must
therefore stop on the norm of the unpreconditioned residual. `PetscKSP` sets this norm before it
calls `configure`, so another type inherits it. Types such as `gmres`, `lgmres` and `bcgs` then
precondition from the right. PETSc reports an error for a type that does not support the norm.

The preconditioner `M` of the engine is in general not a fixed linear operator: `M(r + s)`
differs from `M r + M s`, because the multigrid cycle contains Krylov iterations. Such a
preconditioner needs a flexible method: `fgmres`, `gcr`, or the `FGMRES` in Python. With `gmres`,
`lgmres` or `bcgs` the norm that the method computes drifts away from the true one, and the engine
can refuse the solution.

| PMG profile of the engine | Smoother | Coarsest level | Fixed |
| --- | --- | --- | --- |
| `pmg-deflated-baseline`, `pmg-deflated-matlab-dfgmres`, `pmg-deflated-p8` | Chebyshev | FGMRES with GAMG | no |
| `block-fgmres-p2` | FGMRES | direct | no |

No profile is fixed as it stands. The first three become so with a direct solve on the coarsest
level, `settings={"pmg.coarse_solver": "preonly_lu"}`. That holds up to
`pmg.coarse_direct_maximum_dofs` unknowns on that level, 50000 in the profiles; above, the engine
returns to FGMRES with GAMG. The deflation is linear and changes nothing here. `cg` needs in
addition a symmetric positive definite preconditioner, which `P_R M` is not in general.

If the engine refuses a solution, rank 0 prints a warning for the first one of the run, with the
reported norm, the true residual norm and the limit. If the run then fails, `run.text` has the
number of refused solves and the same numbers; a failed seepage solve has them in its error.

The seepage is solved with the right-hand side `b / system.scale`. The vectors of `system`
are scaled already. An own method must not take `b` from elsewhere.

`preconditioner` and `deflation` can be replaced together with any `krylov` but
`EngineKSP`. Then the operator is the matrix `A` itself, the start is `Q b`, and the
preconditioner is `P_R M`. The result is a solution with `A`, which `LinearSolver` tells the
engine. With `NoDeflation` the engine still builds its deflation space;
`settings={"deflation.enabled": False}` saves that too.

`iteration.tangent`, `system.operator` and the other PETSc objects belong to the engine.
They are valid until the next setup of the linear solver, and at the latest until the end
of `solve_case`.

## Rules for pieces

A piece runs on all ranks at the same time.

- Numbers that it returns must be the same on all ranks. Otherwise the run ends with
  `DifferentValuesError`. Norms and products of PETSc vectors are the same on all ranks.
- All ranks must make the same collective calls, such as `norm`, `dot` and every method of
  the session.
- An error in a piece on one rank ends the run on all of them: the others raise
  `PeerError`. If the others already wait in a collective call, the failing rank ends the
  whole job after ten seconds.
- Vectors in the arguments belong to the loops. Copy one to keep it. Vectors that a piece
  creates should be destroyed with `destroy()`; the engine also collects them between the
  steps.

A run fails when its step cannot be reduced further, or when too many attempts in a row fail.
`solve_case` then returns with `run.success` false, and rank 0 says so. `petsc-ssr control` ends
with the exit code 5 of the engine, also if the script itself ends well. If states were accepted
before and the engine publishes them (`run.published`), the output directory holds them with
`"partial": true` in `data/run_info.json` and `data/summary.json`; the fields are those of the
last accepted state.

Ctrl-C stops the run at the next Newton or Krylov iteration. `solve_case` then returns with
`run.reason` equal to `End.CANCELLED`, and the script goes on. The engine publishes the
accepted states in `engine/result`; the other artifacts are not written. A stop before
the first solve raises a `SessionError` with the status `Status.CANCELLED`. The command ends with the exit code 130.

## Sessions

`solve_case` opens a session, solves and closes it. A script that wants more keeps it open:

```python
with control.open_case("2d-homogeneous-ssr", output="out/session") as session:
    run = control.solve_case(session)
    fields = session.point_fields(run.state, run.factor)  # stress and strain of this rank
```

A session does one run. A process can open several sessions one after the other, but only
one at a time. The methods of `Session` are the functions of `slope/session.h` in the
engine, whose comments are their reference.

## Results

`data/run_info.json` has a section `session` that names the replaced pieces with a SHA-256
of their source. `engine/result/result.json` has the same section. A run that an own
stopping rule ended has the stop reason `driver_stop` and the text of the rule. A run
without this section is one of the executable.

## Cost

Seconds from start to end of the process, median of three runs, with the ratio to the executable
in parentheses. The small case is `2d-homogeneous-ssr` (131 Newton and 1314 Krylov iterations).
The large one is `3d-homogeneous-ssr-p2` on the mesh `adaptive_family_a_l2` with 145,347
displacement components, stopped after three states (20 Newton and about 285 Krylov iterations).

| Python runs | small, 1x1 | small, 4x2 | large, 1x1 | large, 4x2 |
| --- | --- | --- | --- | --- |
| nothing (executable) | 5.4 | 2.5 | 106.6 | 25.7 |
| the continuation | 6.0 (1.11) | 2.9 (1.17) | 107.5 (1.01) | 25.2 (0.98) |
| also the Newton iterations | 6.3 (1.17) | 3.0 (1.21) | 111.8 (1.05) | 26.9 (1.05) |
| also the linear solves, KSP of the engine | 5.6 (1.04) | 3.0 (1.21) | 113.6 (1.06) | 26.9 (1.05) |
| also the linear solves, `FGMRES` in Python | 5.6 (1.04) | 3.1 (1.24) | 113.6 (1.06) | 25.6 (1.00) |

One difference is clear: a driven run of the small case spends about 0.5 s more outside of the
continuation, where Python starts and imports its packages. The times of the continuation itself
do not separate the levels. They differ by up to 7 % on the large case, and two runs of the same
level by up to 31 %. The machine (AMD Threadripper PRO 7975WX, cores 8-15, 2026-12-25) was also in
use by others, with a load of 19 to 49. The conversion of the result is included on neither side.

## Tests

```bash
pytest tests/control
```

The tests need `make engine-python` and are skipped without it. They compare the driven
runs with the executable in the qualification mode of the engine: every dataset of the
result must have the same bits, except the times. That holds for all three levels without
a replaced piece, for limit load, direct and indirect strength reduction, seepage and a
coupled case, at 1x1, 4x1 and 2x4.
