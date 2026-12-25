# C/PETSc Engine Backend

The C engine [Beremi/slope_stability_petsc](https://github.com/Beremi/slope_stability_petsc)
is a git submodule at `extern/slope_stability_petsc`. It builds a standalone
executable, `slope-engine`, that reads and writes files. This page tells how to
get, build, find and use it.

`petsc-ssr run`, `petsc-ssr suite` and the notebooks use this engine unless told
otherwise. The Cython extension `petsc_ssr.native._core` is called the *legacy
backend* here; `--backend legacy` selects it. The default is the constant
`DEFAULT_BACKEND` in `src/petsc_ssr/backends.py`.

> **The pinned engine commit is provisional.** `99a7371` belongs to an
> unpublished history and cannot be fetched from GitHub. The pin must move to a
> commit of the engine's public `main` before this branch is published. Nothing
> in this repository may depend on that exact commit.

## Requirements

- Python 3.12 or newer. The legacy backend alone accepts 3.10.
- PETSc 3.24 with its `PETSc.pc`, MPI, parallel HDF5, BLAS/LAPACK.
- CMake 3.31 or newer, Ninja, `pkg-config`, a C compiler with OpenMP.

The submodule's `docs/building.md` lists the versions and the PETSc options.

## Get

```bash
git clone --recurse-submodules https://github.com/Beremi/slope_stability_petsc4py.git
# or, in an existing clone
git submodule update --init extern/slope_stability_petsc
```

While the pin is provisional, take the commit from a repository that has it. Give
its location for one command, never in `.gitmodules`:

```bash
git submodule init extern/slope_stability_petsc
git -c protocol.file.allow=always \
    -c submodule.extern/slope_stability_petsc.url=/path/to/engine-repository \
    submodule update extern/slope_stability_petsc
```

`git submodule status` must print the commit without a leading `-`. The minus means
that the submodule's URL is not registered in the git configuration; the files can
still be complete. It appears when both steps are joined as
`git -c submodule.….url=… submodule update --init`, because git then takes the URL of
the command line for the registered one. `git submodule init` repairs it.

## Python environment

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]" ./extern/slope_stability_petsc/python
```

This needs neither PETSc nor MPI. The second package is the engine's own
distribution `slope-stability` (modules `slope_stability` and `slope_protocol`).
Install it from the submodule only, never by name from a package index; for that
reason it is not listed as a dependency. Reinstall it after the submodule moves. It cannot share an
environment with the package on the `main` branch of this repository, which is
also called `slope_stability`.

## Build

```bash
export PKG_CONFIG_PATH=/path/to/petsc/lib/pkgconfig
make engine
```

| Variable | Meaning | Default |
| --- | --- | --- |
| `PKG_CONFIG_PATH` | directory with `PETSc.pc` | required, or the next row |
| `PETSC_DIR`, `PETSC_ARCH` | used when `pkg-config` does not find PETSc | none |
| `LD_LIBRARY_PATH` | directories of libraries PETSc itself needs, if the loader does not find them | none |
| `ENGINE_PRESET` | CMake preset of the engine | `release-hybrid-i32` |
| `ENGINE_JOBS` | parallel compile jobs | number of processors |
| `ENGINE_TESTS` | `ON` also builds the engine's own tests | `OFF` |
| `ENGINE_NATIVE_KERNELS` | `ON` compiles some kernels for this CPU only; results change in the last digits | `OFF` |
| `SLOPE_PYTHON` | Python used with `ENGINE_TESTS=ON` | `.venv/bin/python` |

The build tree is `.build/engine/build/<preset>` and the installed engine
`.build/engine/install/<preset>`; git ignores both. The script stops if the
installed `share/slope-stability/build-manifest.json` does not name the commit
of the submodule.

## Find

`find_engine` looks up the engine prefix in this order:

1. the option `--engine-prefix`, or the argument `prefix`;
2. the variable `PETSC_SSR_ENGINE_PREFIX`;
3. `.build/engine/install/<preset>`.

The executable carries no path to PETSc's libraries, so a launcher needs it.
`make engine` writes the path to `.build/engine/install/<preset>.runtime-library-path`.

`petsc-ssr doctor` shows in its `engine` block which engine it found, its source
revision, whether that is the submodule's commit, and whether the build had
uncommitted changes.

Check the engine without this repository's code:

```bash
PREFIX=$PWD/.build/engine/install/release-hybrid-i32
WORK=$PWD/.local/engine-check
cd extern/slope_stability_petsc
../../.venv/bin/slope-stability compile --case-id CASE-003 --destination $WORK/compiled
../../.venv/bin/slope-stability run --prefix $PREFIX \
    --runtime-library-path "$(cat $PREFIX.runtime-library-path)" \
    --compiled $WORK/compiled --case-id CASE-003 --layout 1x1 \
    --destination $WORK/run
```

## Run a case

```bash
petsc-ssr run benchmarks/cases/2d-homogeneous-ssr/case.toml \
  --layout 4x2 --output .local/homogeneous
```

- Start it **without** `mpiexec`: the engine starts its own MPI job. The layout
  `4x2` means 4 MPI ranks with 2 OpenMP threads each; the default is `1x1`.
  Under `mpiexec` the command stops with exit code 2.
- Before the run it prints where the engine departs from the case file and its
  profiles. `--show-not-carried` also lists settings the engine has no use for.
- The exit code is the engine's own: 0 success, 2 invalid input, 3 missing
  resources, 4 setup failure, 5 numerical failure, 6 cancelled, 70 internal error.
  Two are added: 2 also when this program refuses the case, and 1 when the result
  of a successful run cannot be converted.
- Ctrl-C, `SIGTERM` and `SIGHUP` stop the MPI job; the exit code is then 130, 143
  or 129. After `SIGKILL` the job goes on, since a killed process cannot stop it.
- Two runs at the same time are bound to the same cores and become very slow.
  [HPC](hpc.md#choose-the-backend) shows how to separate them.
- `--linear-rtol`, `--ksp-max-it`, `--omega-max`, `--continuation-step-max`,
  `--profile` and `--output-preset` work as before. `--petsc-opt`,
  `--force-c-baseline`, `--write-coordinate-bc-table` and `--refine-levels` belong
  to the legacy backend and are refused.

`petsc-ssr suite run` takes the same `--backend` and `--engine-prefix`. It runs the
suite's rank counts with one thread, or the layouts given by repeated
`--layout RxT`. PETSc logs requested in `[collect]` are listed as `not_collected`.

In a notebook, set `BACKEND` and `LAYOUT` in the control cell.
`PETSC_SSR_ENGINE_PREFIX` selects an installation. A case's `run.sh` reads the
variables `BACKEND`, `MPI_RANKS` and `OMP_THREADS`.

### Results

The output directory has the files that reports and notebooks already read:
`data/petsc_run.npz`, `data/run_info.json`, `data/summary.json`,
`data/continuation_curve.csv` and `exports/final_solution.vtu`. The engine's own
files are in `engine/`. A new run in the same directory replaces both.

A run that is cancelled or fails leaves no artifacts, with one exception. If the
continuation can go no further after some accepted states and the engine publishes
them, the artifacts hold these states and the fields of the last one. Then
`"partial": true` stands in `data/run_info.json` and `data/summary.json`, the
command says so, and its exit code stays 5. Notebooks do not reuse such a run.

- **Node order.** Fields are in the node order of the case mesh. Vertices are found
  by their coordinates, which both programs read from the same mesh file. Every
  other node is found by its position in its cell, for which the engine publishes
  the stable node ids it stores (`slope_stability.results.field_nodes`). A node
  without a partner is an error.
- **Times** come from the engine's result, in seconds on the slowest rank. The total
  covers the solver from its start until it begins to write the result; reading the
  problem and writing the result are not in it. The time of a step is the sum of its
  attempts, including rejected ones.
- **Missing quantities.** The engine does not report the time of assembly, line
  search, and the parts of a linear solve. They are `null` or absent, never zero;
  `missing` in `data/resolved_run_manifest.json` lists them. The timing plot shows
  this time under "other". A residual or correction that the engine did not obtain
  is missing in the same way.
- **Pure seepage.** The engine makes up to three starts, and the last one gives the
  solution. The iteration counts in `summary.json` cover all starts;
  `newton_iterations_per_start` splits them. The convergence history is that of the
  last start.
- **Curved meshes.** Fields of a P2 or P4 case on a mesh with quadratic cells have the
  nodes of the curved cells. The P4 `.vtu` still draws straight cells.
- **Provenance.** The same manifest records the backend, the engine's source
  revision, the catalog case, the layout, and the path of the differences file.

### From Python

```python
from petsc_ssr.engine import find_engine, prepare_run, translate_case

case = translate_case("benchmarks/cases/2d-homogeneous-ssr/case.toml")
run = prepare_run(case, engine=find_engine(), layout="2x2", directory=".local/homogeneous")
for difference in run.differences:
    print(difference)
outcome = run.start(on_event=print)
print(outcome.exit_code, outcome.status, outcome.result_directory)
```

- `on_event` receives the engine's journal while it runs. The file is
  `run.journal_path`.
- `binding="none"` in `prepare_run` starts the ranks without binding them to cores.
- `PETSC_OPTIONS` and `PETSC_OPTIONS_YAML` must not be set. PETSc's option files
  (`~/.petscrc`) have no effect.
- `petsc_ssr.engine.results.convert_run` writes the artifacts of a finished run.
- Only the main thread can handle signals. Wrap `run.start` in
  `petsc_ssr.backends.exit_on_termination()` if `SIGTERM` must stop the job.
- A warning appears when the installed engine was built from another commit than
  the submodule's, or from modified sources.

## Legacy backend

The Cython extension is optional. Its runtime packages are in the extra `legacy`:

```bash
export PETSC_DIR=/path/to/petsc PETSC_ARCH=arch-name
pip install -e ".[legacy]"
make extension
```

`pip install` builds the extension when it finds PETSc (`PETSC_DIR`,
`.build/src/petsc-3.24.5`, or an installed `petsc4py`) and skips it otherwise.
`PETSC_SSR_BUILD_LEGACY=0` always skips it, `1` requires it. `make extension`
always requires PETSc.

It runs inside the MPI job:

```bash
mpiexec -n 4 petsc-ssr run benchmarks/cases/2d-homogeneous-ssr/case.toml --backend legacy
```

## Changes for existing users

`petsc-ssr run`, `petsc-ssr suite`, `run.sh` and the notebooks used the Cython
extension before. To keep that, add `--backend legacy`, or set `BACKEND=legacy` for
`run.sh` and `BACKEND = "legacy"` in a notebook.

| Before | Now, with the engine |
| --- | --- |
| `mpiexec -n 8 petsc-ssr run case.toml` | `petsc-ssr run case.toml --layout 8x1`; under `mpiexec` or `srun` exit code 2 |
| Python 3.10 | Python 3.12 and the package `slope-stability` from the submodule |
| `pip install .` installed `mpi4py` and `petsc4py` | they are in the extra `legacy` |
| `make` | builds the legacy extension as before; `make engine` builds the engine |
| `data/summary.json` with the complete time split | total, continuation, step and linear-solve time; the rest is `null` |
| `logs/petsc_log.txt`, `options_view.txt`, `options_left.txt` | not written; `targets compare` cannot pass |
| `python -m petsc_ssr.runners.run_case_from_config` | unchanged, always the legacy backend |

**Refused**, with an error that names the setting:

- with both backends, a limit-load case without `[continuation].profile` or
  `[newton].profile`. Before, it silently got `direct-limit-load` and
  `limit-load-regularized`, which can overstate the limit factor. The error names these
  and the new ones, `limit-load-relative-slope` and `limit-load-tight`; other analyses keep
  their defaults;
- the options `--petsc-opt`, `--force-c-baseline`, `--write-coordinate-bc-table`,
  `--refine-levels`, and the variable `PETSC_OPTIONS`;
- the solver profiles `direct-debug` and `gamg-p1-baseline`; all other committed
  profiles are accepted;
- `[petsc].extra` and unknown entries of a PETSc options file;
- `[mesh].element = "P3"` and `[geometry].quadrature_rule`;
- a changed `lambda_ell`, and `step_max` above 256, or above 255 for a limit load;
- `relative_slope_tol` in a case of strength reduction, and values outside of 0 to 1;
- mesh assets with a `boundary_geometry`, prescribed fluxes, nonzero prescribed
  displacements, or tractions other than [`normal-pressure`](neumann-bcs.md);
- suites with `refine_levels` or a launcher other than `mpiexec`.

**Different numbers.** Limit-load factors and the results of the Franz dam, Luzec,
Sloan 2013 and COMSOL seepage cases change, because the legacy backend solves these
wrongly; see [below](#known-differences-between-the-backends). In the other cases
factors differ by up to 0.6 %, and iteration counts and times much
more: the engine has its own solver settings, quadrature and stopping rules. A run
can also end at another state than before. [Engine parity](engine-parity.md) lists
the measured differences. Compare factors at equal work, not the last states.

**Units.** The engine receives internal units only (kPa, kN/m³, m, m/s, degree, 1).
The adapter converts, so nothing changes in case files; the unit names in
`meshes/*/definition.py` now matter. A wrong name gives a wrong conversion.

## Known differences between the backends

`case.differences` lists them for one case.
[tests/engine/case_differences.json](../tests/engine/case_differences.json) is the
reviewed list for all benchmark cases; a test fails when the two disagree.

- **Solver policy.** Where a profile in `configs/` has its maintained value, the
  engine runs with the settings of its own case catalog. A value that you change
  is passed on, or refused if the engine cannot follow it. Iteration counts and
  times are not comparable with legacy runs.
- **Kozinec.** The engine uses the unsaturated weight above the water level of
  `meshes/2d_kozinec/definition.py`. The legacy solver ignores that level, so the
  two backends solve different load cases.
- **Units.** The engine receives kPa, kN/m³, m, m/s, degree and 1 only. The asset
  definitions already use these units, with one exception: the Luzec conductivities
  are in m/day. `conductivity_unit` in `meshes/2d_luzec/definition.py` says so and
  the adapter converts them. The legacy solver ignores conductivities
  altogether; see below.
- **End of a limit load.** The five cases `*-ll` of `benchmarks/cases` end where the
  relative slope of the factor falls to 0.005 (`relative_slope_tol` of the continuation
  profile `limit-load-relative-slope`). The slope is the relative increment of the factor
  over that of the work. This setting exists only in the engine backend. The legacy
  backend refuses the five cases with a message that names the setting; before, it ran
  them and gave the factor of a strength reduction. The suite
  `benchmarks/suites/validation.toml` therefore ends with an error at its last case,
  `2d-kozinec-ll`, when it runs with `--backend legacy`. The profiles `direct-limit-load`
  and `limit-load-regularized*` still have the old settings.
- **CASE-010.** The case file asks for seepage forces and a weight that depends on
  saturation, and the adapter does so. The engine's catalog applies the weight only.
- **Errors of the legacy backend**, found by the comparison in
  [Engine parity](engine-parity.md). They are not corrected here:
  - limit-load cases are solved as direct strength reduction, so its factors are no
    reference for them;
  - the seepage solver ignores the conductivities, which matters where materials
    differ (Franz dam, Luzec);
  - the seepage iteration of `2d-sloan2013-seepage` does not converge;
  - meshes in which a point group and a volume have the same tag get additional
    supports inside that volume (`3d_hetero_seepage_transition`).
- **CASE-015.** The case file `3d-homogeneous-seepage-ssr-concave` of this
  repository uses the mesh asset `3d_hetero_seepage_transition`; the engine's catalog
  defines CASE-015 on `3d_homo_slope`. The two results must not be compared until
  this is settled. `benchmarks/matlab-v1.0.0/v1-3d-homo-seepage-ssr-indirect` has the
  problem of the MATLAB script and of the engine's catalog.
- **Relaxed states.** The indirect Newton iteration of the legacy backend, like the
  MATLAB program, accepts a state at ten times the tolerance when it stalls. The engine
  does so only if the Newton profile has `accept_relaxed = true`; otherwise it halves the
  step. Such a run has the outcome `accepted_relaxed`. The legacy backend ignores the
  setting.
- **Davis approach.** The legacy backend has approach B only. It refuses mechanics cases
  with `davis = "A"` or `"C"`, and meshes with curved cells; before, it solved the
  first ones with B.
- **Missing features.** A case that needs something the C engine does not have
  stops with an error that names the setting and the legacy backend. Examples are
  `[geometry].quadrature_rule`, the solver profiles `direct-debug` and
  `gamg-p1-baseline`, free PETSc options, and P3 elements.
