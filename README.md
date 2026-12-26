# PETSc SSR Engine

`petsc-ssr` solves slope-stability problems with C/PETSc. Python owns compact
case TOMLs, benchmark metadata, launch commands, and notebook/reporting helpers.
The C code owns distributed meshes, assembly, PMG, deflation, Krylov solves,
Newton iterations and continuation.

Two solvers run the same case files:

| `--backend` | Solver | Started as |
| --- | --- | --- |
| `engine` (default) | standalone executable from the submodule `extern/slope_stability_petsc` | `petsc-ssr run case.toml --layout 4x2`, without `mpiexec` |
| `legacy` | Cython extension `petsc_ssr.native._core` of this repository | `mpiexec -n 8 petsc-ssr run case.toml --backend legacy` |

The Python solver `slope_stability` that was on `main` until December 2026 has the tag
`former-main`; see [From the former main branch](docs/engine-backend.md#from-the-former-main-branch).
If you used `petsc_ssr` before the engine became the default, read
[Changes for existing users](docs/engine-backend.md#changes-for-existing-users).
A Python script can also drive the engine and replace single parts of the solution, such
as the step control, the line search or the Krylov method; see
[Python Control of the Engine](docs/python-control.md).
[Engine parity](docs/engine-parity.md) gives the measured differences between
the two solvers.

## Layout

- `src/petsc_ssr/`: importable Python package, CLI, case schema, and helpers.
- `src/petsc_ssr/runtime/`: lightweight run-environment and artifact readers.
- `src/petsc_ssr/engine/`: adapter to the C engine: case translation, launch, results.
- `src/petsc_ssr/control/`: Python loops around the C engine, with replaceable pieces.
- `src/petsc_ssr/native/`: legacy backend: Cython extension and its C runtime.
- `extern/slope_stability_petsc/`: the C engine, a git submodule.
- `meshes/`: canonical mesh assets and mesh definition modules.
- `benchmarks/cases/`: runnable case TOML folders and generated notebooks.
- `benchmarks/matlab-v1.0.0/`: the scripts of MATLAB slope_stability v1.0.0 as cases.
- `benchmarks/suites/`: local/HPC sweep definitions.
- `benchmarks/targets/`: committed performance targets.
- `benchmarks/reports/`: curated historical validation reports.
- `benchmarks/tools/`: notebook and benchmark maintenance helpers.
- `configs/petsc/`: PETSc option profiles.
- `configs/continuation_profiles/`, `configs/newton_profiles/`,
  `configs/seepage_profiles/`, and `configs/solver_profiles/`: named
  algorithm/runtime/PETSc profiles used by case TOMLs.
- `cluster/karolina/`: Slurm submission and collection scripts.
- `tools/`: local validation and memory-sampling helpers.
- `docs/`: architecture, layout, benchmark, mesh, and validation notes.

See [docs/layout.md](docs/layout.md) and
[docs/architecture.md](docs/architecture.md) for more detail.

## Build

The engine backend needs Python 3.12 or newer, PETSc 3.24 with parallel HDF5,
Open MPI, CMake and Ninja. [C/PETSc Engine Backend](docs/engine-backend.md) has the
details.

```bash
git submodule update --init extern/slope_stability_petsc
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]" ./extern/slope_stability_petsc/python
export PKG_CONFIG_PATH=/path/to/petsc/lib/pkgconfig
make engine
.venv/bin/petsc-ssr doctor
```

Plotting, notebooks, mesh readers and Python seepage solvers are extras: `mesh`,
`hdf5`, `reports`, `seepage`, `notebooks`.

The legacy backend is optional; it accepts Python 3.10 and needs `mpi4py` and
`petsc4py`:

```bash
export PETSC_DIR=$PWD/.build/src/petsc-3.24.5 PETSC_ARCH=linux-c-opt
.venv/bin/pip install -e ".[legacy]"
make extension
```

`make` without a target still builds the legacy extension, in place under `src/`.

## Run

One case with 4 MPI ranks of 2 OpenMP threads. The engine starts its own MPI job:

```bash
.venv/bin/petsc-ssr run benchmarks/cases/2d-homogeneous-ssr/case.toml \
  --layout 4x2 --output .local/homogeneous
```

Tiny smoke solve of the legacy extension:

```bash
PETSC_DIR=$PWD/.build/src/petsc-3.24.5 \
PETSC_ARCH=linux-c-opt \
make smoke
```

Local L1 benchmark of the legacy backend, for which the targets were recorded:

```bash
RANKS=32 ./tools/run_local_l1_benchmark.sh
```

Three steps of a large case (a smoke run, not a result):

```bash
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main run \
  benchmarks/cases/3d-heterogeneous-ssr-p4/case.toml \
  --layout 8x2 --output .local/tmp/3d-heterogeneous-ssr-p4 \
  --continuation-step-max 3
```

Inspect a case before solving:

```bash
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main case validate \
  benchmarks/cases/3d-heterogeneous-ssr-p4/case.toml
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main mesh-only \
  benchmarks/cases/3d-heterogeneous-ssr-p4/case.toml
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main case explain \
  benchmarks/cases/3d-heterogeneous-ssr-p4/case.toml
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main asset validate 3d_hetero_slope
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main doctor
```

List registered benchmark cases, suites, and targets:

```bash
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main benchmark list
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main benchmark list --kind suites
```

Resolve a local 32-core suite manifest without launching the sweep:

```bash
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main suite expand \
  benchmarks/suites/local-32-smoke.toml \
  --output .local/runs/local-32-smoke/manifest.json
```

## Benchmarks And Notebooks

Cases live in `benchmarks/cases/<slug>/`. Each case owns:

- `case.toml`
- `README.md`
- `simulation.ipynb`
- `visualisation.ipynb`

Active `case.toml` files use compact sections: `[case]`, `[mesh]`,
`[physics]`, `[continuation]`, `[newton]`, `[linear]`, and optional
`[seepage]`/`[output]`. MPI ranks, node counts, partitioners, refinement sweeps,
and generated output paths belong to launcher flags or `benchmarks/suites/*.toml`,
not case TOMLs. Notebook display settings live in per-case `notebook.toml`
sidecars. Continuation, Newton, seepage runtime, and linear solver policy live
in `configs/continuation_profiles/`, `configs/newton_profiles/`,
`configs/seepage_profiles/`, and `configs/solver_profiles/`; normal runs do
not force the C baseline unless `--force-c-baseline` is passed explicitly for
debugging.

Regenerate notebook shells and per-case READMEs with:

```bash
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main benchmark init \
  3d-new-slope-ssr-p4 --asset 3d_hetero_slope --element P4 --analysis ssr
PYTHONPATH=$PWD/src .venv/bin/python -m petsc_ssr.cli.main benchmark init --check
PYTHONPATH=$PWD/src .venv/bin/python benchmarks/tools/generate_benchmark_readmes.py
PYTHONPATH=$PWD/src .venv/bin/python benchmarks/tools/generate_benchmark_notebooks.py
```

Old benchmark names are mapped to canonical slugs in
[docs/benchmark-migration.md](docs/benchmark-migration.md).

## Karolina

```bash
cd cluster/karolina
NODE_COUNTS="1 2" TIME_LIMIT=00:30:00 ./submit_scaling.sh
```

Use Karolina for these jobs. The scripts run the legacy backend under `srun`.

## Validation

The normal cleanup gate is:

```bash
python -m compileall -q src tools benchmarks/tools
python -m pytest -q
PYTHONPATH=$PWD/src python -m petsc_ssr.cli.main benchmark init --check
bash -n tools/*.sh benchmarks/tools/*.sh cluster/karolina/*.sh cluster/karolina/*.sbatch
PETSC_DIR=$PWD/.build/src/petsc-3.24.5 PETSC_ARCH=linux-c-opt make
PETSC_DIR=$PWD/.build/src/petsc-3.24.5 PETSC_ARCH=linux-c-opt make smoke
```

`pytest` needs neither solver. Tests that need one skip and name what is missing;
[Engine parity](docs/engine-parity.md#run-the-comparison) tells how to run them.

Performance targets for the legacy L1 baseline are stored in
`benchmarks/targets/`.
