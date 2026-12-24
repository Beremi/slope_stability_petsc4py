# HPC

## Choose the backend

| | Engine (default) | Legacy |
| --- | --- | --- |
| Start | `petsc-ssr run case.toml --layout RxT` in the allocation | `srun` or `mpiexec` with `--backend legacy` |
| Parallelism | `R` MPI ranks with `T` OpenMP threads each | MPI ranks |
| MPI launcher | Open MPI's `mpiexec`, started by the program; another one with `--mpiexec PATH` | any |
| Python | 3.12, no `mpi4py` or `petsc4py` | 3.10, extra `legacy` |
| PETSc log, `-options_left`, free PETSc options | no | yes |

- Under `srun` or `mpiexec` the engine backend stops with exit code 2: it would
  start an MPI job inside an MPI job.
- One node has been tested. Runs of the engine through this repository on several
  nodes or inside a Slurm allocation have not. The Karolina scripts use the legacy
  backend.
- Suites give the engine one thread per rank. `suite run --layout 8x4` replaces the
  suite's ranks; the option can be repeated.
- The engine binds each rank to its own cores and starts at the first core of the
  machine. Two runs at the same time share those cores and become very slow. Give
  every run its own cores, for example
  `PRTE_MCA_hwloc_default_cpu_list=8-15 petsc-ssr run … --layout 4x2`.
- Stop a run with Ctrl-C or `SIGTERM`; both end the MPI job. After `SIGKILL` of
  `petsc-ssr` the job goes on and must be ended by its own process id.

Build the engine on the machine that runs it; see
[C/PETSc Engine Backend](engine-backend.md).

## Installation and suites

Production and HPC use should keep the Python footprint minimal. Runtime
dependencies are the PETSc/MPI stack plus the package runtime dependencies;
mesh conversion, plotting, notebooks, reports, and HDF5/debug tooling are
optional extras.

Use the minimal install for solver runs, then add extras only on machines that
need them:

```bash
pip install . ./extern/slope_stability_petsc/python
pip install .[legacy]
pip install .[mesh]
pip install .[hdf5]
pip install .[reports]
pip install .[notebooks]
```

Suites are the place for machine policy. Put ranks, repeats, resource labels,
time limits, launchers, environment pins, and collection policy in
`benchmarks/suites/*.toml`, not in case TOMLs. Case TOMLs should remain portable
mathematical descriptions that can be resolved on a login node before an
allocation is used.

Recommended preflight on a login node:

```bash
petsc-ssr doctor
petsc-ssr case validate benchmarks/cases/3d-heterogeneous-ssr-p4/case.toml
petsc-ssr case explain benchmarks/cases/3d-heterogeneous-ssr-p4/case.toml
petsc-ssr suite expand benchmarks/suites/local-32-smoke.toml \
  --output .local/runs/local-32-smoke/manifest.json
```

For production launches of the legacy backend, enable PETSc logging and options-left collection from
the suite, profile, or launcher so reports can detect unused PETSc options and
summarize PETSc events. Resolved manifests should be archived with the run; they
record concrete PMG active ranks, requested-vs-concrete PC variants,
environment, profile selections, the concrete suite resource/launcher selected
for each rank count, and artifact paths. Completed suite runs also write a
per-run `command.json` provenance file so copied run directories remain
self-describing.

The engine has no such output; manifests list the requests as `not_collected`.

The committed HPC-oriented suite scaffold is:

```bash
petsc-ssr suite expand benchmarks/suites/hpc-strong-scaling.toml \
  --output .local/runs/hpc-strong-scaling/manifest.json
```

Do not use case-level machine fields as a shortcut for scheduler metadata. Add
or update a suite instead.
