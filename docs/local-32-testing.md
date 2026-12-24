# Local 32-Core Testing

The committed local suites are the reviewable path for workstation-scale
benchmark checks:

- `benchmarks/suites/local-32-smoke.toml`
- `benchmarks/suites/local-32-strong-scaling.toml`

They sweep ranks `1, 2, 4, 8, 16, 32`, pin `OMP_NUM_THREADS = "1"`, and record
resources as suite metadata instead of case metadata. Expanded manifests record
the concrete local resource and launcher command used for each planned rank.

`suite run` and `suite expand` use the C engine unless `--backend legacy` is given.
Build it first with `make engine`. Two things differ between the backends:

- **Layouts.** The engine can use threads. `--layout` replaces the ranks of the
  suite and can be repeated:

  ```bash
  petsc-ssr suite run benchmarks/suites/local-32-smoke.toml \
    --layout 8x4 --layout 4x8 --output .local/runs/local-32-layouts
  ```

- **Targets.** The targets in `benchmarks/targets/local-32` were recorded with the
  legacy backend and need PETSc's `-options_left` output, which the engine does not
  write. `targets compare` reports `options_left_missing` for engine runs, never a
  pass. Use `--backend legacy` for a comparison with these targets.

Do not start two engine runs at the same time without giving them separate cores;
see [HPC](hpc.md#choose-the-backend).

Prepare a resolved manifest without solving:

```bash
petsc-ssr suite expand benchmarks/suites/local-32-smoke.toml \
  --output .local/runs/local-32-smoke/manifest.json
```

Run a dry suite launch:

```bash
petsc-ssr suite run benchmarks/suites/local-32-smoke.toml --dry-run
```

Run the strong-scaling suite when the local machine is available:

```bash
petsc-ssr suite run benchmarks/suites/local-32-strong-scaling.toml \
  --backend legacy --output .local/runs/local-32-strong-scaling
```

Create reports and compare targets:

```bash
petsc-ssr suite report .local/runs/local-32-strong-scaling
petsc-ssr targets compare .local/runs/local-32-strong-scaling benchmarks/targets/local-32
```

Suites collect PETSc log output and options-left status of legacy runs when
requested. Reports
may compute medians, speedup, and efficiency from completed runs. Do not claim a
performance improvement unless the suite was actually run and the measurement
environment is recorded. Completed run directories include `command.json`, which
records the concrete local resource, launcher, environment pins, resolved
profile, and artifact paths for that run.
