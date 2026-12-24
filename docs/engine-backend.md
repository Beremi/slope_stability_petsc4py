# C/PETSc Engine Backend

The C engine [Beremi/slope_stability_petsc](https://github.com/Beremi/slope_stability_petsc)
is a git submodule at `extern/slope_stability_petsc`. It builds a standalone
executable, `slope-engine`, that reads and writes files. This page tells how to
get, build and find it.

**Status.** `petsc-ssr run` still uses the Cython extension
`petsc_ssr.native._core`, called the *legacy backend* here. The Python package
`petsc_ssr.engine` sends a case of this repository to the C engine; see
[Run a case](#run-a-case). It has no command-line option yet.

> **The pinned engine commit is provisional.** `07bdcf8` belongs to an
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

While the pin is provisional, both commands need the URL of a repository that
has the commit. Give it for one command, never in `.gitmodules`:

```bash
git -c protocol.file.allow=always \
    -c submodule.extern/slope_stability_petsc.url=/path/to/engine-repository \
    submodule update --init extern/slope_stability_petsc
```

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
| `SLOPE_PYTHON` | Python used with `ENGINE_TESTS=ON` | `.venv/bin/python` |

The build tree is `.build/engine/build/<preset>` and the installed engine
`.build/engine/install/<preset>`; git ignores both. The script stops if the
installed `share/slope-stability/build-manifest.json` does not name the commit
of the submodule.

## Find

`find_engine` looks up the engine prefix in this order:

1. the argument `prefix`, meant for a later option `--engine-prefix`;
2. the variable `PETSC_SSR_ENGINE_PREFIX`;
3. `.build/engine/install/<preset>`.

The executable carries no path to PETSc's libraries, so a launcher needs it.
`make engine` writes the path to `.build/engine/install/<preset>.runtime-library-path`.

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

```python
from petsc_ssr.engine import find_engine, prepare_run, translate_case

case = translate_case("benchmarks/cases/2d-homogeneous-ssr/case.toml")
for difference in case.differences:
    print(difference)
run = prepare_run(case, engine=find_engine(), layout="2x2", directory=".local/homogeneous")
outcome = run.start(on_event=print)
print(outcome.exit_code, outcome.status, outcome.result_directory)
```

- Start Python once, without `mpiexec`. The layout `2x2` means 2 MPI ranks with
  2 threads each. Inside an MPI job the call stops with an error.
- `on_event` receives the engine's journal while it runs. The file is
  `run.journal_path`.
- `exit_code` is the engine's own: 0 success, 2 invalid input, 3 missing
  resources, 4 setup failure, 5 numerical failure, 6 cancelled, 70 internal error.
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
  the adapter converts them. The legacy solver uses the numbers as they are, which
  changes fluxes but neither pressure nor factor.
- **CASE-010.** The legacy solver applies seepage forces and a weight that depends
  on saturation, and so does the adapter. The engine's catalog applies the weight only.
- **CASE-015.** The case file `3d-homogeneous-seepage-ssr-concave` of this
  repository uses the mesh asset `3d_hetero_seepage_transition`; the engine's catalog
  defines CASE-015 on `3d_homo_slope`. The two results must not be compared until
  this is settled.
- **Missing features.** A case that needs something the C engine does not have
  stops with an error that names the setting and the legacy backend. Examples are
  `[geometry].quadrature_rule`, the solver profiles `direct-debug` and
  `gamg-p1-baseline`, free PETSc options, and P3 elements.
