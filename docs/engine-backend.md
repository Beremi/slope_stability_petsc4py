# C/PETSc Engine Backend

The C engine [Beremi/slope_stability_petsc](https://github.com/Beremi/slope_stability_petsc)
is a git submodule at `extern/slope_stability_petsc`. It builds a standalone
executable, `slope-engine`, that reads and writes files. This page tells how to
get, build and find it.

**Status.** `petsc-ssr run` still uses the Cython extension
`petsc_ssr.native._core`, called the *legacy backend* here. The code that sends
a case of this repository to the C engine does not exist yet.

> **The pinned engine commit is provisional.** `6fecb4b` belongs to an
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

The engine prefix will be looked up in this order:

1. the option `--engine-prefix`;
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

- **Solver policy.** The C engine backend will use the solver settings of the
  engine's own case catalog, not the solver profiles in `configs/`. Iteration
  counts and times are therefore not comparable with legacy runs.
- **CASE-015.** The case file `3d-homogeneous-seepage-ssr-concave` of this
  repository uses the mesh asset `3d_hetero_seepage_transition`; the engine's catalog
  defines CASE-015 on `3d_homo_slope`. The two results must not be compared until
  this is settled.
- **Missing features.** A case that needs something the C engine does not have
  will stop with an error that names the legacy backend.
