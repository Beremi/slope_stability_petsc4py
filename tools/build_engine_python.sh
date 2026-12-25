#!/usr/bin/env bash
# Build the engine with its session library, and what Python needs to drive it:
# mpi4py, petsc4py from the source tree of the engine's PETSc, and the binding.
# Usage and environment: docs/python-control.md
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESET="${ENGINE_PRESET:-release-hybrid-i32}"
PYTHON="${SLOPE_PYTHON:-$ROOT/.venv/bin/python}"
PREFIX="$ROOT/.build/engine/install/$PRESET"
# Everything goes here, nothing into the Python environment.
TARGET="$PREFIX-python"
TOOLS="$ROOT/.build/engine/python-tools"

die() {
  echo "build_engine_python: $*" >&2
  exit 1
}

ENGINE_SESSION=ON "$ROOT/tools/build_engine.sh"

PETSC_LIB="$(cat "$PREFIX.runtime-library-path")"
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:$PETSC_LIB/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --exists slope-session PETSc || die "no slope-session.pc in $PREFIX/lib/pkgconfig"
# The directory and the architecture that PETSc was configured with.
conf="$(pkg-config --variable=includedir PETSc)/petscconf.h"
PETSC_DIR="$(sed -n 's/^#define PETSC_DIR "\(.*\)"$/\1/p' "$conf")"
PETSC_ARCH="$(sed -n 's/^#define PETSC_ARCH "\(.*\)"$/\1/p' "$conf")"
export PETSC_DIR PETSC_ARCH
SOURCE="${PETSC4PY_SOURCE:-$PETSC_DIR/src/binding/petsc4py}"
[[ -f "$SOURCE/pyproject.toml" ]] ||
  die "no petsc4py source in $SOURCE; set PETSC4PY_SOURCE to src/binding/petsc4py of the same PETSc release"

# petsc4py 3.24 does not build with setuptools 81 or later.
numpy="$("$PYTHON" -c 'import numpy; print(numpy.__version__)')"
wanted="$("$PYTHON" -V) numpy $numpy PETSc $PETSC_LIB"
if [[ ! -d "$TARGET/petsc4py" || "$(cat "$TARGET/built-for" 2>/dev/null)" != "$wanted" ]]; then
  rm -rf "$TARGET" "$TOOLS"
  "$PYTHON" -m venv "$TOOLS"
  "$TOOLS/bin/python" -m pip install --quiet 'setuptools<81' wheel 'Cython>=3.0' "numpy==$numpy"
  MPICC="$(command -v mpicc)" "$TOOLS/bin/python" -m pip install --quiet --no-deps \
    --no-build-isolation --no-binary mpi4py --target "$TARGET" 'mpi4py>=4.0,<5'
  # The build writes into its source, so it gets a copy.
  copy="$ROOT/.build/engine/petsc4py"
  rm -rf "$copy"
  cp -r "$SOURCE" "$copy"
  PYTHONPATH="$TARGET" "$TOOLS/bin/python" -m pip install --quiet --no-deps \
    --no-build-isolation --target "$TARGET" "$copy"
  printf '%s\n' "$wanted" > "$TARGET/built-for"
fi

export PYTHONPATH="$TARGET"
work="$ROOT/.build/engine/session"
mkdir -p "$work"
includes="$("$TOOLS/bin/python" -c '
import mpi4py, numpy, petsc4py, sysconfig
paths = [sysconfig.get_path("include"), mpi4py.get_include(), petsc4py.get_include(), numpy.get_include()]
print(" ".join("-I" + path for path in paths))')"
suffix="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
"$TOOLS/bin/python" -m cython -3 --module-name _petsc_ssr_session -I "$TARGET" \
  -o "$work/session.c" "$ROOT/src/petsc_ssr/control/_session.pyx"
# shellcheck disable=SC2046,SC2086 # the lists are meant to split
mpicc -shared -fPIC -O2 -DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION $includes \
  $(pkg-config --cflags slope-session PETSc) "$work/session.c" \
  -o "$TARGET/_petsc_ssr_session$suffix" $(pkg-config --libs slope-session PETSc) \
  -Wl,-rpath,"$PREFIX/lib" -Wl,-rpath,"$PETSC_LIB"

PYTHONPATH="$TARGET:$ROOT/src" "$PYTHON" -c '
import _petsc_ssr_session as session
print("session interface:   ", session.api_version())'
echo "python packages:       $TARGET"
