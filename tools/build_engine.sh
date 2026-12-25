#!/usr/bin/env bash
# Configure, build and install the C/PETSc engine from its submodule.
# Usage and environment: docs/engine-backend.md
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBMODULE="extern/slope_stability_petsc"
SOURCE="$ROOT/$SUBMODULE"
PRESET="${ENGINE_PRESET:-release-hybrid-i32}"
JOBS="${ENGINE_JOBS:-$(nproc)}"
ENGINE_ROOT="$ROOT/.build/engine"

die() {
  echo "build_engine: $*" >&2
  exit 1
}

[[ -f "$SOURCE/CMakePresets.json" ]] ||
  die "$SUBMODULE is empty; run: git submodule update --init $SUBMODULE"
for tool in cmake ninja pkg-config mpicc git; do
  command -v "$tool" >/dev/null || die "'$tool' is not on PATH"
done

# PKG_CONFIG_PATH selects PETSc; PETSC_DIR/PETSC_ARCH is the fallback.
if ! pkg-config --exists PETSc; then
  [[ -n "${PETSC_DIR:-}" ]] ||
    die "PETSc not found; add the lib/pkgconfig directory of a PETSc 3.24 build to PKG_CONFIG_PATH, or export PETSC_DIR and PETSC_ARCH"
  export PKG_CONFIG_PATH="$PETSC_DIR${PETSC_ARCH:+/$PETSC_ARCH}/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
  pkg-config --exists PETSc ||
    die "no PETSc.pc in $PETSC_DIR${PETSC_ARCH:+/$PETSC_ARCH}/lib/pkgconfig; check PETSC_DIR and PETSC_ARCH"
fi
PETSC_LIB="$(pkg-config --variable=libdir PETSc)"
[[ -d "$PETSC_LIB" ]] || die "PETSc library directory '$PETSC_LIB' does not exist"
export LD_LIBRARY_PATH="$PETSC_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export SLOPE_BUILD_ROOT="$ENGINE_ROOT/build"
export SLOPE_INSTALL_ROOT="$ENGINE_ROOT/install"
export SLOPE_PYTHON="${SLOPE_PYTHON:-$ROOT/.venv/bin/python}"
PREFIX="$SLOPE_INSTALL_ROOT/$PRESET"

revision="$(git -C "$SOURCE" rev-parse HEAD)"
pinned="$(git -C "$ROOT" rev-parse "HEAD:$SUBMODULE")"
[[ "$revision" == "$pinned" ]] ||
  echo "build_engine: note: submodule is at $revision, the repository pins $pinned" >&2
[[ -z "$(git -C "$SOURCE" status --porcelain)" ]] ||
  echo "build_engine: note: the submodule has local changes; the build records a modified source" >&2

echo "engine source: $revision"
echo "PETSc:         $(pkg-config --modversion PETSc) in $PETSC_LIB"
echo "preset:        $PRESET, $JOBS jobs"

# The engine's own tests are off: they need its Python test dependencies and
# are run in the engine repository. ENGINE_TESTS=ON builds them.
cd "$SOURCE"
# The kernel option is stated because an existing build directory keeps its old value.
options=(-DBUILD_TESTING="${ENGINE_TESTS:-OFF}" -DSLOPE_NATIVE_KERNELS="${ENGINE_NATIVE_KERNELS:-OFF}")
# tools/build_engine_python.sh asks for the library; a later plain build keeps it.
[[ "${ENGINE_SESSION:-}" != ON ]] || options+=(-DSLOPE_BUILD_SESSION=ON)
# Without tests the engine does not use the preset's Python; do not warn.
[[ "${ENGINE_TESTS:-OFF}" == ON ]] || options+=(--no-warn-unused-cli)
cmake --preset "$PRESET" "${options[@]}"
cmake --build --preset "$PRESET" --parallel "$JOBS"
cmake --install "$SLOPE_BUILD_ROOT/$PRESET"

grep -q "\"revision\":\"$revision\"" "$PREFIX/share/slope-stability/build-manifest.json" ||
  die "the installed build manifest does not name source revision $revision"
"$PREFIX/bin/slope-engine" --version

# The engine carries no runtime library path; the launcher needs this one.
printf '%s\n' "$PETSC_LIB" > "$PREFIX.runtime-library-path"
echo "engine prefix:        $PREFIX"
echo "runtime library path: $PETSC_LIB (recorded in $PREFIX.runtime-library-path)"
