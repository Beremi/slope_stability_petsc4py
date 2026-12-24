#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CASE_DIR="${1:-$(pwd)}"
shift || true

CASE_DIR="$(cd "$CASE_DIR" && pwd)"
CASE_TOML="${CASE_TOML:-$CASE_DIR/case.toml}"
OUT_DIR="${OUT_DIR:-$CASE_DIR/artifacts/latest}"
MPI_RANKS="${MPI_RANKS:-${RANKS:-1}}"
OMP_THREADS="${OMP_THREADS:-1}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
MPIEXEC="${MPIEXEC:-mpiexec}"

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# The backend: `--backend NAME` among the arguments, then BACKEND, then the default.
BACKEND="${BACKEND:-$("$PYTHON" -c 'from petsc_ssr.backends import DEFAULT_BACKEND; print(DEFAULT_BACKEND)')}"
previous=""
for argument in "$@"; do
  if [[ "$previous" == "--backend" ]]; then BACKEND="$argument"; fi
  if [[ "$argument" == --backend=* ]]; then BACKEND="${argument#--backend=}"; fi
  previous="$argument"
done

if [[ "$BACKEND" != "legacy" ]]; then
  # The engine starts its own MPI processes.
  exec "$PYTHON" -m petsc_ssr.cli.main run \
    "$CASE_TOML" \
    --output "$OUT_DIR" \
    --mpiexec "$MPIEXEC" \
    --layout "${MPI_RANKS}x${OMP_THREADS}" \
    --backend "$BACKEND" \
    "$@"
fi

exec "$MPIEXEC" -n "$MPI_RANKS" "$PYTHON" \
  -m petsc_ssr.cli.main run \
  "$CASE_TOML" \
  --output "$OUT_DIR" \
  --backend legacy \
  "$@"
