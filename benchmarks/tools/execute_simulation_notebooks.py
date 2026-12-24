#!/usr/bin/env python
"""Execute benchmark simulation notebooks through the standalone C/PETSc runner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_DIR = ROOT / "benchmarks" / "cases"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import notebook_support as nb


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="*", default=None, help="Optional benchmark directory names to execute.")
    parser.add_argument("--run-mode", default="run", choices=("run", "auto", "reuse"))
    parser.add_argument("--execution-profile", default="smoke", choices=("smoke", "benchmark", "full"))
    parser.add_argument("--mpi-ranks", type=int, default=2)
    parser.add_argument(
        "--backend", default=None, choices=nb.BACKENDS, help="Solver backend; defaults to that of the notebook."
    )
    parser.add_argument("--layout", default=None, help="Engine only: RANKSxTHREADS, replaces --mpi-ranks.")
    parser.add_argument("--executed-dir", type=Path, default=ROOT / ".local" / "tmp" / "notebook_simulation_execution")
    parser.add_argument("--timeout", type=int, default=1200, help="Per-cell timeout in seconds.")
    return parser.parse_args()


def _selected_case_tomls(case_names: list[str] | None) -> list[Path]:
    all_cases = {path.parent.name: path for path in nb.benchmark_case_tomls(BENCHMARKS_DIR)}
    if not case_names:
        return [all_cases[name] for name in sorted(all_cases)]
    missing = [name for name in case_names if name not in all_cases]
    if missing:
        raise SystemExit(f"Unknown benchmark case(s): {', '.join(missing)}")
    return [all_cases[name] for name in case_names]


def _python_literal(value: object) -> str:
    if value is None:
        return "None"
    if isinstance(value, str):
        return json.dumps(value)
    return repr(value)


def _rewrite_assignment(source: str, name: str, value: object) -> str:
    pattern = re.compile(rf"^{re.escape(name)}\s*=.*$", flags=re.MULTILINE)
    if not pattern.search(source):
        return source
    return pattern.sub(f"{name} = {_python_literal(value)}", source, count=1)


def _prepare_notebook(
    notebook_path: Path,
    *,
    run_mode: str,
    execution_profile: str,
    mpi_ranks: int | None,
    solver_backend: str | None,
    layout: str | None,
):
    notebook = nbformat.read(notebook_path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        source = str(cell.get("source", ""))
        source = _rewrite_assignment(source, "RUN_MODE", run_mode)
        source = _rewrite_assignment(source, "EXECUTION_PROFILE", execution_profile)
        source = _rewrite_assignment(source, "MPI_RANKS", mpi_ranks)
        if solver_backend is not None:
            source = _rewrite_assignment(source, "BACKEND", solver_backend)
        if layout is not None:
            source = _rewrite_assignment(source, "LAYOUT", layout)
        cell["source"] = source
    return notebook


def _execute_notebook(
    notebook_path: Path,
    *,
    run_mode: str,
    execution_profile: str,
    mpi_ranks: int | None,
    solver_backend: str | None,
    layout: str | None,
    executed_dir: Path,
    timeout: int,
) -> dict[str, object]:
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    notebook = _prepare_notebook(
        notebook_path,
        run_mode=run_mode,
        execution_profile=execution_profile,
        mpi_ranks=mpi_ranks,
        solver_backend=solver_backend,
        layout=layout,
    )
    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent)}},
        record_timing=False,
    )
    started = time.perf_counter()
    executed = client.execute()
    runtime = time.perf_counter() - started
    out_path = executed_dir / notebook_path.parent.name / notebook_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(executed, out_path)
    return {
        "benchmark": notebook_path.parent.name,
        "notebook": str(notebook_path),
        "executed_notebook": str(out_path),
        "runtime_seconds": runtime,
        "run_mode": run_mode,
        "execution_profile": execution_profile,
        "mpi_ranks": mpi_ranks,
    }


def main() -> None:
    args = _parse_args()
    results = []
    for case_toml in _selected_case_tomls(args.cases):
        notebook_path = case_toml.parent / "simulation.ipynb"
        result = _execute_notebook(
            notebook_path,
            run_mode=args.run_mode,
            execution_profile=args.execution_profile,
            mpi_ranks=args.mpi_ranks,
            solver_backend=args.backend,
            layout=args.layout,
            executed_dir=args.executed_dir,
            timeout=args.timeout,
        )
        results.append(result)
        print(
            f"{result['benchmark']:<40} {result['runtime_seconds']:>9.2f} s  {result['executed_notebook']}",
            flush=True,
        )
    summary_path = args.executed_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote execution summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
