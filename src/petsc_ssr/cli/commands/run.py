"""Run command adapter helpers."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from petsc_ssr.backends import ENGINE, resolve_backend
from petsc_ssr.cli.commands.case import case_override, changed_case_text


def build_run_case_argv(args: argparse.Namespace) -> list[str]:
    case_toml = case_override(args.case_toml, profile=args.profile, output_preset=args.output_preset)
    argv = [str(case_toml)]
    if args.output_dir is not None:
        argv.extend(["--output-dir", str(args.output_dir)])
    if args.refine_levels is not None:
        argv.extend(["--refine-levels", str(args.refine_levels)])
    if args.omega_max is not None:
        argv.extend(["--omega-max", str(args.omega_max)])
    if args.continuation_step_max is not None:
        argv.extend(["--continuation-step-max", str(args.continuation_step_max)])
    if args.linear_rtol is not None:
        argv.extend(["--linear-rtol", str(args.linear_rtol)])
    if args.ksp_max_it is not None:
        argv.extend(["--ksp-max-it", str(args.ksp_max_it)])
    if args.output_preset is not None:
        argv.extend(["--output-preset", str(args.output_preset)])
    for token in args.petsc_opt:
        argv.append(f"--petsc-opt={token}")
    if args.force_c_baseline:
        argv.append("--force-c-baseline")
    if args.write_coordinate_bc_table:
        argv.append("--write-coordinate-bc-table")
    return argv


def run_case(args: argparse.Namespace) -> int:
    if resolve_backend(args.backend) == ENGINE:
        return run_engine_case(args)
    unused = _given(args, layout="--layout", engine_prefix="--engine-prefix", mpiexec="--mpiexec")
    if unused:
        print(
            f"petsc-ssr: {', '.join(unused)} needs --backend engine. The legacy backend runs "
            "inside `mpiexec -n N petsc-ssr run ...`.",
            file=sys.stderr,
        )
        return 2
    try:
        from petsc_ssr.runners import run_case_from_config
    except ImportError as error:
        print(
            f"petsc-ssr: the legacy backend is not installed ({error}). It needs mpi4py, petsc4py "
            "and the built extension: see docs/quickstart.md, or use --backend engine.",
            file=sys.stderr,
        )
        return 2
    return run_case_from_config.main(build_run_case_argv(args))


def run_engine_case(args: argparse.Namespace) -> int:
    """Run a case with the standalone engine."""
    refused = _given(
        args,
        petsc_opt="--petsc-opt",
        force_c_baseline="--force-c-baseline",
        write_coordinate_bc_table="--write-coordinate-bc-table",
        refine_levels="--refine-levels",
    )
    if refused:
        print(
            f"petsc-ssr: the engine backend has no {', '.join(refused)}. "
            "Leave it out, or use --backend legacy.",
            file=sys.stderr,
        )
        return 2
    try:
        from petsc_ssr.runners.run_case_with_engine import (
            CaseChanges,
            run_case_with_engine,
        )
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] not in {"slope_stability", "slope_protocol"}:
            raise
        print(
            "petsc-ssr: the engine backend needs the engine's Python package (Python 3.12 or "
            "newer): pip install ./extern/slope_stability_petsc/python. See "
            "docs/engine-backend.md, or use --backend legacy.",
            file=sys.stderr,
        )
        return 2
    settings = {
        "linear.relative_tolerance": args.linear_rtol,
        "linear.maximum_iterations": args.ksp_max_it,
    }
    try:
        changes = CaseChanges(
            text=changed_case_text(
                args.case_toml,
                profile=args.profile,
                output_preset=args.output_preset,
                omega_max=args.omega_max,
                step_max=args.continuation_step_max,
            ),
            settings={name: value for name, value in settings.items() if value is not None},
        )
    except (OSError, ValueError) as error:
        print(f"petsc-ssr: error: {error}", file=sys.stderr)
        return 2
    output = args.output_dir
    if output is None:
        # The same place as the legacy runner's.
        output = Path(".local") / "tmp" / "cases" / args.case_toml.resolve().parent.name
    return run_case_with_engine(
        args.case_toml,
        output,
        layout=args.layout or "1x1",
        engine_prefix=args.engine_prefix,
        changes=changes,
        show_not_carried=args.show_not_carried,
        mpiexec=args.mpiexec or "mpiexec",
    )


def _given(args: argparse.Namespace, **options: str) -> list[str]:
    """Return the options that were given with a value other than none, off or zero."""
    return [option for name, option in options.items() if getattr(args, name)]
