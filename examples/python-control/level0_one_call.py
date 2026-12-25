"""Level 0: solve a case with one call, as ``petsc-ssr run`` does.

    petsc-ssr control --layout 4x1 examples/python-control/level0_one_call.py
"""

from petsc_ssr import control

run = control.solve_case("2d-homogeneous-ssr", output=".local/control/level0")

if control.is_root():
    print(f"factor {run.factor:.5f} after {len(run.points)} states, ended by {run.reason.name}")
