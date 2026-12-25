"""Level 2: an own line search in the Newton iterations; the engine solves the systems.

    petsc-ssr control --layout 4x1 examples/python-control/level2_newton.py
"""

from petsc_ssr import control


class Backtracking(control.LineSearch):
    """Shorten the step until the residual decreases by a fraction of the step."""

    def search(self, iteration):
        alpha = 1.0
        while alpha > 1.0e-3:
            trial = iteration.try_step(alpha)
            if trial.usable and trial.residual_norm <= (1.0 - 1.0e-4 * alpha) * iteration.residual_norm:
                return alpha
            alpha *= 0.5
        return 0.0  # no step; the regularization makes the operator stiffer


run = control.solve_case(
    "2d-homogeneous-ssr", output=".local/control/level2", line_search=Backtracking()
)
if control.is_root():
    print(f"factor {run.factor:.5f}, ended by {run.reason.name}")
