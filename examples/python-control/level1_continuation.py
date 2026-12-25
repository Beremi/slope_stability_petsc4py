"""Level 1: an own step control and stopping rule; the engine solves each step.

    petsc-ssr control --layout 4x1 examples/python-control/level1_continuation.py
"""

from petsc_ssr import control


class SteadySteps(control.StepControl):
    """Grow the step by half after a quick solve, halve it after a rejected one."""

    def accepted(self, path, attempt):
        return 1.5 * path.step if attempt.iterations <= 6 else path.step


class EnoughDisplacement(control.EngineStopping):
    """End at a largest displacement, or by the rules of the engine."""

    def accepted(self, path, attempt):
        if path.session.displacement_maximum(path.current) > 0.5:
            return "the largest displacement exceeds 0.5"
        return super().accepted(path, attempt)


def report(path, attempt):
    if control.is_root():
        print(f"state {path.accepted}: factor {path.factor:.5f}, work {path.work:.4g}, "
              f"{attempt.iterations} Newton iterations")


run = control.solve_case(
    "2d-homogeneous-ssr", output=".local/control/level1",
    step_control=SteadySteps(), stopping=EnoughDisplacement(), monitor=report,
)
if control.is_root():
    print(f"factor {run.factor:.5f}, ended by {run.text or run.reason.name}")
