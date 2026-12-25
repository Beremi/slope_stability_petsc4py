"""Level 3: an own Krylov method, with the operator and the preconditioner of the engine.

    petsc-ssr control --layout 4x1 examples/python-control/level3_linear.py ksp
    petsc-ssr control --layout 4x1 examples/python-control/level3_linear.py fgmres
    petsc-ssr control --layout 4x1 examples/python-control/level3_linear.py richardson
"""

import sys

from petsc_ssr import control


class Richardson:
    """The simplest method: correct by the preconditioned residual, with the best length."""

    def solve(self, system):
        x, target = system.solution, max(system.atol, system.rtol * system.rhs.norm())
        residual, correction, image = (x.duplicate() for _ in range(3))
        system.apply(x, residual)
        residual.aypx(-1.0, system.rhs)
        first = norm = residual.norm()
        count = 0
        while norm > target and count < system.maximum_iterations:
            system.precondition(residual, correction)
            system.apply(correction, image)
            length = residual.dot(image) / image.dot(image)
            x.axpy(length, correction)
            residual.axpy(-length, image)
            norm, count = residual.norm(), count + 1
        for vector in (residual, correction, image):
            vector.destroy()
        reason = 2 if norm <= target else -3  # KSP_CONVERGED_RTOL, KSP_DIVERGED_ITS
        return control.Record(reason=reason, iterations=count, reported_norm=norm, initial_norm=first)


METHODS = {
    "ksp": control.PetscKSP(lambda ksp: ksp.setType("gcr")),
    "fgmres": control.FGMRES(),
    "richardson": Richardson(),
}
name = sys.argv[1] if len(sys.argv) > 1 else "fgmres"
run = control.solve_case(
    "2d-homogeneous-ssr", output=f".local/control/level3-{name}", krylov=METHODS[name]
)
if control.is_root():
    print(f"{name}: factor {run.factor:.5f}, ended by {run.reason.name}")
