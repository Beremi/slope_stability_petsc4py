"""One replaced piece of the Newton or the linear solves per run: ``PROGRAM ROOT NAME...``."""

import json
import sys
from pathlib import Path

from petsc_ssr import control

calls = {}


def count(name):
    calls[name] = calls.get(name, 0) + 1


class Convergence(control.Convergence):
    def test(self, iteration):
        count("convergence")
        return not iteration.stepped and iteration.residual_norm < 1e-2 * iteration.load_norm


class LineSearch(control.LineSearch):
    def search(self, iteration):
        count("line_search")
        alpha = 1.0
        while alpha > 1e-3:
            trial = iteration.try_step(alpha)
            if trial.usable and trial.residual_norm < iteration.residual_norm:
                return alpha
            alpha *= 0.7
        return 0.0


class Regularization(control.Regularization):
    def first(self, policy):
        return 2.0 * policy.regularization

    def following(self, iteration, alpha):
        count("regularization")
        return super().following(iteration, alpha)


class Linear(control.EngineLinear):
    def solve(self, iteration, system, b, x, rtol):
        count("linear")
        return super().solve(iteration, system, b, x, 1e-5)


class Preconditioner(control.Preconditioner):
    def apply(self, system, r, z):
        count("preconditioner")
        super().apply(system, r, z)
        z.scale(0.5)


class Deflation(control.Deflation):
    def project(self, system, v, out):
        count("deflation")
        super().project(system, v, out)


class NoDeflation(control.NoDeflation):
    def start(self, system, b, x):
        count("no_deflation")
        super().start(system, b, x)


class Compare(control.EngineLinear):
    """Solve every system with the engine and in Python, to a small tolerance.

    At 1e-10 the general projector limits the true residual of both to about 2e-10.
    """

    def __init__(self, **pieces):
        self.own = control.LinearSolver(**pieces)
        self.largest = 0.0

    def setup(self, iteration):
        return self.own.setup(iteration)

    def solve(self, iteration, system, b, x, rtol):
        count("compare")
        own = x.duplicate()
        own.set(0.0)
        x.set(0.0)
        solve = self.own.solve(iteration, system, b, own, 1e-9)
        assert solve.converged, vars(solve)
        engine = super().solve(iteration, system, b, x, 1e-9)
        assert engine.converged
        own.axpy(-1.0, x)
        self.largest = max(self.largest, own.norm() / x.norm())
        own.destroy()
        return engine


def configure(ksp):
    count("ksp")
    ksp.setType("gcr")


def monitor(iterations, norm):
    count("fgmres")


def configure_right(kind):
    """The unpreconditioned norm, and with it the right side, must survive ``setType``."""

    def configure(ksp):
        from petsc4py import PETSc

        count("ksp")
        ksp.setType(kind)
        ksp.setUp()
        assert ksp.getNormType() == PETSc.KSP.NormType.UNPRECONDITIONED
        assert ksp.getPCSide() == PETSc.PC.Side.RIGHT

    return configure


class Refused:
    """Claims convergence at once."""

    def solve(self, system):
        count("refused")
        return control.Record(reason=2, iterations=0, reported_norm=0.0, initial_norm=1.0)


compare = Compare(krylov=control.FGMRES())
compare_projected = Compare(krylov=control.FGMRES(), deflation=control.Deflation())
PIECES = {
    "engine": {},
    "convergence": {"convergence": Convergence()},
    "line_search": {"line_search": LineSearch()},
    "regularization": {"regularization": Regularization()},
    "linear": {"linear": Linear()},
    "ksp": {"krylov": control.PetscKSP(configure)},
    "gmres": {"krylov": control.PetscKSP(configure_right("gmres"))},
    "lgmres": {"krylov": control.PetscKSP(configure_right("lgmres"))},
    "bcgs": {"krylov": control.PetscKSP(configure_right("bcgs"))},
    "refused": {"krylov": Refused()},
    "fgmres": {"krylov": control.FGMRES(monitor=monitor)},
    "preconditioner": {"preconditioner": Preconditioner()},
    "fgmres_preconditioner": {"krylov": control.FGMRES(), "preconditioner": Preconditioner()},
    "deflation": {"deflation": Deflation()},
    "no_deflation": {"deflation": NoDeflation()},
    "compare": {"linear": compare},
    "compare_projected": {"linear": compare_projected},
}
report = {}
for name in sys.argv[2:]:
    calls.clear()
    with control.open_prepared(Path(sys.argv[1]) / name) as session:
        rank = session.communicator.rank
        try:
            run = control.solve_case(session, **PIECES[name])
        except RuntimeError as error:
            report[name] = {"calls": dict(calls), "error": str(error)}
            continue
        report[name] = {
            "calls": dict(calls), "factor": run.factor, "refusals": session.refusals,
            "end": [run.reason.name, run.success, run.published, len(run.points), run.text],
        }
        if session.has_mechanics:
            report[name]["projector"] = control.Projector(session.deflation_info().projector).name
        if name.startswith("compare"):
            report[name]["difference"] = PIECES[name]["linear"].largest
        if run.pressure is not None:
            report[name]["pressure"] = run.pressure.norm()
if rank == 0:
    print(json.dumps(report))
