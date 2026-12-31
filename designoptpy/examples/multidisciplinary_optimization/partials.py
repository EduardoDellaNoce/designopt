# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why can a local slope of one give a total slope of two?

The relation y = x + y/2 reads its own output. Holding the incoming y
fixed gives a local slope of one with respect to x. At equilibrium both
sides change. Then dy/dx = 1 + (dy/dx)/2 gives a total slope of two.

At x = 1, y = 2, the cost (y - 4) squared has slope -4 with respect to y.
Predict the cost slope with respect to x. Compare the direct and adjoint
solutions with local finite differences. The sparse solve accepts a sparse
local Jacobian. Every derivative uses the same equilibrium.

The multidisciplinary feasible (MDF) solver passes the adjoint gradient
to Point. Try replacing "adjoint" with "direct". Both should reach x = 2
and y = 4, with zero cost. Use --no-save to skip file output.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from scipy.sparse import csr_matrix

from designoptpy import mdo
from designoptpy.core.io import write_run_results

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def problem() -> tuple[mdo.Problem, dict[mdo.Output, float]]:
    """Return a feedback equation, its local partials and an equilibrium start."""
    x = mdo.Design("x", 1.0, bounds=(0, 5))
    y = mdo.Output("y")
    loop = mdo.Discipline(
        "loop",
        lambda u: u[:, 0] + u[:, 1] / 2,
        (x, y),
        (y,),
        jacobian=lambda u: csr_matrix([[1.0, 0.5]]),
    )
    cost = mdo.Term(lambda u: (u - 4) ** 2, (y,), jacobian=lambda u: 2 * (u - 4))
    return mdo.Problem((x,), (loop,), objectives=(cost,)), {y: 2.0}


def run(*, results_folder: str | Path | None = "RESULTS") -> mdo.MdoResult:
    """Compare local differentiation strategies and solve with an adjoint gradient.

    Parameters
    ----------
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.

    Returns
    -------
    MdoResult
        Verified optimization result and its model evaluation history.
    """
    started = perf_counter()
    model, start = problem()
    with _feedback.run_folder("partials", results_folder) as folder:
        analysis = mdo.analyze(model, model.initial_design, initial_couplings=start)
        direct = mdo.total_derivatives(analysis, differentiation="analytical")
        adjoint = mdo.total_derivatives(analysis, method="adjoint", sparse=True)
        probes = mdo.total_derivatives(analysis, differentiation="finite-difference")
        print("Exact slopes dy/dx = 2 and df/dx = -8")
        for label, result in (("Direct", direct), ("Adjoint", adjoint), ("Numerical", probes)):
            print(
                label,
                "dy/dx",
                result.outputs,
                "df/dx",
                result.objective,
                "discipline probe rows",
                result.probe_rows,
            )
        optimum = mdo.solve(model, mdo.MDF(gradient="adjoint"), initial_couplings=start)
        print(
            optimum.status,
            "Success",
            optimum.success,
            "Design",
            optimum.design,
            "Cost",
            optimum.objective_value,
        )
        if folder is not None:
            mdo.write_results(folder, optimum)
            checks = folder / "derivatives"
            checks.mkdir()
            write_run_results(
                checks,
                run_name="partials",
                elapsed_seconds=perf_counter() - started,
                settings={"design": model.initial_design},
                results={
                    "direct": asdict(direct),
                    "adjoint": asdict(adjoint),
                    "finite_difference": asdict(probes),
                },
            )
        return optimum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-save", action="store_true", help="write no files")
    run(results_folder=None if parser.parse_args().no_save else "RESULTS")
