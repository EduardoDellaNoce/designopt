# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does a stricter requirement change the optimum?

At equilibrium b = 5x/3 and cost = 13x²/9. At x = 3, predict the cost
slope as x varies. Holding both responses fixed would give only 2x = 6.
Compare the direct and adjoint derivatives with new analyses at nearby x.

Now impose b >= p. For p near 5, the smallest allowed x is 3p/5.
The optimal cost is 13p²/25. Its derivative at p = 5 is 5.2.
Compare the derivative of the optimality equations with two independent
optimizations. A change of active constraints can invalidate this prediction.

Run this file to save the numerical comparisons and both optimization
histories. Use --no-save to print the values only. Try run(delta=0.01)
to change the step used for the independent checks.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import write_run_results
from designoptpy.mdo.sensitivities import optimal_sensitivity, total_derivatives

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def run(
    delta: float = 0.001,
    *,
    results_folder: str | Path | None = "RESULTS",
) -> None:
    """Compare two sensitivities with independent numerical experiments.

    Parameters
    ----------
    delta : float
        Check step between 0 and 1, exclusive.
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.

    Raises
    ------
    ValueError
        The step is invalid.
    RuntimeError
        A comparison solve failed.
    """
    if not 0 < delta < 1:
        raise ValueError("Choose a positive delta below one.")
    started = perf_counter()
    model, a, b = _feedback.problem()
    guess = {a: 4.0, b: 5.0}

    def evaluate(x: FloatArray, p: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        """Compute the cost and requirement at a new equilibrium."""
        result = mdo.analyze(
            model, x, initial_couplings=guess, options=mdo.AnalysisOptions(tolerance=1e-13)
        )
        if not result.converged[0]:
            raise RuntimeError("The equilibrium check failed.")
        return float(_feedback.cost(result.values)[0]), p - result.outputs[b][0], np.empty(0)

    with _feedback.run_folder("sensitivities", results_folder) as folder:
        designs = np.array([[3.0], [3.0 - delta], [3.0 + delta]])
        analysis = mdo.analyze(
            model, designs, initial_couplings=guess, options=mdo.AnalysisOptions(tolerance=1e-13)
        )
        if not analysis.converged.all():
            raise RuntimeError("A perturbed design did not converge.")
        direct = total_derivatives(analysis)
        adjoint = total_derivatives(analysis, method="adjoint", include_outputs=False)
        costs = _feedback.cost(analysis.values)
        slope = (costs[2] - costs[1]) / (2 * delta)
        print("Cost slope with respect to the design")
        print("Direct", direct.objective[0], "Adjoint", adjoint.objective[0], "Check", slope)
        derivative = optimal_sensitivity(evaluate, [3.0], [5.0], bounds=(0, 6))
        optima = []
        if folder is not None:
            (folder / "analysis").mkdir()
            mdo.write_results(folder / "analysis", analysis)

        for label, limit in (("lower", 5 - delta), ("higher", 5 + delta)):

            def requirement(u: FloatArray, threshold: float = limit) -> FloatArray:
                """Measure the shortfall at the chosen response limit."""
                return threshold - u[:, 0]

            perturbed = replace(model, inequalities=(mdo.Term(requirement, (b,)),))
            run_result = mdo.solve(perturbed, mdo.MDF(), initial_couplings=guess)
            if folder is not None:
                (folder / label).mkdir()
                mdo.write_results(folder / label, run_result)
            if not run_result.success or run_result.objective_value is None:
                raise RuntimeError(f"Optimization failed for the {label} limit.")
            optima.append(run_result.objective_value)
        verified = (optima[1] - optima[0]) / (2 * delta)
        print("Optimal cost slope with respect to the requirement")
        print("Optimality equations", derivative.df_dp[0], "Check", verified)
        if folder is not None:
            write_run_results(
                folder,
                run_name="sensitivities",
                elapsed_seconds=perf_counter() - started,
                settings={"delta": delta, "design": 3.0, "requirement": 5.0},
                results={
                    "direct": asdict(direct),
                    "adjoint": asdict(adjoint),
                    "reanalysis": slope,
                    "optimal": asdict(derivative),
                    "reoptimization": verified,
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-save", action="store_true", help="write no files")
    run(results_folder=None if parser.parse_args().no_save else "RESULTS")
