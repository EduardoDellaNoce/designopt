# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""When can a discipline solve its own optimization problem in one step?

Use the analytical target cascading (ATC) model from atc.py. Every producer
subproblem has one bounded variable and a strictly convex quadratic cost.
The multiplier changes its slope. The penalty changes its curvature.

Three samples determine a quadratic exactly in exact arithmetic. For cost q,
the slope at zero is (q(1) - q(-1)) / 2. Its second derivative is
q(1) + q(-1) - 2 q(0). The minimum lies at minus the slope divided by
the second derivative, clipped to the bounds. Three samples alone cannot
prove that a different model is quadratic.

Predict the first producer optimum, then inspect run().history[0].decisions.
Compare its evaluation count with atc.run(). Point checks the endpoint.
The coordinator still has to reconcile the producer and consumer.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy import mdo, point
from designoptpy.point.results import EvaluationCounts, IterationRecord

if TYPE_CHECKING or __package__:
    from . import _coordination as lesson
    from .atc import problem
else:
    import _coordination as lesson
    from atc import problem


def quadratic_minimum(local: point.OptimizationProblem) -> point.OptimizationResult:
    """Interpolate the producer cost and minimize it on its interval.

    Parameters
    ----------
    local : OptimizationProblem
        One continuous variable, a strictly convex quadratic and only bounds.
        The interval must contain [-1, 1] in optimizer coordinates.

    Returns
    -------
    OptimizationResult
        Vertex or active bound and one iteration of history.

    Raises
    ------
    ValueError
        The problem layout, probes or measured curvature violate the assumptions.
    """
    probes = np.array([[-1.0], [0.0], [1.0]])
    if (
        local.initial_design.shape != (1, 1)
        or local.has_constraints
        or local.has_integer_variables
        or not local.bounds.contains(probes).all()
    ):
        raise ValueError("Expected the producer's continuous interval containing [-1, 1].")
    samples = np.asarray(local.objective(probes), dtype=float).ravel()
    left, middle, right = samples
    slope = (right - left) / 2
    curvature = right + left - 2 * middle
    if not np.isfinite(samples).all() or not np.isfinite(curvature) or curvature <= 0:
        raise ValueError("The samples must give a positive finite curvature.")

    vertex = np.clip(-slope / curvature, local.bounds.lower, local.bounds.upper)
    start = local.initial_design[0]
    costs = np.asarray(local.objective(np.stack((start, vertex))), dtype=float).ravel()
    cost = float(costs[1])
    return point.OptimizationResult(
        problem=local,
        point=vertex,
        objective_value=cost,
        status=point.OptimizationStatus.CONVERGED,
        success=True,
        message="Minimized the bounded producer quadratic.",
        n_iterations=1,
        counts=EvaluationCounts(objective=5, objective_batches=2),
        initial_point=start,
        initial_objective_value=float(costs[0]),
        history=(IterationRecord(iteration=1, point=vertex, objective_value=cost),),
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Replace only the producer optimizer with a quadratic interpolation driver.

    Parameters
    ----------
    results_folder : str, Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and retain it after return, respectively.
    animate, save_gifs : bool
        Enable interactive playback and save the replay, respectively.

    Returns
    -------
    CoordinationResult
        Verified design, local iterations and target exchanges.
    """
    controls = mdo.CoordinationOptions(
        discipline_solvers={"producer": mdo.SubproblemSolver(quadratic_minimum)}
    )
    return lesson.run(
        mdo.ATC(),
        *problem(),
        coordination_options=controls,
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
