"""Tutorial 06: minimize one design objective and retain the search history.

Steepest descent follows the negative gradient and uses a line search to select accepted
steps.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.options import LocalOptions
from designopt.point.problem import Bounds, OptimizationProblem
from designopt.point.results import OptimizationResult


def run() -> OptimizationResult:
    """Minimize squared distance from ``[1, -2]`` and return the retained search trace.

    Start steepest descent at ``[4, 3]`` within ``[-5, 5] ** 2``. Permit at most 40 iterations.
    The negative gradient gives the search direction, and the line search chooses each
    accepted
    step.

    Returns
    -------
    OptimizationResult
        Final design and objective, termination status, evaluation counts, and
        accepted iterations and line-search trials. Finite-difference probes count
        toward evaluations but are not individually retained by this direct application
        programming
        interface (API).

    Notes
    -----
    The gradient contains objective derivatives with respect to the coordinates.
    Finite-difference probes estimate those derivatives by evaluating nearby designs.
    The trace is the sequence of retained search records.
    """

    def objective(points: np.ndarray) -> np.ndarray:
        """Return squared distance from the known optimum for each design row.

        Parameters
        ----------
        points : ndarray of shape (n_samples, 2)
            Design matrix with one sample per row.

        Returns
        -------
        ndarray of shape (n_samples,)
            Nonnegative objective values with a unique zero at ``[1, -2]``.
        """

        return np.sum((points - np.array([1.0, -2.0])) ** 2, axis=1)

    problem = OptimizationProblem(
        objective=objective,
        bounds=Bounds(np.array([-5.0, -5.0]), np.array([5.0, 5.0])),
        initial_design=np.array([[4.0, 3.0]]),
        name="Paraboloid",
    )
    return steepest_descent(problem, options=LocalOptions(max_iterations=40))


if __name__ == "__main__":
    result = run()
    print(result.status.value, result.point, result.objective_value)
