"""Tutorial 06: optimize one design while retaining iteration and line-search traces.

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
    """Minimize a two-dimensional paraboloid and retain its search trace.

    The objective is squared distance from ``[1, -2]``. Steepest descent starts
    at ``[4, 3]``, respects the box ``[-5, 5] ** 2``, and stops after at most
    40 iterations.

    Returns
    -------
    OptimizationResult
        Final design and objective, termination status, evaluation counts, and
        accepted iterations and line-search trials. Finite-difference probes count
        toward evaluations but are not individually retained by this direct API.
    """

    def objective(points: np.ndarray) -> np.ndarray:
        """Return squared distance from the known optimum for each design row.

        Parameters
        ----------
        points : ndarray of shape (n_samples, 2)
            Sample-major design matrix.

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
