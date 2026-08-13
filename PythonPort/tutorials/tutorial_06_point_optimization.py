"""Tutorial 06: optimize one design while retaining the complete trace.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from transparent_optimization.local import steepest_descent
from transparent_optimization.options import LocalOptions
from transparent_optimization.problem import Bounds, OptimizationProblem
from transparent_optimization.results import OptimizationResult


def run() -> OptimizationResult:
    """Find the minimum of a two-dimensional paraboloid."""
    def objective(points: np.ndarray) -> np.ndarray:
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
    print(result.status.value, result.x, result.fun)
