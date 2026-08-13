"""Compare transparent optimizers on the Rosenbrock function.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
from benchmark_functions import rosenbrock

from transparent_optimization.local import quasi_newton
from transparent_optimization.options import LocalOptions
from transparent_optimization.problem import Bounds, OptimizationProblem


def run() -> tuple[np.ndarray, float]:
    """Run a bounded quasi-Newton method and return its final point/value."""
    problem = OptimizationProblem(
        objective=rosenbrock,
        bounds=Bounds(np.array([-3.0, -3.0]), np.array([3.0, 3.0])),
        initial_design=np.array([[-1.5, 1.5]]),
        name="Rosenbrock",
    )
    result = quasi_newton(problem, options=LocalOptions(max_iterations=100))
    print(result.status.value, result.x, result.fun, result.counts.objective)
    return result.x, result.fun


if __name__ == "__main__":
    run()
