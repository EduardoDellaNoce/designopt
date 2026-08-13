"""Compare transparent optimizers on the Rosenbrock function.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
from benchmark_functions import rosenbrock
from numpy.random import default_rng

from transparent_optimization.local import quasi_newton
from transparent_optimization.options import (
    GeneticAlgorithmOptions,
    LocalOptions,
    PatternSearchOptions,
)
from transparent_optimization.problem import Bounds, NonlinearConstraints, OptimizationProblem
from transparent_optimization.workflows import (
    optimization_genetic_algorithm_wrapper,
    optimization_pattern_search_local_wrapper,
)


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


def run_constrained_workflows() -> tuple[np.ndarray, np.ndarray]:
    """Demonstrate hybrid and mixed-integer wrapper orchestration cheaply."""

    constrained = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.25) ** 2 + (points[:, 1] - 0.25) ** 2,
        initial_design=np.array([0.9, 0.9]),
        lower=np.zeros(2),
        upper=np.ones(2),
        constraints=NonlinearConstraints(
            inequality=lambda points: points[:, [0]] + points[:, [1]] - 0.75
        ),
        name="constrained_bowl",
    )
    hybrid = optimization_pattern_search_local_wrapper(
        constrained,
        pattern_search_options=PatternSearchOptions(max_iterations=5),
        local_solver_options={"maxiter": 30},
        log_evaluations=True,
    )

    mixed_integer = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 2.0) ** 2 + (points[:, 1] - 0.2) ** 2,
        initial_design=np.array([0.0, 0.8]),
        lower=np.array([0.0, 0.0]),
        upper=np.array([4.0, 1.0]),
        integer_variables=np.array([0]),
        name="mixed_integer_bowl",
    )
    population = optimization_genetic_algorithm_wrapper(
        mixed_integer,
        options=GeneticAlgorithmOptions(
            max_iterations=5,
            population_size=8,
            generator=default_rng(42),
        ),
    )
    print(
        "hybrid",
        hybrid.x,
        hybrid.fun,
        "phases",
        hybrid.search_result.status.value,
        hybrid.refinement_result.status.value,
    )
    print("mixed integer", population.x, population.fun)
    return hybrid.x, population.x


if __name__ == "__main__":
    run()
    run_constrained_workflows()
