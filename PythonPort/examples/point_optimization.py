"""Compare transparent optimizers on analytical example problem families.

This example keeps
the three behaviorally distinct objectives (Rosenbrock, Himmelblau, and the
weighted paraboloids) as reusable problem factories, then demonstrates local,
hybrid, and population orchestration once.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from benchmark_functions import rosenbrock
from numpy.random import default_rng
from numpy.typing import NDArray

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

type ProblemFamily = Literal[
    "rosenbrock",
    "rosenbrock_constrained",
    "himmelblau",
    "himmelblau_constrained",
    "paraboloid_2d",
    "paraboloid_4d",
]
type FloatArray = NDArray[np.float64]


def himmelblau(points: FloatArray) -> FloatArray:
    """Evaluate the sample-major Himmelblau objective."""

    samples = np.asarray(points, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("points must be a sample-major matrix with two columns")
    x_coordinate, y_coordinate = samples.T
    return (x_coordinate**2 + y_coordinate - 11.0) ** 2 + (
        x_coordinate + y_coordinate**2 - 7.0
    ) ** 2


def weighted_paraboloid(points: FloatArray) -> FloatArray:
    """Evaluate the two- or four-variable weighted paraboloid, chosen by the column count."""

    samples = np.asarray(points, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] not in {2, 4}:
        raise ValueError("points must have two or four columns")
    center = np.array([1.5, 2.0, 3.0, 4.0])[: samples.shape[1]]
    weights = np.array([1.0, 5.0, 3.0, 2.0])[: samples.shape[1]]
    return np.sum(weights * (samples - center) ** 2, axis=1)


def make_problem(family: ProblemFamily) -> OptimizationProblem:
    """Construct a typed native problem for one example family."""

    if family.startswith("rosenbrock"):
        constraints = (
            NonlinearConstraints(inequality=lambda points: points[:, [0]] - 0.5)
            if family.endswith("constrained")
            else None
        )
        return OptimizationProblem.from_bounds(
            rosenbrock,
            np.array([0.1, 0.5]),
            np.zeros(2),
            np.full(2, 1.5),
            constraints=constraints,
            name=family,
        )
    if family.startswith("himmelblau"):
        constraints = (
            NonlinearConstraints(
                inequality=lambda points: np.column_stack(
                    (points[:, 0], points[:, 1] - 2.0)
                )
            )
            if family.endswith("constrained")
            else None
        )
        return OptimizationProblem.from_bounds(
            himmelblau,
            np.array([-3.0, 0.0]),
            np.full(2, -4.0),
            np.full(2, 4.0),
            constraints=constraints,
            name=family,
        )
    dimension = 2 if family == "paraboloid_2d" else 4
    return OptimizationProblem.from_bounds(
        weighted_paraboloid,
        np.array([0.5, 1.5, 2.5, 3.5])[:dimension],
        np.array([0.0, 1.0, 2.0, 3.0])[:dimension],
        np.array([3.0, 4.0, 5.0, 6.0])[:dimension],
        name=family,
    )


def run() -> tuple[FloatArray, float]:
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


def run_constrained_workflows() -> tuple[FloatArray, FloatArray]:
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
