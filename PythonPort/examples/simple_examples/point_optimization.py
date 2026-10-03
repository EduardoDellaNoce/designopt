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
from numpy.random import default_rng
from numpy.typing import NDArray

from designopt.core.arrays import as_samples
from designopt.point.benchmarks import rosenbrock
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions
from designopt.point.methods.pattern_search import PatternSearchOptions
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.options import LocalOptions
from designopt.point.problem import Bounds, NonlinearConstraints, OptimizationProblem
from designopt.point.results import OptimizationResult, SequentialOptimizationResult
from designopt.point.workflow_wrappers import (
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
    """Evaluate Himmelblau's two-dimensional multimodal objective.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Sample-major coordinates at which to evaluate the objective.

    Returns
    -------
    ndarray of shape (n_samples,)
        One nonnegative objective value per row. The function has four global
        minima with value zero.

    Raises
    ------
    ValueError
        If ``points`` is not a two-column matrix.
    """

    samples = as_samples(points, name="points")
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("points must be a sample-major matrix with two columns")
    x_coordinate, y_coordinate = samples.T
    return np.asarray(
        (x_coordinate**2 + y_coordinate - 11.0) ** 2 + (x_coordinate + y_coordinate**2 - 7.0) ** 2,
        dtype=np.float64,
    )


def weighted_paraboloid(points: FloatArray) -> FloatArray:
    """Evaluate the two- or four-dimensional weighted paraboloid example.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2) or (n_samples, 4)
        Design points. The two-dimensional problem uses the first two centers
        and weights of the four-dimensional definition.

    Returns
    -------
    ndarray of shape (n_samples,)
        Weighted squared distance from the known optimum. The center is
        ``[1.5, 2.0]`` or ``[1.5, 2.0, 3.0, 4.0]`` and the corresponding
        weights are ``[1, 5]`` or ``[1, 5, 3, 2]``.

    Raises
    ------
    ValueError
        If ``points`` is not a matrix with two or four columns.
    """

    samples = as_samples(points, name="points")
    if samples.ndim != 2 or samples.shape[1] not in {2, 4}:
        raise ValueError("points must have two or four columns")
    center = np.array([1.5, 2.0, 3.0, 4.0])[: samples.shape[1]]
    weights = np.array([1.0, 5.0, 3.0, 2.0])[: samples.shape[1]]
    return np.sum(weights * (samples - center) ** 2, axis=1)


def make_problem(family: ProblemFamily) -> OptimizationProblem:
    """Construct one of the bounded demonstration problems.

    Parameters
    ----------
    family : {"rosenbrock", "rosenbrock_constrained", "himmelblau", \
              "himmelblau_constrained", "paraboloid_2d", "paraboloid_4d"}
        Objective family and, where available, whether its nonlinear
        inequality constraints should be included.

    Returns
    -------
    OptimizationProblem
        Fully specified objective, initial design, bounds, optional nonlinear
        constraints, and descriptive problem name.

    Notes
    -----
    Inequality callbacks follow the DesignOpt convention ``c(x) <= 0``.
    Consequently the constrained Rosenbrock problem requires ``x[0] <= 0.5``;
    the constrained Himmelblau problem requires ``x[0] <= 0`` and
    ``x[1] <= 2``.
    """

    if family not in {
        "rosenbrock",
        "rosenbrock_constrained",
        "himmelblau",
        "himmelblau_constrained",
        "paraboloid_2d",
        "paraboloid_4d",
    }:
        raise ValueError("family must name a supported objective family.")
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
                inequality=lambda points: np.column_stack((points[:, 0], points[:, 1] - 2.0))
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
        np.array([3.0, 3.0]) if dimension == 2 else np.array([3.0, 4.0, 5.0, 6.0]),
        name=family,
    )


def run() -> OptimizationResult:
    """Minimize a bounded Rosenbrock problem with quasi-Newton search.

    Returns
    -------
    OptimizationResult
        Final design, objective, termination, counts and retained iterations.

    Notes
    -----
    The function prints the termination status, solution, objective, and
    objective-evaluation count so the file is useful as an executable script.
    """
    problem = OptimizationProblem(
        objective=rosenbrock,
        bounds=Bounds(np.array([-3.0, -3.0]), np.array([3.0, 3.0])),
        initial_design=np.array([[-1.5, 1.5]]),
        name="Rosenbrock",
    )
    result = quasi_newton(problem, options=LocalOptions(max_iterations=100))
    print(result.status.value, result.point, result.objective_value, result.counts.objective)
    return result


def run_constrained_workflows() -> tuple[SequentialOptimizationResult, OptimizationResult]:
    """Run compact hybrid and mixed-integer optimization demonstrations.

    A constrained quadratic bowl is first searched by pattern search and then
    refined by the SciPy constrained local wrapper. A second bowl is solved by
    a seeded genetic algorithm with its first variable restricted to integers.

    Returns
    -------
    hybrid : SequentialOptimizationResult
        Both search and refinement outcomes, logs and counts.
    population : OptimizationResult
        Genetic-algorithm outcome; the first design coordinate is integral.

    Notes
    -----
    The small iteration and population limits keep this example quick. They
    are not recommendations for production optimization.
    """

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
        hybrid.point,
        hybrid.objective_value,
        "phases",
        hybrid.search_result.status.value,
        hybrid.refinement_result.status.value,
    )
    print("mixed integer", population.point, population.objective_value)
    return hybrid, population


if __name__ == "__main__":
    run()
    run_constrained_workflows()
