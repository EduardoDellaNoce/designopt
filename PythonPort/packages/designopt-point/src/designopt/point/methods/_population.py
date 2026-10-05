"""Provide population initialization, convergence checks, and result construction.

These helpers retain supplied initial designs, sample missing rows, and project the resulting
population to its domain.
Default convergence uses the objective range within the current population.
Custom callbacks receive copied population state so their changes cannot modify solver state.
Result construction checks the best design's constraints before reporting successful convergence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from inspect import Parameter, signature

import numpy as np
from numpy.random import Generator, default_rng
from numpy.typing import NDArray

from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.problem import FloatArray, OptimizationProblem, _as_real_array, _as_real_scalar
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationStatus,
    PopulationOptimizationResult,
)

IndexArray = NDArray[np.int64]


PopulationSampler = Callable[
    [OptimizationProblem, int, Generator, Mapping[str, object]], FloatArray
]


PopulationConvergence = Callable[..., bool]


def convergence_criterion_max_population_variance(
    optimum_candidate: object,
    optimum_candidate_previous: object | None,
    optimum_objective_value: float,
    optimum_objective_value_previous: float | None,
    population: object,
    population_previous: object | None,
    objective_value_population: object,
    objective_value_population_previous: object | None,
    *,
    tolerance: float = 1e-5,
) -> bool:
    """Return whether the current population objective range is within tolerance.

    Compare the largest and smallest current scalar objectives. Despite the function name, this
    criterion uses range rather than statistical variance. The other state arguments provide the
    shared callback layout and do not affect the calculation.

    Parameters
    ----------
    optimum_candidate : object
        Best design in the current generation. Accepted by the common population-convergence
        callback parameter list.
        This criterion does not use the design values.
    optimum_candidate_previous : object | None
        Best design in the preceding generation, or ``None`` when unavailable.
        This criterion does not inspect the design.
    optimum_objective_value : float
        Best objective value in the current generation. This criterion instead
        examines the complete current objective-value population.
    optimum_objective_value_previous : float | None
        Best objective value in the preceding generation, or ``None`` when
        unavailable. This criterion does not compare successive best values.
    population : object
        Current population with one design per row.
    population_previous : object | None
        Population recorded at the preceding generation.
    objective_value_population : object
        Objective values for the current population.
    objective_value_population_previous : object | None
        Objective values for the preceding population.
    tolerance : float
        Maximum permitted range between the largest and smallest current
        population objective values.

    Returns
    -------
    bool
        ``True`` when the current population objective range is no greater
        than ``tolerance``; otherwise ``False``.
    """

    del (
        optimum_candidate,
        optimum_candidate_previous,
        optimum_objective_value,
        optimum_objective_value_previous,
        population,
        population_previous,
        objective_value_population_previous,
    )
    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    values = _as_real_array(objective_value_population, name="objective_value_population").reshape(
        -1
    )
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("objective_value_population must contain finite values.")
    return bool(np.all(np.isfinite(values))) and float(np.max(values) - np.min(values)) <= tolerance


def convergence_criterion_optimum_candidate_variance(
    optimum_candidate: object,
    optimum_candidate_previous: object | None,
    optimum_objective_value: float,
    optimum_objective_value_previous: float | None,
    population: object,
    population_previous: object | None,
    objective_value_population: object,
    objective_value_population_previous: object | None,
    *,
    tolerance: float = 1e-6,
) -> bool:
    """Return whether successive best objective values differ by at most tolerance.

    If either preceding best design or preceding best objective is unavailable, return False.
    Otherwise compare successive best scalar objective values. Despite the function name, this
    criterion measures objective change rather than design variance.

    Parameters
    ----------
    optimum_candidate : object
        Best design in the current generation. Accepted by the common population-convergence
        callback parameter list.
        This criterion does not use the design values.
    optimum_candidate_previous : object | None
        Best design in the preceding generation, or ``None`` when unavailable.
        Its presence determines whether a successive-generation comparison is
        possible, but the design values themselves are not inspected.
    optimum_objective_value : float
        Best objective value in the current generation.
    optimum_objective_value_previous : float | None
        Best objective value in the preceding generation, or ``None`` when
        unavailable.
    population : object
        Current population with one design per row.
    population_previous : object | None
        Population recorded at the preceding generation.
    objective_value_population : object
        Objective values for the current population.
    objective_value_population_previous : object | None
        Objective values for the preceding population.
    tolerance : float
        Maximum permitted absolute change in the best objective value between
        successive generations.

    Returns
    -------
    bool
        ``True`` when a preceding best design and objective are available and
        the absolute change in best objective is no greater than ``tolerance``;
        otherwise ``False``.
    """

    del (
        optimum_candidate,
        population,
        population_previous,
        objective_value_population,
        objective_value_population_previous,
    )
    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    if optimum_candidate_previous is None or optimum_objective_value_previous is None:
        return False
    return (
        abs(
            _as_real_scalar(optimum_objective_value, name="optimum_objective_value")
            - _as_real_scalar(
                optimum_objective_value_previous, name="optimum_objective_value_previous"
            )
        )
        <= tolerance
    )


def _generator(value: Generator | None) -> Generator:
    """Return a supplied NumPy random generator or create a default generator.

    Return the supplied NumPy Generator, or create a default generator when None is supplied.
    Reusing the supplied generator lets the caller control population sampling and solver random
    choices.
    """
    return default_rng() if value is None else value


def _initialize_population(
    problem: OptimizationProblem,
    population_size: int,
    generator: Generator,
    sampling_function: PopulationSampler | None,
    sampling_options: Mapping[str, object],
) -> FloatArray:
    """Build, project, and validate an initial population within problem bounds.

    Keep supplied initial rows and sample only the missing rows, then project all designs to the
    problem domain. Reject NaN or infinite bounds or malformed sampled arrays. Projection applies
    both box bounds and integer-coordinate restrictions. When rows are missing, a supplied
    sampling_function replaces default uniform sampling. Passing the sampler through an argument
    is dependency injection.
    """
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("population optimization requires finite bounds.")
    if problem.initial_design.shape[0] > population_size:
        raise ValueError("the initial population cannot exceed population_size.")
    remaining = population_size - problem.initial_design.shape[0]
    if remaining == 0:
        sampled = np.empty((0, problem.bounds.dimension))
    elif sampling_function is None:
        sampled = generator.uniform(
            problem.bounds.lower, problem.bounds.upper, size=(remaining, problem.bounds.dimension)
        )
    else:
        sampled = _as_real_array(
            sampling_function(problem, remaining, generator, sampling_options),
            name="sampling_function",
        )
        if sampled.shape != (remaining, problem.bounds.dimension):
            raise ValueError(
                "sampling_function must return remaining rows and one column per variable."
            )
        if not np.all(np.isfinite(sampled)):
            raise ValueError("sampling_function returned non-finite values.")
    population = np.vstack((problem.initial_design, sampled))
    return problem.project(population)


def _population_converged(values: FloatArray, tolerance: float) -> bool:
    """Check the current population objective range.

    Return whether the current objective range is no greater than tolerance. This spread measures
    agreement between current candidates rather than global optimality.
    """
    return float(np.max(values) - np.min(values)) <= tolerance


def _population_has_converged(
    values: FloatArray,
    tolerance: float,
    iteration: int,
    convergence_function: PopulationConvergence | None,
    convergence_options: Mapping[str, object],
    *,
    optimum_candidate: FloatArray,
    optimum_candidate_previous: FloatArray | None,
    optimum_objective_value: float,
    optimum_objective_value_previous: float | None,
    population: FloatArray,
    population_previous: FloatArray | None,
    objective_value_population_previous: FloatArray | None,
) -> bool:
    """Apply default or custom population convergence.

    Use current objective range when no convergence callback is supplied. Otherwise select the
    eight-state or compact callback layout from its parameter list. Pass array copies so callback
    mutation cannot alter solver state. Mutation means changing existing array values or object
    state.
    """
    if convergence_function is None:
        return _population_converged(values, tolerance)
    if _accepts_full_convergence_state(convergence_function):
        return bool(
            convergence_function(
                optimum_candidate.copy(),
                None if optimum_candidate_previous is None else optimum_candidate_previous.copy(),
                optimum_objective_value,
                optimum_objective_value_previous,
                population.copy(),
                None if population_previous is None else population_previous.copy(),
                values.copy(),
                None
                if objective_value_population_previous is None
                else objective_value_population_previous.copy(),
                **dict(convergence_options),
            )
        )
    return bool(convergence_function(values.copy(), tolerance, iteration, convergence_options))


def _accepts_full_convergence_state(function: PopulationConvergence) -> bool:
    """Recognize eight-state convergence callbacks without invoking them twice.

    Recognize callbacks with at least eight positional parameters or an optimum_candidate parameter.
    If parameter inspection fails, select the compact callback layout. The callable signature
    describes its accepted parameters. Inspecting that signature avoids invoking a convergence
    callback twice.
    """

    try:
        parameters = tuple(signature(function).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = tuple(
        parameter
        for parameter in parameters
        if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    )
    return len(positional) >= 8 or any(
        parameter.name == "optimum_candidate" for parameter in parameters
    )


def _population_result(
    problem: OptimizationProblem,
    best_point: FloatArray,
    best_objective_value: float,
    status: OptimizationStatus,
    evaluator: ObjectiveEvaluator,
    initial_point: FloatArray,
    initial_objective_value: float,
    history: Sequence[IterationRecord],
    initial_population: FloatArray,
    initial_values: FloatArray,
    final_population: FloatArray,
    final_values: FloatArray,
) -> PopulationOptimizationResult:
    """Assemble a population result with best-point and generation histories.

    Return the best design with initial and final population arrays and retained history. If
    constraints exist, check the best design once more. A converged population with an infeasible
    best design receives INFEASIBLE status instead of success.
    """
    if problem.constraints is not None:
        feasible = bool(problem.constraints.evaluate(best_point).feasible()[0])
        evaluator.constraint_evaluations += 1
        if status is OptimizationStatus.CONVERGED and not feasible:
            status = OptimizationStatus.INFEASIBLE
    return PopulationOptimizationResult(
        problem=problem,
        point=best_point,
        objective_value=best_objective_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=(
            "The population convergence criterion was satisfied."
            if status is OptimizationStatus.CONVERGED
            else (
                "Stopped by callback."
                if status is OptimizationStatus.STOPPED
                else (
                    "The final design violates constraint feasibility."
                    if status is OptimizationStatus.INFEASIBLE
                    else "Maximum iterations reached."
                )
            )
        ),
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        initial_population=initial_population,
        initial_population_objectives=initial_values,
        final_population=final_population,
        final_population_objectives=final_values,
    )
