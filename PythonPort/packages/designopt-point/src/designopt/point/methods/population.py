"""Provide population initialization, convergence checks, and result construction.

These helpers retain supplied initial designs, sample missing rows, and project the resulting
population to its domain. Default convergence uses the objective range within the current
population. A custom convergence criterion receives one read-only PopulationState record per
generation, so it cannot modify solver state. Result construction checks the best design's
constraints before reporting successful convergence.

``PopulationState`` and the built-in criteria ``population_objective_range`` and
``best_objective_change`` are public. Differential evolution, the genetic algorithm, and particle
swarm optimization also share the underscore-named helpers of this module.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.problem import OptimizationProblem, _as_real_scalar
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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PopulationState(ImmutableArrayRecord):
    """Hold the generation state that a population convergence criterion reads.

    After each generation, a population method builds one record and calls
    ``convergence_function(state, **convergence_options)``. The record copies every array and
    makes the copies read-only, so a criterion cannot change solver state. ``None`` marks an
    unavailable previous state. The built-in methods always supply the previous state; a direct
    caller can pass ``None``, for example before the first generation.

    The eight design and objective fields are the eight state inputs of the population
    convergence criteria. The generation index is the ninth field. One record with named fields
    gives every criterion the same call, independent of how the criterion is wrapped.

    Attributes
    ----------
    iteration : int
        One-based generation index.
    optimum_candidate : FloatArray
        Best design that the method reports after this generation, shape (n_variables,).
    optimum_candidate_previous : FloatArray | None
        Best design before this generation, or None when unavailable.
    optimum_objective_value : float
        Evaluator scalar of optimum_candidate.
    optimum_objective_value_previous : float | None
        Evaluator scalar of optimum_candidate_previous, or None when unavailable.
    population : FloatArray
        Current population with one design per row, shape (population_size, n_variables).
    population_previous : FloatArray | None
        Population before this generation, or None when unavailable.
    objective_value_population : FloatArray
        Evaluator scalars of the current population, shape (population_size,).
    objective_value_population_previous : FloatArray | None
        Evaluator scalars of population_previous, or None when unavailable.
    """

    iteration: int
    optimum_candidate: FloatArray
    optimum_candidate_previous: FloatArray | None
    optimum_objective_value: float
    optimum_objective_value_previous: float | None
    population: FloatArray
    population_previous: FloatArray | None
    objective_value_population: FloatArray
    objective_value_population_previous: FloatArray | None


# A criterion is called as criterion(state, **convergence_options) and returns a bool.
PopulationConvergence = Callable[..., bool]


def population_objective_range(
    state: PopulationState,
    *,
    tolerance: float = 1e-5,
) -> bool:
    """Return whether the current population objective range is within tolerance.

    Compare the largest and smallest current scalar objectives. The difference is the objective
    range of the population. It reads only ``state.objective_value_population``.
    A small range shows agreement between the current candidates, not global optimality.

    Parameters
    ----------
    state : PopulationState
        Generation state supplied by the population method.
    tolerance : float
        Maximum permitted range between the largest and smallest current
        population objective values.

    Returns
    -------
    bool
        ``True`` when the current population objective range is no greater
        than ``tolerance``; otherwise ``False``.

    Raises
    ------
    ValueError
        If tolerance is negative or not finite, or the current objective values are empty or
        not finite.
    """

    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    values = as_float_array(
        state.objective_value_population, name="objective_value_population"
    ).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("objective_value_population must contain finite values.")
    return bool(np.all(np.isfinite(values))) and float(np.max(values) - np.min(values)) <= tolerance


def best_objective_change(
    state: PopulationState,
    *,
    tolerance: float = 1e-6,
) -> bool:
    """Return whether successive best objective values differ by at most tolerance.

    If either preceding best design or preceding best objective is unavailable, return False.
    Otherwise compare successive best scalar objective values. It reads
    ``state.optimum_objective_value``, ``state.optimum_objective_value_previous``, and the
    presence of ``state.optimum_candidate_previous``.

    Parameters
    ----------
    state : PopulationState
        Generation state supplied by the population method.
    tolerance : float
        Maximum permitted absolute change in the best objective value between
        successive generations.

    Returns
    -------
    bool
        ``True`` when a preceding best design and objective are available and
        the absolute change in best objective is no greater than ``tolerance``;
        otherwise ``False``.

    Raises
    ------
    ValueError
        If tolerance is negative or not finite.
    """

    tolerance = _as_real_scalar(tolerance, name="tolerance")
    if tolerance < 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative.")
    if state.optimum_candidate_previous is None or state.optimum_objective_value_previous is None:
        return False
    return (
        abs(
            _as_real_scalar(state.optimum_objective_value, name="optimum_objective_value")
            - _as_real_scalar(
                state.optimum_objective_value_previous, name="optimum_objective_value_previous"
            )
        )
        <= tolerance
    )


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

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds and at most ``population_size`` initial designs.
    population_size : int
        Positive number of population rows.
    generator : Generator
        Random generator of the default uniform draws, also passed to a custom sampler.
    sampling_function : PopulationSampler | None
        Custom sampler ``(problem, remaining, generator, sampling_options) -> rows``, or None.
    sampling_options : Mapping[str, object]
        Options mapping passed to the custom sampler.

    Returns
    -------
    FloatArray
        Projected population, shape (population_size, n_variables): the supplied designs
        first, then the sampled rows.

    Raises
    ------
    ValueError
        A bound is infinite, the initial designs exceed ``population_size``, or the sampler
        returns another shape or a non-finite value.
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
        sampled = as_float_array(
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

    Parameters
    ----------
    values : FloatArray
        Finite objective values of the current population, shape (n_population,).
    tolerance : float
        Nonnegative objective-range tolerance.

    Returns
    -------
    bool
        True when ``max(values) - min(values) <= tolerance``.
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

    Use the current objective range with tolerance when no criterion is supplied. Otherwise build
    one read-only PopulationState and call ``convergence_function(state, **convergence_options)``.
    Build the state only for a supplied criterion, so the default route copies no arrays.

    Parameters
    ----------
    values : FloatArray
        Objective values of the current population, shape (n_population,).
    tolerance : float
        Nonnegative objective-range tolerance of the default criterion.
    iteration : int
        Completed generation number.
    convergence_function : PopulationConvergence | None
        Custom criterion, or None for the default objective-range rule.
    convergence_options : Mapping[str, object]
        Keyword options passed to the custom criterion.
    optimum_candidate, optimum_candidate_previous : FloatArray, FloatArray | None
        Best design after and before this generation; None when unavailable.
    optimum_objective_value, optimum_objective_value_previous : float, float | None
        Best objective after and before this generation; None when unavailable.
    population, population_previous : FloatArray, FloatArray | None
        Population after and before this generation; None when unavailable.
    objective_value_population_previous : FloatArray | None
        Objective values of the previous population, or None.

    Returns
    -------
    bool
        True when the selected criterion reports convergence. The default rule measures
        population agreement, not optimality.
    """
    if convergence_function is None:
        return _population_converged(values, tolerance)
    state = PopulationState(
        iteration=iteration,
        optimum_candidate=optimum_candidate,
        optimum_candidate_previous=optimum_candidate_previous,
        optimum_objective_value=optimum_objective_value,
        optimum_objective_value_previous=optimum_objective_value_previous,
        population=population,
        population_previous=population_previous,
        objective_value_population=values,
        objective_value_population_previous=objective_value_population_previous,
    )
    return bool(convergence_function(state, **convergence_options))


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
    initial_rng_state: Mapping[str, Any],
) -> PopulationOptimizationResult:
    """Assemble a population result with best-point and generation histories.

    Return the best design with initial and final population arrays and retained history.
    The accounting decorator checks the feasibility of the best design.
    ``initial_rng_state`` is the bit-generator state of the method's generator before its
    first draw; the result keeps it so that a caller can replay the run.

    Parameters
    ----------
    problem : OptimizationProblem
        Solved problem.
    best_point : FloatArray
        Best observed design, shape (n_variables,).
    best_objective_value : float
        Evaluator scalar at ``best_point``.
    status : OptimizationStatus
        CONVERGED, STOPPED, or MAX_ITERATIONS. Only CONVERGED gives ``success`` True.
    evaluator : ObjectiveEvaluator
        Evaluator whose objective and constraint row counts the result reports; the accounting
        decorator later replaces them with the counts at the callback boundary.
    initial_point : FloatArray
        Best design of the initial population, shape (n_variables,).
    initial_objective_value : float
        Evaluator scalar at ``initial_point``.
    history : Sequence[IterationRecord]
        Retained generation records; the last record sets ``n_iterations``.
    initial_population, final_population : FloatArray
        Population rows, shape (n_population, n_variables).
    initial_values, final_values : FloatArray
        Objective values of these populations, shape (n_population,).
    initial_rng_state : Mapping[str, Any]
        Bit-generator state before the first random draw.

    Returns
    -------
    PopulationOptimizationResult
        Result before the final feasibility check of the accounting decorator.
    """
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
                else "Maximum iterations reached."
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
        initial_rng_state=initial_rng_state,
    )
