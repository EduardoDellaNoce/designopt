"""Bounded sampling optimization with batched threshold termination.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from numpy.random import Generator, default_rng

from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.options import SamplingOptions
from designopt.point.problem import ConstraintValues, OptimizationProblem, as_points
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationStatus,
    SamplingResult,
)

type SamplingFunction = Callable[
    [OptimizationProblem, int, Generator, Mapping[str, object]], object
]


def sampling_optimization(
    problem: OptimizationProblem,
    *,
    options: SamplingOptions | None = None,
    sampling_function: SamplingFunction | None = None,
    sampling_options: Mapping[str, object] | None = None,
) -> SamplingResult:
    """Evaluate supplied or sampled points and return the best feasible point.

    A sampler receives ``(problem, remaining_count, generator, options)`` and
    returns exactly ``remaining_count`` sample-major points.  Explicit keyword
    arguments override the corresponding values stored in :class:`SamplingOptions`.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : SamplingOptions | None
        Sample count, feasibility tolerance, and random-generator controls;
        :class:`SamplingOptions` defaults are used when omitted.
    sampling_function : SamplingFunction | None
        Callback used to generate candidate design points.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded to the sampling callback.

    Returns
    -------
    SamplingResult
        Best feasible sampled design, all evaluated points/objectives/
        constraints, evaluation counts, and one recorded sampling iteration.

    """

    # Explicit points intentionally form an evaluation sweep: continuous points
    # can lie outside bounds and override the random-sampling budget. Integer
    # metadata instead requests projection to the feasible integer lattice.
    options = SamplingOptions() if options is None else options
    generator = default_rng() if options.generator is None else options.generator
    sampler = options.sampling_function if sampling_function is None else sampling_function
    sampler_options = options.sampling_options if sampling_options is None else sampling_options
    sampler_arguments = {} if sampler_options is None else dict(sampler_options)
    if options.points is not None:
        points = as_points(options.points, dimension=problem.bounds.dimension)
        if problem.has_integer_variables:
            points = problem.project(points)
    else:
        if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
            np.isfinite(problem.bounds.upper)
        ):
            raise ValueError("random sampling requires finite bounds.")
        if problem.initial_design.shape[0] > options.max_evaluations:
            raise ValueError("initial designs cannot exceed max_evaluations.")
        remaining = options.max_evaluations - problem.initial_design.shape[0]
        sampled = (
            generator.uniform(
                problem.bounds.lower,
                problem.bounds.upper,
                size=(remaining, problem.bounds.dimension),
            )
            if sampler is None
            else np.asarray(
                sampler(problem, remaining, generator, sampler_arguments),
                dtype=np.float64,
            )
        )
        if sampled.shape != (remaining, problem.bounds.dimension):
            raise ValueError(
                "sampling_function must return remaining_count rows and one column "
                "per design variable."
            )
        if not np.all(np.isfinite(sampled)):
            raise ValueError("sampling_function returned non-finite values.")
        points = problem.project(np.vstack((problem.initial_design, sampled)))
    sample_count = points.shape[0]
    batch_size = options.batch_size or (
        sample_count
        if not np.isfinite(options.objective_threshold)
        else int(np.ceil(np.sqrt(sample_count)))
    )
    evaluator = ObjectiveEvaluator(problem)
    objectives = np.full(sample_count, np.nan)
    inequality_parts: list[np.ndarray] = []
    equality_parts: list[np.ndarray] = []
    evaluated_count = 0
    best_index = 0
    best_feasible = False
    history: list[IterationRecord] = []
    status = OptimizationStatus.MAX_EVALUATIONS
    for iteration, start in enumerate(range(0, sample_count, batch_size), start=1):
        end = min(start + batch_size, sample_count)
        values, records = evaluator.evaluate(points[start:end])
        objectives[start:end] = values
        batch_constraints = records[0].constraints
        if batch_constraints is None:
            batch_values = ConstraintValues.empty(end - start)
        else:
            inequality = np.vstack(
                [
                    record.constraints.inequality
                    for record in records
                    if record.constraints is not None
                ]
            )
            equality = np.vstack(
                [
                    record.constraints.equality
                    for record in records
                    if record.constraints is not None
                ]
            )
            batch_values = ConstraintValues(inequality, equality)
        inequality_parts.append(batch_values.inequality)
        equality_parts.append(batch_values.equality)
        evaluated_count = end
        feasible = batch_values.feasible(
            problem.constraints.tolerance if problem.constraints is not None else 0.0
        )
        valid = feasible if np.any(feasible) else np.ones(end - start, dtype=bool)
        candidates = np.flatnonzero(valid)
        candidate = int(candidates[np.argmin(values[valid])])
        candidate_feasible = bool(feasible[candidate])
        if (
            start == 0
            or (candidate_feasible and not best_feasible)
            or (candidate_feasible == best_feasible and values[candidate] < objectives[best_index])
        ):
            best_index = start + candidate
            best_feasible = candidate_feasible
        history.append(
            IterationRecord(
                iteration=iteration,
                best_x=points[best_index].copy(),
                best_fun=float(objectives[best_index]),
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if (
            np.isfinite(options.objective_threshold)
            and best_feasible
            and objectives[best_index] <= options.objective_threshold
        ):
            status = OptimizationStatus.OBJECTIVE_THRESHOLD
            break
    evaluated_points = points[:evaluated_count].copy()
    evaluated_objectives = objectives[:evaluated_count].copy()
    evaluated_constraints = ConstraintValues(np.vstack(inequality_parts), np.vstack(equality_parts))
    if (
        status is OptimizationStatus.MAX_EVALUATIONS
        and not best_feasible
        and problem.constraints is not None
    ):
        status = OptimizationStatus.INFEASIBLE
    success = status is not OptimizationStatus.STOPPED and (
        best_feasible or problem.constraints is None
    )
    return SamplingResult(
        problem=problem,
        x=evaluated_points[best_index].copy(),
        fun=float(evaluated_objectives[best_index]),
        status=status,
        success=success,
        message=(
            "Objective threshold reached by a feasible point."
            if status is OptimizationStatus.OBJECTIVE_THRESHOLD
            else (
                "Stopped by callback."
                if status is OptimizationStatus.STOPPED
                else (
                    "No feasible point was found; returning the unconstrained sample minimum."
                    if status is OptimizationStatus.INFEASIBLE
                    else "Evaluation budget exhausted."
                )
            )
        ),
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_x=evaluated_points[0].copy(),
        initial_fun=float(evaluated_objectives[0]),
        history=tuple(history),
        evaluated_points=evaluated_points,
        evaluated_objectives=evaluated_objectives,
        evaluated_constraints=evaluated_constraints,
    )
