"""Inspectable bounded coordinate pattern search.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
from numpy.random import default_rng

from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.options import PatternSearchOptions
from designopt.point.problem import ConstraintValues, FloatArray, OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    OptimizationStatus,
    PatternSearchIteration,
    PatternSearchResult,
)


def pattern_search(
    problem: OptimizationProblem, *, options: PatternSearchOptions | None = None
) -> PatternSearchResult:
    """Minimize a bounded scalar merit through adaptive coordinate polling.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : PatternSearchOptions | None
        Initial mesh, expansion/contraction, tolerance, iteration, evaluation,
        and polling controls; :class:`PatternSearchOptions` defaults are used
        when omitted.

    Returns
    -------
    PatternSearchResult
        Final design/objective/constraint residuals, termination status,
        evaluation counts, and mesh/poll history.

    """

    options = PatternSearchOptions() if options is None else options
    problem.require_continuous("pattern_search")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("pattern_search requires exactly one initial design.")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("pattern_search requires finite bounds.")
    generator = default_rng() if options.generator is None else options.generator
    evaluator = ObjectiveEvaluator(problem)
    current = problem.initial_design[0].copy()
    current_values, initial_records = evaluator.evaluate(current)
    current_fun = float(current_values[0])
    current_constraints = _constraints(initial_records[0].constraints)
    initial_fun = current_fun
    initial_x = current.copy()
    mesh_size = options.initial_mesh_size
    history: list[PatternSearchIteration] = []
    constraint_tolerance = 0.0 if problem.constraints is None else problem.constraints.tolerance
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."

    for iteration in range(1, options.max_iterations + 1):
        if evaluator.objective_evaluations >= options.max_evaluations:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break
        poll_points = _poll_points(problem, current, mesh_size)
        if poll_points.shape[0] == 0:
            status = OptimizationStatus.CONVERGED
            message = "No nonzero bounded poll direction remains."
            break
        if options.randomize_poll:
            poll_points = poll_points[generator.permutation(poll_points.shape[0])]
        remaining = options.max_evaluations - evaluator.objective_evaluations
        poll_points = poll_points[:remaining]
        poll_objectives: list[float] = []
        poll_violations: list[float] = []
        poll_constraints: list[ConstraintValues] = []
        accepted_index: int | None = None
        best_index: int | None = None
        for index, point in enumerate(poll_points):
            values, records = evaluator.evaluate(point)
            candidate_fun = float(values[0])
            candidate_constraints = _constraints(records[0].constraints)
            poll_objectives.append(candidate_fun)
            poll_constraints.append(candidate_constraints)
            poll_violations.append(float(candidate_constraints.violation()[0]))
            if _improves(
                candidate_fun,
                candidate_constraints,
                current_fun,
                current_constraints,
                options.objective_tolerance,
                constraint_tolerance,
            ):
                if best_index is None or _improves(
                    candidate_fun,
                    candidate_constraints,
                    poll_objectives[best_index],
                    poll_constraints[best_index],
                    options.objective_tolerance,
                    constraint_tolerance,
                ):
                    best_index = index
                if not options.complete_poll:
                    accepted_index = index
                    break
        if options.complete_poll:
            accepted_index = best_index
        evaluated_points = poll_points[: len(poll_objectives)]
        accepted = np.zeros(len(poll_objectives), dtype=bool)
        if accepted_index is not None:
            accepted[accepted_index] = True
            current = evaluated_points[accepted_index].copy()
            current_fun = poll_objectives[accepted_index]
            current_constraints = poll_constraints[accepted_index]
        history.append(
            PatternSearchIteration(
                iteration=iteration,
                best_x=current.copy(),
                best_fun=current_fun,
                mesh_size=mesh_size,
                poll_points=evaluated_points.copy(),
                poll_objectives=np.asarray(poll_objectives, dtype=np.float64),
                poll_violations=np.asarray(poll_violations, dtype=np.float64),
                accepted=accepted,
            )
        )
        mesh_size *= (
            options.mesh_expansion if accepted_index is not None else options.mesh_contraction
        )
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if mesh_size <= options.mesh_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "Mesh size is within tolerance."
            break
        if evaluator.objective_evaluations >= options.max_evaluations:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break

    feasible = bool(current_constraints.feasible(constraint_tolerance)[0])
    if not feasible and status in (
        OptimizationStatus.CONVERGED,
        OptimizationStatus.MAX_ITERATIONS,
        OptimizationStatus.MAX_EVALUATIONS,
    ):
        status = OptimizationStatus.INFEASIBLE
        message = "No feasible point was found; returning the least-violating poll point."
    return PatternSearchResult(
        problem=problem,
        x=current,
        fun=current_fun,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible,
        message=message,
        n_iterations=len(history),
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_x=initial_x,
        initial_fun=initial_fun,
        history=tuple(history),
        final_constraints=current_constraints,
    )


def _poll_points(problem: OptimizationProblem, current: FloatArray, mesh_size: float) -> FloatArray:
    """Return unique bounded positive and negative coordinate polls."""

    scale = mesh_size * problem.bounds.width
    points: list[FloatArray] = []
    for index, delta in enumerate(scale):
        if delta <= 0.0:
            continue
        for sign in (-1.0, 1.0):
            candidate = current.copy()
            candidate[index] += sign * delta
            candidate = problem.bounds.clip(candidate)[0]
            if not np.array_equal(candidate, current):
                points.append(candidate)
    if not points:
        return np.empty((0, problem.bounds.dimension), dtype=np.float64)
    return np.unique(np.vstack(points), axis=0)


def _constraints(value: ConstraintValues | None) -> ConstraintValues:
    """Normalize optional objective-evaluation constraints."""

    return ConstraintValues.empty(1) if value is None else value


def _improves(
    candidate_fun: float,
    candidate_constraints: ConstraintValues,
    current_fun: float,
    current_constraints: ConstraintValues,
    objective_tolerance: float,
    constraint_tolerance: float,
) -> bool:
    """Apply feasibility-first pattern-search ordering."""

    candidate_feasible = bool(candidate_constraints.feasible(constraint_tolerance)[0])
    current_feasible = bool(current_constraints.feasible(constraint_tolerance)[0])
    if candidate_feasible != current_feasible:
        return candidate_feasible
    if candidate_feasible:
        return candidate_fun < current_fun - objective_tolerance
    candidate_violation = float(candidate_constraints.violation(constraint_tolerance)[0])
    current_violation = float(current_constraints.violation(constraint_tolerance)[0])
    if candidate_violation < current_violation - np.finfo(np.float64).eps:
        return True
    return bool(
        np.isclose(candidate_violation, current_violation)
        and candidate_fun < current_fun - objective_tolerance
    )
