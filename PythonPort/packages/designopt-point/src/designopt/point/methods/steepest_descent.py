"""Bounded steepest descent with an inspectable step history.

At x_k, evaluate g_k = grad(phi)(x_k), set d_k = -g_k, and choose
alpha_k by a bounded golden-section line search. The accepted point is
x_(k+1) = clip(x_k + alpha_k*d_k). Before searching, outward components at
active bounds are removed; direction normalization is optional (off by default).

Here phi is ObjectiveEvaluator's scalar, including configured scalarization
and constraint terms. Gradients default to bound-aware finite differences;
injected gradients must differentiate that same scalar. The default stopping
test is absolute objective change, not a certificate of stationarity. A zero
step with a remaining projected descent direction reports NO_FEASIBLE_STEP.

History stores the gradient and direction at starting_point, and the accepted point
and scalar value in point and objective_value. Shared LocalOptions and GradientIteration
describe the common gradient-method contract in options.py and results.py.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import steepest_descent
>>> result = steepest_descent(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first = result.history[0]
>>> np.allclose(first.starting_point, [0.0], atol=1e-12)
True
>>> np.allclose(first.gradient, [-2.0], atol=1e-5)
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._gradient import (
    ConvergenceFunction,
    GradientFunction,
    LineSearch,
    _default_line_search,
    _gradient,
    _has_converged,
    _normalize_if_requested,
    _project_direction,
    _single_initial_point,
    _validated_line_search,
)
from designopt.point.options import LocalOptions
from designopt.point.problem import OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    OptimizationStatus,
    _retain_history,
)


@account_evaluations
def steepest_descent(
    problem: OptimizationProblem,
    *,
    options: LocalOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using steepest descent.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, convergence, and iteration controls;
        :class:`LocalOptions` defaults are used when omitted.
    line_search : LineSearch | None
        Line-search callback used to choose a step length.
    gradient_function : GradientFunction | None
        Optional analytic objective-gradient callback.
    convergence_function : ConvergenceFunction | None
        Optional callback implementing a custom convergence criterion.

    Returns
    -------
    GradientOptimizationResult
        Final design/objective, termination status, evaluation counts, and one
        gradient-descent trace record per completed iteration.

    """

    options = LocalOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_value = evaluator.scalar(current)
    current_value = initial_value
    history: list[GradientIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        # Differentiate the scalar objective at the start of this step.
        gradient = _gradient(
            evaluator.scalar, current, options.gradient_step, gradient_function, problem.bounds
        )
        direction = -gradient
        # Keep the search ray inside the box before selecting a step length.
        direction = _project_direction(direction, gradient, current, problem.bounds)
        direction = _normalize_if_requested(direction, options.normalize_direction)
        maximum_step = float(problem.bounds.maximum_step(current, direction)[0])
        search = (
            _default_line_search(
                evaluator.scalar, current, direction, maximum_step, options=options
            )
            if line_search is None
            else line_search(evaluator.scalar, current, direction, maximum_step)
        )
        search = _validated_line_search(search, maximum_step)
        next_point = problem.bounds.clip(current + search.step_size * direction)[0]
        next_values, records = evaluator.evaluate(next_point)
        next_value = float(next_values[0])
        # Record both ends of the step before advancing the current iterate.
        history.append(
            GradientIteration(
                iteration=iteration,
                point=next_point,
                objective_value=next_value,
                evaluation=records[0] if options.retain_evaluations else None,
                starting_point=current,
                gradient=gradient if options.retain_derivatives else np.empty(0),
                search_direction=direction if options.retain_derivatives else np.empty(0),
                step_size=search.step_size,
                line_search=search if options.retain_line_search else None,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        # The default test measures objective change, not gradient stationarity.
        converged = _has_converged(
            current_value,
            next_value,
            iteration,
            options.objective_tolerance,
            convergence_function,
        )
        current, current_value = next_point, next_value
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if (
            converged
            and search.step_size == 0.0
            and np.linalg.norm(_project_direction(-gradient, gradient, current, problem.bounds))
            > options.objective_tolerance
        ):
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Line search failed to find an improving feasible step."
            break
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "Objective change is within tolerance."
            break
    if problem.constraints is not None:
        feasible = bool(problem.constraints.evaluate(current).feasible()[0])
        evaluator.constraint_evaluations += 1
        if status is OptimizationStatus.CONVERGED and not feasible:
            status = OptimizationStatus.INFEASIBLE
            message = "The final design violates constraints."
    return GradientOptimizationResult(
        problem=problem,
        point=current,
        objective_value=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=history[-1].iteration if history else 0,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_value,
        history=tuple(history),
    )
