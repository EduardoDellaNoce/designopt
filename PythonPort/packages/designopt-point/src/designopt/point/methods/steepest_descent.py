"""Minimize a bounded scalar objective with steepest descent.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It removes outward direction components at active bounds before the line
search. Direction normalization is optional and disabled by default.

At x_k, evaluate g_k = grad(phi)(x_k), set d_k = -g_k, and choose alpha_k by a bounded
golden-section line search. The accepted point is x_(k+1) = clip(x_k + alpha_k*d_k). The negative
gradient gives the direction of greatest local decrease in the Euclidean norm. Here phi is the
ObjectiveEvaluator scalar, including the configured scalarization and constraint terms. Finite
differences use probes inside the bounds. Caller-supplied gradients must differentiate the same
scalar.

The default stopping test measures absolute objective change. It does not establish stationarity.
Stationarity requires no first-order decrease along directions permitted by the bounds. When the
objective-change test fires, the solver computes one more gradient g at the accepted design x. It
reports CONVERGED only if the infinity norm of the projected gradient mapping x - clip(x - g) is at
most gradient_tolerance; otherwise it reports STALLED, which is not a success. This mapping is zero
exactly when no bound-feasible first-order descent remains. A zero projected descent direction ends
the search as converged before a step is taken. If the line search fails and returns a zero step,
the solver reports NO_FEASIBLE_STEP. If an accepted step cannot change the stored coordinates, the
solver reports NO_REPRESENTABLE_PROGRESS instead of convergence. Each retained record stores the
starting gradient and direction, followed by the accepted point and scalar value. LocalOptions and
GradientIteration define the shared controls and record fields.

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
from designopt.point.line_search import golden_section_search
from designopt.point.methods._gradient import (
    ConvergenceFunction,
    GradientFunction,
    LineSearch,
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

    Use one initial continuous design with finite lower and upper bounds. The line search uses the
    projected negative gradient. The default stop rule compares successive evaluator scalar values,
    which include configured objective and constraint terms. When that rule fires, one more
    gradient decides the status: CONVERGED if the projected gradient norm is at most
    ``options.gradient_tolerance``, otherwise STALLED.

    Projection removes direction components pointing outside an active bound.
    An active bound is a coordinate limit reached by the current design.
    The negative gradient gives greatest local decrease under Euclidean distance.
    The projected gradient mapping ``x - clip(x - g)`` measures the first-order descent that the
    bounds still permit; its infinity norm is zero at a first-order stationary point.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, stop-rule, stationarity, and iteration controls;
        :class:`LocalOptions` defaults are used when omitted.
    line_search : LineSearch | None
        Optional ``(scalar, point, direction, maximum_step) -> LineSearchResult``
        callback. Treat point and direction as read-only design vectors.
        Return a finite step_size within ``[0, maximum_step]``.
        The selected multiplier is used even if the search reports nonconvergence.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback.
        Differentiate the complete evaluator scalar, including configured
        scalarization and constraint terms. Return one finite real component
        per design variable; the result is flattened to shape ``(n_variables,)``.
        If omitted, use bound-aware finite differences.
    convergence_function : ConvergenceFunction | None
        Optional ``(previous_value, next_value, iteration) -> bool`` callback that replaces
        the objective-change rule. Values are consecutive evaluator scalars; iteration starts
        at one. Return true to request a stop. The projected-gradient check then decides
        between CONVERGED and STALLED. Search-failure and final feasibility checks can override
        that decision.

    Returns
    -------
    GradientOptimizationResult
        Final design and objective, termination status, evaluation counts, and
        retained gradient-descent transitions. ``counts.gradient`` includes the
        stationarity gradient when the stop rule fires. ``success`` is true only for
        CONVERGED at a feasible design.
    """

    options = LocalOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_value = evaluator.scalar(current)
    current_value = initial_value
    history: list[GradientIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    gradient_evaluations = 0
    for iteration in range(1, options.max_iterations + 1):
        # Differentiate the scalar objective at the start of this step.
        gradient = _gradient(
            evaluator.scalar,
            current,
            options.gradient_step,
            gradient_function,
            problem.bounds,
            value_at_point=current_value,
        )
        gradient_evaluations += 1
        direction = -gradient
        # Keep the search ray inside the box before selecting a step length.
        direction, descent_fallback = _project_direction(
            direction, gradient, current, problem.bounds
        )
        direction = _normalize_if_requested(direction, options.normalize_direction)
        # A zero projected direction means no first-order decrease is possible: stationarity.
        if not np.any(direction):
            status = OptimizationStatus.CONVERGED
            message = "No bound-feasible first-order descent direction remains."
            break
        maximum_step = float(problem.bounds.maximum_step(current, direction)[0])
        search = (
            golden_section_search(
                evaluator.scalar,
                current,
                direction,
                maximum_step,
                options=options.line_search,
                starting_value=current_value,
            )
            if line_search is None
            else line_search(evaluator.scalar, current, direction, maximum_step)
        )
        search = _validated_line_search(search, maximum_step)
        next_point = problem.bounds.clip(current + search.step_size * direction)[0]
        next_values, records = evaluator.evaluate(next_point)
        next_value = float(next_values[0])
        unchanged = np.array_equal(next_point, current)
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
                descent_fallback=descent_fallback,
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
        if unchanged and search.step_size == 0.0 and not search.converged:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Line search failed to find an improving feasible step."
            break
        if unchanged:
            status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
            message = "The accepted nonstationary step cannot change stored coordinates."
            break
        if converged:
            # The stop rule measures progress only. One more gradient at the accepted
            # design decides whether the stop is also first-order stationary.
            final_gradient = _gradient(
                evaluator.scalar,
                current,
                options.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_value,
            )
            gradient_evaluations += 1
            projected_mapping = current - problem.bounds.clip(current - final_gradient)[0]
            stationarity = float(np.linalg.norm(projected_mapping, ord=np.inf))
            if stationarity <= options.gradient_tolerance:
                status = OptimizationStatus.CONVERGED
                message = "Stop rule met and projected gradient is within gradient_tolerance."
            else:
                status = OptimizationStatus.STALLED
                message = (
                    "Stop rule met, but the projected gradient norm "
                    f"{stationarity:.3g} exceeds gradient_tolerance."
                )
            break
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
            gradient=gradient_evaluations,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_value,
        history=tuple(history),
    )
