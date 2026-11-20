# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective with steepest descent.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It removes outward direction components at active bounds before the line
search. Direction normalization is optional and disabled by default. Bounds can be infinite.

At x_k, the solver evaluates g_k = grad(phi)(x_k), sets d_k = -pg_k, the negative projected
gradient, and chooses alpha_k by a bounded golden-section line search. The accepted point is
x_(k+1) = clip(x_k + alpha_k*d_k); a coordinate that lands within rounding of the bound ahead of
it is placed on that bound, so the next pass finds it blocked. The negative gradient gives the
direction of greatest local decrease in the Euclidean norm. Here phi is the ObjectiveEvaluator
scalar, including the configured scalarization and constraint terms. Finite differences use
probes inside the bounds. Caller-supplied gradients must differentiate the same scalar.

Stationarity requires no first-order decrease along directions permitted by the bounds. After
every gradient evaluation, before the line search, the solver measures the infinity norm of the
projected gradient pg, the gradient with blocked components set to zero. It reports CONVERGED
when the norm is at most gradient_tolerance * max(1, ||pg_0||_inf), with pg_0 at the initial
design. The default stopping test measures absolute objective change and does not establish
stationarity. When it fires, the next pass computes the gradient at the accepted design: the
stationarity test then gives CONVERGED, otherwise STALLED, which is not a success. This pass runs
also after the last permitted iteration.

If the line search rejects its step, the solver keeps the current design and reports
NO_FEASIBLE_STEP. If an accepted step cannot change the stored coordinates, the solver reports
NO_REPRESENTABLE_PROGRESS instead of convergence. When the evaluation budget denies a callback
batch, the solver returns the last accepted design with MAX_EVALUATIONS. Each retained record
stores the starting gradient and direction, followed by the accepted point and scalar value. The
value of an accepted point is the line-search trial at exactly that point when one exists.
LocalOptions and GradientIteration define the shared controls and record fields.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import steepest_descent
>>> result = steepest_descent(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first = result.history[0]
>>> np.allclose(first.starting_point, [0.0], atol=1e-12)
True
>>> np.allclose(first.gradient, [-2.0], atol=1e-5)
True

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

import numpy as np

from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.line_search import golden_section_search
from designoptpy.point.methods._gradient import (
    GradientFunction,
    LineSearch,
    _bounded_step_point,
    _budget_message,
    _evaluate_design,
    _first_trial_options,
    _gradient,
    _has_converged,
    _normalize_if_requested,
    _project_direction,
    _projected_gradient,
    _rejection_message,
    _single_initial_point,
    _TrialRecorder,
    _validated_line_search,
)
from designoptpy.point.options import LocalOptions
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import (
    ConvergenceFunction,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    ObjectiveEvaluation,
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

    The method uses one initial continuous design; bounds can be finite or outward infinite.
    After each gradient evaluation the solver tests stationarity first: CONVERGED when the projected
    gradient norm is at most ``options.gradient_tolerance * max(1, ||pg_0||_inf)``. Otherwise
    the line search uses the projected negative gradient. The default stop rule compares
    successive evaluator scalar values, which include configured objective and constraint terms.
    When that rule fires, the next pass computes the gradient at the accepted design and the
    stationarity test decides: CONVERGED, otherwise STALLED. A rejected line search keeps the
    current design and gives NO_FEASIBLE_STEP. A budget denial gives MAX_EVALUATIONS at the last
    accepted design.

    Projection removes direction components pointing outside an active bound.
    An active bound is a coordinate limit reached by the current design.
    The negative gradient gives greatest local decrease under Euclidean distance.
    The projected gradient, the gradient with blocked components zero, measures the
    first-order descent that the bounds still permit; its infinity norm is zero at a
    first-order stationary point. Testing it before every search is the textbook first-order
    stopping test (Nocedal and Wright) and costs no extra gradient.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, stop-rule, stationarity, finite-difference, and iteration
        controls; :class:`LocalOptions` defaults are used when omitted.
    line_search : LineSearch | None
        Optional ``(scalar, point, direction, maximum_step, *, starting_value,
        directional_derivative) -> LineSearchResult`` callback (:class:`LineSearch`). The solver
        passes the current scalar as ``starting_value`` and ``gradient @ direction`` as
        ``directional_derivative``, so an Armijo search such as
        ``functools.partial(backtracking_search, bounds=problem.bounds)`` evaluates only its
        trials. The callback must treat point and direction as read-only design vectors.
        It returns a finite step_size within ``[0, maximum_step]``; ``maximum_step`` is infinite
        on an unbounded ray. ``converged=True`` accepts the step. ``converged=False`` rejects it:
        the solver keeps the current design and stops with NO_FEASIBLE_STEP.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback.
        The callback differentiates the complete evaluator scalar, including configured
        scalarization and constraint terms. It returns one finite real component
        per design variable; the method flattens the result to shape ``(n_variables,)``.
        If omitted, the method uses bound-aware finite differences.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` stop rule that replaces the objective-change rule.
        ``state`` is a :class:`~designoptpy.point.ConvergenceState` with the iteration (from
        one), the accepted design ``point`` and the design ``starting_point`` before the
        iteration, their evaluator scalars, ``tolerance=options.objective_tolerance``, and
        ``constraints=None``. The rule runs only after a changed endpoint. A true return value
        requests a stop. The stationarity test of the next pass then decides between CONVERGED
        and STALLED. The final feasibility check can override that decision.

    Returns
    -------
    GradientOptimizationResult
        Final design and objective, termination status, evaluation counts, and
        retained gradient-descent transitions. ``counts.gradient`` includes the
        stationarity gradient of the pass after the stop rule fires. ``success`` is true only
        for CONVERGED at a feasible design. When the budget denies the initial evaluation, the
        result holds the initial design with a NaN objective and MAX_EVALUATIONS.
    """

    options = LocalOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    initial_value = float("nan")
    current_value = float("nan")
    current_record: ObjectiveEvaluation | None = None
    history: list[GradientIteration] = []
    completed_iterations = 0
    gradient_evaluations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    stationarity_scale: float | None = None
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    stagnant = False
    # Accepted step and slope of the previous iteration, for the adaptive first trial.
    previous_trial: tuple[float, float] | None = None
    try:
        current_value, current_record = _evaluate_design(
            evaluator, current, options.retain_evaluations
        )
        initial_value = current_value
        # After the stop rule fires, one more pass tests stationarity at the accepted design.
        while completed_iterations < options.max_iterations or stagnant:
            # Differentiate the scalar objective at the start of this step.
            gradient, gradient_record = _gradient(
                evaluator.scalar,
                current,
                options.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=current_value,
                typical_x=options.typical_x,
                objective_rows=evaluator.values,
                stencil=options.first_derivative_stencil,
                relative_points=options.gradient_relative_points,
                use_relative_step_size=options.use_relative_step_size,
                evaluation_batch_size=options.evaluation_batch_size,
                retain_record=options.retain_derivative_records,
            )
            gradient_evaluations += 1
            # Converge at first-order stationarity: a small projected gradient.
            projected_gradient, _ = _projected_gradient(gradient, current, problem.bounds)
            stationarity = float(np.linalg.norm(projected_gradient, ord=np.inf))
            final_norm = stationarity
            if stationarity_scale is None:
                stationarity_scale = max(1.0, stationarity)
            threshold = options.gradient_tolerance * stationarity_scale
            if stationarity <= threshold:
                status = OptimizationStatus.CONVERGED
                message = (
                    f"Projected gradient norm {stationarity:.3g} is within "
                    f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
                )
                break
            if stagnant:
                status = OptimizationStatus.STALLED
                message = (
                    f"Stop rule met, but the projected gradient norm {stationarity:.3g} exceeds "
                    f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
                )
                break
            iteration = completed_iterations + 1
            # Steepest descent: follow the negative projected gradient inside the box.
            direction, descent_fallback = _project_direction(
                -gradient, gradient, current, problem.bounds
            )
            direction = _normalize_if_requested(direction, options.normalize_direction)
            maximum_step = float(problem.bounds.maximum_step(current, direction)[0])
            trials = _TrialRecorder(evaluator, options.retain_evaluations)
            slope = float(gradient @ direction)
            search = (
                golden_section_search(
                    trials,
                    current,
                    direction,
                    maximum_step,
                    options=_first_trial_options(
                        options.line_search, options.adaptive_initial_step, previous_trial, slope
                    ),
                    starting_value=current_value,
                    bounds=problem.bounds,
                )
                if line_search is None
                else line_search(
                    trials,
                    current,
                    direction,
                    maximum_step,
                    starting_value=current_value,
                    directional_derivative=slope,
                )
            )
            search = _validated_line_search(search, maximum_step)
            rejected = not search.converged
            step_size = 0.0 if rejected else search.step_size
            next_point = _bounded_step_point(current, step_size, direction, problem.bounds)
            unchanged = np.array_equal(next_point, current)
            # Keep the current state after a rejected or unchanged step. Otherwise reuse the
            # search evaluation of exactly next_point, or evaluate it.
            if unchanged:
                next_value, next_record = current_value, current_record
            else:
                next_value, next_record = trials.value_at(next_point)
                # The criterion detects small progress; stationarity decides convergence.
                stagnant = _has_converged(
                    current,
                    next_point,
                    current_value,
                    next_value,
                    iteration,
                    options.objective_tolerance,
                    convergence_function,
                    relative_tolerance=options.objective_relative_tolerance,
                )
            # Record both ends of the step before advancing the current iterate.
            history.append(
                GradientIteration(
                    iteration=iteration,
                    point=next_point,
                    objective_value=next_value,
                    evaluation=next_record,
                    starting_point=current,
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    search_direction=direction if options.retain_derivatives else np.empty(0),
                    step_size=step_size,
                    line_search=search if options.retain_line_search else None,
                    descent_fallback=descent_fallback,
                    gradient_record=gradient_record,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            if step_size > 0.0:
                previous_trial = (step_size, slope)
            current, current_value, current_record = next_point, next_value, next_record
            if not unchanged:
                final_norm = None
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if rejected:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = _rejection_message(search)
                break
            if unchanged:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "The accepted nonstationary step cannot change stored coordinates."
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop is a normal termination at the last accepted design.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    return GradientOptimizationResult(
        problem=problem,
        point=current,
        objective_value=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=gradient_evaluations,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
    )
