# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded steepest descent for a scalar objective.

Steepest descent follows the negative gradient, the direction of greatest local decrease in the
Euclidean norm. At the design x_k with gradient g_k, the direction is the negative projected
gradient ``d_k = -pg_k``, and a bounded line search selects the step ``alpha_k``. The new design
is ``x_(k+1) = clip(x_k + alpha_k * d_k)``. The method needs only first derivatives and makes
progress from a poor start. Its convergence is linear and slow when the curvature differs much
between directions, because the direction ignores curvature.

The bound handling, the stationarity test, the stop rule, and the descent fallback are shared
with the other gradient methods; :mod:`designoptpy.point.methods` explains them.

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
from designoptpy.point.options import LocalOptions, _check_options_type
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
    """Minimize a bounded problem with steepest descent.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design. Bounds can be finite or outward infinite.
    options : LocalOptions | None
        Solver controls; None uses the :class:`LocalOptions` defaults.
    line_search : LineSearch | None
        Optional search callback (:class:`LineSearch`). None uses golden-section search with
        ``options.line_search``.
    gradient_function : GradientFunction | None
        Optional gradient callback (:data:`GradientFunction`). None uses bound-aware finite
        differences.
    convergence_function : ConvergenceFunction | None
        Optional ``(state) -> bool`` rule that replaces the objective-change stop rule. It
        receives a :class:`~designoptpy.point.ConvergenceState` with
        ``tolerance=options.objective_tolerance`` and ``constraints=None``, only after a step
        that moved the design. A True return requests the stationarity pass.

    Returns
    -------
    GradientOptimizationResult
        Final design, status, counts, and the retained transitions. ``counts.gradient``
        includes the gradient of the stationarity pass. When the budget denies the initial
        evaluation, the result holds the initial design with a NaN objective.

    Raises
    ------
    TypeError
        ``options`` is not exactly a :class:`LocalOptions`, for example a
        :class:`~designoptpy.point.ModifiedNewtonOptions`.
    """

    options = LocalOptions() if options is None else options
    _check_options_type(options, LocalOptions)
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
    # Merit value at the start of the previous iteration, for the adaptive first trial.
    previous_value: float | None = None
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
                        options.line_search,
                        options.adaptive_initial_step,
                        previous_value,
                        current_value,
                        slope,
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
            previous_value = current_value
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
