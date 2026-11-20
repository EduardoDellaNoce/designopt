# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective with nonlinear conjugate gradients.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It reuses the preceding search direction, with a coefficient computed from the
current and previous projected gradients. Bounds can be infinite.

At x_k let pg_k be the projected gradient: the gradient with each blocked component set to zero.
A component is blocked when x_k lies at that bound and -g_k points out of the box. The first
direction is -pg_0. Subsequently beta_k = (||pg_k|| / ||pg_(k-1)||)**2, the Fletcher--Reeves
coefficient, and d_k = -pg_k + beta_k*d_(k-1). The coefficient becomes zero, a restart, when the
blocked set changes or when the bound-projected d_k is not a descent direction; the step then
uses -pg_k. A custom conjugacy_coefficient_function can replace the Fletcher--Reeves formula; it
receives the projected gradients. At the first iteration the previous projected gradient is a
zero vector, and the first step always restarts; the Fletcher--Reeves value there is zero.

The preceding direction d_(k-1) is the direction after bound projection and before optional
normalization. The Fletcher--Reeves coefficient assumes that unnormalized scale: on a quadratic
with exact line searches, it makes successive directions conjugate. Normalization therefore
rescales only the copy passed to the line search, and the line-search multiplier absorbs the
scale.

The projected gradients keep the blocked components out of the coefficient. A large blocked
component in a full-gradient coefficient keeps beta near one and repeats the previous direction,
so the search stalls at the bound. When the blocked set changes, the free subspace changes and the
previous direction is no longer conjugate there, so the method restarts; this is the standard
projected conjugate-gradient rule.

Golden-section search selects a step along the feasible ray. The gradient differentiates the
ObjectiveEvaluator scalar, including configured constraint terms. Stationarity requires no
first-order decrease along directions permitted by the bounds. After every gradient evaluation,
before the line search, the solver reports CONVERGED when ||pg_k||_inf is at most
gradient_tolerance * max(1, ||pg_0||_inf). The default stopping test measures absolute objective
change and does not prove stationarity or global optimality. When it fires, the next pass decides
the status by the stationarity test: CONVERGED, otherwise STALLED, which is not a success.

A rejected line search keeps the current design and reports NO_FEASIBLE_STEP. An accepted step
that cannot change the stored coordinates reports NO_REPRESENTABLE_PROGRESS. A budget denial
reports MAX_EVALUATIONS at the last accepted design. Each retained record stores starting_point,
its gradient, the final direction, and the accepted endpoint point, with the raw and the
effective conjugacy coefficients.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import conjugate_gradient
>>> result = conjugate_gradient(problem)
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

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, as_float_array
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
from designoptpy.point.problem import OptimizationProblem, _as_real_scalar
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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConjugateGradientIteration(GradientIteration):
    """Gradient iteration with the raw and the effective conjugacy coefficient.

    The record describes one transition and separates the coefficient rule from bound
    projection. The effective coefficient multiplies the preceding unnormalized direction. It is
    the raw callback value, or zero on the first step and after a restart. With
    ``normalize_direction=True`` the retained ``search_direction`` is the unit-length line-search
    copy, while the recurrence uses the unnormalized direction.

    Attributes
    ----------
    conjugacy_coefficient : float
        Raw value of ``conjugacy_coefficient_function`` for the current and previous projected
        gradients. On the first step the previous projected gradient is a zero vector, so the
        Fletcher--Reeves value is zero.
    effective_coefficient : float
        Coefficient that multiplied the preceding direction. Zero on the first step and after a
        restart.
    restarted : bool
        Whether a previous direction existed and the effective coefficient was forced to zero,
        because the blocked set changed or because the bound-projected conjugate direction
        failed the descent check (the descent fallback).
    """

    conjugacy_coefficient: float = 0.0
    effective_coefficient: float = 0.0
    restarted: bool = False


ConjugacyCoefficientFunction = Callable[[FloatArray, FloatArray], float]


def _scaled_norm(vector: FloatArray) -> float:
    """Return the Euclidean norm without squaring extreme components.

    The function divides by the largest absolute component before the norm, then multiplies back.
    This keeps components above about ``1e154`` from overflowing and tiny components from
    underflowing.

    Parameters
    ----------
    vector : FloatArray
        Finite vector.

    Returns
    -------
    float
        Euclidean norm; zero for a zero vector.
    """
    scale = float(np.max(np.abs(vector), initial=0.0))
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    return scale * float(np.linalg.norm(vector / scale))


def fletcher_reeves_coefficient(current_gradient: object, previous_gradient: object) -> float:
    """Return the Fletcher--Reeves nonlinear conjugacy coefficient.

    The function returns ``(||g_k|| / ||g_(k-1)||)**2``, the squared ratio of the current and the
    previous gradient norms, which sets the contribution of the preceding direction. It returns
    zero when the ratio is NaN or infinite, for example for a zero previous gradient; the method
    then restarts with steepest descent.

    The coefficient is a dimensionless ratio, so it does not depend on the objective scale. The
    norm ratio, unlike a ratio of squared norms, does not overflow for components above about
    ``1e154``. No absolute threshold is applied, so conjugacy also holds at small gradient
    norms.

    Parameters
    ----------
    current_gradient : object
        Gradient vector at the current iterate; the solver passes the projected gradient.
    previous_gradient : object
        Gradient vector at the preceding iterate, used in the denominator of the ratio.

    Returns
    -------
    float
        Squared ratio of the current to the previous gradient norm, or ``0.0`` when that ratio
        is NaN or infinite.
    """

    current = as_float_array(current_gradient, name="current_gradient").reshape(-1)
    previous = as_float_array(previous_gradient, name="previous_gradient").reshape(-1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = float((np.float64(_scaled_norm(current)) / _scaled_norm(previous)) ** 2)
    return value if np.isfinite(value) else 0.0


@account_evaluations
def conjugate_gradient(
    problem: OptimizationProblem,
    *,
    options: LocalOptions | None = None,
    conjugacy_coefficient_function: ConjugacyCoefficientFunction = fletcher_reeves_coefficient,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using nonlinear conjugate gradients.

    The method uses one initial continuous design; bounds can be finite or outward infinite.
    After each gradient evaluation the solver tests stationarity first: CONVERGED when the projected
    gradient norm is at most ``options.gradient_tolerance * max(1, ||pg_0||_inf)``. Otherwise the
    Fletcher--Reeves recurrence combines the negative projected gradient with the preceding
    direction. A changed blocked set or a failed descent check after bound projection restarts
    the recurrence before the bounded line search. When the stop rule fires, the next pass
    decides the status by the stationarity test: CONVERGED, otherwise STALLED. A rejected line
    search keeps the current design and gives NO_FEASIBLE_STEP. A budget denial gives
    MAX_EVALUATIONS at the last accepted design.

    A recurrence computes the new direction from the preceding direction.
    The conjugacy coefficient weights that preceding direction.
    Projection removes components pointing outside a reached bound.
    The recurrence keeps the unnormalized projected direction; ``normalize_direction`` rescales
    only the line-search copy.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, stop-rule, stationarity, finite-difference, and iteration
        controls; :class:`LocalOptions` defaults are used when omitted.
    conjugacy_coefficient_function : ConjugacyCoefficientFunction
        Callback computing the conjugacy coefficient from the current and previous projected
        gradient vectors. Defaults to the Fletcher--Reeves formula. On the first step the
        previous projected gradient is a zero vector; the step restarts whatever the callback
        returns, and the record keeps the raw value.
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
        Final design/objective, termination status, evaluation counts, and
        conjugate-gradient direction history. Each retained ``search_direction`` is the
        line-search direction, normalized when requested. ``counts.gradient`` includes the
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
    # A zero previous projected gradient and an unknown previous blocked set make the first
    # iteration a restart along the negative projected gradient.
    previous_projected_gradient: FloatArray = np.zeros_like(current)
    previous_blocked: BoolArray | None = None
    previous_direction: FloatArray | None = None
    history: list[ConjugateGradientIteration] = []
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
            projected_gradient, blocked = _projected_gradient(gradient, current, problem.bounds)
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
            # Weight the previous direction by the coefficient of the projected gradients.
            # A changed blocked set restarts the method on the new free subspace; the unknown
            # blocked set of the first iteration also restarts it.
            conjugacy_coefficient = _as_real_scalar(
                conjugacy_coefficient_function(projected_gradient, previous_projected_gradient),
                name="conjugacy_coefficient_function",
            )
            active_set_changed = previous_blocked is not None and not np.array_equal(
                blocked, previous_blocked
            )
            effective_coefficient = (
                0.0 if previous_blocked is None or active_set_changed else conjugacy_coefficient
            )
            direction = -projected_gradient
            if effective_coefficient != 0.0 and previous_direction is not None:
                direction = direction + effective_coefficient * previous_direction
            # Keep the search ray inside the box. A non-descent result falls back to the
            # negative projected gradient, which also restarts the recurrence.
            direction, descent_fallback = _project_direction(
                direction, gradient, current, problem.bounds
            )
            if descent_fallback:
                effective_coefficient = 0.0
            restarted = previous_direction is not None and (active_set_changed or descent_fallback)
            # The recurrence needs the direction at its own scale. Normalize only the line-search
            # copy; the line-search multiplier absorbs the scale.
            recurrence_direction = direction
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
                ConjugateGradientIteration(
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
                    conjugacy_coefficient=float(conjugacy_coefficient),
                    effective_coefficient=float(effective_coefficient),
                    restarted=restarted,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            if step_size > 0.0:
                previous_trial = (step_size, slope)
            # Keep the projected gradient, the blocked set, and the unnormalized direction.
            previous_projected_gradient = projected_gradient
            previous_blocked = blocked
            previous_direction = recurrence_direction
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
