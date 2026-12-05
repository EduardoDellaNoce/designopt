# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded nonlinear conjugate gradients for a scalar objective.

Conjugate gradient adds a multiple of the previous direction to the negative gradient. On a
convex quadratic with exact line searches, the Fletcher--Reeves coefficient makes successive
directions conjugate, so the method converges in at most n steps for n variables. On a general
objective, it needs only first derivatives and little memory, and it is usually faster than
steepest descent.

At the design x_k, the direction is ``d_k = -pg_k + beta_k * d_(k-1)``, with the projected
gradient ``pg_k`` and the Fletcher--Reeves coefficient ``beta_k = (||pg_k|| / ||pg_(k-1)||)**2``.
A custom coefficient function can replace this formula.

Bounds change the recurrence in three ways:

- The coefficient uses projected gradients. A large blocked component in a full-gradient
  coefficient keeps beta near one and repeats the previous direction, so the search stalls at
  the bound.
- The method restarts (``beta_k = 0``, so ``d_k = -pg_k``) when the blocked set changes, because
  the previous direction is no longer conjugate in the new free subspace. The first step also
  restarts. This is the standard projected conjugate-gradient rule.
- A projected direction that is not a descent direction also restarts the recurrence, through
  the descent fallback.

The recurrence keeps ``d_(k-1)`` after the bound projection and before the optional
normalization, because the coefficient assumes that scale. Normalization rescales only the copy
that the line search receives.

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
>>> from designoptpy.point import conjugate_gradient
>>> result = conjugate_gradient(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first = result.history[0]
>>> np.allclose(first.starting_point, [0.0], atol=1e-12)
True
>>> np.allclose(first.gradient, [-2.0], atol=1e-5)
True
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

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
from designoptpy.point.options import LocalOptions, _check_options_type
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

    With ``normalize_direction=True`` the retained ``search_direction`` is the unit-length
    line-search copy; the recurrence uses the unnormalized direction.

    Attributes
    ----------
    conjugacy_coefficient : float
        Raw value of ``conjugacy_coefficient_function``. The Fletcher--Reeves value of the first
        step is zero, because its previous projected gradient is a zero vector.
    effective_coefficient : float
        Coefficient that multiplied the previous unnormalized direction: the raw value, or zero
        on the first step and after a restart.
    restarted : bool
        True when a previous direction existed and the coefficient was set to zero, because the
        blocked set changed or the descent fallback replaced the direction. False on the first
        step.
    """

    conjugacy_coefficient: float = 0.0
    effective_coefficient: float = 0.0
    restarted: bool = False


ConjugacyCoefficientFunction = Callable[[FloatArray, FloatArray], float]


def _scaled_norm(vector: FloatArray) -> float:
    """Return the Euclidean norm of a finite vector without overflow or underflow.

    Division by the largest absolute component before the norm keeps components above about
    ``1e154`` from overflowing and tiny components from underflowing.
    """
    scale = float(np.max(np.abs(vector), initial=0.0))
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    return scale * float(np.linalg.norm(vector / scale))


def fletcher_reeves_coefficient(current_gradient: ArrayLike, previous_gradient: ArrayLike) -> float:
    """Return the Fletcher--Reeves coefficient ``(||g_k|| / ||g_(k-1)||)**2``.

    The coefficient is a dimensionless ratio, so it does not depend on the objective scale, and
    no absolute threshold limits it at small gradient norms. The ratio of norms, unlike a ratio
    of squared norms, does not overflow for components above about ``1e154``.

    Parameters
    ----------
    current_gradient : ArrayLike
        Gradient vector at the current iterate; the solver passes the projected gradient.
    previous_gradient : ArrayLike
        Gradient vector at the previous iterate, same length.

    Returns
    -------
    float
        The coefficient, at least 0. It is ``0.0`` when the ratio is NaN or infinite, for
        example for a zero previous gradient, so the method restarts.

    Examples
    --------
    >>> fletcher_reeves_coefficient([1.0, 0.0], [2.0, 0.0])
    0.25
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
    """Minimize a bounded problem with nonlinear conjugate gradients.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design. Bounds can be finite or outward infinite.
    options : LocalOptions | None
        Solver controls; None uses the :class:`LocalOptions` defaults.
    conjugacy_coefficient_function : ConjugacyCoefficientFunction
        ``(current, previous) -> float`` coefficient of the current and the previous projected
        gradient. The first step restarts whatever it returns; its previous projected gradient
        is a zero vector.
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
        Final design, status, counts, and the retained :class:`ConjugateGradientIteration`
        records. ``counts.gradient`` includes the gradient of the stationarity pass. When the
        budget denies the initial evaluation, the result holds the initial design with a NaN
        objective.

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
            previous_value = current_value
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
