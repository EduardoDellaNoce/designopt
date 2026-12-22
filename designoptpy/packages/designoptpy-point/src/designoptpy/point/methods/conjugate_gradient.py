# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded nonlinear conjugate gradients for a scalar objective.

At each design, the direction is ``d_k = -g_k + beta_k * d_(k-1)`` for projected gradient
``g_k``. On a strictly convex quadratic without active bounds, exact line searches make all
built-in formulas agree. The directions are conjugate, meaning ``d_i @ H @ d_j = 0`` for
distinct directions and Hessian H. Each step therefore preserves the minima along earlier
directions. In exact arithmetic the method needs at most one step per variable.

On other smooth objectives the formulas differ. Fletcher--Reeves, Polak--Ribière+ and
Hestenes--Stiefel assume strong Wolfe steps. For Fletcher--Reeves the usual descent argument
requires a curvature fraction below one half. Dai--Yuan assumes standard Wolfe steps.
Hager--Zhang pairs its descent formula with an approximate Wolfe search. The solver allows
other combinations. A bound can truncate a step before the curvature condition holds.
The projected-gradient test gives first-order evidence only. See
:mod:`designoptpy.point.methods` for the merit, stationarity test and stop rule.

The recurrence uses the previous projected direction before normalization. Only the line
search sees the normalized copy. A change of blocked coordinates changes the free subspace,
so the solver restarts with the negative projected gradient. It also starts this way and
falls back to this direction if the projected recurrence fails to give descent.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import ConjugateGradientOptions, conjugate_gradient, strong_wolfe_search
>>> options = ConjugateGradientOptions(beta="polak-ribiere-plus", restart="powell")
>>> result = conjugate_gradient(problem, options=options, line_search=strong_wolfe_search)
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
from functools import partial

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
    _has_converged,
    _LineGradients,
    _normalize_if_requested,
    _project_direction,
    _projected_gradient,
    _rejection_message,
    _single_initial_point,
    _TrialRecorder,
    _validated_line_search,
)
from designoptpy.point.options import ConjugateGradientOptions, _check_options_type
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
    line-search copy. The recurrence uses the unnormalized direction.

    Attributes
    ----------
    conjugacy_coefficient : float
        Raw value from the selected formula or custom callback.
    effective_coefficient : float
        Weight of the previous unnormalized direction. It equals the raw value except on the
        first step and after a restart, when it is zero.
    restarted : bool
        True when the method discarded an existing direction. This occurs for a zero built-in
        coefficient, a change in blocked coordinates, a Powell restart or a descent fallback.
        False on the first step.
    line_search_name : str
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Function or callable type name, also when the trial trace is disabled.
    """

    conjugacy_coefficient: float = 0.0
    effective_coefficient: float = 0.0
    restarted: bool = False
    line_search_name: str


ConjugacyCoefficientFunction = Callable[[FloatArray, FloatArray, FloatArray], float]
"""Return a coefficient for the previous direction.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

See :func:`conjugate_gradient` for the callback arguments.
"""


def _scaled_norm(vector: FloatArray) -> float:
    """Return the Euclidean norm of a finite vector without overflow or underflow.

    Division by the largest absolute component before the norm keeps components above about
    ``1e154`` from overflowing and tiny components from underflowing.
    """
    scale = float(np.max(np.abs(vector), initial=0.0))
    if scale == 0.0 or not np.isfinite(scale):
        return scale
    return scale * float(np.linalg.norm(vector / scale))


def _gradient_pair(
    current_gradient: ArrayLike, previous_gradient: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Require equal lengths so the gradient difference cannot broadcast a scalar."""
    current = as_float_array(current_gradient, name="current_gradient").reshape(-1)
    previous = as_float_array(previous_gradient, name="previous_gradient").reshape(-1)
    if current.size != previous.size:
        raise ValueError("current_gradient and previous_gradient must have the same length.")
    return current, previous


def _coefficient_ratio(numerator: float, denominator: float) -> float:
    """Restart if the ratio cannot give a finite weight for the previous direction."""
    if denominator == 0.0 or not np.isfinite(denominator):
        return 0.0
    value = numerator / denominator
    return value if np.isfinite(value) else 0.0


def fletcher_reeves_coefficient(
    current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike
) -> float:
    """Return the Fletcher--Reeves coefficient ``(||g_k|| / ||g_(k-1)||)**2``.

    Taking the ratio before squaring avoids overflow for large gradients of similar size.

    Parameters
    ----------
    current_gradient : ArrayLike
        Current projected gradient, a real vector.
    previous_gradient : ArrayLike
        Previous projected gradient of the same length.
    previous_direction : ArrayLike
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Not used by this policy.

    Returns
    -------
    float
        The coefficient, at least 0. It is ``0.0`` when the ratio is NaN or infinite, for
        example for a zero previous gradient, so the method restarts.

    Raises
    ------
    ValueError
        The gradients are complex or differ in length.

    Examples
    --------
    >>> fletcher_reeves_coefficient([1.0, 0.0], [2.0, 0.0], [-2.0, 0.0])
    0.25
    """

    current, previous = _gradient_pair(current_gradient, previous_gradient)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = float((np.float64(_scaled_norm(current)) / _scaled_norm(previous)) ** 2)
    return value if np.isfinite(value) else 0.0


def polak_ribiere_plus_coefficient(
    current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike
) -> float:
    """Return the Polak--Ribière+ coefficient for the previous direction.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    current_gradient : ArrayLike
        Current projected gradient ``g``, a real vector.
    previous_gradient : ArrayLike
        Previous projected gradient ``p`` of the same length.
    previous_direction : ArrayLike
        Not used by this policy.

    Returns
    -------
    float
        ``max(0, (g @ y) / (p @ p))`` with ``y = g - p``.
        A zero or nonfinite denominator or a nonfinite coefficient gives zero.

    Raises
    ------
    ValueError
        The gradients are complex or differ in length.
    """
    current, previous = _gradient_pair(current_gradient, previous_gradient)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        change = current - previous
        value = _coefficient_ratio(float(current @ change), float(previous @ previous))
    return max(0.0, value)


def hestenes_stiefel_coefficient(
    current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike
) -> float:
    """Return the Hestenes--Stiefel coefficient for the previous direction.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    current_gradient : ArrayLike
        Current projected gradient ``g``, a real vector.
    previous_gradient : ArrayLike
        Previous projected gradient ``p`` of the same length.
    previous_direction : ArrayLike
        Previous unnormalized direction ``d`` of the same length.

    Returns
    -------
    float
        ``(g @ y) / (d @ y)`` with ``y = g - p``.
        A zero or nonfinite denominator or a nonfinite coefficient gives zero.

    Raises
    ------
    ValueError
        The vectors are complex or differ in length.
    """
    current, previous = _gradient_pair(current_gradient, previous_gradient)
    direction = as_float_array(previous_direction, name="previous_direction").reshape(-1)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        change = current - previous
        return _coefficient_ratio(float(current @ change), float(direction @ change))


def dai_yuan_coefficient(
    current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike
) -> float:
    """Return the Dai--Yuan coefficient for the previous direction.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    current_gradient : ArrayLike
        Current projected gradient ``g``, a real vector.
    previous_gradient : ArrayLike
        Previous projected gradient ``p`` of the same length.
    previous_direction : ArrayLike
        Previous unnormalized direction ``d`` of the same length.

    Returns
    -------
    float
        ``(g @ g) / (d @ y)`` with ``y = g - p``.
        A zero or nonfinite denominator or a nonfinite coefficient gives zero.

    Raises
    ------
    ValueError
        The vectors are complex or differ in length.
    """
    current, previous = _gradient_pair(current_gradient, previous_gradient)
    direction = as_float_array(previous_direction, name="previous_direction").reshape(-1)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        change = current - previous
        return _coefficient_ratio(float(current @ current), float(direction @ change))


def hager_zhang_coefficient(
    current_gradient: ArrayLike, previous_gradient: ArrayLike, previous_direction: ArrayLike
) -> float:
    """Return the Hager--Zhang coefficient for the previous direction.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
    This uses equation (1.3) of Hager and Zhang (2005), without a lower bound.

    Parameters
    ----------
    current_gradient : ArrayLike
        Current projected gradient ``g``, a real vector.
    previous_gradient : ArrayLike
        Previous projected gradient ``p`` of the same length.
    previous_direction : ArrayLike
        Previous unnormalized direction ``d`` of the same length.

    Returns
    -------
    float
        ``(y - 2*d*(y @ y)/(d @ y)) @ g / (d @ y)`` with ``y = g - p``.
        A zero or nonfinite denominator or a nonfinite coefficient gives zero.

    Raises
    ------
    ValueError
        The vectors are complex or differ in length.
    """
    current, previous = _gradient_pair(current_gradient, previous_gradient)
    direction = as_float_array(previous_direction, name="previous_direction").reshape(-1)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        change = current - previous
        denominator = float(direction @ change)
        if denominator == 0.0 or not np.isfinite(denominator):
            return 0.0
        corrected = change - 2.0 * ((change @ change) / denominator) * direction
        return _coefficient_ratio(float(corrected @ current), denominator)


_COEFFICIENTS: dict[str, ConjugacyCoefficientFunction] = {
    "fletcher-reeves": fletcher_reeves_coefficient,
    "polak-ribiere-plus": polak_ribiere_plus_coefficient,
    "hestenes-stiefel": hestenes_stiefel_coefficient,
    "dai-yuan": dai_yuan_coefficient,
    "hager-zhang": hager_zhang_coefficient,
}


def _powell_restart(current: FloatArray, previous: FloatArray) -> bool:
    """Scale both sides of Powell's test to avoid overflow in the dot products."""
    # The stationarity test guarantees a nonzero current projected gradient.
    current_scale = float(np.max(np.abs(current)))
    scale = max(current_scale, float(np.max(np.abs(previous))))
    g = current / current_scale
    return bool(abs(g @ (previous / scale)) >= 0.2 * (g @ (current / scale)))


@account_evaluations
def conjugate_gradient(
    problem: OptimizationProblem,
    *,
    options: ConjugateGradientOptions | None = None,
    conjugacy_coefficient_function: ConjugacyCoefficientFunction | None = None,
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
    options : ConjugateGradientOptions | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        None uses the :class:`ConjugateGradientOptions` defaults.
    conjugacy_coefficient_function : ConjugacyCoefficientFunction | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        None selects ``options.beta``. A callback replaces the default formula. It receives
        both projected gradients (current first) and the previous unnormalized direction.
        The previous vectors are zero on the first step. Leave the input vectors unchanged.
        Return one finite scalar.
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
        The options type is incorrect or the supplied coefficient is not callable.
    ValueError
        A custom coefficient conflicts with a nondefault ``beta``.
    """

    options = ConjugateGradientOptions() if options is None else options
    _check_options_type(options, ConjugateGradientOptions)
    if conjugacy_coefficient_function is None:
        coefficient = _COEFFICIENTS[options.beta]
    else:
        if not callable(conjugacy_coefficient_function):
            raise TypeError("conjugacy_coefficient_function must be callable.")
        if options.beta != "fletcher-reeves":
            raise ValueError("A custom conjugacy_coefficient_function conflicts with beta.")
        coefficient = conjugacy_coefficient_function
    search_function = golden_section_search if line_search is None else line_search
    if isinstance(search_function, partial):
        search_function = search_function.func
    search_name = getattr(search_function, "__name__", type(search_function).__name__)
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
    previous_direction: FloatArray = np.zeros_like(current)
    history: list[ConjugateGradientIteration] = []
    completed_iterations = 0
    gradients = _LineGradients(evaluator, problem.bounds, options, gradient_function)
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
            gradient, gradient_record = gradients.at_iterate(current, current_value)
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
            # Keep the raw coefficient even when a restart overrides it.
            conjugacy_coefficient = _as_real_scalar(
                coefficient(projected_gradient, previous_projected_gradient, previous_direction),
                name="conjugacy_coefficient_function",
            )
            restarted = previous_blocked is not None and (
                not np.array_equal(blocked, previous_blocked)
                or (conjugacy_coefficient_function is None and conjugacy_coefficient == 0.0)
                or (
                    options.restart == "powell"
                    and _powell_restart(projected_gradient, previous_projected_gradient)
                )
            )
            effective_coefficient = (
                0.0 if previous_blocked is None or restarted else conjugacy_coefficient
            )
            direction = -projected_gradient
            if effective_coefficient != 0.0:
                direction = direction + effective_coefficient * previous_direction
            # Keep the search ray inside the box. A non-descent result falls back to the
            # negative projected gradient, which also restarts the recurrence.
            direction, descent_fallback = _project_direction(
                direction, gradient, current, problem.bounds
            )
            if descent_fallback:
                effective_coefficient = 0.0
                restarted = previous_blocked is not None
            # The recurrence needs the direction at its own scale. Normalize only the line-search
            # copy; the line-search multiplier absorbs the scale.
            recurrence_direction = direction
            direction = _normalize_if_requested(direction, options.normalize_direction)
            maximum_step = float(problem.bounds.maximum_step(current, direction)[0])
            trials = _TrialRecorder(evaluator, options.retain_evaluations, gradients)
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
                    trial_gradient=trials.gradient,
                    bounds=problem.bounds,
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
                    line_search_name=search_name,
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
            gradient=gradients.calls,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
    )
