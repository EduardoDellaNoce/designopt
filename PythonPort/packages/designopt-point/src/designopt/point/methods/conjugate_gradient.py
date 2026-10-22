"""Minimize a bounded scalar objective with nonlinear conjugate gradients.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It reuses the preceding search direction, with a coefficient computed from the
current and previous gradients. If the proposed direction does not decrease the local linear model,
the recurrence restarts with steepest descent.

The first direction is -g_0. Subsequently beta_k = (g_k.T g_k)/(g_(k-1).T g_(k-1)) and d_k = -g_k +
beta_k*d_(k-1). A non-descent direction (d_k.T g_k >= 0) restarts with beta_k = 0 and d_k = -g_k.
The Fletcher--Reeves coefficient uses squared gradient norms. A negligible denominator produces a
zero coefficient. A custom conjugacy_coefficient_function can replace that formula. The preceding
direction d_(k-1) is the direction after bound projection and before optional normalization. The
Fletcher--Reeves coefficient assumes that unnormalized scale: on a quadratic with exact line
searches, it makes successive directions conjugate. Normalization therefore rescales only the copy
passed to the line search, and the line-search multiplier absorbs the scale.

Bound projection removes outward components and can select projected steepest descent.
Golden-section search selects a step along the feasible ray. The gradient differentiates the
ObjectiveEvaluator scalar, including configured constraint terms. The default stopping test measures
absolute objective change. It does not prove stationarity or global optimality. Stationarity
requires no first-order decrease along directions permitted by the bounds. When the objective-change
test fires, one more gradient g at the accepted design x decides the status: CONVERGED if the
infinity norm of x - clip(x - g) is at most gradient_tolerance, otherwise STALLED, which is not a
success. An accepted step that cannot change the stored coordinates reports
NO_REPRESENTABLE_PROGRESS. Each retained record stores starting_point, its gradient, the final
direction, and the accepted endpoint point. The restarted flag records the recurrence descent check.
Bound projection is a separate safeguard.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import conjugate_gradient
>>> result = conjugate_gradient(problem)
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

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import FloatArray, as_float_array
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
from designopt.point.problem import OptimizationProblem, _as_real_scalar
from designopt.point.results import (
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConjugateGradientIteration(GradientIteration):
    """Gradient iteration with a conjugacy coefficient.

    The record describes one accepted transition and separates recurrence restart from bound
    projection. The coefficient multiplies the preceding projected direction; a descent failure
    resets it to zero. With ``normalize_direction=True`` the retained ``search_direction`` is the
    unit-length line-search copy, while the recurrence uses the unnormalized projected direction.

    Attributes
    ----------
    conjugacy_coefficient : float
        Coefficient multiplying the preceding unnormalized projected direction. Zero for the
        first step and after an explicit non-descent restart.
    restarted : bool
        Whether a previous direction existed and the unprojected conjugate
        direction failed the descent check. Active-bound projection is separate.
    """

    conjugacy_coefficient: float = 0.0
    restarted: bool = False


ConjugacyCoefficientFunction = Callable[[FloatArray, FloatArray], float]


def fletcher_reeves_coefficient(current_gradient: object, previous_gradient: object) -> float:
    """Return the Fletcher--Reeves nonlinear conjugacy coefficient.

    Compare squared gradient norms to set the contribution of the preceding direction. If the
    denominator is negligible or the ratio is NaN or infinite, return zero to restart with steepest
    descent.

    Parameters
    ----------
    current_gradient : object
        Objective-gradient vector at the current iterate.
    previous_gradient : object
        Objective-gradient vector at the preceding iterate, used in the
        denominator of the Fletcher--Reeves ratio.

    Returns
    -------
    float
        Squared current-gradient norm divided by the squared previous-gradient
        norm. Returns ``0.0`` for a negligible denominator or NaN or infinite ratio.
    """

    current = as_float_array(current_gradient, name="current_gradient").reshape(-1)
    previous = as_float_array(previous_gradient, name="previous_gradient").reshape(-1)
    denominator = float(previous @ previous)
    if denominator <= np.finfo(np.float64).eps or not np.isfinite(denominator):
        return 0.0
    value = float((current @ current) / denominator)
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

    Use one initial continuous design with finite lower and upper bounds. The Fletcher--Reeves
    recurrence combines the current negative gradient with the preceding projected direction. A
    failed descent check restarts the recurrence before bounded line search. When the stop rule
    fires, one more gradient decides the status: CONVERGED if the projected gradient norm is at
    most ``options.gradient_tolerance``, otherwise STALLED.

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
        Evaluation, line-search, stop-rule, stationarity, and iteration controls;
        :class:`LocalOptions` defaults are used when omitted.
    conjugacy_coefficient_function : ConjugacyCoefficientFunction
        Callback computing the conjugacy coefficient from the current and
        previous gradient vectors. Defaults to the Fletcher--Reeves formula.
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
        Final design/objective, termination status, evaluation counts, and
        conjugate-gradient direction history. Each retained ``search_direction`` is the
        line-search direction, normalized when requested. ``counts.gradient`` includes the
        stationarity gradient when the stop rule fires. ``success`` is true only for
        CONVERGED at a feasible design.
    """

    options = LocalOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_value = evaluator.scalar(current)
    current_value = initial_value
    previous_gradient: FloatArray | None = None
    previous_direction: FloatArray | None = None
    history: list[ConjugateGradientIteration] = []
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
        conjugacy_coefficient = (
            0.0
            if previous_gradient is None
            else _as_real_scalar(
                conjugacy_coefficient_function(gradient, previous_gradient),
                name="conjugacy_coefficient_function",
            )
        )
        direction = (
            -gradient
            if previous_direction is None
            else -gradient + conjugacy_coefficient * previous_direction
        )
        restarted = False
        if float(direction @ gradient) >= 0.0:
            restarted = previous_direction is not None
            direction = -gradient
            conjugacy_coefficient = 0.0
        # Keep the search ray inside the box before selecting a step length.
        direction, descent_fallback = _project_direction(
            direction, gradient, current, problem.bounds
        )
        # The recurrence needs the projected direction at its own scale. Normalize only the
        # line-search copy; the line-search multiplier absorbs the scale.
        recurrence_direction = direction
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
            ConjugateGradientIteration(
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
                conjugacy_coefficient=float(conjugacy_coefficient),
                restarted=restarted,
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
        previous_gradient, previous_direction = gradient, recurrence_direction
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
