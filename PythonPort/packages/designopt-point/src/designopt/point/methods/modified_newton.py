"""Minimize a bounded scalar objective with Newton directions and gradient fallback.

The solver starts from one continuous design and returns the final design, status, counts, and
retained transitions. It computes a gradient and Hessian at each starting point, then solves for a
Newton direction. With the default controls, a failed positive-definiteness check selects the
negative gradient. A singular linear solve always selects the negative gradient, regardless of the
fallback option.

At x_k compute g_k and the Hessian B_k of the ObjectiveEvaluator scalar, then solve B_k*d_k = -g_k.
This equation minimizes the local quadratic model when B_k is positive definite. Bound-aware finite
differences are the defaults. Analytic gradient and Hessian callbacks can replace them. The optional
Cholesky check detects a Hessian that is not positive definite. The solver does not shift Hessian
eigenvalues or add regularization.

The solver projects the direction at active bounds, optionally normalizes it, and applies bounded
golden-section search. The default stopping test measures absolute objective change. It measures
progress, not stationarity. When it fires, one more gradient g at the accepted design x decides the
status: CONVERGED if the infinity norm of the projected gradient mapping x - clip(x - g) is at most
gradient_tolerance, otherwise STALLED, which is not a success. This check computes no Hessian. An
accepted step that cannot change the stored coordinates reports NO_REPRESENTABLE_PROGRESS. Each
retained NewtonIteration stores the starting Hessian and gradient, accepted point, and
used_gradient_fallback flag.

Positive definite means positive curvature in every nonzero direction.
Cholesky factorization tests this by forming a triangular factor and its transpose.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import modified_newton
>>> result = modified_newton(problem)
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

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import (
    finite_difference_hessian,
)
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
from designopt.point.problem import OptimizationProblem, _normalize_real_fields
from designopt.point.results import (
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ModifiedNewtonOptions(LocalOptions):
    """Modified-Newton controls.

    These controls enable the Cholesky check and fallback after that check fails. Newton directions
    use the local quadratic objective model. A singular linear solve always falls back to the
    negative gradient.

    Positive definite means positive curvature in every nonzero direction.
    The Cholesky factorization detects whether the supplied Hessian has that property.

    Attributes
    ----------
    check_positive_definite : bool
        Whether the Hessian is checked for positive definiteness before use as a
        descent-direction operator.
    gradient_fallback : bool
        Whether a failed positive-definiteness check selects steepest descent.
        Singular linear solves always select steepest descent.
    """

    check_positive_definite: bool = True
    gradient_fallback: bool = True

    def __post_init__(self) -> None:
        """Validate inherited local controls and the Newton safeguard flags.

        Require Boolean controls for the Cholesky check and gradient fallback.
        These flags select how an unsuitable Hessian changes the search direction.

        Raises
        ------
        TypeError
            If safeguard flags or inherited local controls have incompatible types.
        ValueError
            If inherited local controls violate their declared limits.
        """
        _normalize_real_fields(self)
        LocalOptions.__post_init__(self)
        if not isinstance(self.check_positive_definite, bool):
            raise TypeError("check_positive_definite must be a boolean.")
        if not isinstance(self.gradient_fallback, bool):
            raise TypeError("gradient_fallback must be a boolean.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NewtonIteration(GradientIteration):
    """Gradient iteration carrying a Hessian matrix.

    The record describes one accepted transition and the Hessian at its starting point. Two flags
    record the two places where the solver can replace the Newton direction by the negative
    gradient. ``used_gradient_fallback`` records the Hessian check or the linear solve, before
    bound projection. The inherited ``descent_fallback`` records the later check after bound
    projection: a Newton direction of an indefinite Hessian, used with
    ``check_positive_definite=False``, can fail it.

    Attributes
    ----------
    hessian : FloatArray
        Hessian of the evaluator scalar at ``starting_point``, shape (n_variables, n_variables).
    used_gradient_fallback : bool
        Whether the Hessian check or linear solve selected ``-gradient`` instead.
    """

    hessian: FloatArray
    used_gradient_fallback: bool = False


HessianFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]


@account_evaluations
def modified_newton(
    problem: OptimizationProblem,
    *,
    options: ModifiedNewtonOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: HessianFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using Newton directions with a gradient fallback.

    Use one initial continuous design with finite lower and upper bounds. Newton directions solve
    the stationarity equation for the local quadratic objective model. Bound projection and the line
    search limit the accepted movement. When the stop rule fires, one more gradient decides the
    status: CONVERGED if the projected gradient norm is at most ``options.gradient_tolerance``,
    otherwise STALLED.

    Stationarity of the local quadratic model means its gradient is zero.
    A Hessian with positive curvature in every direction gives a model minimum.
    A singular Hessian does not determine a unique Newton solution.
    The projected gradient mapping ``x - clip(x - g)`` measures the first-order descent that the
    bounds still permit; its infinity norm is zero at a first-order stationary point.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ModifiedNewtonOptions | None
        Evaluation, line-search, stop-rule, stationarity, Hessian-check, and
        iteration controls; :class:`ModifiedNewtonOptions` defaults are used
        when omitted.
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
    hessian_function : HessianFunction | None
        Optional ``(scalar, copied_point) -> Hessian`` callback for the same
        complete evaluator scalar. Return a finite real matrix with shape
        ``(n_variables, n_variables)``. If omitted, use bound-aware finite differences.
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
        Newton-step and gradient-fallback history. ``counts.gradient`` includes the
        stationarity gradient when the stop rule fires; ``counts.hessian`` counts only the
        Hessians that formed Newton directions. ``success`` is true only for CONVERGED at a
        feasible design.
    """

    options = ModifiedNewtonOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_value = evaluator.scalar(current)
    current_value = initial_value
    history: list[NewtonIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    gradient_evaluations = 0
    hessian_evaluations = 0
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
        hessian_evaluations += 1
        hessian = as_float_array(
            finite_difference_hessian(
                evaluator.scalar, current, relative_step=options.hessian_step, bounds=problem.bounds
            )
            if hessian_function is None
            else hessian_function(evaluator.scalar, current.copy()),
            name="hessian_function",
        )
        if hessian.shape != (current.size, current.size) or not np.all(np.isfinite(hessian)):
            raise ValueError("hessian_function must return a finite square variable matrix.")
        fallback = False
        positive_definite = True
        if options.check_positive_definite:
            try:
                np.linalg.cholesky(hessian)
            except np.linalg.LinAlgError:
                positive_definite = False
        if not positive_definite and options.gradient_fallback:
            direction = -gradient
            fallback = True
        else:
            try:
                direction = -np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                direction = -gradient
                fallback = True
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
            NewtonIteration(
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
                hessian=hessian if options.retain_derivatives else np.empty((0, 0)),
                used_gradient_fallback=fallback,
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
            hessian=hessian_evaluations,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_value,
        history=tuple(history),
    )
