"""Bounded Newton directions with explicit gradient fallback.

At x_k compute g_k and the Hessian B_k of ObjectiveEvaluator's scalar, then
solve B_k*d_k = -g_k. Bound-aware finite differences are the defaults; analytic
gradient and Hessian callbacks can replace them. The default Cholesky check
rejects a non-positive-definite Hessian and uses d_k = -g_k. A singular solve
also falls back to -g_k, even when the positive-definiteness check is disabled.
This implementation does not shift Hessian eigenvalues or add regularization.

Project the direction at active bounds, optionally normalize it, and choose a
step by bounded golden-section search. Default termination measures absolute
objective change, not the gradient norm. NewtonIteration stores the Hessian
and gradient at starting_point, the accepted point, and used_gradient_fallback.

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

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import (
    finite_difference_hessian,
)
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
from designopt.point.problem import (
    FloatArray,
    OptimizationProblem,
    _as_real_array,
    _normalize_real_fields,
)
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

    Attributes
    ----------
    check_positive_definite : bool
        Whether the Hessian is checked for positive definiteness before use as a
        descent-direction operator.
    gradient_fallback : bool
        Whether the step falls back to steepest descent when the Hessian is not
        usable (singular or not positive definite).
    """

    check_positive_definite: bool = True
    gradient_fallback: bool = True

    def __post_init__(self) -> None:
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

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ModifiedNewtonOptions | None
        Evaluation, line-search, convergence, Hessian-check, and
        iteration controls; :class:`ModifiedNewtonOptions` defaults are used
        when omitted.
    line_search : LineSearch | None
        Line-search callback used to choose a step length.
    gradient_function : GradientFunction | None
        Optional analytic objective-gradient callback.
    hessian_function : HessianFunction | None
        Optional analytic objective-Hessian callback.
    convergence_function : ConvergenceFunction | None
        Optional callback implementing a custom convergence criterion.

    Returns
    -------
    GradientOptimizationResult
        Final design/objective, termination status, evaluation counts, and
        Newton-step and gradient-fallback history.

    """

    options = ModifiedNewtonOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_value = evaluator.scalar(current)
    current_value = initial_value
    history: list[NewtonIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        # Differentiate the scalar objective at the start of this step.
        gradient = _gradient(
            evaluator.scalar, current, options.gradient_step, gradient_function, problem.bounds
        )
        hessian = _as_real_array(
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
            hessian=history[-1].iteration if history else 0,
        ),
        initial_point=_single_initial_point(problem),
        initial_objective_value=initial_value,
        history=tuple(history),
    )
