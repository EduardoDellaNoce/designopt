"""Transparent bounded local optimization algorithms.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from designopt.point.differentiation import (
    bfgs_inverse_update,
    finite_difference_gradient,
    finite_difference_hessian,
)
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.line_search import golden_section_search
from designopt.point.options import LocalOptions, ModifiedNewtonOptions
from designopt.point.problem import Bounds, FloatArray, OptimizationProblem
from designopt.point.results import (
    ConjugateGradientIteration,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    LineSearchResult,
    NewtonIteration,
    OptimizationStatus,
    QuasiNewtonIteration,
)

LineSearch = Callable[
    [Callable[[FloatArray], float], FloatArray, FloatArray, float], LineSearchResult
]
BetaFunction = Callable[[FloatArray, FloatArray], float]
GradientFunction = Callable[[Callable[[FloatArray], float], FloatArray, float], FloatArray]
ConvergenceFunction = Callable[[float, float, int], bool]
HessianFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]


def fletcher_reeves_beta(current_gradient: object, previous_gradient: object) -> float:
    """Return the Fletcher--Reeves nonlinear conjugacy coefficient.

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
        norm. Returns ``0.0`` for a negligible denominator or nonfinite ratio.

    """

    current = np.asarray(current_gradient, dtype=np.float64).reshape(-1)
    previous = np.asarray(previous_gradient, dtype=np.float64).reshape(-1)
    denominator = float(previous @ previous)
    if denominator <= np.finfo(np.float64).eps or not np.isfinite(denominator):
        return 0.0
    value = float((current @ current) / denominator)
    return value if np.isfinite(value) else 0.0


def _default_line_search(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    direction: FloatArray,
    maximum_step: float,
    *,
    options: LocalOptions,
) -> LineSearchResult:
    """Run the default golden-section line search along a search direction."""
    return golden_section_search(
        objective, start, direction, maximum_step, options=options.line_search
    )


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
        gradient = _gradient(
            evaluator.scalar, current, options.gradient_step, gradient_function, problem.bounds
        )
        direction = -gradient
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
        next_point = problem.bounds.clip(current + search.step_size * direction)[0]
        next_values, records = evaluator.evaluate(next_point)
        next_value = float(next_values[0])
        history.append(
            GradientIteration(
                iteration=iteration,
                best_x=next_point.copy(),
                best_fun=next_value,
                evaluation=records[0],
                gradient=gradient.copy(),
                search_direction=direction.copy(),
                step_size=search.step_size,
                line_search=search,
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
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
        x=current.copy(),
        fun=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=history[-1].iteration if history else 0,
        ),
        initial_x=_single_initial_point(problem),
        initial_fun=initial_value,
        history=tuple(history),
    )


def conjugate_gradient(
    problem: OptimizationProblem,
    *,
    options: LocalOptions | None = None,
    beta_function: BetaFunction = fletcher_reeves_beta,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using nonlinear conjugate gradients.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : LocalOptions | None
        Evaluation, line-search, convergence, and iteration controls;
        :class:`LocalOptions` defaults are used when omitted.
    beta_function : BetaFunction
        Callback computing the conjugacy coefficient from the current and
        previous gradient vectors. Defaults to the Fletcher--Reeves formula.
    line_search : LineSearch | None
        Line-search callback used to choose a step length.
    gradient_function : GradientFunction | None
        Optional analytic objective-gradient callback.
    convergence_function : ConvergenceFunction | None
        Optional callback implementing a custom convergence criterion.

    Returns
    -------
    GradientOptimizationResult
        Final design/objective, termination status, evaluation counts, and
        conjugate-gradient direction history.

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
    for iteration in range(1, options.max_iterations + 1):
        gradient = _gradient(
            evaluator.scalar, current, options.gradient_step, gradient_function, problem.bounds
        )
        beta = 0.0 if previous_gradient is None else beta_function(gradient, previous_gradient)
        direction = (
            -gradient if previous_direction is None else -gradient + beta * previous_direction
        )
        if float(direction @ gradient) >= 0.0:
            direction = -gradient
            beta = 0.0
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
        next_point = problem.bounds.clip(current + search.step_size * direction)[0]
        next_values, records = evaluator.evaluate(next_point)
        next_value = float(next_values[0])
        history.append(
            ConjugateGradientIteration(
                iteration=iteration,
                best_x=next_point.copy(),
                best_fun=next_value,
                evaluation=records[0],
                gradient=gradient.copy(),
                search_direction=direction.copy(),
                step_size=search.step_size,
                line_search=search,
                beta=float(beta),
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
        converged = _has_converged(
            current_value,
            next_value,
            iteration,
            options.objective_tolerance,
            convergence_function,
        )
        previous_gradient, previous_direction = gradient, direction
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
        x=current.copy(),
        fun=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=history[-1].iteration if history else 0,
        ),
        initial_x=_single_initial_point(problem),
        initial_fun=initial_value,
        history=tuple(history),
    )


def quasi_newton(
    problem: OptimizationProblem,
    *,
    options: LocalOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using a guarded inverse-BFGS method.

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
        Final design/objective, termination status, evaluation counts, and
        inverse-Hessian update history.

    """

    options = LocalOptions() if options is None else options
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_value = evaluator.scalar(current)
    current_value = initial_value
    inverse_hessian = np.eye(problem.bounds.dimension)
    previous_gradient: FloatArray | None = None
    previous_point: FloatArray | None = None
    history: list[QuasiNewtonIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        gradient = _gradient(
            evaluator.scalar, current, options.gradient_step, gradient_function, problem.bounds
        )
        if previous_gradient is not None and previous_point is not None:
            inverse_hessian, _ = bfgs_inverse_update(
                inverse_hessian, current - previous_point, gradient - previous_gradient
            )
        direction = -(inverse_hessian @ gradient)
        if float(direction @ gradient) >= 0.0:
            inverse_hessian = np.eye(problem.bounds.dimension)
            direction = -gradient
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
        next_point = problem.bounds.clip(current + search.step_size * direction)[0]
        next_values, records = evaluator.evaluate(next_point)
        next_value = float(next_values[0])
        history.append(
            QuasiNewtonIteration(
                iteration=iteration,
                best_x=next_point.copy(),
                best_fun=next_value,
                evaluation=records[0],
                gradient=gradient.copy(),
                search_direction=direction.copy(),
                step_size=search.step_size,
                line_search=search,
                inverse_hessian=inverse_hessian.copy(),
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
        converged = _has_converged(
            current_value,
            next_value,
            iteration,
            options.objective_tolerance,
            convergence_function,
        )
        previous_point, previous_gradient = current, gradient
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
        x=current.copy(),
        fun=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=history[-1].iteration if history else 0,
        ),
        initial_x=_single_initial_point(problem),
        initial_fun=initial_value,
        history=tuple(history),
    )


def modified_newton(
    problem: OptimizationProblem,
    *,
    options: ModifiedNewtonOptions | None = None,
    line_search: LineSearch | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: HessianFunction | None = None,
    convergence_function: ConvergenceFunction | None = None,
) -> GradientOptimizationResult:
    """Minimize a bounded problem using finite-difference Newton directions.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : ModifiedNewtonOptions | None
        Evaluation, line-search, convergence, Hessian-regularization, and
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
        regularized Newton-step history.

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
        gradient = _gradient(
            evaluator.scalar, current, options.gradient_step, gradient_function, problem.bounds
        )
        hessian = np.asarray(
            finite_difference_hessian(evaluator.scalar, current, bounds=problem.bounds)
            if hessian_function is None
            else hessian_function(evaluator.scalar, current.copy()),
            dtype=np.float64,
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
        next_point = problem.bounds.clip(current + search.step_size * direction)[0]
        next_values, records = evaluator.evaluate(next_point)
        next_value = float(next_values[0])
        history.append(
            NewtonIteration(
                iteration=iteration,
                best_x=next_point.copy(),
                best_fun=next_value,
                evaluation=records[0],
                gradient=gradient.copy(),
                search_direction=direction.copy(),
                step_size=search.step_size,
                line_search=search,
                hessian=hessian.copy(),
                used_gradient_fallback=fallback,
            )
        )
        if (
            len(history) > 1
            and history[-2].iteration != 1
            and history[-2].iteration % options.history_stride
        ):
            del history[-2]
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
        x=current.copy(),
        fun=current_value,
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
        initial_x=_single_initial_point(problem),
        initial_fun=initial_value,
        history=tuple(history),
    )


def _single_initial_point(problem: OptimizationProblem) -> FloatArray:
    """Return the sole initial point and reject population-shaped starts."""
    problem.require_continuous("local optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("local optimization requires finite bounds.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("local optimization requires exactly one initial point.")
    return np.asarray(problem.initial_design[0].copy(), dtype=np.float64)


def _normalize_if_requested(direction: FloatArray, normalize: bool) -> FloatArray:
    """Normalize a direction when requested while preserving a zero vector."""
    if not normalize:
        return direction
    norm = float(np.linalg.norm(direction))
    return direction / norm if norm > 0.0 else np.zeros_like(direction)


def _gradient(
    objective: Callable[[FloatArray], float],
    point: FloatArray,
    relative_step: float,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
) -> FloatArray:
    """Evaluate and validate an injected or finite-difference gradient."""

    value = (
        finite_difference_gradient(objective, point, relative_step=relative_step, bounds=bounds)
        if gradient_function is None
        else gradient_function(objective, point.copy(), relative_step)
    )
    gradient = np.asarray(value, dtype=np.float64).reshape(-1)
    if gradient.shape != point.shape or not np.all(np.isfinite(gradient)):
        raise ValueError("gradient_function must return one finite value per variable.")
    return gradient


def _has_converged(
    previous_value: float,
    next_value: float,
    iteration: int,
    tolerance: float,
    convergence_function: ConvergenceFunction | None,
) -> bool:
    """Apply an injected convergence policy or objective-delta default."""

    if convergence_function is None:
        return abs(next_value - previous_value) <= tolerance
    return bool(convergence_function(previous_value, next_value, iteration))


def _project_direction(
    direction: FloatArray, gradient: FloatArray, point: FloatArray, bounds: Bounds
) -> FloatArray:
    """Remove outward active-bound components, falling back to projected descent."""
    projected = np.array(direction, copy=True)
    projected[
        ((point <= bounds.lower) & (projected < 0.0))
        | ((point >= bounds.upper) & (projected > 0.0))
    ] = 0.0
    if float(projected @ gradient) >= 0.0:
        projected = -gradient.copy()
        projected[
            ((point <= bounds.lower) & (projected < 0.0))
            | ((point >= bounds.upper) & (projected > 0.0))
        ] = 0.0
    return projected
