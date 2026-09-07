"""Transparent constrained nonlinear optimization methods.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial

import numpy as np
from scipy.optimize import linprog, minimize

from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import (
    bfgs_hessian_update,
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_jacobian,
    is_negligible_step,
)
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.line_search import golden_section_search
from designopt.point.options import (
    MmaOptions,
    PenaltyOptions,
    SlpOptions,
    SqpOptions,
)
from designopt.point.population import differential_evolution
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
)
from designopt.point.programming import (
    LinearProgram,
    QuadraticProgram,
    solve_linear_program,
    solve_quadratic_program,
)
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationCounts,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
    QuadraticProgrammingResult,
)

BaseOptimizer = Callable[[OptimizationProblem], OptimizationResult]
GradientFunction = Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]
JacobianFunction = Callable[[OptimizationProblem, FloatArray], tuple[FloatArray, FloatArray]]
ConstraintConvergence = Callable[[float, float, ConstraintValues, int, float], bool]
ConstraintLineSearch = Callable[
    [Callable[[FloatArray], float], FloatArray, FloatArray, float], LineSearchResult
]
LinearSubproblemSolver = Callable[[LinearProgram], OptimizationResult]
MoveLimitFunction = Callable[[object, "FloatArray | float", object, object], Bounds]
QuadraticSubproblemSolver = Callable[[QuadraticProgram, FloatArray], QuadraticProgrammingResult]
MmaSubproblemSolver = Callable[
    [
        Callable[[FloatArray], float],
        FloatArray,
        Bounds,
        Sequence[dict[str, object]],
        float,
    ],
    FloatArray,
]


def penalty_factor_update(initial_penalty: float, current_penalty: float, iteration: int) -> float:
    """Return the toolbox's default geometric penalty-factor update.

    ``initial_penalty`` and ``iteration`` remain explicit so the function can
    be replaced by state-aware policies with the same callback contract.

    Parameters
    ----------
    initial_penalty : float
        Original positive factor retained for compatible state-aware update callbacks.
    current_penalty : float
        Current positive factor; the default policy returns half this value.
    iteration : int
        Zero-based algorithm iteration index.

    Returns
    -------
    float
        Next positive penalty factor, equal to half ``current_penalty``.

    """

    del initial_penalty, iteration
    value = float(current_penalty)
    if value <= 0.0 or not np.isfinite(value):
        raise ValueError("current_penalty must be finite and positive.")
    return value / 2.0


def _merit_value(
    point: FloatArray,
    *,
    evaluator: ObjectiveEvaluator,
    constraints: NonlinearConstraints,
    inequality_weights: FloatArray,
    equality_weights: FloatArray,
) -> float:
    """Evaluate an exact L1 merit function with captured iteration weights."""

    value = evaluator.scalar(point)
    residuals = constraints.evaluate(point)
    inequality = np.maximum(residuals.inequality.reshape(-1), 0.0)
    equality = np.abs(residuals.equality.reshape(-1))
    return float(
        value + np.sum(inequality_weights * inequality) + np.sum(equality_weights * equality)
    )


def _lagrangian_value(
    point: FloatArray,
    *,
    evaluator: ObjectiveEvaluator,
    constraints: NonlinearConstraints,
    inequality_multipliers: FloatArray,
    equality_multipliers: FloatArray,
) -> float:
    """Evaluate the current SQP Lagrangian for Hessian approximation."""

    residuals = constraints.evaluate(point)
    return float(
        evaluator.scalar(point)
        + inequality_multipliers @ residuals.inequality.reshape(-1)
        + equality_multipliers @ residuals.equality.reshape(-1)
    )


def _initial_multipliers(value: FloatArray | None, size: int, name: str) -> FloatArray:
    """Expand and validate optional initial Lagrange multipliers."""

    if value is None:
        return np.zeros(size, dtype=np.float64)
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 1:
        return np.full(size, array[0], dtype=np.float64)
    if array.size != size:
        raise ValueError(f"{name} must contain one value per corresponding constraint.")
    return array.copy()


def _reciprocal_value(
    point: FloatArray,
    *,
    row: int,
    positive: FloatArray,
    negative: FloatArray,
    constant: FloatArray,
    lower_asymptote: FloatArray,
    upper_asymptote: FloatArray,
    multiplier: float,
) -> float:
    """Evaluate one separable reciprocal MMA approximation row."""

    value = np.sum(
        positive[row] / (upper_asymptote - point) + negative[row] / (point - lower_asymptote)
    )
    return multiplier * float(value + constant[row])


def _linearized_equality(
    point: FloatArray,
    *,
    initial_residual: float,
    gradient: FloatArray,
    center: FloatArray,
) -> float:
    """Evaluate a first-order equality approximation."""

    return initial_residual + float(gradient @ (point - center))


def mma_subproblem(
    initial_design: object,
    positive_coefficients: object,
    negative_coefficients: object,
    constants: object,
    lower_asymptote: object,
    upper_asymptote: object,
    lower_bound: object,
    upper_bound: object,
    equality_initial_values: object | None = None,
    equality_gradients: object | None = None,
    *,
    optimization_function: Callable[..., OptimizationResult] | None = None,
    optimization_options: Mapping[str, object] | None = None,
) -> OptimizationResult:
    """Solve one separable reciprocal MMA subproblem.

    Row zero of the coefficient matrices defines the objective; subsequent
    rows define inequality residuals. Equality residuals use the standard
    first-order approximation about ``initial_design``.  A custom optimizer
    receives the constructed :class:`OptimizationProblem` and an ``options``
    keyword, matching the package's native solver convention.

    Parameters
    ----------
    initial_design : object
        Initial design point or sample-major starting population.
    positive_coefficients : object
        Matrix of reciprocal terms divided by ``upper_asymptote - x``;
        row zero is the objective and remaining rows are inequalities.
    negative_coefficients : object
        Matching reciprocal coefficients divided by ``x - lower_asymptote``.
    constants : object
        One additive constant for every objective/inequality approximation row.
    lower_asymptote : object
        Per-variable reciprocal asymptotes strictly below the subproblem region.
    upper_asymptote : object
        Per-variable reciprocal asymptotes strictly above the subproblem region.
    lower_bound : object
        Per-variable lower bounds.
    upper_bound : object
        Per-variable upper bounds.
    equality_initial_values : object | None
        Equality residuals at ``initial_design``; omitted means no equalities.
    equality_gradients : object | None
        Matrix with one first-order equality gradient per residual.
    optimization_function : Callable[..., OptimizationResult] | None
        Solver accepting the constructed problem and ``options`` keyword;
        native SLSQP is used when omitted.
    optimization_options : Mapping[str, object] | None
        Keyword settings forwarded to the selected subproblem optimizer.

    Returns
    -------
    OptimizationResult
        Subproblem minimizer, approximation objective, termination status,
        evaluation counts, and the delegated optimizer's iteration history.

    """

    initial = np.asarray(initial_design, dtype=np.float64).reshape(-1)
    bounds = Bounds(
        np.asarray(lower_bound, dtype=np.float64),
        np.asarray(upper_bound, dtype=np.float64),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and subproblem bounds have incompatible dimensions.")
    lower = np.asarray(lower_asymptote, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper_asymptote, dtype=np.float64).reshape(-1)
    if lower.size != initial.size or upper.size != initial.size:
        raise ValueError("asymptotes must contain one value per design variable.")
    if np.any(lower >= bounds.lower) or np.any(upper <= bounds.upper):
        raise ValueError("subproblem bounds must lie strictly inside the asymptotes.")
    positive = np.asarray(positive_coefficients, dtype=np.float64)
    negative = np.asarray(negative_coefficients, dtype=np.float64)
    if positive.ndim == 1:
        positive = positive.reshape(1, -1)
    if negative.ndim == 1:
        negative = negative.reshape(1, -1)
    constant = np.asarray(constants, dtype=np.float64).reshape(-1)
    expected = (constant.size, initial.size)
    if positive.shape != expected or negative.shape != expected or constant.size < 1:
        raise ValueError("MMA coefficient arrays have incompatible shapes.")
    if not all(np.all(np.isfinite(value)) for value in (positive, negative, constant)):
        raise ValueError("MMA coefficients must contain only finite values.")

    equality_values = (
        np.empty(0, dtype=np.float64)
        if equality_initial_values is None
        else np.asarray(equality_initial_values, dtype=np.float64).reshape(-1)
    )
    equality_matrix = (
        np.empty((0, initial.size), dtype=np.float64)
        if equality_gradients is None
        else np.asarray(equality_gradients, dtype=np.float64)
    )
    if equality_matrix.ndim == 1 and equality_matrix.size:
        equality_matrix = equality_matrix.reshape(1, -1)
    if equality_matrix.shape != (equality_values.size, initial.size):
        raise ValueError("equality values and gradients have incompatible shapes.")

    def approximations(points: FloatArray) -> FloatArray:
        """Compute approximations.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        FloatArray
            Reciprocal approximation matrix with shape
            ``(n_points, 1 + n_inequalities)``; column zero is the objective.

        """
        return np.asarray(
            np.sum(
                positive[None, :, :] / (upper - points[:, None, :])
                + negative[None, :, :] / (points[:, None, :] - lower),
                axis=2,
            )
            + constant,
            dtype=np.float64,
        )

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate the locally defined scalar objective.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        FloatArray
            Approximate objective for each sample row, shape ``(n_points,)``.

        """
        return approximations(points)[:, 0]

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate and concatenate the configured constraint groups.

        Parameters
        ----------
        points : FloatArray
            Sample-major design points to evaluate.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Inequality and equality residual matrices, in that order, with
            one row per sample and one column per corresponding constraint.

        """
        inequality = approximations(points)[:, 1:]
        equality = equality_values + (points - initial) @ equality_matrix.T
        return inequality, equality

    problem = OptimizationProblem(
        objective=objective,
        initial_design=initial,
        bounds=bounds,
        constraints=NonlinearConstraints(combined=combined),
        name="mma_subproblem",
    )
    keyword_options = {} if optimization_options is None else dict(optimization_options)
    if optimization_function is None:
        from designopt.point.adapters import scipy_minimize

        return scipy_minimize(problem, method="SLSQP", options=keyword_options)
    result = optimization_function(problem, options=keyword_options)
    if not isinstance(result, OptimizationResult):
        raise TypeError("optimization_function must return an OptimizationResult.")
    return result


def _penalized_values(
    points: FloatArray,
    *,
    problem: OptimizationProblem,
    constraints: NonlinearConstraints,
    factor: float,
    barrier: bool,
) -> FloatArray:
    """Evaluate one fixed-factor penalty or barrier subproblem."""

    samples = np.asarray(points, dtype=np.float64)
    base = np.asarray(problem.objective(samples), dtype=np.float64).reshape(-1)
    residuals = constraints.evaluate(samples)
    if barrier:
        inequality = np.full(residuals.inequality.shape, np.inf)
        feasible = residuals.inequality < 0.0
        inequality[feasible] = -np.log(-residuals.inequality[feasible])
        penalty = factor * np.sum(inequality, axis=1)
        penalty += np.sum(residuals.equality**2, axis=1) / factor
    else:
        penalty = (
            np.sum(np.maximum(residuals.inequality, 0.0) ** 2, axis=1)
            + np.sum(residuals.equality**2, axis=1)
        ) / factor
    return base + penalty


def absolute_move_limits(
    point: object, move_limit: FloatArray | float, lower: object, upper: object
) -> Bounds:
    """Return absolute move limits clipped to global bounds.

    Parameters
    ----------
    point : object
        Design point to evaluate.
    move_limit : FloatArray | float
        Absolute or relative per-variable move allowance.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.

    Returns
    -------
    Bounds
        Lower and upper bounds after applying the requested move limits.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    global_lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    global_upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    return Bounds(
        np.maximum(x - move_limit, global_lower), np.minimum(x + move_limit, global_upper)
    )


def relative_move_limits(
    point: object, move_limit: FloatArray | float, lower: object, upper: object
) -> Bounds:
    """Return relative move limits clipped and correctly ordered.

    Parameters
    ----------
    point : object
        Design point to evaluate.
    move_limit : FloatArray | float
        Absolute or relative per-variable move allowance.
    lower : object
        Per-variable lower bounds.
    upper : object
        Per-variable upper bounds.

    Returns
    -------
    Bounds
        Lower and upper bounds after applying the requested move limits.

    """

    x = np.asarray(point, dtype=np.float64).reshape(-1)
    delta = move_limit * np.maximum(np.abs(x), 1.0)
    return absolute_move_limits(x, delta, lower, upper)


@account_evaluations
def sequential_linear_programming(
    problem: OptimizationProblem,
    *,
    options: SlpOptions | None = None,
    relative_move_limit: bool = True,
    move_limit_function: MoveLimitFunction | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    linear_solver: LinearSubproblemSolver | None = None,
    line_search_function: ConstraintLineSearch | None = None,
    convergence_function: ConstraintConvergence | None = None,
) -> ConstrainedOptimizationResult:
    """Solve a nonlinear constrained problem through feasible linearized steps.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : SlpOptions | None
        Move-limit, feasibility-retry, line-search, linear-subproblem,
        convergence, and iteration controls; :class:`SlpOptions` defaults are
        used when omitted.
    relative_move_limit : bool
        Scale the move allowance by ``max(abs(x), 1)`` instead of using an
        absolute allowance at every coordinate. Ignored when
        ``move_limit_function`` is supplied.
    move_limit_function : MoveLimitFunction | None
        Optional callback ``(point, move_limit, lower, upper) -> Bounds``
        implementing a custom move-limit strategy. When
        omitted, ``relative_move_limit`` selects between the built-in
        :func:`relative_move_limits` and :func:`absolute_move_limits`.
    gradient_function : GradientFunction | None
        Optional analytic objective-gradient callback.
    jacobian_function : JacobianFunction | None
        Optional analytic constraint-Jacobian callback.
    linear_solver : LinearSubproblemSolver | None
        Callback solving each bounded linearized objective/constraint subproblem;
        the package linear-program solver is used when omitted.
    line_search_function : ConstraintLineSearch | None
        Callback used to select a step along each search direction.
    convergence_function : ConstraintConvergence | None
        Optional callback implementing a custom convergence criterion.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design/objective/constraint residuals, termination status,
        evaluation counts, and sequential linearization history.

    """

    options = SlpOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = ObjectiveEvaluator(problem)
    current = _single_initial(problem)
    initial_fun = evaluator.scalar(current)
    current_fun = initial_fun
    current_constraints = constraints.evaluate(current)
    move_limit = options.move_limit
    history: list[ConstrainedIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        objective_gradient = _objective_gradient(
            evaluator.scalar, current, gradient_function, problem.bounds
        )
        inequality_jacobian, equality_jacobian = _jacobians(problem, current, jacobian_function)
        feasible_step: FloatArray | None = None
        next_constraints: ConstraintValues | None = None
        trial_move = move_limit
        for _ in range(options.max_feasibility_retries):
            if move_limit_function is not None:
                move_bounds = move_limit_function(
                    current, trial_move, problem.bounds.lower, problem.bounds.upper
                )
            else:
                move_bounds = (
                    relative_move_limits(
                        current, trial_move, problem.bounds.lower, problem.bounds.upper
                    )
                    if relative_move_limit
                    else absolute_move_limits(
                        current, trial_move, problem.bounds.lower, problem.bounds.upper
                    )
                )
            delta_bounds = Bounds(move_bounds.lower - current, move_bounds.upper - current)
            lp = LinearProgram(
                linear=objective_gradient,
                constant=current_fun,
                bounds=delta_bounds,
                inequality_matrix=inequality_jacobian,
                inequality_rhs=-current_constraints.inequality.reshape(-1),
                equality_matrix=equality_jacobian,
                equality_rhs=-current_constraints.equality.reshape(-1),
            )
            lp_result = (
                solve_linear_program(lp, options=options.linear_program_options)
                if linear_solver is None
                else linear_solver(lp)
            )
            if lp_result.success:
                candidate = problem.bounds.clip(current + lp_result.x)[0]
                candidate_constraints = constraints.evaluate(candidate)
                if bool(candidate_constraints.feasible(options.tolerance)[0]):
                    feasible_step = candidate - current
                    next_constraints = candidate_constraints
                    break
            trial_move = max(options.minimum_move_limit, trial_move * options.move_limit_update)
        if feasible_step is None or next_constraints is None:
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "No feasible linearized step was found within the retry budget."
            break
        candidate = current + feasible_step
        if options.line_search:
            negligible, norm, _ = is_negligible_step(
                feasible_step, np.concatenate((current, candidate))
            )
            if not negligible:
                direction = feasible_step / norm if options.normalize_direction else feasible_step
                maximum = norm if options.normalize_direction else 1.0
                search = (
                    golden_section_search(
                        evaluator.scalar,
                        current,
                        direction,
                        maximum,
                        options=options.line_search_options,
                    )
                    if line_search_function is None
                    else line_search_function(evaluator.scalar, current, direction, maximum)
                )
                line_candidate = problem.bounds.clip(current + search.step_size * direction)[0]
                line_constraints = constraints.evaluate(line_candidate)
                if bool(line_constraints.feasible(options.tolerance)[0]):
                    candidate = line_candidate
                    next_constraints = line_constraints
        next_fun = evaluator.scalar(candidate)
        history.append(
            ConstrainedIteration(
                iteration=iteration,
                best_x=candidate.copy(),
                best_fun=next_fun,
                constraints=next_constraints,
            )
        )
        converged = _constrained_has_converged(
            current_fun,
            next_fun,
            next_constraints,
            iteration,
            options.tolerance,
            convergence_function,
            require_feasible=False,
        )
        current, current_fun, current_constraints = candidate, next_fun, next_constraints
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        move_limit = max(options.minimum_move_limit, move_limit * options.move_limit_update)
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "Objective change is within tolerance."
            break
    return _constrained_result(
        problem,
        current,
        current_fun,
        initial_fun,
        current_constraints,
        history,
        status,
        message,
        evaluator,
    )


@account_evaluations
def sequential_quadratic_programming(
    problem: OptimizationProblem,
    *,
    options: SqpOptions | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: Callable[[Callable[[FloatArray], float], FloatArray], FloatArray]
    | None = None,
    jacobian_function: JacobianFunction | None = None,
    quadratic_solver: QuadraticSubproblemSolver | None = None,
    line_search_function: ConstraintLineSearch | None = None,
    convergence_function: ConstraintConvergence | None = None,
) -> ConstrainedOptimizationResult:
    """Solve a nonlinear constrained problem using SQP and a merit line search.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : SqpOptions | None
        Hessian formulation, multiplier initialization, line-search,
        quadratic-subproblem, convergence, and iteration controls;
        :class:`SqpOptions` defaults are used when omitted.
    gradient_function : GradientFunction | None
        Optional analytic objective-gradient callback.
    hessian_function : Callable[[Callable[[FloatArray], float], FloatArray], FloatArray] | None
        Optional analytic objective-Hessian callback.
    jacobian_function : JacobianFunction | None
        Optional analytic constraint-Jacobian callback.
    quadratic_solver : QuadraticSubproblemSolver | None
        Callback solving each quadratic Lagrangian model with linearized
        constraints and returning step and multiplier estimates.
    line_search_function : ConstraintLineSearch | None
        Callback used to select a step along each search direction.
    convergence_function : ConstraintConvergence | None
        Optional callback implementing a custom convergence criterion.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design/objective/constraint residuals, termination status,
        evaluation counts, and per-iteration point, objective, and constraint records.

    """

    options = SqpOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = ObjectiveEvaluator(problem)
    current = _single_initial(problem)
    initial_fun = evaluator.scalar(current)
    current_fun = initial_fun
    current_constraints = constraints.evaluate(current)
    dimension = problem.bounds.dimension
    hessian = np.eye(dimension)
    previous_gradient: FloatArray | None = None
    previous_point: FloatArray | None = None
    history: list[ConstrainedIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    inequality_multipliers = _initial_multipliers(
        options.initial_inequality_multipliers,
        current_constraints.inequality.shape[1],
        "initial_inequality_multipliers",
    )
    equality_multipliers = _initial_multipliers(
        options.initial_equality_multipliers,
        current_constraints.equality.shape[1],
        "initial_equality_multipliers",
    )
    inequality_weights = np.abs(inequality_multipliers)
    equality_weights = np.abs(equality_multipliers)
    for iteration in range(1, options.max_iterations + 1):
        gradient = _objective_gradient(evaluator.scalar, current, gradient_function, problem.bounds)
        update_gradient = gradient
        if options.use_lagrangian_quadratic_formulation:
            update_gradient = finite_difference_gradient(
                partial(
                    _lagrangian_value,
                    evaluator=evaluator,
                    constraints=constraints,
                    inequality_multipliers=inequality_multipliers.copy(),
                    equality_multipliers=equality_multipliers.copy(),
                ),
                current,
                bounds=problem.bounds,
            )
        if options.use_bfgs:
            if previous_gradient is not None and previous_point is not None:
                if options.use_lagrangian_quadratic_formulation:
                    previous_gradient = finite_difference_gradient(
                        partial(
                            _lagrangian_value,
                            evaluator=evaluator,
                            constraints=constraints,
                            inequality_multipliers=inequality_multipliers.copy(),
                            equality_multipliers=equality_multipliers.copy(),
                        ),
                        previous_point,
                        bounds=problem.bounds,
                    )
                hessian, _ = bfgs_hessian_update(
                    hessian, current - previous_point, update_gradient - previous_gradient
                )
        else:
            hessian_objective = evaluator.scalar
            if options.use_lagrangian_quadratic_formulation:
                hessian_objective = partial(
                    _lagrangian_value,
                    evaluator=evaluator,
                    constraints=constraints,
                    inequality_multipliers=inequality_multipliers.copy(),
                    equality_multipliers=equality_multipliers.copy(),
                )
            hessian = np.asarray(
                finite_difference_hessian(hessian_objective, current, bounds=problem.bounds)
                if hessian_function is None
                else hessian_function(hessian_objective, current.copy()),
                dtype=np.float64,
            )
            if hessian.shape != (dimension, dimension) or not np.all(np.isfinite(hessian)):
                raise ValueError("hessian_function must return a finite square variable matrix.")
        inequality_jacobian, equality_jacobian = _jacobians(problem, current, jacobian_function)
        qp = QuadraticProgram(
            quadratic=0.5 * hessian,
            linear=gradient,
            constant=current_fun,
            bounds=Bounds(problem.bounds.lower - current, problem.bounds.upper - current),
            inequality_matrix=inequality_jacobian,
            inequality_rhs=-current_constraints.inequality.reshape(-1),
            equality_matrix=equality_jacobian,
            equality_rhs=-current_constraints.equality.reshape(-1),
        )
        qp_result = (
            solve_quadratic_program(
                qp, np.zeros(dimension), options=options.quadratic_program_options
            )
            if quadratic_solver is None
            else quadratic_solver(qp, np.zeros(dimension))
        )
        if not qp_result.success:
            status = qp_result.status
            message = "SQP subproblem failed: " + qp_result.message
            break
        step = qp_result.x
        negligible, norm, _ = is_negligible_step(step, np.concatenate((current, current + step)))
        if negligible:
            candidate = current.copy()
        else:
            direction = step / norm if options.normalize_direction else step
            maximum = norm if options.normalize_direction else 1.0
            inequality_multiplier = qp_result.inequality_multipliers[
                : current_constraints.inequality.shape[1]
            ]
            equality_multiplier = qp_result.equality_multipliers
            inequality_multipliers = inequality_multiplier.copy()
            equality_multipliers = equality_multiplier.copy()
            if iteration == 1:
                inequality_weights = np.abs(inequality_multiplier)
                equality_weights = np.abs(equality_multiplier)
            else:
                inequality_weights = np.maximum(
                    np.abs(inequality_multiplier),
                    0.5 * (inequality_weights + np.abs(inequality_multiplier)),
                )
                equality_weights = np.maximum(
                    np.abs(equality_multiplier),
                    0.5 * (equality_weights + np.abs(equality_multiplier)),
                )

            merit = partial(
                _merit_value,
                evaluator=evaluator,
                constraints=constraints,
                inequality_weights=inequality_weights.copy(),
                equality_weights=equality_weights.copy(),
            )
            search = (
                golden_section_search(
                    merit,
                    current,
                    direction,
                    maximum,
                    options=options.line_search_options,
                )
                if line_search_function is None
                else line_search_function(merit, current, direction, maximum)
            )
            candidate = problem.bounds.clip(current + search.step_size * direction)[0]
        next_fun = evaluator.scalar(candidate)
        next_constraints = constraints.evaluate(candidate)
        history.append(
            ConstrainedIteration(
                iteration=iteration,
                best_x=candidate.copy(),
                best_fun=next_fun,
                constraints=next_constraints,
            )
        )
        converged = _constrained_has_converged(
            current_fun,
            next_fun,
            next_constraints,
            iteration,
            options.tolerance,
            convergence_function,
            require_feasible=True,
        )
        previous_point, previous_gradient = current, update_gradient
        current, current_fun, current_constraints = candidate, next_fun, next_constraints
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "SQP objective and feasibility tolerances are satisfied."
            break
    return _constrained_result(
        problem,
        current,
        current_fun,
        initial_fun,
        current_constraints,
        history,
        status,
        message,
        evaluator,
    )


@account_evaluations
def method_of_moving_asymptotes(
    problem: OptimizationProblem,
    *,
    options: MmaOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
    subproblem_solver: MmaSubproblemSolver | None = None,
    convergence_function: ConstraintConvergence | None = None,
) -> ConstrainedOptimizationResult:
    """Solve a smooth constrained problem using separable reciprocal MMA approximations.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : MmaOptions | None
        Asymptote initialization/update, move-limit, subproblem-budget,
        convergence, and iteration controls; :class:`MmaOptions` defaults are
        used when omitted.
    gradient_function : GradientFunction | None
        Optional analytic objective-gradient callback.
    jacobian_function : JacobianFunction | None
        Optional analytic constraint-Jacobian callback.
    subproblem_solver : MmaSubproblemSolver | None
        Callback minimizing each reciprocal MMA approximation; the native
        bounded SLSQP subproblem route is used when omitted.
    convergence_function : ConstraintConvergence | None
        Optional callback implementing a custom convergence criterion.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design/objective/constraint residuals, termination status,
        evaluation counts, and per-iteration point, objective, and constraint records.

    """

    options = MmaOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = ObjectiveEvaluator(problem)
    current = _single_initial(problem)
    initial_fun = evaluator.scalar(current)
    current_fun = initial_fun
    current_constraints = constraints.evaluate(current)
    previous_one = current.copy()
    previous_two = current.copy()
    lower_asymptote = current - options.initial_asymptote_fraction * problem.bounds.width
    upper_asymptote = current + options.initial_asymptote_fraction * problem.bounds.width
    history: list[ConstrainedIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        objective_gradient = _objective_gradient(
            evaluator.scalar, current, gradient_function, problem.bounds
        )
        inequality_jacobian, equality_jacobian = _jacobians(problem, current, jacobian_function)
        values = np.concatenate(([current_fun], current_constraints.inequality.reshape(-1)))
        derivatives = np.vstack((objective_gradient, inequality_jacobian))
        if iteration > 2:
            oscillating = np.sign(current - previous_one) != np.sign(previous_one - previous_two)
            relax = (1.0 / options.asymptote_update) ** options.asymptote_relaxation_exponent
            factor = np.where(oscillating, options.asymptote_update, relax)
            lower_asymptote = current - factor * (previous_one - lower_asymptote)
            upper_asymptote = current + factor * (upper_asymptote - previous_one)
        else:
            lower_asymptote = current - options.initial_asymptote_fraction * problem.bounds.width
            upper_asymptote = current + options.initial_asymptote_fraction * problem.bounds.width
        p = np.maximum(derivatives, 0.0) * (upper_asymptote - current) ** 2
        q = np.maximum(-derivatives, 0.0) * (current - lower_asymptote) ** 2
        r = values - np.sum(
            p / (upper_asymptote - current) + q / (current - lower_asymptote), axis=1
        )
        lower = np.maximum(
            (1.0 - options.move_limit_fraction) * lower_asymptote
            + options.move_limit_fraction * current,
            problem.bounds.lower,
        )
        upper = np.minimum(
            (1.0 - options.move_limit_fraction) * upper_asymptote
            + options.move_limit_fraction * current,
            problem.bounds.upper,
        )

        scipy_constraints: list[dict[str, object]] = []
        for row in range(current_constraints.inequality.shape[1]):
            scipy_constraints.append(
                {
                    "type": "ineq",
                    "fun": partial(
                        _reciprocal_value,
                        row=row + 1,
                        positive=p,
                        negative=q,
                        constant=r,
                        lower_asymptote=lower_asymptote,
                        upper_asymptote=upper_asymptote,
                        multiplier=-1.0,
                    ),
                }
            )
        for row in range(current_constraints.equality.shape[1]):
            initial_residual = float(current_constraints.equality[0, row])
            gradient = equality_jacobian[row]
            scipy_constraints.append(
                {
                    "type": "eq",
                    "fun": partial(
                        _linearized_equality,
                        initial_residual=initial_residual,
                        gradient=gradient,
                        center=current.copy(),
                    ),
                }
            )
        reciprocal_objective = partial(
            _reciprocal_value,
            row=0,
            positive=p,
            negative=q,
            constant=r,
            lower_asymptote=lower_asymptote,
            upper_asymptote=upper_asymptote,
            multiplier=1.0,
        )
        if subproblem_solver is None:
            result = minimize(
                reciprocal_objective,
                current,
                method="SLSQP",
                bounds=list(zip(lower, upper, strict=True)),
                constraints=scipy_constraints,
                options={
                    "maxiter": options.subproblem_max_iterations,
                    "ftol": options.tolerance,
                    "disp": False,
                },
            )
            if result.x is None or not np.all(np.isfinite(result.x)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The MMA reciprocal subproblem failed numerically."
                break
            if not result.success:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "MMA subproblem did not converge: " + str(result.message)
                break
            candidate_raw = result.x
        else:
            candidate_raw = subproblem_solver(
                reciprocal_objective,
                current.copy(),
                Bounds(lower, upper),
                tuple(scipy_constraints),
                options.tolerance,
            )
            if not np.all(np.isfinite(candidate_raw)):
                raise ValueError("subproblem_solver returned non-finite values.")
        candidate = problem.bounds.clip(candidate_raw)[0]
        next_fun = evaluator.scalar(candidate)
        next_constraints = constraints.evaluate(candidate)
        history.append(
            ConstrainedIteration(
                iteration=iteration,
                best_x=candidate.copy(),
                best_fun=next_fun,
                constraints=next_constraints,
            )
        )
        converged = _constrained_has_converged(
            current_fun,
            next_fun,
            next_constraints,
            iteration,
            options.tolerance,
            convergence_function,
            require_feasible=True,
        )
        previous_two, previous_one = previous_one, current
        current, current_fun, current_constraints = candidate, next_fun, next_constraints
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "MMA objective and feasibility tolerances are satisfied."
            break
    return _constrained_result(
        problem,
        current,
        current_fun,
        initial_fun,
        current_constraints,
        history,
        status,
        message,
        evaluator,
    )


@account_evaluations
def penalty_barrier(
    problem: OptimizationProblem,
    *,
    base_optimizer: BaseOptimizer = differential_evolution,
    options: PenaltyOptions | None = None,
    barrier: bool = False,
) -> ConstrainedOptimizationResult:
    """Repeatedly solve penalized subproblems while updating the penalty factor.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    base_optimizer : BaseOptimizer, default=differential_evolution
        Scalar optimizer applied to each penalized or barrier subproblem.
    options : PenaltyOptions | None
        Initial penalty factor, outer iteration budget, convergence tolerance,
        update callback, and stop callback; :class:`PenaltyOptions` defaults are
        used when omitted.
    barrier : bool
        Use logarithmic/inverse interior barriers when true; otherwise use
        squared inequality and equality penalties. Barrier mode requires an
        injected backend declaring ``supports_infinite_objective=True``; native
        finite-objective backends are rejected before evaluating the model.

    Returns
    -------
    ConstrainedOptimizationResult
        Best constrained design/objective/residuals, outer-loop termination
        data, evaluation counts, and per-iteration point, objective, and constraint records.

    """

    options = PenaltyOptions() if options is None else options
    if barrier and not getattr(base_optimizer, "supports_infinite_objective", False):
        raise ValueError(
            "barrier requires a base_optimizer declaring supports_infinite_objective=True; "
            "native finite-objective solvers are incompatible"
        )
    constraints = _required_constraints(problem)
    original_evaluator = ObjectiveEvaluator(problem)
    initial = _single_initial(problem)
    initial_fun = original_evaluator.scalar(initial)
    current, current_fun = initial.copy(), initial_fun
    current_constraints = constraints.evaluate(current)
    factor = options.initial_penalty_factor
    history: list[ConstrainedIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum outer iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        penalized = partial(
            _penalized_values,
            problem=problem,
            constraints=constraints,
            factor=factor,
            barrier=barrier,
        )

        subproblem = OptimizationProblem(
            objective=penalized,
            initial_design=current,
            bounds=problem.bounds,
            name="penalized_subproblem",
        )
        subresult = base_optimizer(subproblem)
        candidate = subresult.x.copy()
        next_fun = original_evaluator.scalar(candidate)
        next_constraints = constraints.evaluate(candidate)
        history.append(
            ConstrainedIteration(
                iteration=iteration,
                best_x=candidate.copy(),
                best_fun=next_fun,
                constraints=next_constraints,
            )
        )
        converged = abs(next_fun - current_fun) <= options.tolerance and bool(
            next_constraints.feasible(options.tolerance)[0]
        )
        current, current_fun, current_constraints = candidate, next_fun, next_constraints
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        update = options.update or penalty_factor_update
        factor = float(update(options.initial_penalty_factor, factor, iteration))
        if factor <= 0.0 or not np.isfinite(factor):
            raise ValueError("penalty update must return a finite positive value.")
        if converged:
            status = OptimizationStatus.CONVERGED
            message = "Outer objective and feasibility tolerances are satisfied."
            break
    return _constrained_result(
        problem,
        current,
        current_fun,
        initial_fun,
        current_constraints,
        history,
        status,
        message,
        original_evaluator,
    )


def _constraint_jacobians(
    problem: OptimizationProblem, point: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Evaluate inequality and equality Jacobians at a single design point."""
    constraints = _required_constraints(problem)
    values = constraints.evaluate(point)
    inequality_count = values.inequality.shape[1]
    equality_count = values.equality.shape[1]
    inequality = (
        finite_difference_jacobian(
            lambda x: constraints.evaluate(x).inequality.reshape(-1), point, bounds=problem.bounds
        )
        if inequality_count
        else np.empty((0, point.size))
    )
    equality = (
        finite_difference_jacobian(
            lambda x: constraints.evaluate(x).equality.reshape(-1), point, bounds=problem.bounds
        )
        if equality_count
        else np.empty((0, point.size))
    )
    return inequality, equality


def _objective_gradient(
    objective: Callable[[FloatArray], float],
    point: FloatArray,
    gradient_function: GradientFunction | None,
    bounds: Bounds,
) -> FloatArray:
    """Evaluate or finite-difference the scalar objective gradient."""
    value = (
        finite_difference_gradient(objective, point, bounds=bounds)
        if gradient_function is None
        else gradient_function(objective, point.copy())
    )
    gradient = np.asarray(value, dtype=np.float64).reshape(-1)
    if gradient.shape != point.shape or not np.all(np.isfinite(gradient)):
        raise ValueError("gradient_function must return one finite value per variable.")
    return gradient


def _jacobians(
    problem: OptimizationProblem,
    point: FloatArray,
    jacobian_function: JacobianFunction | None,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate supplied Jacobians or finite-difference constraint callbacks."""
    values = (
        _constraint_jacobians(problem, point)
        if jacobian_function is None
        else jacobian_function(problem, point.copy())
    )
    constraints = _required_constraints(problem).evaluate(point)
    expected_inequality = (constraints.inequality.shape[1], point.size)
    expected_equality = (constraints.equality.shape[1], point.size)
    inequality = np.asarray(values[0], dtype=np.float64)
    equality = np.asarray(values[1], dtype=np.float64)
    if inequality.shape != expected_inequality or equality.shape != expected_equality:
        raise ValueError("jacobian_function returned matrices with incompatible shapes.")
    if not np.all(np.isfinite(inequality)) or not np.all(np.isfinite(equality)):
        raise ValueError("jacobian_function returned non-finite values.")
    return inequality, equality


def _constrained_has_converged(
    previous_fun: float,
    next_fun: float,
    constraints: ConstraintValues,
    iteration: int,
    tolerance: float,
    convergence_function: ConstraintConvergence | None,
    *,
    require_feasible: bool,
) -> bool:
    """Test step, objective, and feasibility tolerances for constrained solvers."""
    if convergence_function is not None:
        return bool(convergence_function(previous_fun, next_fun, constraints, iteration, tolerance))
    objective_converged = abs(next_fun - previous_fun) <= tolerance
    return objective_converged and (
        not require_feasible or bool(constraints.feasible(tolerance)[0])
    )


def _required_constraints(problem: OptimizationProblem) -> NonlinearConstraints:
    """Return a validated nonempty constraint sequence."""
    if problem.constraints is None:
        raise ValueError("this optimizer requires nonlinear constraints.")
    return problem.constraints


def _single_initial(problem: OptimizationProblem) -> FloatArray:
    """Return the sole initial design point required by local solvers."""
    problem.require_continuous("constrained optimization")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("constrained optimization requires finite bounds.")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("this optimizer requires exactly one initial point.")
    return np.asarray(problem.initial_design[0].copy(), dtype=np.float64)


def _constrained_result(
    problem: OptimizationProblem,
    current: FloatArray,
    current_fun: float,
    initial_fun: float,
    current_constraints: ConstraintValues,
    history: list[ConstrainedIteration],
    status: OptimizationStatus,
    message: str,
    evaluator: ObjectiveEvaluator,
) -> ConstrainedOptimizationResult:
    """Assemble a constrained result with consistent histories and counters."""
    feasible = bool(
        current_constraints.feasible(
            problem.constraints.tolerance if problem.constraints is not None else 0.0
        )[0]
    )
    if status is OptimizationStatus.CONVERGED and feasible:
        tolerance = problem.constraints.tolerance if problem.constraints is not None else 1e-6
        if not _is_stationary(problem, current, current_constraints, tolerance, evaluator.scalar):
            status = OptimizationStatus.NO_FEASIBLE_STEP
            message = "Objective stagnated before first-order stationarity was established."
    return ConstrainedOptimizationResult(
        problem=problem,
        x=current.copy(),
        fun=current_fun,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible,
        message=message,
        n_iterations=len(history),
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=len(history),
            subproblems=len(history),
        ),
        initial_x=_single_initial(problem),
        initial_fun=initial_fun,
        history=tuple(history),
        final_constraints=current_constraints,
    )


def _is_stationary(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    tolerance: float,
    objective: Callable[[FloatArray], float],
) -> bool:
    """Reject false convergence when the linearized feasible cone has descent."""
    gradient = finite_difference_gradient(
        objective,
        point,
        bounds=problem.bounds,
    )
    inequality, equality = _constraint_jacobians(problem, point)
    active = values.inequality.reshape(-1) >= -max(tolerance, 1e-8)
    lower = np.maximum(problem.bounds.lower - point, -1.0)
    upper = np.minimum(problem.bounds.upper - point, 1.0)
    result = linprog(
        gradient,
        A_ub=inequality[active] if np.any(active) else None,
        b_ub=np.zeros(np.count_nonzero(active)) if np.any(active) else None,
        A_eq=equality if equality.size else None,
        b_eq=np.zeros(equality.shape[0]) if equality.size else None,
        bounds=list(zip(lower, upper, strict=True)),
        method="highs",
    )
    return bool(result.success and result.fun >= -max(np.sqrt(tolerance), 1e-6))
