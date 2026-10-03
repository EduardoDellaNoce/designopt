"""Moving-asymptote optimization using separable reciprocal subproblems.

Approximate each objective/inequality row by sum(p/(U-x) + q/(x-L)) + r,
matching its value and gradient at the current point. Positive derivatives
contribute to p and negative derivatives to q. After two steps, shrink
asymptote distances for oscillating coordinates and relax them otherwise.
Move bounds keep candidate designs away from the reciprocal poles. Fixed
coordinates retain their bound value, zero derivative, and finite asymptote
distances, so reciprocal arithmetic remains defined.

The outer loop solves the reciprocal objective and inequality approximations,
with linearized equalities, using SciPy SLSQP by default. A subproblem callback
can replace that solve. The standalone mma_subproblem function below exposes
a coefficient-based reciprocal subproblem interface. Accepted endpoints and
actual residuals are recorded; shared finalization checks feasibility and
stationarity before reporting convergence.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem, NonlinearConstraints
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
...     constraints=NonlinearConstraints(inequality=lambda points: points[:, :1]-0.5),
... )
>>> from designopt.point import method_of_moving_asymptotes, MmaOptions
>>> result = method_of_moving_asymptotes(problem, options=MmaOptions(max_iterations=20))
>>> bool(result.objective_value < 1.0)
True
>>> bool(result.final_constraints.feasible(1e-4)[0])
True
>>> first_step_residuals = result.history[0].constraints

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from scipy.optimize import minimize

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.numdiff import DerivativePolicy
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.methods._constrained import (
    ConstraintConvergence,
    GradientFunction,
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_gradient,
    _required_constraints,
    _single_initial,
)
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    Bounds,
    FloatArray,
    NonlinearConstraints,
    OptimizationProblem,
    _as_real_array,
    _normalize_real_fields,
)
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class MmaOptions(ImmutableArrayRecord):
    """Method of Moving Asymptotes controls.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Bound-aware numerical gradient, Jacobian and Hessian relative steps.
        Supplied analytic providers remain in use during final verification.
    stationarity : StationarityOptions
        Final verification, active-set and descent-LP settings; verification
        remains enabled by default.
    history_stride : int
        Retain first, latest, and each stride-th completed iteration.
    history_limit : int | None
        Optional positive cap retaining the latest selected records; counts
        and completed iterations remain independent of trace retention.
    max_iterations : int
        Maximum number of algorithm iterations.
    tolerance : float
        Absolute objective-change convergence tolerance.
    initial_asymptote_fraction : float
        Initial distance of the moving asymptotes from the current design
        point, as a fraction of the variable's bounded range.
    asymptote_update : float
        Factor by which the asymptote distance shrinks (oscillating) or
        grows (monotone) between iterations.
    asymptote_relaxation_exponent : float
        Exponent controlling how aggressively the asymptote distance is
        relaxed based on the sign-change history of the design variables.
    move_limit_fraction : float
        Per-variable move limit relative to the current asymptote distance.
    subproblem_max_iterations : int
        Maximum number of iterations allowed when solving the convex,
        separable MMA subproblem at each outer iteration.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
    """

    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    history_stride: int = 1
    history_limit: int | None = None
    max_iterations: int = 1000
    tolerance: float = 1e-6
    initial_asymptote_fraction: float = 1.0
    asymptote_update: float = 0.7
    asymptote_relaxation_exponent: float = 0.5
    move_limit_fraction: float = 0.1
    subproblem_max_iterations: int = 200
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
        _validate_integer(self.history_stride, "history_stride", 1)
        if self.history_limit is not None:
            _validate_integer(self.history_limit, "history_limit", 1)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.subproblem_max_iterations, "subproblem_max_iterations", 1)
        if self.tolerance < 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.initial_asymptote_fraction <= 0.0 or not np.isfinite(
            self.initial_asymptote_fraction
        ):
            raise ValueError("initial_asymptote_fraction must be finite and positive.")
        if not 0.0 < self.asymptote_update < 1.0:
            raise ValueError("asymptote_update must lie in (0, 1).")
        if self.asymptote_relaxation_exponent <= 0.0 or not np.isfinite(
            self.asymptote_relaxation_exponent
        ):
            raise ValueError("asymptote_relaxation_exponent must be finite and positive.")
        if not 0.0 < self.move_limit_fraction < 1.0:
            raise ValueError("move_limit_fraction must lie in (0, 1).")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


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
        Callback minimizing each reciprocal MMA approximation; the bounded
        SciPy SLSQP subproblem route is used when omitted.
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
    initial_objective_value = evaluator.scalar(current)
    current_objective_value = initial_objective_value
    current_constraints = constraints.evaluate(current)
    asymptote_span = np.where(problem.bounds.width > 0.0, problem.bounds.width, 1.0)
    previous_one = current.copy()
    previous_two = current.copy()
    lower_asymptote = current - options.initial_asymptote_fraction * asymptote_span
    upper_asymptote = current + options.initial_asymptote_fraction * asymptote_span
    history: list[ConstrainedIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    for iteration in range(1, options.max_iterations + 1):
        evaluator.gradient_evaluations += 1
        objective_gradient = _objective_gradient(
            evaluator.scalar, current, gradient_function, problem.bounds, options.derivative_policy
        )
        inequality_jacobian, equality_jacobian = _jacobians(
            problem, current, jacobian_function, options.derivative_policy
        )
        values = np.concatenate(
            ([current_objective_value], current_constraints.inequality.reshape(-1))
        )
        derivatives = np.vstack((objective_gradient, inequality_jacobian))
        if iteration > 2:
            oscillating = np.sign(current - previous_one) != np.sign(previous_one - previous_two)
            relax = (1.0 / options.asymptote_update) ** options.asymptote_relaxation_exponent
            factor = np.where(oscillating, options.asymptote_update, relax)
            lower_asymptote = current - factor * (previous_one - lower_asymptote)
            upper_asymptote = current + factor * (upper_asymptote - previous_one)
        else:
            lower_asymptote = current - options.initial_asymptote_fraction * asymptote_span
            upper_asymptote = current + options.initial_asymptote_fraction * asymptote_span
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
        evaluator.subproblem_evaluations += 1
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
        next_objective_value = evaluator.scalar(candidate)
        next_constraints = constraints.evaluate(candidate)
        history.append(
            ConstrainedIteration(
                iteration=iteration,
                point=candidate.copy(),
                objective_value=next_objective_value,
                constraints=next_constraints,
            )
        )
        converged = _constrained_has_converged(
            current_objective_value,
            next_objective_value,
            next_constraints,
            iteration,
            options.tolerance,
            convergence_function,
            require_feasible=True,
            constraint_tolerance=constraints.tolerance,
        )
        previous_two, previous_one = previous_one, current
        current, current_objective_value, current_constraints = (
            candidate,
            next_objective_value,
            next_constraints,
        )
        _retain_history(history, options.history_stride, options.history_limit)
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
        current_objective_value,
        initial_objective_value,
        current_constraints,
        history,
        status,
        message,
        evaluator,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=options.derivative_policy,
        stationarity=options.stationarity,
    )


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

    initial = _as_real_array(initial_design, name="initial_design").reshape(-1)
    bounds = Bounds(
        _as_real_array(lower_bound, name="lower_bound"),
        _as_real_array(upper_bound, name="upper_bound"),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and subproblem bounds have incompatible dimensions.")
    lower = _as_real_array(lower_asymptote, name="lower_asymptote").reshape(-1)
    upper = _as_real_array(upper_asymptote, name="upper_asymptote").reshape(-1)
    if lower.size != initial.size or upper.size != initial.size:
        raise ValueError("asymptotes must contain one value per design variable.")
    if np.any(lower >= bounds.lower) or np.any(upper <= bounds.upper):
        raise ValueError("subproblem bounds must lie strictly inside the asymptotes.")
    positive = _as_real_array(positive_coefficients, name="positive_coefficients")
    negative = _as_real_array(negative_coefficients, name="negative_coefficients")
    if positive.ndim == 1:
        positive = positive.reshape(1, -1)
    if negative.ndim == 1:
        negative = negative.reshape(1, -1)
    constant = _as_real_array(constants, name="constants").reshape(-1)
    expected = (constant.size, initial.size)
    if positive.shape != expected or negative.shape != expected or constant.size < 1:
        raise ValueError("MMA coefficient arrays have incompatible shapes.")
    if not all(np.all(np.isfinite(value)) for value in (positive, negative, constant)):
        raise ValueError("MMA coefficients must contain only finite values.")

    equality_values = (
        np.empty(0, dtype=np.float64)
        if equality_initial_values is None
        else _as_real_array(equality_initial_values, name="equality_initial_values").reshape(-1)
    )
    equality_matrix = (
        np.empty((0, initial.size), dtype=np.float64)
        if equality_gradients is None
        else _as_real_array(equality_gradients, name="equality_gradients")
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
