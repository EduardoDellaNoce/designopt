"""Solve smooth constrained problems with the Method of Moving Asymptotes (MMA).

Accept one continuous initial design, finite bounds, configured residuals, and optional
derivative/subproblem callbacks. Return accepted endpoints, evaluator objectives, actual residuals,
counts, and iteration records. Use SciPy sequential least squares programming (SLSQP) for each
subproblem unless a callback replaces it. The public mma_subproblem solves one subproblem from its
approximation coefficients with the same solver path. Final feasibility and default stationarity
verification qualify convergence after objective stagnation. The stationarity check searches
linearized feasible directions for significant first-order objective decrease.

Approximate each objective/inequality row by sum(p/(U-x) + q/(x-L)) + r. Match its current value and
gradient; positive derivatives contribute to p and negative derivatives to q. After two steps,
shrink asymptote distances for changing motion signs and relax them otherwise. Move bounds keep
candidates away from the reciprocal poles, where a denominator becomes zero. Linearize equalities
about the current point. Fixed coordinates retain their bound value and use a finite unit asymptote
span. Bound-aware numerical derivatives are zero for fixed coordinates, so their reciprocal
arithmetic remains defined. The approximations describe local behavior and do not certify global
optimality.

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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.validation import validate_integer
from designopt.point._accounting import account_evaluations
from designopt.point.differentiation import DerivativePolicy
from designopt.point.methods._gradient import (
    GradientFunction,
    _gradient,
    _single_initial_point,
)
from designopt.point.methods.constrained import (
    ConstraintConvergence,
    JacobianFunction,
    StationarityOptions,
    _constrained_has_converged,
    _constrained_result,
    _jacobians,
    _objective_evaluator,
    _required_constraints,
)
from designopt.point.problem import Bounds, OptimizationProblem, _normalize_real_fields
from designopt.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class MmaOptions(ImmutableArrayRecord):
    """Configure Method of Moving Asymptotes (MMA) local approximations and subproblem solves.

    Default to 1000 iterations, tolerance=1e-6, and initial_asymptote_fraction=1. Use
    asymptote_update=0.7 to shrink changing-sign motion and its inverse power for relaxation.
    Default asymptote_relaxation_exponent=0.5 controls that relaxation. move_limit_fraction=0.1
    keeps move bounds strictly inside asymptotes. Allow 200 iterations in the default reciprocal
    subproblem solver. StationarityOptions verifies feasible local descent before accepting a
    stagnation-based convergence claim.

    An asymptote is a coordinate where a reciprocal model term would diverge.
    Bounds inside these limits keep denominators nonzero.
    Moving the limits changes local curvature in response to the preceding design motion.

    Attributes
    ----------
    derivative_policy : DerivativePolicy
        Relative steps for numerical gradients, Jacobians, and Hessians inside bounds.
        Use supplied analytic providers during final verification too.
    stationarity : StationarityOptions
        Controls for final verification, active inequalities, and feasible-descent
        linear programs. Enable verification by default.
    history_stride : int
        Retain the first and latest completed iterations, and every history_stride iterations.
        A positive integer.
    history_limit : int | None
        Positive optional limit on retained records. Keep the latest selected records.
        Retention does not change counts or completed iterations.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    tolerance : float
        Absolute objective-change convergence tolerance.
    initial_asymptote_fraction : float
        Initial distance of the moving asymptotes from the current design
        point, as a fraction of the variable's bounded range.
    asymptote_update : float
        Shrink factor for changing motion signs. Otherwise, relax distances
        by (1/asymptote_update)**asymptote_relaxation_exponent. Strictly between zero and one.
    asymptote_relaxation_exponent : float
        Exponent controlling how aggressively the asymptote distance is
        relaxed based on the sign-change history of the design variables. Finite and positive.
    move_limit_fraction : float
        Fraction blending each asymptote toward the current point to form a move bound;
        larger fractions give smaller allowable moves.
    subproblem_max_iterations : int
        Maximum number of iterations allowed when solving the convex,
        separable MMA subproblem at each outer iteration. A positive integer.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. Return true to request termination.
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
        """Validate asymptote motion, subproblem limits, and final-verification policies.

        Require positive initial spans and relaxation exponents.
        Require shrink and move fractions between zero and one.
        These limits control reciprocal curvature and keep steps away from the model's poles.

        Raises
        ------
        TypeError
            If integer controls, policy objects, or stop_callback have incompatible types.
        ValueError
            If counts, tolerances, or asymptote controls violate their declared limits.
        """
        _normalize_real_fields(self)
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions")
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.subproblem_max_iterations, "subproblem_max_iterations", minimum=1)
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


@dataclass(frozen=True, slots=True, eq=False)
class MmaSubproblemResult(ImmutableArrayRecord):
    """Hold the candidate and solver evidence of one MMA reciprocal subproblem.

    Attributes
    ----------
    point : FloatArray
        Candidate design with shape ``(n_variables,)``, in absolute design coordinates.
    objective_value : float
        Reciprocal approximation objective at ``point``; NaN when ``point`` is not finite or
        lies outside the subproblem bounds, where the approximation is not a valid model.
    success : bool
        SciPy SLSQP success flag, false for a non-finite candidate or a candidate outside the
        subproblem bounds. A custom ``subproblem_solver`` reports no flag, so its finite design
        inside the bounds gives True.
    message : str
        SciPy SLSQP termination message; empty for a custom ``subproblem_solver``.
    """

    point: FloatArray
    objective_value: float
    success: bool
    message: str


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
    """Solve a smooth constrained objective with Method of Moving Asymptotes (MMA) approximations.

    Use one continuous initial point, finite bounds, and analytic or bounded numerical
    gradients/Jacobians. Construct reciprocal objective and inequality rows with linearized
    equalities. Solve them using SciPy sequential least squares programming (SLSQP) unless
    subproblem_solver replaces it. Return accepted endpoints, actual residuals, counts, and retained
    outer history. Adaptive asymptotes control reciprocal curvature and the region of each local
    approximation.

    An asymptote is a coordinate where a reciprocal model term would diverge.
    Moving these limits changes local curvature while keeping each trial safely away from a zero
    denominator.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : MmaOptions | None
        Asymptote initialization and updates, move bounds, subproblem budgets,
        convergence, and outer iteration controls. If omitted, use
        :class:`MmaOptions` defaults.
    gradient_function : GradientFunction | None
        Optional ``(scalar, copied_point) -> gradient`` callback for the
        supplied scalar objective. Return one finite real component per variable;
        the result is flattened to shape ``(n_variables,)``.
        If omitted, use bound-aware finite differences under derivative_policy.
    jacobian_function : JacobianFunction | None
        Optional ``(problem, copied_point) -> (inequality, equality)`` callback.
        Return finite real Jacobian matrices with one residual per row and
        one variable per column. An absent family has shape ``(0, n_variables)``.
        If omitted, use bound-aware finite differences under derivative_policy.
    subproblem_solver : MmaSubproblemSolver | None
        Optional ``(reciprocal_scalar, point, bounds, constraints, tolerance) -> design``
        callback. point is a copy. Return a finite real design vector with shape
        ``(n_variables,)``, in absolute design coordinates. The method clips it
        to the problem box before evaluating actual objective and residuals.
        constraints is a tuple of SciPy constraint dictionaries: inequalities
        require nonnegative values, and equalities require zero values.
        If omitted, use bounded SciPy sequential least squares programming (SLSQP).
    convergence_function : ConstraintConvergence | None
        Optional ``(previous, next, constraints, iteration, tolerance) -> bool``
        callback. previous and next are consecutive scalar objective values;
        constraints contains the next design's actual residuals in one row.
        Iteration starts at one. A true decision triggers final verification.

    Returns
    -------
    ConstrainedOptimizationResult
        Final design, objective, constraint residuals, status, and evaluation counts.
        Include retained design, objective, and constraint records for outer iterations.
    """

    options = MmaOptions() if options is None else options
    constraints = _required_constraints(problem)
    evaluator = _objective_evaluator(problem)
    current = _single_initial_point(problem)
    initial_objective_value = evaluator.scalar(current)
    current_objective_value = initial_objective_value
    current_constraints = constraints(current)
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
        objective_gradient = _gradient(
            evaluator.scalar,
            current,
            options.derivative_policy.gradient_relative_step,
            gradient_function,
            problem.bounds,
            value_at_point=current_objective_value,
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

        evaluator.subproblem_evaluations += 1
        candidate_raw, solved, solver_message = _solve_reciprocal_subproblem(
            current,
            p,
            q,
            r,
            lower_asymptote,
            upper_asymptote,
            lower,
            upper,
            current_constraints.equality[0],
            equality_jacobian,
            tolerance=options.tolerance,
            max_iterations=options.subproblem_max_iterations,
            subproblem_solver=subproblem_solver,
        )
        if subproblem_solver is None:
            if candidate_raw is None or not np.all(np.isfinite(candidate_raw)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The MMA reciprocal subproblem failed numerically."
                break
            if not solved:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "MMA subproblem did not converge: " + solver_message
                break
        elif not np.all(np.isfinite(candidate_raw)):
            raise ValueError("subproblem_solver returned non-finite values.")
        candidate = problem.bounds.clip(candidate_raw)[0]
        next_objective_value = evaluator.scalar(candidate)
        next_constraints = constraints(candidate)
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
    """Evaluate one separable reciprocal Method of Moving Asymptotes (MMA) row.

    Sum upper- and lower-asymptote terms, add the row constant, and apply multiplier. Use
    multiplier=-1 to adapt a residual to SciPy's nonnegative inequality convention. The caller must
    keep point strictly between the asymptotes to avoid reciprocal poles.

    The row value is ``multiplier * (sum(p / (U - x) + q / (x - L)) + r)``, with p, q, and r
    the row's positive, negative, and constant coefficients.

    Parameters
    ----------
    point : FloatArray
        Design vector strictly between the asymptotes, shape (n_variables,).
    row : int
        Row of the coefficient arrays: 0 is the objective, later rows are inequalities.
    positive, negative : FloatArray
        Nonnegative coefficients p and q, shape (n_rows, n_variables).
    constant : FloatArray
        Row constants r, shape (n_rows,).
    lower_asymptote, upper_asymptote : FloatArray
        Asymptotes L and U, shape (n_variables,), with ``L < x < U``.
    multiplier : float
        Sign factor, 1 or -1.

    Returns
    -------
    float
        Approximated row value at ``point``.
    """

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
    """Return an affine (linear terms plus a constant) equality approximation about center.

    Add initial_residual to gradient dotted with point-center.
    This first-order model preserves the original residual value and derivative at
    center.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (n_variables,).
    initial_residual : float
        Equality residual at ``center``.
    gradient : FloatArray
        Residual gradient at ``center``, shape (n_variables,).
    center : FloatArray
        Linearization point, shape (n_variables,).

    Returns
    -------
    float
        ``initial_residual + gradient @ (point - center)``; zero means the linearized
        equality holds.
    """

    return initial_residual + float(gradient @ (point - center))


def _solve_reciprocal_subproblem(
    initial: FloatArray,
    positive: FloatArray,
    negative: FloatArray,
    constant: FloatArray,
    lower_asymptote: FloatArray,
    upper_asymptote: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    equality_values: FloatArray,
    equality_gradients: FloatArray,
    *,
    tolerance: float,
    max_iterations: int,
    subproblem_solver: MmaSubproblemSolver | None,
) -> tuple[Any, bool, str]:
    """Build and solve one reciprocal Method of Moving Asymptotes (MMA) subproblem.

    Row zero of ``positive``, ``negative``, and ``constant`` is the objective; later rows are
    inequality residuals, nonpositive when satisfied. Equalities are linearized about
    ``initial`` from ``equality_values`` and one gradient row per equality.
    SciPy SLSQP solves within ``lower`` and ``upper`` from ``initial``, with ``tolerance`` as
    ``ftol`` and at most ``max_iterations`` iterations. A ``subproblem_solver`` receives the
    reciprocal objective, a copy of ``initial``, the bounds, the SciPy constraint
    dictionaries, and ``tolerance`` instead.

    Parameters
    ----------
    initial : FloatArray
        Current design and solver start, shape (n_variables,).
    positive, negative : FloatArray
        Nonnegative reciprocal coefficients, shape (1 + n_inequalities, n_variables).
    constant : FloatArray
        Row constants, shape (1 + n_inequalities,).
    lower_asymptote, upper_asymptote : FloatArray
        Asymptotes, shape (n_variables,), strictly outside ``[lower, upper]``.
    lower, upper : FloatArray
        Move bounds of the subproblem, shape (n_variables,).
    equality_values : FloatArray
        Equality residuals at ``initial``, shape (n_equalities,).
    equality_gradients : FloatArray
        Equality gradients at ``initial``, shape (n_equalities, n_variables).
    tolerance : float
        Positive solver tolerance.
    max_iterations : int
        Positive SLSQP iteration limit.
    subproblem_solver : MmaSubproblemSolver | None
        Custom solver, or None for SciPy SLSQP.

    Returns
    -------
    tuple
        The raw candidate design, the solver success flag, and the solver message.
        A custom solver reports success ``True`` and an empty message. The caller decides how
        a non-finite or unsuccessful candidate ends its search.

    Notes
    -----
    SciPy expects nonnegative inequality functions, so each inequality row uses
    ``multiplier=-1``. The bounds must lie strictly between the asymptotes; then every
    reciprocal denominator stays positive and the subproblem is convex and separable.
    """
    scipy_constraints: list[dict[str, object]] = []
    for row in range(1, constant.size):
        scipy_constraints.append(
            {
                "type": "ineq",
                "fun": partial(
                    _reciprocal_value,
                    row=row,
                    positive=positive,
                    negative=negative,
                    constant=constant,
                    lower_asymptote=lower_asymptote,
                    upper_asymptote=upper_asymptote,
                    multiplier=-1.0,
                ),
            }
        )
    for row in range(equality_values.size):
        scipy_constraints.append(
            {
                "type": "eq",
                "fun": partial(
                    _linearized_equality,
                    initial_residual=float(equality_values[row]),
                    gradient=equality_gradients[row],
                    center=initial.copy(),
                ),
            }
        )
    reciprocal_objective = partial(
        _reciprocal_value,
        row=0,
        positive=positive,
        negative=negative,
        constant=constant,
        lower_asymptote=lower_asymptote,
        upper_asymptote=upper_asymptote,
        multiplier=1.0,
    )
    if subproblem_solver is None:
        result = minimize(
            reciprocal_objective,
            initial,
            method="SLSQP",
            bounds=list(zip(lower, upper, strict=True)),
            constraints=scipy_constraints,
            options={"maxiter": max_iterations, "ftol": tolerance, "disp": False},
        )
        return result.x, bool(result.success), str(result.message)
    candidate = subproblem_solver(
        reciprocal_objective,
        initial.copy(),
        Bounds(lower, upper),
        tuple(scipy_constraints),
        tolerance,
    )
    return candidate, True, ""


def mma_subproblem(
    initial_design: ArrayLike,
    positive_coefficients: ArrayLike,
    negative_coefficients: ArrayLike,
    constants: ArrayLike,
    lower_asymptote: ArrayLike,
    upper_asymptote: ArrayLike,
    lower_bound: ArrayLike,
    upper_bound: ArrayLike,
    equality_initial_values: ArrayLike | None = None,
    equality_gradients: ArrayLike | None = None,
    *,
    options: MmaOptions | None = None,
    subproblem_solver: MmaSubproblemSolver | None = None,
) -> MmaSubproblemResult:
    """Solve one coefficient-based Method of Moving Asymptotes (MMA) subproblem.

    Minimize the reciprocal objective ``sum(p/(U-x) + q/(x-L)) + r`` of row zero subject to
    the reciprocal inequality rows that follow, nonpositive when satisfied.
    Linearize equalities about ``initial_design`` from ``equality_initial_values`` and
    ``equality_gradients``. Require each bound strictly inside its asymptotes.
    :func:`method_of_moving_asymptotes` solves every outer iteration with this same solver
    path: SciPy SLSQP with ``options.tolerance`` as ``ftol`` and at most
    ``options.subproblem_max_iterations`` iterations, unless ``subproblem_solver`` replaces it.

    Separable means that each reciprocal row sums independent coordinate terms.
    An asymptote marks where a term would diverge. Bounds strictly inside the asymptotes keep
    every denominator positive. Nonnegative coefficients then make each term convex, so the
    subproblem is convex.

    Parameters
    ----------
    initial_design : array_like
        One initial design vector, flattened to the subproblem dimension.
    positive_coefficients : array_like
        Nonnegative matrix of terms divided by ``upper_asymptote - x``; row zero is the
        objective and later rows are inequalities. One vector means the objective only.
    negative_coefficients : array_like
        Matching nonnegative terms divided by ``x - lower_asymptote``.
    constants : array_like
        One additive constant for every objective/inequality row.
    lower_asymptote, upper_asymptote : array_like
        Per-variable asymptotes strictly below and above the subproblem bounds.
    lower_bound, upper_bound : array_like
        Per-variable subproblem bounds.
    equality_initial_values : array_like or None
        Equality residuals at ``initial_design``; omitted means no equalities.
    equality_gradients : array_like or None
        Matrix with one first-order equality gradient per residual.
    options : MmaOptions | None
        Source of ``tolerance`` and ``subproblem_max_iterations``. ``None`` uses the
        :class:`MmaOptions` defaults, 1e-6 and 200.
    subproblem_solver : MmaSubproblemSolver | None
        Optional replacement solver with the call of the ``subproblem_solver`` argument of
        :func:`method_of_moving_asymptotes`. It must return a finite design vector with one
        value per design variable. A returned design outside the subproblem bounds gives
        ``success=False``.

    Returns
    -------
    MmaSubproblemResult
        Candidate design, approximation objective, and solver success evidence.
        ``success`` requires a finite candidate inside ``[lower_bound, upper_bound]``.
        Inspect ``success`` before using the candidate.

    Raises
    ------
    TypeError
        If ``options`` is not ``MmaOptions`` or ``None``.
    ValueError
        If shapes are incompatible, coefficients are not finite, a positive or negative
        coefficient is below zero, the bounds do not lie strictly inside the asymptotes, the
        candidate does not have one value per design variable, or a ``subproblem_solver``
        returns a non-finite design.
    """

    options = MmaOptions() if options is None else options
    if not isinstance(options, MmaOptions):
        raise TypeError("options must be MmaOptions or None.")
    initial = as_float_array(initial_design, name="initial_design").reshape(-1)
    bounds = Bounds(
        as_float_array(lower_bound, name="lower_bound"),
        as_float_array(upper_bound, name="upper_bound"),
    )
    if initial.size != bounds.dimension:
        raise ValueError("initial_design and subproblem bounds have incompatible dimensions.")
    lower = as_float_array(lower_asymptote, name="lower_asymptote").reshape(-1)
    upper = as_float_array(upper_asymptote, name="upper_asymptote").reshape(-1)
    if lower.size != initial.size or upper.size != initial.size:
        raise ValueError("asymptotes must contain one value per design variable.")
    if np.any(lower >= bounds.lower) or np.any(upper <= bounds.upper):
        raise ValueError("subproblem bounds must lie strictly inside the asymptotes.")
    positive = as_float_array(positive_coefficients, name="positive_coefficients")
    negative = as_float_array(negative_coefficients, name="negative_coefficients")
    if positive.ndim == 1:
        positive = positive.reshape(1, -1)
    if negative.ndim == 1:
        negative = negative.reshape(1, -1)
    constant = as_float_array(constants, name="constants").reshape(-1)
    expected = (constant.size, initial.size)
    if positive.shape != expected or negative.shape != expected or constant.size < 1:
        raise ValueError("MMA coefficient arrays have incompatible shapes.")
    if not all(np.all(np.isfinite(value)) for value in (positive, negative, constant)):
        raise ValueError("MMA coefficients must contain only finite values.")
    # A negative reciprocal coefficient makes its term concave, so the subproblem loses the
    # convexity that MMA relies on. The constants only shift each row and can have any sign.
    if np.any(positive < 0.0) or np.any(negative < 0.0):
        raise ValueError("MMA positive and negative coefficients must be nonnegative.")
    equality_values = (
        np.empty(0, dtype=np.float64)
        if equality_initial_values is None
        else as_float_array(equality_initial_values, name="equality_initial_values").reshape(-1)
    )
    equality_matrix = (
        np.empty((0, initial.size), dtype=np.float64)
        if equality_gradients is None
        else as_float_array(equality_gradients, name="equality_gradients")
    )
    if equality_matrix.ndim == 1 and equality_matrix.size:
        equality_matrix = equality_matrix.reshape(1, -1)
    if equality_matrix.shape != (equality_values.size, initial.size):
        raise ValueError("equality values and gradients have incompatible shapes.")

    candidate, success, message = _solve_reciprocal_subproblem(
        initial,
        positive,
        negative,
        constant,
        lower,
        upper,
        bounds.lower,
        bounds.upper,
        equality_values,
        equality_matrix,
        tolerance=options.tolerance,
        max_iterations=options.subproblem_max_iterations,
        subproblem_solver=subproblem_solver,
    )
    point = as_float_array(candidate, name="subproblem design").reshape(-1)
    if point.size != initial.size:
        raise ValueError("subproblem candidate must contain one value per design variable.")
    finite = bool(np.all(np.isfinite(point)))
    if subproblem_solver is not None and not finite:
        raise ValueError("subproblem_solver returned non-finite values.")
    # The reciprocal model is a valid convex approximation only inside the subproblem bounds,
    # which lie strictly inside the asymptotes. A candidate outside them is not a solution.
    inside = finite and bool(np.all(bounds.contains(point)))
    objective_value = (
        _reciprocal_value(
            point,
            row=0,
            positive=positive,
            negative=negative,
            constant=constant,
            lower_asymptote=lower,
            upper_asymptote=upper,
            multiplier=1.0,
        )
        if inside
        else float("nan")
    )
    return MmaSubproblemResult(point, objective_value, success and inside, message)
