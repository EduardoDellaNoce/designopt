# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Dense reduced-Hessian sequential quadratic programming (SQP).

A quadratic program (QP) models the objective change by
``g @ p + p @ H @ p / 2`` at displacement p. It enforces the original box
and linearizes all other constraints. A slack s >= 0 converts each
inequality c <= 0 to c + s = 0. Nonbasic variables stay at bounds.
The basic variables satisfy the equations as the independent, superbasic
variables move. The tangent matrix Z maps those independent changes to
the full step. The working set gains a bound at a blocking step and
releases a bound when its reduced cost has the wrong sign.

Limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates estimate
the Lagrangian Hessian H from accepted steps. Each update uses the same
multipliers at both ends. Applying these updates to the design rows of
Z gives the reduced Hessian Z.T @ H @ Z without storing H. Its dense
factorization suits problems with few superbasic variables.

If simplex proves that the linearization is infeasible, nonnegative
elastic variables absorb its violations. Their linear cost is gamma times
the sum of violations. A stationary elastic model can still violate the
original constraints. Increasing gamma then gives feasibility more weight
and can restore descent. Each new linearization tries the ordinary QP first.
The augmented Lagrangian uses r = c + s, with elastic corrections when
needed. The merit is the objective including elastic cost, plus
``multipliers @ r + penalties @ (r**2) / 2``. The line search interpolates
the design, slacks, elastic variables and multipliers together. Each
constraint gets a penalty from the minimum-norm descent condition.
Damping limits oscillations as those penalties decrease.

The method assumes smooth, deterministic functions. Near dependence of
the active rows can prevent a stable basis. Elastic steps cannot prove
infeasibility of the nonlinear problem. The original constraint residuals,
projected Lagrangian gradient, multiplier signs and complementarity test
first-order optimality. The independent linear program described in
:mod:`designoptpy.point.methods.constrained` checks for feasible descent.
Neither test establishes a minimum.

References
----------
Gill, Murray and Saunders (2005), SNOPT: An SQP Algorithm for Large-Scale
Constrained Optimization, sections 2.7, 2.9 and 2.11, doi:10.1137/S0036144504446096.
Gill, Murray and Wright (1981), Practical Optimization.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.benchmarks import hock_schittkowski
>>> case = hock_schittkowski(28)
>>> result = reduced_hessian_sqp(case.problem)
>>> result.success and np.allclose(result.point, case.design, atol=1e-5)
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _gradient,
    _single_initial_point,
)
from designoptpy.point.methods._reduced_basis import select_basis
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _objective_observation,
)
from designoptpy.point.methods.gradient_projection import _constraint_derivatives
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    ConstraintLinearization,
    EvaluationBudgetExceededError,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ReducedHessianSqpOptions(ImmutableArrayRecord):
    """Controls for :func:`reduced_hessian_sqp`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    tolerance : float, default=1e-6
        Positive finite absolute limit for each first-order residual.
        The source constraint tolerances must also hold.
    memory : int, default=20
        Positive maximum number of secant pairs.
        Tradeoff: a smaller history saves work but can slow convergence.
    elastic_weight : float, default=1e4
        Positive finite initial cost per unit of linearized violation.
        At elastic stationarity with remaining allowances, successive retries
        multiply this cost by 10, 100 and 1000. The run keeps the increased cost.
    max_qp_iterations : int, default=500
        Positive limit on active-set iterations per quadratic program.
        The feasibility search has the same limit on simplex pivots.
    max_backtracks : int, default=40
        Nonnegative limit on step halvings per line search.
    max_iterations : int, default=200
        Nonnegative limit on major iterations, including the final optimality test.
    max_evaluations : int | None, default=None
        Positive cap on objective and nonlinear constraint rows together.
        None uses the problem budget alone. The tighter limit applies.
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference controls when analytic callbacks are absent.
    stationarity : StationarityOptions, default=StationarityOptions()
        Options for the required independent check.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Only the scalarizer can change. The QP handles constraints directly.
    history_stride : int, default=1
        Positive spacing of retained iterations. The first and newest also stay.
    history_limit : int | None, default=None
        Nonnegative cap on retained records. None keeps all selected records.
    retain_evaluations : bool, default=True
        Keep the objective decomposition at accepted designs.
    retain_derivatives : bool, default=True
        Keep the linearization that defined each QP.
    stop_callback : StopCallback | None, default=None
        Receives every completed record even with no retained history.
        A true return stops before any convergence claim.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    tolerance: float = 1e-6
    memory: int = 20
    elastic_weight: float = 1e4
    max_qp_iterations: int = 500
    max_backtracks: int = 40
    max_iterations: int = 200
    max_evaluations: int | None = None
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate all controls before evaluating the problem."""
        _normalize_real_fields(self)
        for name in ("tolerance", "elastic_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("max_iterations", "max_backtracks"):
            validate_integer(getattr(self, name), name, minimum=0)
        for name in ("memory", "max_qp_iterations", "history_stride"):
            validate_integer(getattr(self, name), name, minimum=1)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name, kind in (
            ("retain_evaluations", bool),
            ("retain_derivatives", bool),
            ("stationarity", StationarityOptions),
            ("derivative_policy", DerivativePolicy),
            ("evaluation", EvaluationOptions),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be {kind.__name__}.")
        if self.evaluation != EvaluationOptions(scalarizer=self.evaluation.scalarizer):
            raise ValueError("Only evaluation.scalarizer can change for reduced-Hessian SQP.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ReducedHessianSqpIteration(ConstrainedIteration):
    """One major iteration of reduced-Hessian sequential quadratic programming.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    basic, superbasic, nonbasic : IntArray
        Final partition of the quadratic program (QP), with zero-based indices.
        Design variables precede inequality slacks. In elastic mode these precede
        positive residual allowances for all rows, then negative ones for equalities.
    qp_iterations : int
        Total active-set iterations, including elastic retries.
    elastic_weights : FloatArray
        Costs per unit of violation in order of attempted elastic QPs.
        Empty outside elastic mode. The last cost applies to the merit search.
    elastic_variables : FloatArray
        QP allowances in the order above. Empty outside elastic mode.
    multipliers, penalties : FloatArray
        QP multipliers and line-search penalties, inequalities before equalities.
    step_length : float
        Accepted fraction of the QP displacement. Zero means no step.
    optimality_residual : float | None
        Largest original first-order residual before the step. None in elastic mode.
    linearization : ConstraintLinearization | None
        Derivatives at the start of the iteration, or None when omitted.
    """

    basic: IntArray
    superbasic: IntArray
    nonbasic: IntArray
    qp_iterations: int
    elastic_weights: FloatArray
    elastic_variables: FloatArray
    multipliers: FloatArray
    penalties: FloatArray
    step_length: float
    optimality_residual: float | None
    linearization: ConstraintLinearization | None


@dataclass(slots=True)
class _Hessian:
    """Apply BFGS updates as signed outer products of normalized vectors."""

    pairs: list[tuple[FloatArray, FloatArray]] = field(default_factory=list)
    factors: list[tuple[FloatArray, FloatArray]] = field(default_factory=list)

    def apply(self, vectors: FloatArray) -> FloatArray:
        """Multiply a vector or matrix by H without assembling the full matrix."""
        product = vectors.copy()
        for add, remove in self.factors:
            product += np.multiply.outer(add, add @ vectors) - np.multiply.outer(
                remove, remove @ vectors
            )
        return product

    def update(self, step: FloatArray, change: FloatArray, memory: int) -> None:
        """Apply Powell damping and rebuild the factors after dropping an old pair."""
        product = self.apply(step)
        curvature = float(step @ product)
        if curvature <= 0.0:
            return
        observed = float(step @ change)
        if observed < 0.2 * curvature:
            weight = 0.8 * curvature / (curvature - observed)
            change = weight * change + (1 - weight) * product
        self.pairs.append((step, change))
        if len(self.pairs) > memory:
            self.pairs.pop(0)
            self.factors.clear()
        for displacement, difference in self.pairs[len(self.factors) :]:
            product = self.apply(displacement)
            self.factors.append(
                (
                    difference / np.sqrt(displacement @ difference),
                    product / np.sqrt(displacement @ product),
                )
            )


@dataclass(slots=True)
class _Step:
    """Solution of a linearized subproblem, including its working set."""

    direction: FloatArray
    elastic: FloatArray
    multipliers: FloatArray
    basic: IntArray
    superbasic: IntArray
    nonbasic: IntArray
    iterations: int


def _residuals(values: ConstraintValues) -> FloatArray:
    """Stack the residuals in multiplier order."""
    return np.concatenate((values.inequality[0], values.equality[0]))


def _feasible_step(
    jacobian: FloatArray,
    residuals: FloatArray,
    m: int,
    lower: FloatArray,
    upper: FloatArray,
    options: ReducedHessianSqpOptions,
) -> FloatArray | None:
    """Find a feasible displacement. Only certified infeasibility returns None."""
    # A short normal step avoids starting at a distant vertex for nearly feasible designs.
    active = np.ones(residuals.size, dtype=bool)
    active[:m] = residuals[:m] > 0
    if not np.any(residuals[active]):
        return np.zeros_like(lower)
    correction = np.linalg.lstsq(jacobian[active], -residuals[active], rcond=None)[0]
    start = np.clip(correction, lower, upper)
    error = jacobian @ start + residuals
    if np.max(error[:m], initial=0.0) <= 1e-12 and np.max(np.abs(error[m:]), initial=0.0) <= 1e-12:
        return start
    repair = simplex(
        np.zeros_like(lower),
        0.0,
        jacobian[:m],
        -residuals[:m],
        jacobian[m:],
        -residuals[m:],
        lower,
        upper,
        options=SimplexOptions(max_iterations=options.max_qp_iterations, history_limit=0),
    )
    if repair.status is OptimizationStatus.INFEASIBLE:
        return None
    if not repair.success:
        raise np.linalg.LinAlgError(f"QP feasibility search failed. {repair.message}")
    return np.clip(repair.point, lower, upper)


def _quadratic_step(
    gradient: FloatArray,
    hessian: _Hessian,
    jacobian: FloatArray,
    residuals: FloatArray,
    m: int,
    lower: FloatArray,
    upper: FloatArray,
    start: FloatArray | None,
    options: ReducedHessianSqpOptions,
    elastic_weight: float,
) -> _Step:
    """Solve the bounded equality QP by adding and releasing bound contacts."""
    n = gradient.size
    rows = residuals.size
    identity = np.eye(rows)
    matrix = np.column_stack((jacobian, identity[:, :m]))
    linear = np.concatenate((gradient, np.zeros(m)))
    if start is None:
        # At zero displacement the elastic variables pay exactly the original violation.
        matrix = np.column_stack((matrix, -identity, identity[:, m:]))
        elastic = np.concatenate((np.maximum(residuals, 0.0), np.maximum(-residuals[m:], 0.0)))
        linear = np.concatenate((linear, np.full(elastic.size, elastic_weight)))
        state = np.concatenate((np.zeros(n), np.maximum(-residuals[:m], 0.0), elastic))
    else:
        state = np.concatenate((start, np.maximum(-residuals[:m] - jacobian[:m] @ start, 0.0)))
    lower = np.concatenate((lower, np.zeros(state.size - n)))
    upper = np.concatenate((upper, np.full(state.size - n, np.inf)))
    # Basic variables can also touch bounds at a degenerate vertex.
    free = (state > lower) & (state < upper)
    initial = select_basis(matrix, lower < upper, preferred=free)
    free[initial.basic] = True
    threshold = min(1e-9, 0.1 * options.tolerance)
    for iteration in range(1, options.max_qp_iterations + 1):
        basis = select_basis(matrix, free)
        basic = basis.basic
        tangent = basis.tangent
        cost = linear.copy()
        cost[:n] += hessian.apply(state[:n])
        reduced = tangent.T @ cost
        if not np.all(np.isfinite(reduced)):
            raise np.linalg.LinAlgError("The reduced gradient is not finite.")

        # A stationary face is optimal only if its bound multipliers have valid signs.
        if np.max(np.abs(reduced), initial=0.0) <= threshold:
            prices = np.linalg.solve(basis.scaled[:, basic].T, -cost[basic]) / basis.scale
            reduced_cost = cost + matrix.T @ prices
            violation = np.where(state == lower, -reduced_cost, reduced_cost)
            violation[free | (lower == upper)] = 0.0
            if not np.all(np.isfinite(reduced_cost)):
                raise np.linalg.LinAlgError("The QP multipliers are not finite.")
            entering = int(np.argmax(violation))
            if violation[entering] <= threshold:
                # The merit derivative assumes that the QP endpoint satisfies
                # all augmented equations. Reject drift from inexact pivots.
                mismatch = matrix @ state + residuals
                scale = 1.0 + np.abs(residuals) + np.abs(matrix) @ np.abs(state)
                if not np.all(np.isfinite(scale)) or not np.all(np.abs(mismatch) <= 1e-10 * scale):
                    raise np.linalg.LinAlgError("The QP lost primal feasibility.")
                return _Step(
                    state[:n],
                    state[n + m :],
                    prices,
                    basic,
                    basis.independent,
                    np.flatnonzero(~free),
                    iteration,
                )
            free[entering] = True
            continue

        # Slacks and elastic variables have zero curvature. On this face each
        # independent change has a design component because opposite allowances
        # cannot both have a favorable reduced cost.
        design = tangent[:n]
        curvature = design.T @ hessian.apply(design)
        direction = tangent @ np.linalg.solve(curvature, -reduced)
        if not np.all(np.isfinite(direction)):
            raise np.linalg.LinAlgError("The QP step is not finite.")
        ratios = np.full(state.size, np.inf)
        for bound, moving in ((lower, direction < 0), (upper, direction > 0)):
            ratios[moving] = (bound[moving] - state[moving]) / direction[moving]
        leaving = int(np.argmin(ratios))
        length = min(1.0, float(ratios[leaving]))
        state = np.clip(state + length * direction, lower, upper)
        if ratios[leaving] <= 1.0:
            state[leaving] = upper[leaving] if direction[leaving] > 0 else lower[leaving]
            free[leaving] = False
    raise np.linalg.LinAlgError("The QP reached max_qp_iterations.")


@dataclass(slots=True)
class _Penalties:
    """Damped componentwise penalties of Gill, Murray and Saunders, equation (2.4)."""

    values: FloatArray
    damping: float = 1.0
    trend: int = 0

    def update(self, residual: FloatArray, slope: float, curvature: float) -> float:
        """Enforce the descent bound and return the new merit slope."""
        # Along the primal, dual and slack line the linearized residual change is -r.
        # Solve min ||rho|| subject to (r**2) @ rho >= slope + curvature / 2.
        squares = residual**2
        target = max(0.0, slope + 0.5 * curvature)
        scale = np.max(squares, initial=0.0)
        minimum = np.zeros_like(squares)
        if scale > 0 and target > 0:
            normal = squares / scale
            minimum = (target / scale / (normal @ normal)) * normal
        old = self.values
        limit = minimum + self.damping
        damped = np.where(old < 4 * limit, old, np.sqrt(old) * np.sqrt(limit))
        self.values = np.maximum(minimum, damped)
        # A common scale avoids overflow when comparing large penalty norms.
        scale = max(np.max(old, initial=1.0), np.max(self.values, initial=1.0))
        trend = int(np.sign(np.linalg.norm(self.values / scale) - np.linalg.norm(old / scale)))
        if trend and trend != self.trend:
            if self.trend:
                self.damping *= 2.0
            self.trend = trend
        return float(slope - self.values @ squares)


def _optimality(
    gradient: FloatArray,
    jacobian: FloatArray,
    residuals: FloatArray,
    m: int,
    lower: FloatArray,
    upper: FloatArray,
    prices: FloatArray,
    elastic_weight: float | None = None,
) -> float:
    """Test first-order conditions at the base design, with or without allowances."""
    lagrangian = gradient + jacobian.T @ prices
    if not np.all(np.isfinite(lagrangian)):
        raise FloatingPointError("The Lagrangian gradient is not finite.")
    projected = np.clip(-lagrangian, lower, upper)
    elastic_error = 0.0
    if elastic_weight is not None:
        # Minimum allowances at the current design must satisfy their own
        # lower-bound optimality and complementarity conditions.
        allowances = np.concatenate((np.maximum(residuals, 0.0), np.maximum(-residuals[m:], 0.0)))
        costs = np.concatenate((elastic_weight - prices, elastic_weight + prices[m:]))
        elastic_error = max(float(np.max(-costs)), float(np.max(np.abs(allowances * costs))))
        residuals = np.concatenate((np.minimum(residuals[:m], 0.0), np.zeros_like(residuals[m:])))
    return float(
        np.max(
            [
                elastic_error,
                np.max(np.abs(projected), initial=0.0),
                np.max(np.abs(residuals[m:]), initial=0.0),
                np.max(residuals[:m], initial=0.0),
                np.max(-prices[:m], initial=0.0),
                np.max(np.abs(prices[:m] * residuals[:m]), initial=0.0),
            ]
        )
    )


def reduced_hessian_sqp(
    problem: OptimizationProblem,
    *,
    options: ReducedHessianSqpOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> ConstrainedOptimizationResult:
    """Minimize a smooth objective with dense reduced-Hessian sequential quadratic programming.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design with finite, fixed or infinite bounds.
        The initial design can violate linear or nonlinear constraints.
    options : ReducedHessianSqpOptions | None
        None uses the defaults.
    gradient_function : GradientFunction | None
        Callback (scalar, point) returning one finite objective derivative per variable.
        None uses bound-aware finite differences.
    jacobian_function : JacobianFunction | None
        Callback (problem, point) returning inequality and equality matrices.
        Each has one finite row per residual, linear rows first, and one column
        per variable. None uses exact linear rows and finite differences.

    Returns
    -------
    ConstrainedOptimizationResult
        Last accepted design with constraint values and retained
        :class:`ReducedHessianSqpIteration` records. CONVERGED requires
        first-order optimality and independent stationarity verification.
        Elastic variables cannot satisfy the original feasibility test.

    Raises
    ------
    TypeError, ValueError
        Invalid controls, derivative callbacks, multiple starts or integer variables.
    """
    options = ReducedHessianSqpOptions() if options is None else options
    if not isinstance(options, ReducedHessianSqpOptions):
        raise TypeError("options must be ReducedHessianSqpOptions.")
    for name, callback in (
        ("gradient_function", gradient_function),
        ("jacobian_function", jacobian_function),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable.")
    capped = (
        problem
        if options.max_evaluations is None
        else with_row_cap(problem, options.max_evaluations)
    )
    result = _reduced_hessian_sqp(
        capped,
        options=options,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return replace(result, problem=problem) if capped is not problem else result


@account_evaluations
def _reduced_hessian_sqp(
    problem: OptimizationProblem,
    *,
    options: ReducedHessianSqpOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> ConstrainedOptimizationResult:
    """Run the major iterations under the combined callback budget."""
    point = _single_initial_point(problem)
    evaluator = ObjectiveEvaluator(
        replace(problem, constraints=None, linear_constraints=None), options.evaluation
    )
    policy = options.derivative_policy
    initial_value = value = float("nan")
    values: ConstraintValues | None = None
    initial_gradient: FloatArray | None = None
    previous: tuple[ConstraintLinearization, float] | None = None
    derivatives = None
    hessian = _Hessian()
    elastic_weight = options.elastic_weight
    weight_increases = 0
    history: list[ConstrainedIteration] = []
    completed = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum major iterations reached."

    try:
        initial_value, observation = _objective_observation(
            evaluator, point, options.retain_evaluations
        )
        value = initial_value
        values = problem.evaluate_constraints(point)
        m = values.inequality.shape[1]
        multipliers = np.zeros(m + values.equality.shape[1])
        penalties = _Penalties(np.zeros_like(multipliers))
        if not np.isfinite(value):
            status = OptimizationStatus.NO_FINITE_CANDIDATE
            message = "The initial objective is not finite."

        for iteration in range(1, options.max_iterations + 1):
            if status is not OptimizationStatus.MAX_ITERATIONS:
                break
            if np.all(problem.bounds.lower == problem.bounds.upper):
                if values.feasible()[0]:
                    status = OptimizationStatus.CONVERGED
                    message = "The only design satisfies all constraints."
                else:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "The only design violates the constraints."
                break
            gradient, _ = _gradient(
                evaluator.scalar,
                point,
                policy.gradient_step,
                gradient_function,
                problem.bounds,
                value_at_point=value,
                typical_x=policy.typical_x,
                objective_rows=evaluator.values,
                stencil=policy.first_derivative_stencil,
                relative_points=policy.gradient_relative_points,
                use_relative_step_size=policy.use_relative_step_size,
                evaluation_batch_size=policy.evaluation_batch_size,
            )
            evaluator.gradient_evaluations += 1
            if initial_gradient is None:
                initial_gradient = gradient.copy()
            inequality, equality = _constraint_derivatives(
                problem, point, values, jacobian_function, policy
            )
            derivatives = point, gradient, inequality, equality
            model = ConstraintLinearization(
                point=point,
                objective_gradient=gradient,
                inequality_jacobian=inequality,
                equality_jacobian=equality,
            )
            jacobian = np.vstack((inequality, equality))
            residuals = _residuals(values)

            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    # 1. Compare gradients at the same updated multiplier estimate.
                    if previous is not None:
                        old, fraction = previous
                        change = (
                            gradient
                            - old.objective_gradient
                            + (inequality - old.inequality_jacobian).T @ multipliers[:m]
                            + (equality - old.equality_jacobian).T @ multipliers[m:]
                        )
                        displacement = point - old.point
                        # Repeated damping on shortened steps of negative curvature
                        # can drive the model curvature to zero along the search.
                        if fraction == 1.0 or displacement @ change > 0.0:
                            hessian.update(displacement, change, options.memory)

                    # 2. Try the hard linearization first. Only certified infeasibility
                    # permits elastic variables. Increase their cost only when the
                    # current design is stationary for the elastic problem.
                    lower, upper = problem.bounds.lower - point, problem.bounds.upper - point
                    evaluator.subproblem_evaluations += 1
                    start = _feasible_step(jacobian, residuals, m, lower, upper, options)
                    weights: list[float] = []
                    qp_iterations = 0
                    while True:
                        if start is None:
                            evaluator.subproblem_evaluations += 1
                            weights.append(elastic_weight)
                        step = _quadratic_step(
                            gradient,
                            hessian,
                            jacobian,
                            residuals,
                            m,
                            lower,
                            upper,
                            start,
                            options,
                            elastic_weight,
                        )
                        qp_iterations += step.iterations
                        if start is not None or not np.any(step.elastic > 0.0):
                            break
                        elastic_error = _optimality(
                            gradient,
                            jacobian,
                            residuals,
                            m,
                            lower,
                            upper,
                            step.multipliers,
                            elastic_weight,
                        )
                        if not np.isfinite(elastic_error):
                            raise FloatingPointError("Nonfinite elastic optimality residual.")
                        if elastic_error > options.tolerance:
                            break
                        # Equation (2.10) gives successive factors of 10, 100, 1000.
                        factor = 10.0 ** (weight_increases + 1)
                        if weight_increases == 3 or elastic_weight > np.finfo(float).max / factor:
                            status = OptimizationStatus.NO_FEASIBLE_STEP
                            message = "Elastic stationarity persisted at the weight limit."
                            break
                        elastic_weight *= factor
                        weight_increases += 1
                    error = None
                    if start is not None:
                        error = _optimality(
                            gradient, jacobian, residuals, m, lower, upper, step.multipliers
                        )
                        if not np.isfinite(error):
                            raise FloatingPointError("Nonfinite optimality residual.")
                        if values.feasible()[0] and error <= options.tolerance:
                            status = OptimizationStatus.CONVERGED
                            message = "The original first-order residuals meet their tolerances."

                    # 3. Choose starting slacks and update the descent penalties.
                    if status is OptimizationStatus.MAX_ITERATIONS:
                        direction = step.direction
                        dual_step = step.multipliers - multipliers
                        base = residuals.copy()
                        elastic_cost = change_cost = 0.0
                        if start is None:
                            base[:] = 0.0
                            elastic_cost = elastic_weight * (
                                np.sum(np.maximum(residuals[:m], 0.0))
                                + np.sum(np.abs(residuals[m:]))
                            )
                            change_cost = elastic_weight * np.sum(step.elastic) - elastic_cost
                        else:
                            # Minimize the merit over nonnegative slacks. A flat term
                            # permits the slack giving the smallest residual.
                            slack = np.maximum(-residuals[:m], 0.0)
                            rho = penalties.values[:m]
                            positive = rho > 0.0
                            slack[positive] = np.maximum(
                                -residuals[:m][positive]
                                - multipliers[:m][positive] / rho[positive],
                                0.0,
                            )
                            slack[~positive & (multipliers[:m] > 0.0)] = 0.0
                            base[:m] += slack
                        # The QP equations give the combined slack and elastic change.
                        correction = base - residuals
                        correction_step = -base - jacobian @ direction
                        slope = float(
                            gradient @ direction + change_cost + (dual_step - multipliers) @ base
                        )
                        curvature = float(direction @ hessian.apply(direction))
                        slope = penalties.update(base, slope, curvature)
                        merit = float(
                            value
                            + elastic_cost
                            + multipliers @ base
                            + 0.5 * penalties.values @ (base**2)
                        )
                        if not np.isfinite(slope) or not np.isfinite(merit):
                            raise FloatingPointError("The augmented Lagrangian is not finite.")
            except (FloatingPointError, np.linalg.LinAlgError) as failure:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = f"Step computation failed. {failure}"
                break

            # 4. Search the joint primal, multiplier and slack line for sufficient decrease.
            length = 0.0
            if status is OptimizationStatus.MAX_ITERATIONS:
                alpha = 1.0
                for _ in range(options.max_backtracks + 1):
                    trial = np.clip(
                        point + alpha * direction, problem.bounds.lower, problem.bounds.upper
                    )
                    if slope >= 0.0 or np.array_equal(trial, point):
                        break
                    trial_value, trial_observation = _objective_observation(
                        evaluator, trial, options.retain_evaluations
                    )
                    if np.isfinite(trial_value):
                        trial_values = problem.evaluate_constraints(trial)
                        trial_dual = multipliers + alpha * dual_step
                        with np.errstate(over="ignore", invalid="ignore"):
                            trial_error = (
                                _residuals(trial_values) + correction + alpha * correction_step
                            )
                            trial_merit = (
                                trial_value
                                + elastic_cost
                                + alpha * change_cost
                                + trial_dual @ trial_error
                                + 0.5 * penalties.values @ (trial_error**2)
                            )
                        if (
                            np.isfinite(trial_merit)
                            and (start is not None or trial_merit < merit)
                            and trial_merit <= merit + 1e-4 * alpha * slope
                        ):
                            length = alpha
                            # The elastic multipliers price allowances. They do not
                            # estimate multipliers for the next ordinary QP.
                            previous = (model, alpha) if start is not None else None
                            point, value, values = trial, trial_value, trial_values
                            multipliers = (
                                trial_dual if start is not None else np.zeros_like(trial_dual)
                            )
                            observation = trial_observation
                            break
                    alpha *= 0.5
                if length == 0.0:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "No step gave sufficient decrease in the augmented Lagrangian."

            record = ReducedHessianSqpIteration(
                iteration=iteration,
                point=point,
                objective_value=value,
                evaluation=observation,
                constraints=values,
                basic=step.basic,
                superbasic=step.superbasic,
                nonbasic=step.nonbasic,
                qp_iterations=qp_iterations,
                elastic_weights=np.array(weights),
                elastic_variables=step.elastic,
                multipliers=step.multipliers,
                penalties=penalties.values,
                step_length=length,
                optimality_residual=error,
                linearization=model if options.retain_derivatives else None,
            )
            completed = iteration
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
    except EvaluationBudgetExceededError as denial:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(denial)

    return _constrained_result(
        problem,
        point,
        value,
        initial_value,
        values,
        history,
        status,
        message,
        evaluator,
        n_iterations=completed,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=policy,
        stationarity=options.stationarity,
        initial_gradient=initial_gradient,
        known_derivatives=derivatives,
    )
