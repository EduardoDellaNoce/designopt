# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Rosen gradient projection for smooth objectives with constraints and bounds.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The working set contains the equality rows and the active inequality and bound
normals. Let A stack these rows. The direction d projects the negative gradient
onto the null space of A. A column-pivoted QR factorization of A.T identifies
independent normals. If Q spans these normals, d = -g + Q @ (Q.T @ g).
This avoids forming either the projector or the inverse of A @ A.T.

A vanishing projection only rules out descent tangent to the working set.
The triangular factor gives multipliers for the normals. A negative multiplier
on an inequality or bound means that releasing the row can expose descent.
The method removes one such row and repeats the projection. A previously
released row can block the new direction at the current design. In that case
the method restores the row and recomputes the projection. If these exchanges
cycle, a bounded least-squares fit selects a supporting set of normals.

The line search limits a trial to the nearest blocking linearized constraint.
For a curved boundary, a tangent step can leave the surface. Newton corrections
along the constraint normals restore equalities, active rows and violated
inequalities. The same corrections can recover an infeasible start. Backtracking
requires sufficient objective decrease at the restored design.

The Karush-Kuhn-Tucker (KKT) conditions test feasibility, stationarity, multiplier
signs and complementarity. A separate linear program checks for feasible descent
as described in :mod:`designoptpy.point.methods.constrained`. Both tests depend
on the local derivatives. Neither proves a minimum. Poorly scaled or singular
constraints can prevent restoration or make the active set ambiguous.

References
----------
J. B. Rosen, The Gradient Projection Method for Nonlinear Programming,
Part I (1960), doi:10.1137/0108053 and Part II (1961), doi:10.1137/0109044.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, LinearConstraints, OptimizationProblem
>>> problem = OptimizationProblem(
...     lambda x: -x[:, 0], np.array([0.0, 0.0]), Bounds(np.zeros(2), np.ones(2)),
...     linear_constraints=LinearConstraints(2, np.ones((1, 2)), np.array([0.5])),
... )
>>> result = gradient_projection(problem)
>>> result.success and np.allclose(result.point, [0.5, 0.0])
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np
from scipy.linalg import qr, solve_triangular

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _budget_message,
    _gradient,
    _single_initial_point,
)
from designoptpy.point.methods.constrained import (
    JacobianFunction,
    StationarityOptions,
    _constrained_result,
    _jacobians,
    _objective_evaluator,
    _objective_observation,
)
from designoptpy.point.methods.linear_least_squares import (
    LinearLeastSquaresOptions,
    bounded_least_squares,
)
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
)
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
class GradientProjectionOptions(ImmutableArrayRecord):
    """Options for :func:`gradient_projection`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=200
        Maximum accepted steps, including initial restoration. At least zero.
    max_evaluations : int | None, default=None
        Positive cap on objective and nonlinear constraint rows. None uses the problem budget.
    tolerance : float, default=1e-6
        Positive finite absolute tolerance on the projected gradient, stationarity
        and complementarity. Feasibility uses each constraint source's tolerance.
    active_tolerance : float, default=1e-10
        Finite nonnegative residual distance for active inequalities. Bounds use exact contact.
    initial_step : float, default=1.0
        Positive finite first trial length along the projected negative gradient.
        Later searches try twice the previous length, at least this initial value.
    max_backtracks : int, default=40
        Maximum number of trial length halvings per step, at least zero.
    max_restorations : int, default=12
        Maximum Newton corrections per trial or infeasible start, at least zero.
        Tradeoff: a smaller limit can reject useful steps on curved boundaries.
    derivative_policy : DerivativePolicy, default=DerivativePolicy()
        Finite-difference controls. The final linear program uses three-point stencils.
    stationarity : StationarityOptions, default=StationarityOptions()
        Options for the required independent stationarity check.
    history_stride : int, default=1
        Keep the first, latest and every nth step. At least one.
    history_limit : int | None, default=None
        Maximum retained records, at least zero. None keeps all selected records.
    retain_evaluations : bool, default=True
        Keep the objective decomposition of each accepted design.
    retain_derivatives : bool, default=True
        Keep the derivatives used for each projection.
    stop_callback : StopCallback | None, default=None
        Receives every accepted step before the next derivative evaluation.
        A true return stops the run, even when history is disabled.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    max_iterations: int = 200
    max_evaluations: int | None = None
    tolerance: float = 1e-6
    active_tolerance: float = 1e-10
    initial_step: float = 1.0
    max_backtracks: int = 40
    max_restorations: int = 12
    derivative_policy: DerivativePolicy = field(default_factory=DerivativePolicy)
    stationarity: StationarityOptions = field(default_factory=StationarityOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = True
    retain_derivatives: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check types and numerical domains before evaluating the problem."""
        _normalize_real_fields(self)
        for name in ("max_iterations", "max_backtracks", "max_restorations"):
            validate_integer(getattr(self, name), name, minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        for name in ("tolerance", "initial_step"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(self.active_tolerance) or self.active_tolerance < 0:
            raise ValueError("active_tolerance must be finite and nonnegative.")
        for name in ("retain_evaluations", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if not isinstance(self.derivative_policy, DerivativePolicy):
            raise TypeError("derivative_policy must be DerivativePolicy.")
        if not isinstance(self.stationarity, StationarityOptions):
            raise TypeError("stationarity must be StationarityOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientProjectionKkt(ImmutableArrayRecord):
    """Karush-Kuhn-Tucker residuals and multipliers at the returned design.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    primal_residual : float
        Largest raw constraint or bound violation, before source tolerances.
    stationarity_residual : float
        Infinity norm of the Lagrangian gradient, including the bound terms.
    dual_residual : float
        Largest negative part of an inequality or bound multiplier.
    complementarity_residual : float
        Largest absolute product of a multiplier and its inequality or bound residual.
    equality_multipliers, inequality_multipliers : FloatArray
        One multiplier per corresponding constraint column. Equality multipliers are free.
    lower_multipliers, upper_multipliers : FloatArray
        One multiplier per variable for lower - x and x - upper respectively.
    """

    primal_residual: float
    stationarity_residual: float
    dual_residual: float
    complementarity_residual: float
    equality_multipliers: FloatArray
    inequality_multipliers: FloatArray
    lower_multipliers: FloatArray
    upper_multipliers: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientProjectionIteration(ConstrainedIteration):
    """An accepted projection step or the recovery of an infeasible start.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    step : FloatArray
        Design change including corrections, shape (n_variables,).
    direction : FloatArray | None
        Projected negative gradient before corrections, or None for initial restoration.
    step_length : float
        Accepted multiple of the direction before restoration. Zero for initial restoration.
    active_rank : int
        Number of independent normals used in the projection. Zero for initial restoration.
    released : int
        Number of rows removed for negative multipliers.
    restorations : int
        Number of Newton corrections for the accepted design.
    linearization : ConstraintLinearization | None
        Derivatives at the previous design, if retained and a projection was made.
    """

    step: FloatArray
    direction: FloatArray | None
    step_length: float
    active_rank: int
    released: int
    restorations: int
    linearization: ConstraintLinearization | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GradientProjectionResult(ConstrainedOptimizationResult):
    """Solution and first-order evidence from :func:`gradient_projection`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    CONVERGED requires the native Karush-Kuhn-Tucker tests and the independent
    stationarity check. STALLED means the projection vanished but verification
    failed. NO_FEASIBLE_STEP means restoration or the line search failed.
    NUMERICAL_ERROR means the projection or its directional derivatives failed.

    Attributes
    ----------
    kkt : GradientProjectionKkt | None
        Native evidence at the returned design. None when the run ended before
        completing its projection there.
    """

    kkt: GradientProjectionKkt | None = None


@dataclass(slots=True)
class _Projection:
    direction: FloatArray
    active: BoolArray
    fixed: BoolArray
    rank: int
    released: int
    kkt: GradientProjectionKkt


def _supporting_rows(
    model: ConstraintLinearization,
    values: ConstraintValues,
    bounds: Bounds,
    options: GradientProjectionOptions,
) -> tuple[BoolArray, BoolArray, BoolArray]:
    """Find a supporting face when several releases block each other at contact."""
    active = values.inequality[0] >= -options.active_tolerance
    lower = model.point == bounds.lower
    upper = model.point == bounds.upper
    fixed = lower & upper
    # Fit -g with free equality multipliers and nonnegative contact multipliers.
    # A positive multiplier identifies a face tangent to the projected direction.
    indices = np.concatenate((np.flatnonzero(lower), np.flatnonzero(upper)))
    bound_rows = np.zeros((indices.size, model.point.size))
    bound_rows[np.arange(indices.size), indices] = 1.0
    bound_rows[: lower.sum()] *= -1.0
    rows = np.vstack((model.equality_jacobian, model.inequality_jacobian[active], bound_rows))
    scale = np.max(np.abs(rows), axis=1)
    scale[scale == 0] = 1.0
    free_count = len(model.equality_jacobian)
    minimum = np.zeros(len(rows))
    minimum[:free_count] = -np.inf
    fit = bounded_least_squares(
        (rows / scale[:, None]).T,
        -model.objective_gradient,
        minimum,
        np.full(len(rows), np.inf),
        options=LinearLeastSquaresOptions(tolerance=min(1e-10, options.tolerance), history_limit=0),
    )
    if not fit.success:
        raise FloatingPointError
    support = fit.point[free_count:] > 0
    end = int(active.sum())
    split = end + int(lower.sum())
    active[active] = support[:end]
    lower[lower] = support[end:split]
    upper[upper] = support[split:]
    return active, lower | fixed, upper | fixed


def _project(
    model: ConstraintLinearization,
    values: ConstraintValues,
    bounds: Bounds,
    options: GradientProjectionOptions,
    evaluator: ObjectiveEvaluator,
) -> _Projection:
    """Project onto the active tangent plane and release rows with the wrong sign."""
    gradient = model.objective_gradient
    lower = model.point == bounds.lower
    upper = model.point == bounds.upper
    active = values.inequality[0] >= -options.active_tolerance
    equality_count = values.equality.shape[1]
    released = 0
    exchanges: set[tuple[bytes, bytes, bytes]] = set()
    fitted = False

    while True:
        # Eliminate bound normals by fixing their coordinates in the tangent plane.
        free = ~(lower | upper)
        normals = np.vstack((model.equality_jacobian, model.inequality_jacobian[active]))
        rows = normals[:, free]
        # Scale the rows before rank detection so units do not decide which rows survive.
        scale = np.max(np.abs(rows), axis=1, initial=0.0)
        scale[scale == 0] = 1.0
        q, r, pivots = qr((rows / scale[:, None]).T, mode="economic", pivoting=True)
        diagonal = np.abs(np.diag(r))
        cutoff = np.finfo(float).eps * max(rows.shape) * diagonal.max(initial=0.0)
        rank = int(np.count_nonzero(diagonal > cutoff))

        # A.T = Q R on the independent columns. The triangular solve recovers their
        # multipliers. Dependent rows get zero and remain available after a release.
        direction = np.zeros_like(gradient)
        multipliers = np.zeros(len(rows))
        basis = q[:, :rank]
        coordinates = basis.T @ gradient[free]
        if rank < np.count_nonzero(free):
            direction[free] = -gradient[free] + basis @ coordinates
        if rank:
            chosen = pivots[:rank]
            multipliers[chosen] = solve_triangular(r[:rank, :rank], -coordinates) / scale[chosen]
        lagrangian = gradient + normals.T @ multipliers
        if not (np.all(np.isfinite(lagrangian)) and np.all(np.isfinite(direction))):
            raise FloatingPointError
        # At coincident bounds either sign can be balanced by a nonnegative pair.
        low = np.where(lower, lagrangian, 0.0)
        high = np.where(upper, -lagrangian, 0.0)
        low[upper] = np.maximum(0.0, low[upper])
        high[lower] = np.maximum(0.0, high[lower])
        inequality = np.zeros_like(values.inequality[0])
        inequality[active] = multipliers[equality_count:]
        signed = np.concatenate((inequality, low, high))
        worst = int(np.argmin(signed))
        if np.max(np.abs(direction)) > options.tolerance:
            if released:
                # A row dropped before another release can block the new tangent at zero.
                # Put the blocker back and let the multiplier test choose another face.
                blocked = (
                    ~active
                    & (values.inequality[0] >= 0.0)
                    & (model.inequality_jacobian @ direction > 0.0)
                )
                low_blocked = (model.point == bounds.lower) & (direction < 0.0)
                high_blocked = (model.point == bounds.upper) & (direction > 0.0)
                if np.any(blocked) or np.any(low_blocked) or np.any(high_blocked):
                    state = (active.tobytes(), lower.tobytes(), upper.tobytes())
                    if state in exchanges:
                        if fitted:
                            raise FloatingPointError
                        evaluator.subproblem_evaluations += 1
                        active, lower, upper = _supporting_rows(model, values, bounds, options)
                        fitted = True
                        exchanges.clear()
                        continue
                    exchanges.add(state)
                    active |= blocked
                    lower |= low_blocked
                    upper |= high_blocked
                    continue
            break
        if signed[worst] >= 0.0:
            break

        if worst < inequality.size:
            active[worst] = False
        elif worst < inequality.size + low.size:
            lower[worst - inequality.size] = False
        else:
            upper[worst - inequality.size - low.size] = False
        released += 1

    # Every nonzero bound multiplier is at exact contact. Its slack product is zero,
    # including in boxes with an infinite opposite bound.
    products = inequality * values.inequality[0]
    kkt = GradientProjectionKkt(
        primal_residual=float(values.violation()[0]),
        stationarity_residual=float(np.max(np.abs(lagrangian - low + high))),
        dual_residual=max(0.0, -float(signed[worst])),
        complementarity_residual=float(np.max(np.abs(products), initial=0.0)),
        equality_multipliers=multipliers[:equality_count],
        inequality_multipliers=inequality,
        lower_multipliers=low,
        upper_multipliers=high,
    )
    return _Projection(direction, active, ~free, rank + int(np.count_nonzero(~free)), released, kkt)


def _constraint_derivatives(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    callback: JacobianFunction | None,
    policy: DerivativePolicy,
) -> tuple[FloatArray, FloatArray]:
    """Use exact linear normals and honor a supplied full Jacobian."""
    if not problem.has_constraints:
        return np.empty((0, point.size)), np.empty((0, point.size))
    linear = problem.linear_constraints
    if callback is None and linear is not None and problem.constraints is None:
        return np.asarray(linear.inequality_matrix), np.asarray(linear.equality_matrix)
    inequality, equality, _ = _jacobians(
        problem,
        point,
        values,
        callback,
        policy,
        policy.first_derivative_stencil,
        relative_points=policy.jacobian_relative_points,
    )
    if callback is None and linear is not None:
        for jacobian, matrix in (
            (inequality, linear.inequality_matrix),
            (equality, linear.equality_matrix),
        ):
            if matrix is not None:
                jacobian[: len(matrix)] = matrix
    return inequality, equality


def _restore(
    problem: OptimizationProblem,
    point: FloatArray,
    values: ConstraintValues,
    active: BoolArray,
    fixed: BoolArray,
    callback: JacobianFunction | None,
    options: GradientProjectionOptions,
) -> tuple[FloatArray, ConstraintValues, int] | None:
    """Correct normal errors at a trial, or reject it without moving the iterate."""
    # Resolve small errors as well as infeasibility. Otherwise roundoff-sized
    # improvements in the objective can be lost to drift away from a curved surface.
    target = min(options.active_tolerance, options.tolerance * 1e-4)
    for count in range(options.max_restorations + 1):
        repair = active | (values.inequality[0] > 0.0)
        errors = np.concatenate((values.equality[0], values.inequality[0, repair]))
        if values.feasible()[0] and np.max(np.abs(errors), initial=0.0) <= target:
            return point, values, count
        if count == options.max_restorations or np.all(fixed):
            return None
        inequality, equality = _constraint_derivatives(
            problem, point, values, callback, options.derivative_policy
        )
        normals = np.vstack((equality, inequality[repair]))
        # The minimum-norm Newton step disturbs the tangential motion as little as possible.
        # A clipped correction can approach the surface arbitrarily slowly. If a
        # coordinate cannot move outwards, redistribute its correction to the rest.
        free = ~fixed
        while True:
            try:
                correction = np.linalg.lstsq(normals[:, free], -errors, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None
            blocked = ((point[free] == problem.bounds.lower[free]) & (correction < 0)) | (
                (point[free] == problem.bounds.upper[free]) & (correction > 0)
            )
            if not np.any(blocked):
                break
            free[free] = ~blocked
            if not np.any(free):
                return None
        trial = point.copy()
        with np.errstate(over="ignore"):
            trial[free] += correction
        if not np.all(np.isfinite(trial)):
            return None
        trial = problem.bounds.clip(trial)[0]
        if np.array_equal(point, trial):
            return None
        point = trial
        values = problem.evaluate_constraints(point)
    return None


def gradient_projection(
    problem: OptimizationProblem,
    *,
    options: GradientProjectionOptions | None = None,
    gradient_function: GradientFunction | None = None,
    jacobian_function: JacobianFunction | None = None,
) -> GradientProjectionResult:
    """Minimize a smooth objective with Rosen gradient projection.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous design with finite or outward infinite bounds. Linear
        constraints, nonlinear constraints and infeasible starts are supported.
    options : GradientProjectionOptions | None
        None uses the defaults.
    gradient_function : GradientFunction | None
        Analytic callback (scalar, point) returning one finite gradient component
        per variable. None uses bound-aware finite differences.
    jacobian_function : JacobianFunction | None
        Analytic callback (problem, point) returning inequality and equality
        matrices. Each has one row per residual, linear rows first, and one
        column per variable. None uses linear coefficients and finite differences.

    Returns
    -------
    GradientProjectionResult
        Last accepted design, constraint residuals, history and first-order evidence.

    Raises
    ------
    ValueError
        The initial design has multiple rows, the problem uses integer variables,
        or a callback violates its output contract.
    TypeError
        The options or derivative callbacks have incompatible types.
    """
    options = GradientProjectionOptions() if options is None else options
    if not isinstance(options, GradientProjectionOptions):
        raise TypeError("options must be GradientProjectionOptions.")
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
    result = _gradient_projection(
        capped,
        options=options,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
    )
    return replace(result, problem=problem) if capped is not problem else result


@account_evaluations
def _gradient_projection(
    problem: OptimizationProblem,
    *,
    options: GradientProjectionOptions,
    gradient_function: GradientFunction | None,
    jacobian_function: JacobianFunction | None,
) -> GradientProjectionResult:
    """Run :func:`gradient_projection` under the effective callback budget."""
    point = _single_initial_point(problem)
    evaluator = _objective_evaluator(problem)
    policy = options.derivative_policy
    history: list[ConstrainedIteration] = []
    iteration = 0
    initial_value = value = float("nan")
    values: ConstraintValues | None = None
    initial_gradient: FloatArray | None = None
    model: ConstraintLinearization | None = None
    kkt: GradientProjectionKkt | None = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    next_length = options.initial_step

    try:
        initial_value = value = evaluator.scalar(point)
        values = problem.evaluate_constraints(point)

        while True:
            if not np.isfinite(value):
                status = OptimizationStatus.NO_FINITE_CANDIDATE
                message = "The objective at the current design is not finite."
                break
            if not values.feasible()[0]:
                if iteration == options.max_iterations:
                    break
                # Recover the start separately. No objective decrease is needed here.
                restored = _restore(
                    problem,
                    point,
                    values,
                    np.zeros(values.inequality.shape[1], dtype=bool),
                    problem.bounds.lower == problem.bounds.upper,
                    jacobian_function,
                    options,
                )
                if restored is None:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "Restoration failed at the initial design."
                    break
                trial, residuals, corrections = restored
                trial_value, observation = _objective_observation(
                    evaluator, trial, options.retain_evaluations
                )
                projection = None
                length = 0.0
            else:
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
                if iteration == 0:
                    initial_gradient = gradient.copy()
                inequality, equality = _constraint_derivatives(
                    problem, point, values, jacobian_function, policy
                )
                model = ConstraintLinearization(
                    point=point,
                    objective_gradient=gradient,
                    inequality_jacobian=inequality,
                    equality_jacobian=equality,
                )
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        projection = _project(model, values, problem.bounds, options, evaluator)
                except (FloatingPointError, np.linalg.LinAlgError):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "Nonfinite arithmetic or failed factorization in gradient projection."
                    break
                kkt = projection.kkt
                direction = projection.direction
                if np.max(np.abs(direction)) <= options.tolerance:
                    if (
                        kkt.stationarity_residual <= options.tolerance
                        and kkt.dual_residual == 0.0
                        and kkt.complementarity_residual <= options.tolerance
                    ):
                        status = OptimizationStatus.CONVERGED
                        message = "The Karush-Kuhn-Tucker residuals meet their tolerances."
                    else:
                        status = OptimizationStatus.STALLED
                        message = "The projection is small but the multiplier checks failed."
                    break
                if iteration == options.max_iterations:
                    break

                # Walk to the nearest blocking inequality or bound at most.
                with np.errstate(over="ignore", invalid="ignore"):
                    rates = model.inequality_jacobian @ direction
                    slope = float(model.objective_gradient @ direction)
                if not np.isfinite(slope) or not np.all(np.isfinite(rates)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "A directional derivative is not finite."
                    break
                approaching = ~projection.active & (rates > 0.0)
                with np.errstate(over="ignore"):
                    hits = -values.inequality[0, approaching] / rates[approaching]
                    face = np.where(direction > 0, problem.bounds.upper, problem.bounds.lower)
                    bound_hits = np.divide(
                        face - point,
                        direction,
                        out=np.full_like(point, np.inf),
                        where=direction != 0,
                    )
                    length = min(
                        next_length, float(np.min(bound_hits)), float(np.min(hits, initial=np.inf))
                    )
                accepted = False
                for _ in range(options.max_backtracks + 1):
                    if length <= 0.0 or slope >= 0.0:
                        break
                    with np.errstate(over="ignore"):
                        trial = point + length * direction
                    # A rounded product can stop one float short of the blocking face.
                    # Set the hit exactly so the next projection can turn along the bound.
                    # Simultaneous hits can differ by roundoff in the projected direction.
                    reached = np.isclose(
                        bound_hits, length, rtol=16 * np.finfo(float).eps, atol=0.0
                    )
                    trial[reached] = face[reached]
                    if not np.all(np.isfinite(trial)):
                        length *= 0.5
                        continue
                    trial = problem.bounds.clip(trial)[0]
                    if np.array_equal(trial, point):
                        break
                    restored = _restore(
                        problem,
                        trial,
                        problem.evaluate_constraints(trial),
                        projection.active,
                        projection.fixed,
                        jacobian_function,
                        options,
                    )
                    if restored is not None:
                        trial, residuals, corrections = restored
                        trial_value, observation = _objective_observation(
                            evaluator, trial, options.retain_evaluations
                        )
                        # Armijo decrease uses the tangent derivative at the starting design.
                        if trial_value < value and trial_value <= value + 0.1 * length * slope:
                            accepted = True
                            next_length = min(
                                float(np.finfo(float).max), max(options.initial_step, 2.0 * length)
                            )
                            break
                    length *= 0.5
                if not accepted:
                    status = OptimizationStatus.NO_FEASIBLE_STEP
                    message = "No restored trial gave sufficient decrease."
                    break

            iteration += 1
            record = GradientProjectionIteration(
                iteration=iteration,
                point=trial,
                objective_value=trial_value,
                evaluation=observation,
                constraints=residuals,
                step=trial - point,
                direction=None if projection is None else projection.direction,
                step_length=length,
                active_rank=0 if projection is None else projection.rank,
                released=0 if projection is None else projection.released,
                restorations=corrections,
                linearization=model if options.retain_derivatives else None,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            point, value, values = trial, trial_value, residuals
            model = kkt = None
            if options.stop_callback is not None and options.stop_callback(record):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    result = _constrained_result(
        problem,
        point,
        value,
        initial_value,
        values,
        history,
        status,
        message,
        evaluator,
        n_iterations=iteration,
        gradient_function=gradient_function,
        jacobian_function=jacobian_function,
        derivative_policy=policy,
        stationarity=options.stationarity,
        initial_gradient=initial_gradient,
        known_derivatives=None
        if model is None
        else (
            model.point,
            model.objective_gradient,
            model.inequality_jacobian,
            model.equality_jacobian,
        ),
    )
    return GradientProjectionResult(
        **{item.name: getattr(result, item.name) for item in fields(result) if item.init},
        kkt=kkt,
    )
