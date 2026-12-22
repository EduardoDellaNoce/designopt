# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Active-set methods for dense linear least squares with bounds.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Lawson and Hanson's nonnegative least squares (NNLS, chapter 23 of *Solving Least
Squares Problems*) holds active variables at zero. The remaining variables form the
passive or free set. Stark and Parker's bounded-variable least squares (BVLS, 1995)
also permits upper bounds and nonzero lower bounds. Both minimize half the squared
norm of the residual r = Ax - b.

The initial design is zero clipped to the box. First fit any free variables.
At a minimum on this face of the box, the negative gradient w = -A.T @ r vanishes
on the free set. At a lower bound, a positive w component indicates that increasing
that variable decreases the cost. At an upper bound the signs reverse. Release the
variable with the largest such violation. Equal bounds fix a variable permanently.

The free step p minimizes the norm of ``A[:, free] @ p + r``. A pivoted QR
factorization splits the free columns into an orthogonal basis and a triangular
factor. It also permits dependent columns. When the step would cross a bound,
move only to the first bound along the segment. Hold the variables that hit their
bounds there and refit the remaining free variables before releasing another.

The Karush-Kuhn-Tucker (KKT) conditions combine feasibility with these gradient
tests. They suffice for a minimum because the cost is convex and the box is convex.
The numerical check uses the original coefficients and an absolute tolerance in
gradient units. Scaling changes its meaning. Poor conditioning can limit attainable
accuracy, and rank deficiency can make the minimizer nonunique.

Examples
--------
>>> import numpy as np
>>> fit = nonnegative_least_squares(np.eye(2), [2.0, -1.0])
>>> fit.success and np.allclose(fit.point, [2.0, 0.0])
True
>>> fit = bounded_least_squares(np.eye(2), [2.0, -1.0], [0.0, -2.0], [1.0, 2.0])
>>> fit.kkt_satisfied and np.allclose(fit.point, [1.0, -1.0])
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import lstsq

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.problem import Bounds, OptimizationProblem, _normalize_real_fields
from designoptpy.point.program_models import LinearLeastSquares
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class LinearLeastSquaresOptions(ImmutableArrayRecord):
    """Control the active-set steps and the final optimality test.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=1000
        Maximum number of free-set solves, at least zero. Zero checks the starting point only.
    tolerance : float, default=1e-10
        Absolute KKT violation allowed, finite and nonnegative.
    history_stride : int, default=1
        Positive spacing of retained iterations. The first and newest also stay, subject to
        ``history_limit``.
    history_limit : int | None, default=None
        Maximum number of retained records, at least zero. Zero disables history.
        None keeps every record selected by the stride.
    stop_callback : StopCallback | None, default=None
        Receives each completed :class:`LinearLeastSquaresIteration`, even without history.
        True stops the run before the solver declares success.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or lies outside its domain.
    """

    max_iterations: int = 1000
    tolerance: float = 1e-10
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the iteration controls and the certificate tolerance."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearLeastSquaresIteration(IterationRecord):
    """One free-set solve and the feasible step toward its solution.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    entering_variable : int | None
        Zero-based index of the released variable. None for a fit of the current free set.
    blocking_variable : int | None
        First variable to reach a bound, with ties resolved by lowest index.
        None when no bound was reached.
    step_fraction : float
        Fraction of the free step taken, in [0, 1].
    kkt_violation : float
        Largest gradient violation at the new point, as in :class:`LinearLeastSquaresResult`.
    """

    entering_variable: int | None
    blocking_variable: int | None
    step_fraction: float
    kkt_violation: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LinearLeastSquaresResult(OptimizationResult):
    """Linear least-squares fit with the evidence at the returned design.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    ``counts.gradient`` counts checks of the negative gradient, including the initial check.
    ``counts.subproblems`` counts attempted free-set solves. Direct matrix operations cost
    no callback rows. A failed numerical step leaves the last checked design in place.

    Attributes
    ----------
    model : LinearLeastSquares
        Coefficients and bounds. The inherited ``problem`` is its scalar adapter.
    final_residuals : FloatArray
        Vector ``A @ point - b``, shape (m,). It can be nonfinite on initial overflow.
    kkt_violation : float | None
        Largest of zero, w at lower bounds, -w at upper bounds and abs(w) on free variables,
        for w = A.T @ (b - Ax). Fixed variables are excluded. None when arithmetic failed.
    kkt_satisfied : bool
        True for a feasible design with finite cost and KKT violation within tolerance.
        This gives OPTIMAL unless the caller stopped that iteration.
    """

    model: LinearLeastSquares
    final_residuals: FloatArray
    kkt_violation: float | None
    kkt_satisfied: bool


def nonnegative_least_squares(
    A: ArrayLike,  # noqa: N803 - conventional coefficient matrix
    b: ArrayLike,
    *,
    options: LinearLeastSquaresOptions | None = None,
) -> LinearLeastSquaresResult:
    """Fit A @ x to b with nonnegative variables by the Lawson-Hanson method.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    A : array_like
        Finite real matrix, shape (m, n), with m and n positive.
    b : array_like
        Finite real target vector, shape (m,).
    options : LinearLeastSquaresOptions | None
        Iteration controls. None uses the defaults.

    Returns
    -------
    LinearLeastSquaresResult
        Fit, work counts and optimality evidence.

    Raises
    ------
    ValueError
        A or b has an invalid shape or value.
    """
    matrix = as_float_array(A, name="A", ndim=2)
    bounds = Bounds(np.zeros(matrix.shape[1]), np.full(matrix.shape[1], np.inf))
    model = LinearLeastSquares(matrix, as_float_array(b, name="b", ndim=1), bounds)
    return _solve(model, options or LinearLeastSquaresOptions())


def bounded_least_squares(
    A: ArrayLike,  # noqa: N803 - conventional coefficient matrix
    b: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    options: LinearLeastSquaresOptions | None = None,
) -> LinearLeastSquaresResult:
    """Fit A @ x to b inside a box by the Stark-Parker method.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    A : array_like
        Finite real matrix, shape (m, n), with m and n positive.
    b : array_like
        Finite real target vector, shape (m,).
    lower, upper : array_like
        Real vectors, shape (n,), with lower <= upper. Equal bounds fix a variable.
        Lower bounds may be -inf and upper bounds may be +inf.
    options : LinearLeastSquaresOptions | None
        Iteration controls. None uses the defaults.

    Returns
    -------
    LinearLeastSquaresResult
        Fit, work counts and optimality evidence.

    Raises
    ------
    ValueError
        A, b or a bound has an invalid shape or value.
    """
    bounds = Bounds(
        as_float_array(lower, name="lower", ndim=1), as_float_array(upper, name="upper", ndim=1)
    )
    model = LinearLeastSquares(
        as_float_array(A, name="A", ndim=2), as_float_array(b, name="b", ndim=1), bounds
    )
    return _solve(model, options or LinearLeastSquaresOptions())


@dataclass(slots=True)
class _Fit:
    """Residual evidence and the signed bound violations at one feasible point."""

    residuals: FloatArray
    cost: float
    bound_violations: FloatArray
    violation: float | None


def _check_fit(model: LinearLeastSquares, point: FloatArray) -> _Fit:
    """Recompute the cost and KKT evidence directly from the original coefficients."""
    lower, upper = model.bounds.lower, model.bounds.upper
    fixed = lower == upper
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        residuals = model.matrix @ point - model.rhs
        cost = float(np.sum((0.5 * residuals) * residuals))
        w = -(model.matrix.T @ residuals)
    w[fixed] = 0.0
    if not np.isfinite(cost) or not np.all(np.isfinite(w)):
        return _Fit(residuals, cost, np.zeros_like(point), None)

    at_lower, at_upper = point == lower, point == upper
    signed = np.where(at_lower, w, np.where(at_upper, -w, 0.0))
    free_error = np.where(at_lower | at_upper, 0.0, np.abs(w))
    violation = max(float(signed.max()), float(free_error.max()))
    return _Fit(residuals, cost, signed, violation)


def _free_step(
    model: LinearLeastSquares, point: FloatArray, residuals: FloatArray, free: BoolArray
) -> tuple[FloatArray, float, int | None] | None:
    """Fit the free columns by pivoted QR and stop at the first blocking bound."""
    direction = np.zeros_like(point)
    try:
        # GELSY estimates rank by column pivoting. Allow for roundoff across the
        # full dimension so dependent columns do not generate huge cancelling steps.
        columns = model.matrix[:, free]
        cutoff = np.finfo(np.float64).eps * max(columns.shape)
        direction[free] = lstsq(columns, -residuals, cond=cutoff, lapack_driver="gelsy")[0]
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(direction)):
        return None

    lower, upper = model.bounds.lower, model.bounds.upper
    ahead = np.where(direction < 0, lower, upper)
    ratios = np.full_like(point, np.inf)
    with np.errstate(over="ignore", under="ignore"):
        np.divide(ahead - point, direction, out=ratios, where=direction != 0)
        fraction = min(1.0, float(ratios.min()))
        candidate = point + fraction * direction
    if not np.all(np.isfinite(candidate)):
        return None
    # Assign all ties exactly. A rounded endpoint just inside a bound would stay free.
    hits = ratios == fraction
    candidate[hits] = ahead[hits]
    candidate = np.clip(candidate, lower, upper)
    blocking = free & ((candidate == lower) | (candidate == upper))
    blocker = int(np.argmax(blocking)) if np.any(blocking) else None
    return candidate, fraction, blocker


def _solve(
    model: LinearLeastSquares, options: LinearLeastSquaresOptions
) -> LinearLeastSquaresResult:
    """Alternate between releasing a bound and fitting the free variables."""
    started = perf_counter()
    lower, upper = model.bounds.lower, model.bounds.upper
    initial = np.clip(np.zeros(lower.size), lower, upper)
    point = initial
    fit = _check_fit(model, point)
    initial_cost = fit.cost
    checks = 1
    subproblems = 0
    iteration = 0
    history: list[LinearLeastSquaresIteration] = []
    refit = True

    while True:
        if fit.violation is None:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The initial cost or gradient is not finite."
            break
        if fit.violation <= options.tolerance:
            status = OptimizationStatus.OPTIMAL
            message = "The bounds and the KKT gradient tests hold."
            break
        if iteration >= options.max_iterations:
            status = OptimizationStatus.MAX_ITERATIONS
            message = "The active-set iteration limit was reached."
            break

        free = (lower < point) & (point < upper)
        entering = None
        if not (refit and np.any(free)):
            entering = int(np.argmax(fit.bound_violations))
            if fit.bound_violations[entering] <= options.tolerance:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The free fit failed its gradient test."
                break
            free[entering] = True

        subproblems += 1
        step = _free_step(model, point, fit.residuals, free)
        if step is None:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The free-set step failed."
            break
        candidate, fraction, blocker = step
        trial = _check_fit(model, candidate)
        checks += 1
        if trial.violation is None:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The trial cost or gradient is not finite."
            break

        unchanged = np.array_equal(candidate, point)
        point, fit = candidate, trial
        refit = blocker is not None
        iteration += 1
        record = LinearLeastSquaresIteration(
            iteration=iteration,
            point=point,
            objective_value=fit.cost,
            entering_variable=entering,
            blocking_variable=blocker,
            step_fraction=fraction,
            kkt_violation=trial.violation,
        )
        history.append(record)
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(record):
            status = OptimizationStatus.STOPPED
            message = "The stop callback requested termination."
            break
        if unchanged and entering is not None:
            status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
            message = "Releasing the bound did not change the design."
            break

    feasible = bool(model.bounds.contains(point)[0])
    return LinearLeastSquaresResult(
        problem=OptimizationProblem(model.objective, initial, model.bounds),
        evaluation_options=EvaluationOptions(),
        model=model,
        point=point,
        objective_value=fit.cost,
        final_residuals=fit.residuals,
        kkt_violation=fit.violation,
        kkt_satisfied=feasible and fit.violation is not None and fit.violation <= options.tolerance,
        status=status,
        success=status == OptimizationStatus.OPTIMAL,
        feasible=feasible,
        message=message,
        n_iterations=iteration,
        counts=EvaluationCounts(
            gradient=checks, subproblems=subproblems, objective_batches=0, constraint_batches=0
        ),
        initial_point=initial,
        initial_objective_value=initial_cost,
        history=tuple(history),
        elapsed_seconds=perf_counter() - started,
    )
