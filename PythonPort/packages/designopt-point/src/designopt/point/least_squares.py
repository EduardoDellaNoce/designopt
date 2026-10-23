"""Define residual problems, evaluate residuals and Jacobians, and retain result evidence.

The minimized scalar is ``F(x) = 0.5 * r(x).T @ r(x)``. Residual callbacks
take points with one sample per row; Jacobian callbacks take one design vector and put
residual derivatives in rows. These rules describe unconstrained continuous
problems. A scalar-objective adapter allows ordinary result plotting without
discarding the residual structure used by Gauss-Newton and Levenberg-Marquardt.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designopt.core.validation import validate_integer
from designopt.point.differentiation import finite_difference_jacobian
from designopt.point.problem import OptimizationProblem, _normalize_real_fields, as_points
from designopt.point.results import EvaluationCounts, OptimizationResult, StopCallback

type ResidualFunction = Callable[[FloatArray], FloatArray]
type JacobianFunction = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True, eq=False)
class LeastSquaresProblem(ImmutableArrayRecord):
    """Unconstrained residual minimization with one finite starting design.

    Store one finite starting design and residual callbacks for unconstrained continuous
    optimization. The methods minimize half the squared residual norm rather than treating residual
    columns as separate objectives.

    The evaluator invokes the supplied residual function or object through function-call syntax.
    Such an object is callable; the evaluator invokes it as a callback.
    An analytic Jacobian comes from a formula.
    Finite differences estimate it from perturbed residual evaluations.

    Parameters
    ----------
    residual : callable
        Maps points of shape ``(n_samples, n_variables)`` to finite residuals
        of shape ``(n_samples, n_residuals)``. For a single sample a vector
        of residuals is also accepted. The residual count must remain fixed.
    initial_design : FloatArray
        One design vector, or a matrix containing exactly one row.
    jacobian : callable | None
        Optional analytic derivative, mapping ``(n_variables,)`` to a finite
        ``(n_residuals, n_variables)`` matrix. Otherwise use finite differences.
    name : str | None
        Optional descriptive name, preserved by the scalar adapter.
    """

    residual: ResidualFunction
    initial_design: FloatArray
    jacobian: JacobianFunction | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        """Validate residual callbacks and retain one independent finite starting vector.

        Require exactly one nonempty design and callable residual and optional Jacobian providers.
        Residual methods build one local linear model at this starting design.
        """
        _normalize_real_fields(self)
        if not callable(self.residual):
            raise TypeError("residual must be callable.")
        if self.jacobian is not None and not callable(self.jacobian):
            raise TypeError("jacobian must be callable when supplied.")
        points = as_points(self.initial_design, name="initial_design")
        if points.shape[0] != 1 or points.shape[1] == 0:
            raise ValueError("initial_design must contain exactly one nonempty design.")
        object.__setattr__(self, "initial_design", points[0])
        ImmutableArrayRecord.__post_init__(self)

    def evaluate_residuals(self, points: ArrayLike) -> FloatArray:
        """Evaluate finite residuals with one sample per row, rejecting ambiguous shapes.

        Normalize inputs to design rows and return finite residual rows with at least one residual
        column. For one sample, accept a residual vector and convert it to one row. Row alignment
        keeps each residual vector attached to its evaluated design.

        Parameters
        ----------
        points : array_like
            Finite design rows with the same coordinate count as the initial design.

        Returns
        -------
        ndarray of shape (n_samples, n_residuals)
            Independent finite real residual values with at least one output column.

        Raises
        ------
        ValueError
            Design or residual shapes, real values, or finite values violate the contract.
        """
        samples = as_points(points, dimension=self.initial_design.size)
        values = as_float_array(self.residual(samples.copy()), name="residual")
        if values.ndim == 1 and samples.shape[0] == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[0] != samples.shape[0] or values.shape[1] == 0:
            raise ValueError("residual must return shape (n_samples, n_residuals).")
        if not np.all(np.isfinite(values)):
            raise ValueError("residual must contain only finite values.")
        return values.copy()

    def objective(self, points: FloatArray) -> FloatArray:
        """Return ``0.5 * sum(residual**2)`` per design for scalar solvers.

        Return half the sum of squared residuals for each design row.
        Reject arithmetic overflow so the scalar adapter remains finite.
        Squaring combines residual magnitudes without cancellation between their signs.

        Parameters
        ----------
        points : FloatArray
            Finite design samples with one design per row.

        Returns
        -------
        ndarray of shape (n_samples,)
            Half the squared Euclidean norm of each residual vector.

        Raises
        ------
        ValueError
            Residual data violate their contract or the computed cost is nonfinite.
        """
        residuals = self.evaluate_residuals(points)
        with np.errstate(over="ignore"):
            values = 0.5 * np.sum(residuals**2, axis=1)
        if not np.all(np.isfinite(values)):
            raise ValueError("residual cost must be finite.")
        return np.asarray(values, dtype=np.float64)

    def to_optimization_problem(self) -> OptimizationProblem:
        """Adapt to the common scalar problem with explicitly infinite bounds.

        Return the equivalent scalar objective problem with unbounded coordinates.
        This conversion between residual and scalar problem interfaces is an adapter. It supports
        common result inspection while residual solvers retain the original residual structure.

        Returns
        -------
        OptimizationProblem
            Scalar objective problem with the same start, name, and residual cost callback.
        """
        dimension = self.initial_design.size
        return OptimizationProblem.from_bounds(
            self.objective,
            self.initial_design,
            np.full(dimension, -np.inf),
            np.full(dimension, np.inf),
            name=self.name,
        )


@dataclass(frozen=True, slots=True, eq=False)
class LeastSquaresOptions(ImmutableArrayRecord):
    """Shared controls for residual-based local methods.

    Set work limits, derivative controls, stopping thresholds, and iteration retention.
    A stationary least-squares objective requires a small J.T @ r, even when residuals are nonzero.

    ``gradient_tolerance`` (default ``1e-8``) is relative to the gradient at the start: a run
    converges when ``||J.T @ r||_inf <= gradient_tolerance * max(1, ||J.T @ r0||_inf)``, with
    ``r0`` the initial residuals. This is the only success criterion, and the methods test it
    before every attempted step. Below an initial gradient norm of one the threshold is absolute.
    ``step_tolerance`` (default ``1e-12``) is the stop rule: a step with
    ``||step|| <= step_tolerance * (1 + ||x||)`` requests the stationarity test at the resulting
    design. A failed test reports ``STALLED``. ``jacobian_step`` (default ``cbrt(eps)``) controls
    relative central finite differences. ``max_iterations`` counts attempted steps (including
    rejected ones); after the last permitted step the run ends with ``MAX_ITERATIONS`` without a
    new Jacobian, unless the stop rule requested the stationarity test. ``history_stride``
    retains first, latest, and stride-aligned records; ``history_limit`` (None or positive) keeps
    only the most recent retained records; ``stop_callback`` observes every attempt. Counts and
    ``n_iterations`` include every attempt.

    Here, J is the residual Jacobian and r is the residual vector.
    The infinity norm is the largest absolute component.
    Stationarity means no first-order objective decrease remains, even when residuals are nonzero.
    The threshold is relative: it scales with the initial gradient norm when that norm exceeds one.
    It keeps the test reachable for large residual scales, where finite-difference noise exceeds
    an absolute ``1e-8``. Tradeoff: for an initial gradient norm above one, the test is looser
    than an absolute threshold of the same value. The default ``1e-8`` is stricter than the
    ``1e-6`` of the scalar gradient methods, because residual methods converge fast near a
    solution with small residuals.
    """

    max_iterations: int = 100
    gradient_tolerance: float = 1e-8
    step_tolerance: float = 1e-12
    jacobian_step: float = np.cbrt(np.finfo(np.float64).eps)
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate work, derivative, stopping, and retained-history controls.

        Require discrete counts, finite nonnegative thresholds, and a positive Jacobian step.
        Gradient tolerance certifies stationarity; step tolerance only identifies stalled movement.
        """
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for name in ("gradient_tolerance", "step_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not np.isfinite(self.jacobian_step) or self.jacobian_step <= 0.0:
            raise ValueError("jacobian_step must be finite and positive.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LeastSquaresResult(OptimizationResult):
    """Standard scalar result retaining the residual problem and final residuals.

    ``problem`` is the scalar adapter; ``least_squares_problem`` retains the
    original residual/Jacobian callbacks. ``counts.objective`` counts residual
    design evaluations, including finite-difference probes; ``counts.gradient``
    counts Jacobian evaluations, analytic or numerical.
    """

    least_squares_problem: LeastSquaresProblem
    final_residuals: FloatArray


class _LeastSquaresEvaluator:
    """Count residual probes and validate a fixed residual/Jacobian dimension.

    Count residual and Jacobian evaluations and keep the residual width fixed.
    Stable dimensions make Jacobian rows correspond to the same residual output groups at every
    step.
    """

    def __init__(self, problem: LeastSquaresProblem, relative_step: float) -> None:
        self.problem = problem
        self.relative_step = relative_step
        self.residual_count: int | None = None
        self.residual_evaluations = 0
        self.jacobian_evaluations = 0

    def residual(self, point: FloatArray) -> FloatArray:
        """Evaluate one residual vector, including numerical-derivative probes.

        Return the current residual vector and increase the residual evaluation count.
        Reject width changes because the solver linearizes a fixed residual system.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        FloatArray
            Finite residual vector, shape (n_residuals,). The first call fixes n_residuals.

        Raises
        ------
        ValueError
            The residual count differs from the first call, or the problem rejects the output.
        """
        self.residual_evaluations += 1
        value = np.asarray(self.problem.evaluate_residuals(point)[0], dtype=np.float64)
        if self.residual_count is not None and value.size != self.residual_count:
            raise ValueError("residual count must remain constant.")
        self.residual_count = value.size
        return value

    def jacobian(self, point: FloatArray) -> FloatArray:
        """Evaluate or approximate the residual derivative with outputs in rows.

        Use the analytic callback when supplied; otherwise approximate residual derivatives with
        finite differences. Require one Jacobian row per residual and one column per design
        coordinate. Each call adds one to the Jacobian count; numerical probes also add to the
        residual count.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,). With an analytic Jacobian, a residual must
            already be evaluated, so the residual count is known.

        Returns
        -------
        FloatArray
            Finite Jacobian copy, shape (n_residuals, n_variables).

        Raises
        ------
        ValueError
            The Jacobian has another shape or holds NaN or infinity.
        """
        self.jacobian_evaluations += 1
        if self.problem.jacobian is None:
            value = finite_difference_jacobian(
                self.residual, point, relative_step=self.relative_step
            )
        else:
            value = as_float_array(self.problem.jacobian(point.copy()), name="jacobian")
        if value.shape != (self.residual_count, point.size) or not np.all(np.isfinite(value)):
            raise ValueError("jacobian must be finite with shape (n_residuals, n_variables).")
        return value.copy()

    def counts(self) -> EvaluationCounts:
        """Expose sample and batch counts under the common result convention.

        Report residual design evaluations as objective rows and batches, with Jacobian calls as
        gradient work. One-point residual probes make row and batch counts equal.

        Returns
        -------
        EvaluationCounts
            Nonnegative objective rows and batches (residual evaluations) and gradient work
            (Jacobian calls). Constraint counts are zero, because the problem has no constraints.
        """
        return EvaluationCounts(
            objective=self.residual_evaluations,
            objective_batches=self.residual_evaluations,
            gradient=self.jacobian_evaluations,
        )


def _residual_cost(residual: FloatArray) -> float:
    """Compute the half-squared residual norm, rejecting arithmetic overflow.

    Return half the residual inner product when it is finite.
    Reject overflow because an infinite squared norm cannot provide a valid finite least-squares
    objective.

    Parameters
    ----------
    residual : FloatArray
        Finite residual vector, shape (n_residuals,).

    Returns
    -------
    float
        Cost ``0.5 * residual @ residual``, finite and nonnegative.

    Raises
    ------
    ValueError
        The squared norm overflows the float64 range.
    """
    with np.errstate(over="ignore"):
        cost = 0.5 * float(residual @ residual)
    if not np.isfinite(cost):
        raise ValueError("residual cost must be finite.")
    return cost
