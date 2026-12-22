# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Square nonlinear systems with optional bounds on the variables.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

A root solves every equation in the vector F(x) = 0. The infinity norm of F is the
largest absolute residual, so a single threshold checks every equation. Scale the
equations to comparable units before choosing this threshold.

For differentiable F with Jacobian J, the gradient of half the squared Euclidean norm
is J.T @ F. The projected gradient removes components whose descent direction a bound
blocks. This gradient can vanish with nonzero residuals, for example when J is singular
or a bound excludes a root. Stationarity proves neither a minimum nor absence of a root.
The check uses a fresh Jacobian. A matrix updated from steps can lose accuracy in
directions that the steps did not explore.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.equations import EquationProblem
>>> system = EquationProblem(lambda x: x**2 - 4, initial_design=np.array([1.0]))
>>> system.evaluate_residuals([[1.0], [2.0]])
array([[-3.],
       [ 0.]])
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point.differentiation import _evaluation_batch_size
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.least_squares import (
    JacobianFunction,
    LeastSquaresOptions,
    LeastSquaresProblem,
    ResidualFunction,
    _LeastSquaresEvaluator,
)
from designoptpy.point.methods._gradient import _projected_gradient
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    OptimizationProblem,
    _normalize_real_fields,
    as_points,
)
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
)


class _SquareResidualModel(LeastSquaresProblem):
    """Apply the square-system contract to solver trials and numerical probes alike."""

    __slots__ = ()

    def evaluate_residuals(self, points: ArrayLike) -> FloatArray:
        """Check the design box before the call and the equation count after it."""
        samples = as_points(points, dimension=self.initial_design.size)
        if self.bounds is not None and not np.all(self.bounds.contains(samples)):
            raise ValueError("points must lie inside bounds.")
        if samples.shape[0] == 0:
            return np.empty_like(samples)
        values = super().evaluate_residuals(samples)
        if values.shape != samples.shape:
            raise ValueError("A square system requires one residual per design variable.")
        return values


@dataclass(frozen=True, slots=True, eq=False)
class EquationProblem(ImmutableArrayRecord):
    """A system of n equations in n real variables with one starting design.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    residual : ResidualFunction
        Maps design rows of shape (n_samples, n) to finite residuals of the same shape.
        For one design the callback can also return a vector of length n.
    initial_design : FloatArray
        One nonempty finite vector or one row inside the bounds. Stored as a vector.
    jacobian : JacobianFunction | None, default=None
        Maps one vector of length n to a finite (n, n) matrix. Entry (i, j) is the
        derivative of equation i with respect to variable j. None uses finite differences.
    name : str | None, default=None
        Optional name for the system.
    bounds : Bounds | None, default=None
        One closed interval per variable. Infinite outward limits and fixed variables
        are allowed. None leaves every variable unbounded.
    evaluation_budget : EvaluationBudget | None, default=None
        Optional cap on residual rows, including numerical probes. Analytic Jacobian
        evaluations use no residual rows.

    Raises
    ------
    TypeError
        A callback, the bounds, or the budget has an invalid type.
    ValueError
        The initial design is invalid or incompatible with the bounds.
    """

    residual: ResidualFunction
    initial_design: FloatArray
    jacobian: JacobianFunction | None = None
    name: str | None = None
    bounds: Bounds | None = None
    evaluation_budget: EvaluationBudget | None = None
    _model: _SquareResidualModel = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the residual model without spending a callback row."""
        model = _SquareResidualModel(
            self.residual,
            self.initial_design,
            jacobian=self.jacobian,
            name=self.name,
            bounds=self.bounds,
            evaluation_budget=self.evaluation_budget,
        )
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "initial_design", model.initial_design)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def design_bounds(self) -> Bounds:
        """The design box, with infinite limits when the caller supplied no bounds."""
        return self._model.design_bounds

    def evaluate_residuals(self, points: ArrayLike) -> FloatArray:
        """Evaluate the equations outside a solver budget.

        Parameters
        ----------
        points : array_like
            One finite design vector or a matrix of design rows inside the box.

        Returns
        -------
        FloatArray
            Finite residuals of shape (n_samples, n_variables).

        Raises
        ------
        ValueError
            A design is outside the box, a shape is wrong, or a value is nonfinite.
        """
        return self._model.evaluate_residuals(points)

    def _objective(self, points: FloatArray) -> FloatArray:
        """Give result plots the same residual measure as the root test."""
        return np.max(np.abs(self.evaluate_residuals(points)), axis=1)


@dataclass(frozen=True, slots=True, eq=False)
class EquationOptions(ImmutableArrayRecord):
    """Shared tolerances, work limits, and diagnostics of equation solvers.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=100
        Largest number of attempted steps, at least zero.
    max_evaluations : int | None, default=None
        Nonnegative residual row cap. None adds no limit. The smaller of this cap
        and the problem budget applies.
    residual_tolerance : float, default=1e-8
        Finite nonnegative absolute tolerance for each residual.
    gradient_tolerance : float, default=1e-8
        Finite nonnegative absolute tolerance for each projected gradient component.
    step_tolerance : float, default=1e-12
        Finite nonnegative relative step threshold for a stagnation check.
    jacobian_step : float, default=cbrt(eps)
        Finite positive relative step for three-point differences. Here eps is float64
        machine precision. Probes scale with max(1, abs(x_i)) and stay inside the box.
    evaluation_batch_size : int | None, default=1
        Maximum probe rows per residual call, at least one. None batches all probes.
        Tradeoff: larger batches reduce calls but must fit the remaining budget as a unit.
    history_stride : int, default=1
        Keep the first, the latest, and every such iteration. At least one.
    history_limit : int | None, default=None
        Maximum recent records to retain, at least one. None keeps all selected records.
    retain_derivatives : bool, default=True
        Keep the solver's derivative matrices in the history. False saves memory.
    stop_callback : StopCallback | None, default=None
        Called after each completed iteration, before termination tests.

    Raises
    ------
    TypeError
        A control has the wrong type or a supplied stop callback is not callable.
    ValueError
        A count, tolerance, or step is outside its domain.
    """

    max_iterations: int = 100
    max_evaluations: int | None = None
    residual_tolerance: float = 1e-8
    gradient_tolerance: float = 1e-8
    step_tolerance: float = 1e-12
    jacobian_step: float = np.cbrt(np.finfo(np.float64).eps)
    evaluation_batch_size: int | None = 1
    history_stride: int = 1
    history_limit: int | None = None
    retain_derivatives: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the common controls before a solver calls the model."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        if self.max_evaluations is not None:
            validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        _evaluation_batch_size(self.evaluation_batch_size)
        for name in ("residual_tolerance", "gradient_tolerance", "step_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not np.isfinite(self.jacobian_step) or self.jacobian_step <= 0.0:
            raise ValueError("jacobian_step must be finite and positive.")
        if not isinstance(self.retain_derivatives, bool):
            raise TypeError("retain_derivatives must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class EquationResult(OptimizationResult):
    """Equation solution or last accepted design with its residual and derivative evidence.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Only a checked root gives CONVERGED and success. RESIDUAL_STATIONARY means the
    projected gradient is within tolerance at a non-root. A callback stop takes
    priority over both tests. The scalar problem reports the residual infinity norm.
    Objective rows and batches count residual work. Gradient counts include analytic
    Jacobian calls and numerical sweeps, including interrupted sweeps.

    Attributes
    ----------
    equation_problem : EquationProblem
        Original system and callbacks.
    final_residuals : FloatArray | None
        Residual vector at the returned design. None when the initial row was denied.
    residual_norm : float | None
        Largest absolute final residual. None without a residual observation, when
        objective_value is NaN.
    gradient_norm : float | None
        Infinity norm of the projected gradient of half the squared Euclidean norm.
        A component just above the tolerance rounds upward if rounding to nearest
        would change the verdict. None without a finite check from a fresh Jacobian.
    """

    equation_problem: EquationProblem
    final_residuals: FloatArray | None
    residual_norm: float | None
    gradient_norm: float | None


def _residual_norm(residuals: FloatArray) -> float:
    """Measure the largest absolute residual without squaring large entries."""
    return float(np.max(np.abs(residuals)))


class _EquationEvaluator:
    """Count equation work and bind the evidence for each claim to its observation."""

    def __init__(self, problem: EquationProblem, options: EquationOptions) -> None:
        self.problem = problem
        self.options = options
        self.bounds = problem.design_bounds
        self._evaluator = _LeastSquaresEvaluator(
            problem._model,
            LeastSquaresOptions(
                jacobian_step=options.jacobian_step,
                evaluation_batch_size=options.evaluation_batch_size,
            ),
        )
        cap = options.max_evaluations
        limit = self._evaluator.row_limit
        if cap is not None and (limit is None or cap < limit):
            self._evaluator.row_limit = cap
        self._root: tuple[FloatArray, FloatArray] | None = None
        self._gradient_check: tuple[FloatArray, FloatArray, float] | None = None

    def residual(self, point: FloatArray) -> FloatArray:
        """Check one trial and preserve root evidence independently of mutable solver arrays."""
        values = self._evaluator.residual(point)
        if _residual_norm(values) <= self.options.residual_tolerance:
            self._root = point.copy(), values.copy()
        return values

    def jacobian(
        self, point: FloatArray, residuals: FloatArray, *, force_numerical: bool = False
    ) -> tuple[FloatArray, float | None]:
        """Return a fresh matrix and the projected gradient norm, unavailable on overflow."""
        self._gradient_check = None
        jacobian, _ = self._evaluator.jacobian(point, residuals, force_numerical=force_numerical)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            gradient = jacobian.T @ residuals
            magnitude = np.abs(jacobian).T @ np.abs(residuals)
        # Check before projection. A blocked coordinate could hide an overflow.
        if not np.all(np.isfinite(gradient)):
            return jacobian, None
        # Roundoff in a dot product grows with the sum of absolute products.
        # Recompute uncertain signs and threshold decisions with exact products.
        limits = np.finfo(float)
        with np.errstate(under="ignore"):
            error = 2 * residuals.size * (limits.eps * magnitude + limits.smallest_subnormal)
        uncertain = (np.abs(gradient) <= error) | (
            np.abs(np.abs(gradient) - self.options.gradient_tolerance) <= error
        )
        for i in np.flatnonzero(uncertain):
            column = jacobian[:, i]
            nonzero = (column != 0) & (residuals != 0)
            if not np.any(nonzero):
                continue
            total = sum(
                (
                    Fraction(float(column[j])) * Fraction(float(residuals[j]))
                    for j in np.flatnonzero(nonzero)
                ),
                Fraction(),
            )
            try:
                gradient[i] = float(total)
            except OverflowError:
                return jacobian, None
            if total and gradient[i] == 0.0:
                return jacobian, None
            # Keep the exact verdict if conversion rounded a larger magnitude down
            # to the tolerance. Projection can still block this component.
            tolerance = self.options.gradient_tolerance
            if abs(gradient[i]) == tolerance and abs(total) > tolerance:
                larger = math.nextafter(tolerance, math.inf)
                if not math.isfinite(larger):
                    return jacobian, None
                gradient[i] = math.copysign(larger, gradient[i])
        projected, _ = _projected_gradient(gradient, point, self.bounds)
        norm = float(np.max(np.abs(projected)))
        self._gradient_check = point.copy(), residuals.copy(), norm
        return jacobian, norm

    def counts(self) -> EvaluationCounts:
        """Report all residual rows, callback batches, and Jacobian evaluations."""
        return self._evaluator.counts()

    def result(
        self,
        *,
        point: FloatArray,
        residuals: FloatArray | None,
        initial_value: float,
        status: OptimizationStatus,
        message: str,
        n_iterations: int,
        history: Sequence[IterationRecord],
        started: float,
        subproblems: int = 0,
    ) -> EquationResult:
        """Qualify only the requested claim, preserving callback, budget, and failure stops."""
        norm = None if residuals is None else _residual_norm(residuals)
        gradient_norm = None
        check = self._gradient_check
        if (
            check is not None
            and residuals is not None
            and np.array_equal(point, check[0])
            and np.array_equal(residuals, check[1])
        ):
            gradient_norm = check[2]
        if status is OptimizationStatus.CONVERGED and (
            self._root is None
            or residuals is None
            or not np.array_equal(point, self._root[0])
            or not np.array_equal(residuals, self._root[1])
        ):
            status = OptimizationStatus.STALLED
            message = "The returned observation does not establish a root."
        elif status is OptimizationStatus.RESIDUAL_STATIONARY and (
            norm is None
            or not np.isfinite(norm)
            or norm <= self.options.residual_tolerance
            or gradient_norm is None
            or gradient_norm > self.options.gradient_tolerance
        ):
            status = OptimizationStatus.STALLED
            message = "The returned observation does not establish residual stationarity."

        return EquationResult(
            problem=OptimizationProblem(
                self.problem._objective,
                self.problem.initial_design,
                self.bounds,
                name=self.problem.name,
                evaluation_budget=self.problem.evaluation_budget,
            ),
            equation_problem=self.problem,
            point=point,
            final_residuals=residuals,
            residual_norm=norm,
            gradient_norm=gradient_norm,
            objective_value=float("nan") if norm is None else norm,
            initial_point=self.problem.initial_design,
            initial_objective_value=initial_value,
            status=status,
            success=status is OptimizationStatus.CONVERGED,
            message=message,
            n_iterations=n_iterations,
            counts=replace(self.counts(), subproblems=subproblems),
            history=tuple(history),
            elapsed_seconds=perf_counter() - started,
            feasible=True if residuals is not None else None,
            constraint_violation=0.0 if residuals is not None else None,
            evaluation_options=EvaluationOptions(),
        )
