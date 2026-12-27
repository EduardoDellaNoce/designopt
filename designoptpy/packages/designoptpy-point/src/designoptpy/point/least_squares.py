# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Residual least-squares problems, their solver options, and their result.

A residual model gives a vector r and a Jacobian J with one row per residual.
The cost is ``F(x) = 0.5 * sum(rho(r_i²))``. Ordinary least squares uses ``rho(s) = s``.
Robust losses reduce the influence of large residuals. For a scale C in residual units,
``rho(s) = C² L(s / C²)``. The functions L are

- linear, ``L(z) = z``
- Huber, ``L(z) = z`` up to one and ``2 sqrt(z) - 1`` above one
- soft L1, ``L(z) = 2 (sqrt(1 + z) - 1)``
- Cauchy, ``L(z) = log(1 + z)``
- arctan, ``L(z) = arctan(z)``.

The residual solvers use iteratively reweighted least squares.
At each linearization, they multiply residual i and row i of J by ``sqrt(w_i)``,
where ``w_i = rho'(r_i²)``. The model has the exact cost gradient ``J.T @ (w * r)``.
It omits the Triggs radial curvature correction ``2 rho''(r_i²) r_i² J_i.T @ J_i`` per row.
This term is negative semidefinite wherever it exists. Omitting it keeps the model
curvature positive semidefinite. Trial acceptance uses F with the selected loss.
Cauchy and arctan can give several local minima even for affine residuals.

Stationarity. A minimum can have nonzero residuals, so the solvers test the cost gradient.
A design is stationary when no first-order decrease of F remains. With bounds, an
active bound can block the descent of a gradient component. The projected gradient ``pg`` sets
each blocked component to zero. The reflective method instead scales each free component
by the distance to the bound in its descent direction, or by one without such a bound.
The scaled and projected gradients can differ greatly near a bound.
A small step alone does not prove stationarity.

Jacobian. An analytic Jacobian comes from a formula in a callback. Otherwise the solvers
estimate J by finite differences: residual evaluations at probe designs near x. The probes stay
inside the design bounds. Bounds express physical parameter limits, for example a positive rate
constant. The evaluation budget limits the residual callback rows of an expensive simulation.

:meth:`LeastSquaresProblem.to_optimization_problem` gives the equivalent scalar problem, so that
the ordinary result plots apply.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import LeastSquaresProblem
>>> problem = LeastSquaresProblem(lambda x: x - np.array([1.0, 2.0]), initial_design=[0.0, 0.0])
>>> problem.objective(np.array([[0.0, 0.0]]))
array([2.5])
>>> from designoptpy.point import GaussNewtonOptions, gauss_newton
>>> fit = LeastSquaresProblem(lambda x: x - np.array([0., 0., 8.]), np.array([0.]))
>>> result = gauss_newton(fit, options=GaussNewtonOptions(loss="huber"))
>>> np.allclose(result.point, [0.5]) and result.outlier_count == 1
True
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point.differentiation import (
    FirstDerivativeStencil,
    _evaluation_batch_size,
    _general_stencil_derivative,
    _jacobian_sweep,
    _positive_coordinate_control,
    _relative_points,
    _sweep_callback,
)
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    OptimizationProblem,
    _as_real_scalar,
    _normalize_real_fields,
    as_points,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationResult,
    StopCallback,
)

type ResidualFunction = Callable[[FloatArray], FloatArray]
type JacobianFunction = Callable[[FloatArray], FloatArray]
type _Loss = Literal["linear", "huber", "soft-l1", "cauchy", "arctan"]


def _validated_loss(loss: _Loss, loss_scale: float) -> tuple[_Loss, float]:
    """Normalize the loss name and check the positive scale in residual units."""
    choices: tuple[_Loss, ...] = ("linear", "huber", "soft-l1", "cauchy", "arctan")
    name = parse_choice(loss, choices, name="loss")
    loss_scale = _as_real_scalar(loss_scale, name="loss_scale")
    if not np.isfinite(loss_scale) or loss_scale <= 0.0:
        raise ValueError("loss_scale must be finite and positive.")
    return name, loss_scale


@dataclass(frozen=True, slots=True, eq=False)
class LeastSquaresProblem(ImmutableArrayRecord):
    """Residual minimization from one finite starting design, with optional bounds and budget.

    Attributes
    ----------
    residual : ResidualFunction
        Callable that maps designs, shape (n_samples, n_variables), to finite residuals, shape
        (n_samples, n_residuals). For one design a residual vector is also accepted. The residual
        count must not change between calls.
    initial_design : FloatArray
        One design vector, or a matrix with exactly one row, inside ``bounds``. Stored as a vector.
    jacobian : JacobianFunction | None
        Optional analytic Jacobian: maps one design, shape (n_variables,), to a finite matrix,
        shape (n_residuals, n_variables). None uses finite differences.
    name : str | None
        Optional problem name, kept by the scalar adapter.
    bounds : Bounds | None
        Closed design box, one interval per variable; infinite outward limits are allowed. None
        means no bounds. Every residual evaluation stays inside the box, finite-difference probes
        and line-search trials included.
    evaluation_budget : EvaluationBudget | None
        Optional cap ``total`` on the residual callback rows. Each residual row costs one row;
        analytic Jacobian calls cost none. A row that does not fit ends the run with
        ``MAX_EVALUATIONS`` at the last accepted design. None, or a total of None, sets no cap.

    Raises
    ------
    TypeError
        ``residual`` or ``jacobian`` is not callable, ``bounds`` is not Bounds or None, or
        ``evaluation_budget`` is not EvaluationBudget or None.
    ValueError
        ``initial_design`` is not one nonempty finite design, or it does not match or lie inside
        ``bounds``.
    """

    residual: ResidualFunction
    initial_design: FloatArray
    jacobian: JacobianFunction | None = None
    name: str | None = None
    bounds: Bounds | None = None
    evaluation_budget: EvaluationBudget | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        if not callable(self.residual):
            raise TypeError("residual must be callable.")
        if self.jacobian is not None and not callable(self.jacobian):
            raise TypeError("jacobian must be callable when supplied.")
        if self.bounds is not None and not isinstance(self.bounds, Bounds):
            raise TypeError("bounds must be Bounds or None.")
        if self.evaluation_budget is not None and not isinstance(
            self.evaluation_budget, EvaluationBudget
        ):
            raise TypeError("evaluation_budget must be EvaluationBudget or None.")
        points = as_points(self.initial_design, name="initial_design")
        if points.shape[0] != 1 or points.shape[1] == 0:
            raise ValueError("initial_design must contain exactly one nonempty design.")
        if self.bounds is not None:
            if self.bounds.dimension != points.shape[1]:
                raise ValueError("bounds must have one interval per design variable.")
            if not bool(self.bounds.contains(points)[0]):
                raise ValueError("initial_design must lie inside bounds.")
        object.__setattr__(self, "initial_design", points[0])
        ImmutableArrayRecord.__post_init__(self)

    @property
    def design_bounds(self) -> Bounds:
        """Design box of the solvers: ``bounds``, or infinite limits when ``bounds`` is None.

        Returns
        -------
        Bounds
            ``bounds`` itself, or a box from ``-inf`` to ``inf`` in every coordinate.
        """
        if self.bounds is not None:
            return self.bounds
        dimension = self.initial_design.size
        return Bounds(np.full(dimension, -np.inf), np.full(dimension, np.inf))

    def evaluate_residuals(self, points: ArrayLike) -> FloatArray:
        """Evaluate the residuals of each design row and check their shape and values.

        The callback receives a copy of the designs. For one design, a residual vector becomes one
        row.

        Parameters
        ----------
        points : array_like
            Finite designs, one per row, with the width of the initial design.

        Returns
        -------
        FloatArray
            Finite residuals, shape (n_samples, n_residuals) with at least one column. A copy of the
            callback output.

        Raises
        ------
        ValueError
            A design or residual shape is wrong, or a value is not finite.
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

    def objective(
        self, points: FloatArray, *, loss: _Loss = "linear", loss_scale: float = 1.0
    ) -> FloatArray:
        """Return the residual cost of each design row.

        Parameters
        ----------
        points : FloatArray
            Finite designs, one per row.
        loss : str, default="linear"
            Loss name from :class:`LeastSquaresOptions`.
        loss_scale : float, default=1.0
            Positive finite scale in residual units.

        Returns
        -------
        FloatArray
            Cost of each design, shape (n_samples,).

        Raises
        ------
        TypeError, ValueError
            A loss setting is invalid, the residuals violate their contract, or a cost overflows.
        """
        loss, loss_scale = _validated_loss(loss, loss_scale)
        residuals = self.evaluate_residuals(points)
        with np.errstate(over="ignore", under="ignore"):
            if loss == "linear":
                values = 0.5 * np.sum(residuals**2, axis=1)
            else:
                values = np.sum(_robust_costs(residuals, loss, loss_scale), axis=1)
        if not np.all(np.isfinite(values)):
            raise ValueError("residual cost must be finite.")
        return np.asarray(values, dtype=np.float64)

    def to_optimization_problem(
        self, *, loss: _Loss = "linear", loss_scale: float = 1.0
    ) -> OptimizationProblem:
        """Return the equivalent scalar problem with the same start, name, bounds, and budget.

        The solvers set ``result.problem`` to this adapter with the loss settings of the run.

        Parameters
        ----------
        loss : str, default="linear"
            Loss name from :class:`LeastSquaresOptions`.
        loss_scale : float, default=1.0
            Positive finite scale in residual units.

        Returns
        -------
        OptimizationProblem
            Scalar problem whose objective is the residual cost.

        Raises
        ------
        TypeError, ValueError
            A loss setting is invalid.
        """
        loss, loss_scale = _validated_loss(loss, loss_scale)
        return OptimizationProblem(
            self.objective
            if loss == "linear"
            else partial(self.objective, loss=loss, loss_scale=loss_scale),
            self.initial_design,
            self.design_bounds,
            name=self.name,
            evaluation_budget=self.evaluation_budget,
        )


@dataclass(frozen=True, slots=True, eq=False)
class LeastSquaresOptions(ImmutableArrayRecord):
    """Shared options of the nonlinear least-squares solvers.

    The module docstring defines the projected gradient ``pg`` and stationarity. Here eps is the
    float64 machine epsilon, and ``||.||_inf`` is the largest absolute component.

    Attributes
    ----------
    loss : {"linear", "huber", "soft-l1", "cauchy", "arctan"}, default="linear"
        ``"linear"`` minimizes half the squared residual norm. The other losses reduce
        the influence of outliers. The module docstring defines each function.
    loss_scale : float, default=1.0
        Positive finite scale in residual units. It sets the transition to lower weights
        and the threshold for the inlier count. For ``"linear"``, only the counts use it.
    max_iterations : int, default=100
        Largest number of attempted steps, rejected steps included, at least 0. After the last
        permitted step the run ends with ``MAX_ITERATIONS`` without a new Jacobian, unless the step
        tolerance requested the stationarity test.
    gradient_tolerance : float, default=1e-8
        Stationarity tolerance, finite and at least 0. A run converges when
        ``norm <= gradient_tolerance * max(1, initial_norm)``. Both norms use the largest absolute
        component of the projected gradient, or the scaled gradient for the reflective method.
        This is the only success criterion. The solvers test it
        before every attempted step. Below an initial gradient norm of one, the threshold is
        absolute. The relative threshold keeps the test reachable at large residual scales, where
        finite-difference noise exceeds an absolute ``1e-8``. Tradeoff: above an initial norm of
        one, it is looser than an absolute threshold of the same value. The default is stricter
        than the ``1e-6`` of the scalar gradient methods, because residual methods converge fast
        near a solution with small residuals.
    step_tolerance : float, default=1e-12
        Finite and at least 0. A step with ``||step|| <= step_tolerance * (1 + ||x||)`` requests
        the stationarity test at the new design. A failed test reports ``STALLED``.
    jacobian_step : float, default=cbrt(eps)
        Finite positive base step of the finite-difference Jacobian, relative or absolute, as
        ``use_relative_step_size`` selects.
    first_derivative_stencil : {"three-point", "two-point"}, default="three-point"
        Nominal finite-difference stencil. ``"two-point"`` uses one one-sided probe per free
        coordinate instead of two. Tradeoff: the truncation error grows from ``O(h**2)`` to
        ``O(h)``; set ``jacobian_step`` to ``sqrt(eps)`` for a relative error near ``1e-8``. The
        stationarity test then uses a less accurate gradient, so a run near the tolerance can
        end with another status.
    jacobian_relative_points : tuple[int, ...] | None, default=None
        None uses the nominal stencil. At least two distinct integer offsets select a general
        stencil of :func:`designoptpy.core.numdiff.gradient`. It uses ``jacobian_step``,
        ``use_relative_step_size``, ``typical_x``, ``evaluation_batch_size``, the bounds, and the
        known residual at the design as its base value. Near a bound the stencil shifts to the open
        side and its step shrinks. It conflicts with ``"two-point"``. Tradeoff: a wider stencil
        costs more residual rows per Jacobian. Match the step to the stencil, because the
        ``jacobian_step`` default does not depend on it: for example, the five-point central
        stencil ``(-2, -1, 0, 1, 2)`` balances its errors near ``eps**(1/5)``.
    typical_x : float | FloatArray, default=1.0
        Positive finite typical magnitude of the coordinates: one scalar, or one value per
        variable. The relative step of coordinate i is ``jacobian_step * max(|x_i|, typical_x_i)``.
        With finite bounds and ``typical_x_i >= max(|lower_i|, |upper_i|)``, coordinate i then has
        the constant step ``jacobian_step * typical_x_i`` at every design inside the bounds.
    use_relative_step_size : bool, default=True
        True scales the step as ``typical_x`` states. False uses ``jacobian_step`` as the absolute
        step of every coordinate, nominal or general stencil, and ignores ``typical_x``. Tradeoff:
        an absolute step can round away at a large coordinate; the stencil check then raises
        ValueError.
    evaluation_batch_size : int | None, default=1
        Largest number of probe rows in one residual call of the finite-difference Jacobian, at
        least 1. 1 makes one call per probe. None sends all probes of one Jacobian in one call. An
        integer ``k >= 2`` cuts the sweep into calls of at most k rows. The Jacobian is the same
        for a callback that treats its rows independently. Tradeoffs of large calls: the budget
        admits or denies a whole call, so a run near its row limit can stop before it spends the
        remaining rows (the status stays ``MAX_EVALUATIONS``); the batch count falls below the row
        count; and a callback whose batch arithmetic differs at rounding level gives other last
        bits. A callback that accepts only one design per call needs 1.
    retain_derivatives : bool, default=True
        True keeps the raw Jacobian, the cost gradient, and the step in each record. False
        stores empty arrays, so the history grows with the residual and design sizes instead of
        ``n_residuals * n_variables`` per attempt. Results, counts, and statuses do not change.
    retain_derivative_records : bool, default=False
        True stores the :class:`~designoptpy.core.numdiff.DerivativeResult` of each
        finite-difference Jacobian in the ``jacobian_record`` of its iteration: the probe designs,
        their residuals, the stencil offsets, the steps, and the row count. The record is None for
        an analytic Jacobian and when a retry reuses the previous Jacobian at the unchanged
        design. Independent of ``retain_derivatives`` and of history
        thinning. Tradeoff: memory, about ``2 n`` designs and ``2 n`` residual rows per Jacobian
        for n variables. Iterates, counts, and statuses do not change.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th record, at least 1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 1. None keeps all. Counts and
        ``n_iterations`` include every attempt either way.
    stop_callback : StopCallback | None, default=None
        Called after each attempt; see :class:`~designoptpy.point.results.StopCallback`.

    Raises
    ------
    TypeError
        A count or ``evaluation_batch_size`` is a bool or not an integer, a switch is not a bool,
        an offset of ``jacobian_relative_points`` is not an integer, or ``stop_callback`` is not
        callable, or a loss setting has an invalid type.
    ValueError
        A count, tolerance, step, ``loss_scale``, or ``typical_x`` is outside its domain.
        The loss or stencil is unknown. The offsets repeat, are fewer than two, or
        conflict with ``"two-point"``.
    """

    loss: _Loss = field(default="linear", kw_only=True)
    loss_scale: float = field(default=1.0, kw_only=True)
    max_iterations: int = 100
    gradient_tolerance: float = 1e-8
    step_tolerance: float = 1e-12
    jacobian_step: float = np.cbrt(np.finfo(np.float64).eps)
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    jacobian_relative_points: tuple[int, ...] | None = None
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    evaluation_batch_size: int | None = 1
    retain_derivatives: bool = True
    retain_derivative_records: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        loss, _ = _validated_loss(self.loss, self.loss_scale)
        object.__setattr__(self, "loss", loss)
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
        for name in ("use_relative_step_size", "retain_derivatives", "retain_derivative_records"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        object.__setattr__(
            self, "typical_x", _positive_coordinate_control(self.typical_x, "typical_x")
        )
        object.__setattr__(
            self,
            "jacobian_relative_points",
            _relative_points(self.jacobian_relative_points, "jacobian_relative_points", 2),
        )
        object.__setattr__(
            self, "evaluation_batch_size", _evaluation_batch_size(self.evaluation_batch_size)
        )
        if (
            self.jacobian_relative_points is not None
            and self.first_derivative_stencil == "two-point"
        ):
            raise ValueError(
                'jacobian_relative_points conflicts with first_derivative_stencil="two-point".'
            )
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LeastSquaresResult(OptimizationResult):
    """Result of a residual solver, with the residual problem and the final residuals.

    ``problem`` is the scalar adapter of the residual problem. ``counts.objective`` counts residual
    rows, finite-difference probes included, and ``counts.gradient`` counts Jacobian evaluations,
    analytic or numerical. Dogbox and the reflective method count trust-region solves in
    ``counts.subproblems``. :class:`~designoptpy.point.OptimizationStatus` defines each status.

    Attributes
    ----------
    least_squares_problem : LeastSquaresProblem
        The original residual problem with its callbacks.
    final_residuals : FloatArray | None
        Raw residual vector at ``point``, shape (n_residuals,). None when the budget denied
        the initial evaluation or the reflective method found no interior start.
        Then ``objective_value`` is NaN.
    inlier_count : int | None
        Number of final residuals with magnitude at most ``loss_scale``. None without residuals.
    outlier_count : int | None
        Number of final residuals with magnitude above ``loss_scale``. None without residuals.
    gradient_norm : float | None
        Stationarity norm at ``point`` as defined by ``LeastSquaresOptions.gradient_tolerance``.
        None when the solver
        did not compute a finite gradient at exactly that design: after an accepted step without a
        new Jacobian (``MAX_ITERATIONS`` or ``STOPPED`` after an accepted step, or a budget denial
        of the new Jacobian), after a denied initial evaluation, with ``max_iterations=0``, and
        after an overflowed gradient. ``CONVERGED`` and ``STALLED`` always have a value. It does not
        depend on history retention.
    """

    least_squares_problem: LeastSquaresProblem
    final_residuals: FloatArray | None
    inlier_count: int | None = None
    outlier_count: int | None = None
    gradient_norm: float | None = None


class _LeastSquaresEvaluator:
    """Count residual rows, enforce the row cap, and keep the residual count fixed.

    A fixed residual count keeps each Jacobian row tied to the same residual at every step. Before
    each residual call, the evaluator reserves the rows of that call in ``evaluation_budget.total``.
    A call that does not fit raises ``EvaluationBudgetExceededError`` before the callback runs, so a
    denied call spends no model work. Analytic Jacobian calls use no row, because the cap counts the
    rows sent to the residual callback.
    """

    def __init__(self, problem: LeastSquaresProblem, options: LeastSquaresOptions) -> None:
        """Start the counters; the first residual call fixes the residual count.

        Parameters
        ----------
        problem : LeastSquaresProblem
            Validated residual problem with an optional row budget.
        options : LeastSquaresOptions
            Solver options; the finite-difference Jacobian reads its derivative fields.
        """
        self.problem = problem
        self.options = options
        budget = problem.evaluation_budget
        self.row_limit: int | None = None if budget is None else budget.total
        self.residual_count: int | None = None
        self.residual_evaluations = 0
        self.residual_batches = 0
        self.jacobian_evaluations = 0

    def residual(self, point: FloatArray) -> FloatArray:
        """Evaluate the residual vector of one design; :meth:`residual_rows` states the rules.

        Parameters
        ----------
        point : FloatArray
            Design vector, shape (n_variables,).

        Returns
        -------
        FloatArray
            Finite residual vector, shape (n_residuals,).

        Raises
        ------
        EvaluationBudgetExceededError
            The row does not fit the remaining budget; the callback is not called.
        ValueError
            The residual count differs from the first call, or the problem rejects the output.
        """
        return np.asarray(self.residual_rows(np.reshape(point, (1, -1)))[0], dtype=np.float64)

    def residual_rows(self, points: FloatArray) -> FloatArray:
        """Evaluate the residuals of several designs in one callback call.

        The method reserves one budget row per design and counts one batch.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, n_variables), with at least one row.

        Returns
        -------
        FloatArray
            Finite residual rows, shape (n_rows, n_residuals). The first call fixes n_residuals.

        Raises
        ------
        EvaluationBudgetExceededError
            The rows do not fit the remaining budget; the callback is not called.
        ValueError
            The residual count differs from the first call, or the problem rejects the output.
        """
        rows = int(np.shape(points)[0])
        if self.row_limit is not None and self.residual_evaluations + rows > self.row_limit:
            work = {"objective": self.residual_evaluations, "constraints": 0}
            batches = {"objective": self.residual_batches, "constraints": 0}
            raise EvaluationBudgetExceededError("objective", rows, work, batches)
        self.residual_evaluations += rows
        self.residual_batches += 1
        values = np.asarray(self.problem.evaluate_residuals(points), dtype=np.float64)
        if self.residual_count is not None and values.shape[1] != self.residual_count:
            raise ValueError("residual count must remain constant.")
        self.residual_count = values.shape[1]
        return values

    def jacobian(
        self,
        point: FloatArray,
        residuals: FloatArray,
        *,
        retain_record: bool = False,
        force_numerical: bool = False,
        probe_bounds: Bounds | None = None,
    ) -> tuple[FloatArray, DerivativeResult | None]:
        """Evaluate the analytic Jacobian, or estimate it by finite differences inside the bounds.

        Without ``jacobian_relative_points`` the method uses the nominal stencil; with them, the
        general stencil of :func:`designoptpy.core.numdiff.gradient`. ``evaluation_batch_size`` sets
        the probe rows of one residual call. The stencil reuses the known residuals at ``point`` as
        its base value, so it makes no residual call there. Each call adds one to the Jacobian
        count; numerical probes also add to the residual count.

        Parameters
        ----------
        point : FloatArray
            Design vector inside the bounds, shape (n_variables,).
        residuals : FloatArray
            Residual vector already evaluated at ``point``, shape (n_residuals,).
        retain_record : bool
            True also returns the finite-difference record of a numerical Jacobian.
        force_numerical : bool
            True requests a finite-difference restart even with an analytic callback.
        probe_bounds : Bounds | None
            Restrict numerical probes to a smaller box for strictly interior iterations.
            None uses the problem bounds.

        Returns
        -------
        jacobian : FloatArray
            Finite Jacobian copy, shape (n_residuals, n_variables).
        record : DerivativeResult | None
            Finite-difference record with ``retain_record``: its ``values[0]`` equals the Jacobian,
            and its rows are the residual probes. None without ``retain_record`` or for an analytic
            Jacobian.

        Raises
        ------
        EvaluationBudgetExceededError
            A finite-difference probe does not fit the remaining budget.
        ValueError
            The Jacobian has another shape or holds NaN or infinity.
        """
        self.jacobian_evaluations += 1
        options = self.options
        record: DerivativeResult | None = None
        bounds = self.problem.bounds if probe_bounds is None else probe_bounds
        if self.problem.jacobian is not None and not force_numerical:
            value = as_float_array(self.problem.jacobian(point.copy()), name="jacobian")
        elif options.jacobian_relative_points is not None:
            result = _general_stencil_derivative(
                self.residual_rows,
                point,
                order=1,
                relative_points=options.jacobian_relative_points,
                base_step=options.jacobian_step,
                typical_x=options.typical_x,
                use_relative_step_size=options.use_relative_step_size,
                bounds=bounds,
                value_at_point=residuals,
                output_width=residuals.size,
                evaluation_batch_size=options.evaluation_batch_size,
                retain_record=retain_record,
            )
            value = np.array(result.values[0], dtype=np.float64)
            record = result if retain_record else None
        else:
            callback, batched = _sweep_callback(
                self.residual, self.residual_rows, options.evaluation_batch_size
            )
            value, record = _jacobian_sweep(
                callback,
                point,
                base_step=options.jacobian_step,
                typical_x=options.typical_x,
                bounds=bounds,
                value_at_point=residuals,
                batched=batched,
                stencil=options.first_derivative_stencil,
                use_relative_step_size=options.use_relative_step_size,
                retain_record=retain_record,
            )
        if value.shape != (self.residual_count, point.size) or not np.all(np.isfinite(value)):
            raise ValueError("jacobian must be finite with shape (n_residuals, n_variables).")
        return value.copy(), record

    def cost(self, residuals: FloatArray) -> float:
        """Return the true cost of a residual vector, rejecting overflow."""
        loss = self.options.loss
        with np.errstate(over="ignore", under="ignore"):
            if loss == "linear":
                cost = 0.5 * float(residuals @ residuals)
            else:
                cost = float(np.sum(_robust_costs(residuals, loss, self.options.loss_scale)))
        if not np.isfinite(cost):
            raise ValueError("residual cost must be finite.")
        return cost

    def weighted_model(
        self, residuals: FloatArray, jacobian: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Scale both parts of the local model by the square root of the loss derivative."""
        loss = self.options.loss
        if loss == "linear":
            return residuals, jacobian

        scale = self.options.loss_scale
        magnitude = np.abs(residuals)
        larger = np.maximum(magnitude, scale)
        # The ratio never exceeds one, even for a residual whose square overflows.
        with np.errstate(under="ignore"):
            ratio = np.minimum(magnitude, scale) / larger
            if loss == "huber":
                root_weight = np.sqrt(scale) / np.sqrt(larger)
            elif loss == "soft-l1":
                root_weight = np.sqrt(scale) / np.sqrt(larger) / np.sqrt(np.hypot(1.0, ratio))
            elif loss == "cauchy":
                root_weight = (scale / larger) / np.hypot(1.0, ratio)
            else:
                root_weight = (scale / larger) ** 2 / np.hypot(1.0, ratio**2)
            if np.any(root_weight == 0.0):
                raise ValueError("Robust row weights underflowed. Rescale the residual model.")
            return root_weight * residuals, root_weight[:, None] * jacobian

    def residual_counts(self, residuals: FloatArray | None) -> tuple[int | None, int | None]:
        """Count inliers and outliers at the retained design without a new evaluation."""
        if residuals is None:
            return None, None
        inliers = int(np.count_nonzero(np.abs(residuals) <= self.options.loss_scale))
        return inliers, residuals.size - inliers

    def counts(self) -> EvaluationCounts:
        """Return the work counts under the common result convention.

        Residual rows count as objective rows, residual calls as objective batches, and Jacobian
        calls as gradient work. One-design residual calls make the row and batch counts equal; a
        batched Jacobian sweep is one batch of many rows.

        Returns
        -------
        EvaluationCounts
            Objective rows and batches, and gradient work. Constraint counts are zero, because the
            problem has no constraints.
        """
        return EvaluationCounts(
            objective=self.residual_evaluations,
            objective_batches=self.residual_batches,
            gradient=self.jacobian_evaluations,
        )


def _robust_costs(residuals: FloatArray, loss: _Loss, scale: float) -> FloatArray:
    """Evaluate half the nonlinear loss per entry of a residual vector or batch.

    Factor out the smaller of the residual magnitude and scale before squaring.
    This avoids overflow in the normalized residual and cancellation near zero.
    """
    magnitude = np.abs(residuals)
    smaller = np.minimum(magnitude, scale)
    if loss == "huber":
        return smaller * (magnitude - 0.5 * smaller)
    larger = np.maximum(magnitude, scale)
    ratio = smaller / larger
    if loss == "soft-l1":
        # Rationalize sqrt(1 + z) - 1 before evaluating it.
        return smaller * (magnitude / (np.hypot(1.0, ratio) + scale / larger))

    z = ratio**2
    if loss == "cauchy":
        core = np.log1p(z)
        # Outside the scale, log(1 + 1/z) = log(1 + z) - log(z).
        # Keep small changes near the scale. Separate the logs only for overflow.
        log_ratio = np.log1p((larger - scale) / scale)
        overflow = np.isinf(log_ratio)
        log_ratio[overflow] = np.log(larger[overflow]) - np.log(scale)
        outer = core + 2.0 * log_ratio
    else:
        core = np.arctan(z)
        outer = np.pi / 2.0 - core
    # Inside the scale, L(z) / z tends to one as z tends to zero.
    inner = np.divide(core, z, out=np.ones_like(z), where=z > 0.0)
    factor = np.where(magnitude <= scale, inner, outer)
    return smaller * (smaller * (0.5 * factor))
