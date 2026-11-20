# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define residual problems, evaluate residuals and Jacobians, and retain result evidence.

The minimized scalar is ``F(x) = 0.5 * r(x).T @ r(x)``. Residual callbacks
take points with one sample per row; Jacobian callbacks take one design vector and put
residual derivatives in rows. These rules describe continuous problems with optional design
bounds (infinite limits allowed) and an optional cap on the residual callback rows. Bounds
express physical parameter limits, for example a positive rate constant; the row cap limits the
work of an expensive simulation. A scalar-objective adapter allows ordinary result plotting
without discarding the residual structure used by Gauss-Newton and Levenberg-Marquardt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.differentiation import FirstDerivativeStencil, finite_difference_jacobian
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    OptimizationProblem,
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


@dataclass(frozen=True, slots=True, eq=False)
class LeastSquaresProblem(ImmutableArrayRecord):
    """Bounded residual minimization with one finite starting design.

    The problem stores one finite starting design, residual callbacks, optional design bounds, and
    an optional cap on the residual callback rows. The methods minimize half the squared residual
    norm rather than treating residual columns as separate objectives.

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
        One design vector, or a matrix containing exactly one row, inside ``bounds``.
    jacobian : callable | None
        Optional analytic derivative, mapping ``(n_variables,)`` to a finite
        ``(n_residuals, n_variables)`` matrix. Otherwise the solvers use finite differences.
    name : str | None
        Optional descriptive name, preserved by the scalar adapter.
    bounds : Bounds | None
        Optional closed design box with one interval per variable; outward infinite limits are
        allowed. None means ``-inf`` to ``inf`` in every coordinate. Every residual evaluation,
        including finite-difference probes and line-search trials, stays inside the box.
    evaluation_budget : EvaluationBudget | None
        Optional cap ``total`` on the residual callback rows. Each residual call costs one row;
        analytic Jacobian calls cost none. A row that does not fit ends the run with
        ``MAX_EVALUATIONS`` at the last accepted design. None, or a total of None, sets no cap.
    """

    residual: ResidualFunction
    initial_design: FloatArray
    jacobian: JacobianFunction | None = None
    name: str | None = None
    bounds: Bounds | None = None
    evaluation_budget: EvaluationBudget | None = None

    def __post_init__(self) -> None:
        """Validate residual callbacks, bounds, and the budget, and keep one starting vector.

        The method requires exactly one nonempty design and callable residual and optional
        Jacobian providers. It requires bounds with one interval per design variable that contain
        the starting design. Residual methods build one local linear model at this starting
        design.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`LeastSquaresProblem`.

        Returns
        -------
        None
            The method validates and initializes this LeastSquaresProblem instance in place. It
            returns no value.
        """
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

        The property has no explicit inputs. It reads ``bounds`` and ``initial_design`` from this
        LeastSquaresProblem instance.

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
        """Evaluate finite residuals with one sample per row, rejecting ambiguous shapes.

        The method normalizes inputs to design rows and returns finite residual rows with at least
        one residual column. For one sample, it accepts a residual vector and converts it to one
        row. Row alignment keeps each residual vector attached to its evaluated design.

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

        The method returns half the sum of squared residuals for each design row.
        It rejects arithmetic overflow, so the scalar adapter remains finite.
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
        """Adapt to the common scalar problem with the same bounds and budget.

        The method returns the equivalent scalar objective problem. Coordinates without bounds get
        explicitly infinite limits. This conversion between residual and scalar problem interfaces
        is an adapter. It supports common result inspection while residual solvers retain the
        original residual structure.

        The method has no explicit inputs. It reads ``design_bounds``, ``evaluation_budget``,
        ``initial_design``, ``name``, and ``objective`` from this LeastSquaresProblem instance.

        Returns
        -------
        OptimizationProblem
            Scalar objective problem with the same start, name, bounds (:attr:`design_bounds`),
            evaluation budget, and residual cost callback.
        """
        return OptimizationProblem(
            self.objective,
            self.initial_design,
            self.design_bounds,
            name=self.name,
            evaluation_budget=self.evaluation_budget,
        )


@dataclass(frozen=True, slots=True, eq=False)
class LeastSquaresOptions(ImmutableArrayRecord):
    """Shared controls for residual-based local methods.

    The options set work limits, derivative controls, stopping thresholds, and iteration
    retention. A stationary least-squares objective requires a small projected J.T @ r, even when
    residuals are nonzero.

    ``gradient_tolerance`` (default ``1e-8``) is relative to the gradient at the start. A run
    converges when ``||pg||_inf <= gradient_tolerance * max(1, ||pg0||_inf)``. Here ``pg`` is the
    projected gradient, ``J.T @ r`` with each component set to zero whose descent an active bound
    blocks, and ``pg0`` is its value at the initial design. Without active bounds ``pg`` is
    ``J.T @ r``. This is the only success criterion, and the methods test it before every
    attempted step. Below an initial gradient norm of one the threshold is absolute.

    ``step_tolerance`` (default ``1e-12``) is the stop rule. A step with
    ``||step|| <= step_tolerance * (1 + ||x||)`` requests the stationarity test at the resulting
    design. A failed test reports ``STALLED``. ``jacobian_step`` (default ``cbrt(eps)``) controls
    relative central finite differences.

    ``first_derivative_stencil`` (default ``"three-point"``) selects the finite-difference
    Jacobian stencil. ``"two-point"`` uses one one-sided probe per free coordinate instead of
    two. Tradeoff: the truncation error grows from ``O(h**2)`` to ``O(h)``; set
    ``jacobian_step`` to ``sqrt(eps)`` for a relative error near ``1e-8``. The stationarity test
    then uses ``J.T @ r`` from the less accurate Jacobian, so a run near the tolerance can end
    with another status.

    ``retain_derivatives`` (default True) decides whether each record keeps the Jacobian, the
    gradient ``J.T @ r``, and the step. False stores empty arrays, so the history grows with the
    residual and design sizes instead of ``n_residuals * n_variables`` per attempt, and a
    rejected Levenberg-Marquardt trial no longer copies the Jacobian again. Results, counts,
    and statuses do not change.

    ``batch_derivative_probes`` (default False) selects how the finite-difference Jacobian
    evaluates its probes. False makes one residual call per probe, two per free coordinate. True
    sends all probe designs of one Jacobian to the residual callback in one call, as rows. The
    Jacobian is the same for a residual callback that treats its rows independently. Tradeoffs:
    the evaluation budget admits or denies the whole sweep, so a run near its row limit stops
    before it spends the remaining rows (the status stays ``MAX_EVALUATIONS``), the batch count
    falls below the row count, and a callback that accepts only one design per call fails.

    ``max_iterations`` counts attempted steps (including rejected ones). After the last permitted
    step the run ends with ``MAX_ITERATIONS`` without a new Jacobian, unless the stop rule
    requested the stationarity test. ``history_stride`` retains first, latest, and stride-aligned
    records; ``history_limit`` (None or positive) keeps only the most recent retained records;
    ``stop_callback`` observes every attempt. Counts and ``n_iterations`` include every attempt.
    ``LeastSquaresProblem.evaluation_budget`` limits the residual callback rows separately; a
    denied row reports ``MAX_EVALUATIONS``.

    Here, J is the residual Jacobian and r is the residual vector, and eps is the float64 machine
    epsilon. The infinity norm is the largest absolute component.
    Stationarity means no first-order objective decrease remains, even when residuals are nonzero.
    The relative threshold keeps the test reachable for large residual scales, where
    finite-difference noise exceeds an absolute ``1e-8``. Tradeoff: for an initial gradient norm
    above one, the test is looser than an absolute threshold of the same value. The default
    ``1e-8`` is stricter than the
    ``1e-6`` of the scalar gradient methods, because residual methods converge fast near a
    solution with small residuals.
    """

    max_iterations: int = 100
    gradient_tolerance: float = 1e-8
    step_tolerance: float = 1e-12
    jacobian_step: float = np.cbrt(np.finfo(np.float64).eps)
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    batch_derivative_probes: bool = False
    retain_derivatives: bool = True
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate work, derivative, stopping, and retained-history controls.

        The method requires discrete counts, finite nonnegative thresholds, and a positive
        Jacobian step. Gradient tolerance certifies stationarity; step tolerance only identifies
        stalled movement.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`LeastSquaresOptions`.

        Returns
        -------
        None
            The method validates and initializes this LeastSquaresOptions instance in place. It
            returns no value.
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
        for name in ("batch_derivative_probes", "retain_derivatives"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if self.first_derivative_stencil not in ("three-point", "two-point"):
            raise ValueError('first_derivative_stencil must be "three-point" or "two-point".')
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LeastSquaresResult(OptimizationResult):
    """Standard scalar result retaining the residual problem and final residuals.

    ``problem`` is the scalar adapter; ``least_squares_problem`` retains the
    original residual/Jacobian callbacks. ``counts.objective`` counts residual
    design evaluations, including finite-difference probes; ``counts.gradient``
    counts Jacobian evaluations, analytic or numerical. ``final_residuals`` is the residual
    vector at ``point``, shape (n_residuals,), or None when the evaluation budget denied the
    initial evaluation; ``point`` is then the initial design and ``objective_value`` is NaN.

    ``gradient_norm`` is the infinity norm of the projected gradient of ``J.T @ r`` at ``point``,
    the quantity of the stationarity test: the cost gradient with each blocked component set to
    zero. It is None when the solver did not compute a finite gradient at exactly that design:
    after an accepted step without a new Jacobian (``MAX_ITERATIONS`` or ``STOPPED`` after an
    accepted step, or a budget denial of the new linearization), after a denied initial
    evaluation, with ``max_iterations=0``, and after an overflowed gradient. ``CONVERGED`` and
    ``STALLED`` always have a value. It does not depend on history retention.
    """

    least_squares_problem: LeastSquaresProblem
    final_residuals: FloatArray | None
    gradient_norm: float | None = None


class _LeastSquaresEvaluator:
    """Count residual probes, enforce the row cap, and validate a fixed residual dimension.

    The class counts residual and Jacobian evaluations and keeps the residual width fixed.
    Stable dimensions make Jacobian rows correspond to the same residual output groups at every
    step. Before each residual call, the class reserves the rows of that call in
    ``evaluation_budget.total``: one row, or every probe row of a batched Jacobian sweep. A call
    that does not fit raises ``EvaluationBudgetExceededError`` without a call, so a denied call
    spends no model work. Analytic Jacobian calls use no row, because the cap counts the rows sent
    to the residual callback.
    """

    def __init__(
        self,
        problem: LeastSquaresProblem,
        relative_step: float,
        *,
        batched: bool = False,
        stencil: FirstDerivativeStencil = "three-point",
    ) -> None:
        """Initialize residual work accounting and the optional hard row cap.

        Parameters
        ----------
        problem : LeastSquaresProblem
            Validated residual problem with an optional total callback-row budget.
        relative_step : float
            Positive finite relative step used for finite-difference Jacobian probes.
        batched : bool
            True sends all probes of one finite-difference Jacobian to the residual callback in
            one call (``LeastSquaresOptions.batch_derivative_probes``); False (default) sends
            one probe per call.
        stencil : {"three-point", "two-point"}
            Finite-difference stencil of the Jacobian
            (``LeastSquaresOptions.first_derivative_stencil``).

        Returns
        -------
        None
            The method initializes residual and Jacobian counters. It leaves the residual
            dimension unknown until the first evaluation.
        """
        self.problem = problem
        self.relative_step = relative_step
        self.batched = batched
        self.stencil: FirstDerivativeStencil = stencil
        budget = problem.evaluation_budget
        self.row_limit: int | None = None if budget is None else budget.total
        self.residual_count: int | None = None
        self.residual_evaluations = 0
        self.residual_batches = 0
        self.jacobian_evaluations = 0

    def residual(self, point: FloatArray) -> FloatArray:
        """Evaluate one residual vector, including numerical-derivative probes.

        The method reserves one budget row, returns the residual vector, and increases the
        residual evaluation count. It rejects width changes because the solver linearizes a fixed
        residual system.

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
        EvaluationBudgetExceededError
            The row does not fit the remaining ``evaluation_budget``; the residual is not called.
        ValueError
            The residual count differs from the first call, or the problem rejects the output.
        """
        return np.asarray(self.residual_rows(np.reshape(point, (1, -1)))[0], dtype=np.float64)

    def residual_rows(self, points: FloatArray) -> FloatArray:
        """Evaluate the residuals of several designs in one callback call.

        The method reserves one budget row per design, counts one batch, and returns one
        residual row per design. :meth:`residual` is the one-design form.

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
            The rows do not fit the remaining ``evaluation_budget``; the residual is not called.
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

    def jacobian(self, point: FloatArray, residuals: FloatArray) -> FloatArray:
        """Evaluate or approximate the residual derivative with outputs in rows.

        The method uses the analytic callback when supplied; otherwise it approximates residual
        derivatives with bound-aware finite differences, one residual call per probe or, when
        ``batched``, one call for all probes. The stencil reuses the known residual
        vector at ``point`` as its base value, so it makes no residual call there. The method
        requires one Jacobian row per residual and one column per design coordinate. Each call
        adds one to the Jacobian count; numerical probes also add to the residual count.

        Parameters
        ----------
        point : FloatArray
            Design vector inside the problem bounds, shape (n_variables,).
        residuals : FloatArray
            Residual vector already evaluated at ``point``, shape (n_residuals,).

        Returns
        -------
        FloatArray
            Finite Jacobian copy, shape (n_residuals, n_variables).

        Raises
        ------
        EvaluationBudgetExceededError
            A finite-difference probe does not fit the remaining ``evaluation_budget``.
        ValueError
            The Jacobian has another shape or holds NaN or infinity.
        """
        self.jacobian_evaluations += 1
        if self.problem.jacobian is None:
            value = finite_difference_jacobian(
                self.residual_rows if self.batched else self.residual,
                point,
                relative_step=self.relative_step,
                bounds=self.problem.bounds,
                value_at_point=residuals,
                batched=self.batched,
                stencil=self.stencil,
            )
        else:
            value = as_float_array(self.problem.jacobian(point.copy()), name="jacobian")
        if value.shape != (self.residual_count, point.size) or not np.all(np.isfinite(value)):
            raise ValueError("jacobian must be finite with shape (n_residuals, n_variables).")
        return value.copy()

    def counts(self) -> EvaluationCounts:
        """Expose sample and batch counts under the common result convention.

        The property reports residual design evaluations as objective rows, residual calls as
        objective batches, and Jacobian calls as gradient work. One-point residual probes make
        row and batch counts equal; a batched Jacobian sweep is one batch of many rows.

        The property has no explicit inputs. It reads ``jacobian_evaluations``,
        ``residual_evaluations``, and ``residual_batches`` from this _LeastSquaresEvaluator
        instance.

        Returns
        -------
        EvaluationCounts
            Nonnegative objective rows and batches (residual evaluations) and gradient work
            (Jacobian calls). Constraint counts are zero, because the problem has no constraints.
        """
        return EvaluationCounts(
            objective=self.residual_evaluations,
            objective_batches=self.residual_batches,
            gradient=self.jacobian_evaluations,
        )


def _residual_cost(residual: FloatArray) -> float:
    """Compute the half-squared residual norm, rejecting arithmetic overflow.

    The function returns half the residual inner product when it is finite.
    It rejects overflow, because an infinite squared norm cannot provide a valid finite
    least-squares objective.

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
