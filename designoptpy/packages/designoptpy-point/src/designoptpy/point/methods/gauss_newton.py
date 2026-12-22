# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded Gauss-Newton minimization of a residual cost.

Gauss-Newton linearizes the residual vector r using its Jacobian J, the matrix of first
derivatives. For a robust cost F, r and J below include the row weights from
:mod:`designoptpy.point.least_squares`. The weights stay fixed within the model.
The step p minimizes ``||J p + r||``. This model approximates the Hessian of F by
``J.T @ J``, so it needs only first derivatives of r. Near a solution with small residuals the
convergence is fast. The model can fail when the residuals are large and strongly curved, or
when the start is far from a solution.

The solver solves the linear least-squares model directly instead of forming the normal
equations ``J.T J p = -J.T r``, because the product ``J.T J`` squares the condition number. The
minimum-norm solution, the shortest step among equally good model steps, also supports a
rank-deficient Jacobian, whose columns are linearly dependent.

Bounds use an active-set step (the projected-Newton step of Bertsekas). A coordinate whose
descent an active bound blocks keeps ``p_i = 0``, and the model is solved on the free columns
``J_F``. The bound projection of :mod:`designoptpy.point.methods` then removes outward
components. Removing an outward component cannot remove descent, because each removed term
``g_i * p_i`` is at least 0. In exact arithmetic, ``g @ p`` equals minus the squared norm of the
projection of r on the range of ``J_F``, which is negative at a nonstationary design. Rank
truncation or rounding can still give ``g @ p >= 0``; the descent fallback then uses the
projected negative gradient.

Armijo backtracking tests F along the bounded direction, starting at the full step.
The stationarity test is that of the other gradient methods, applied to ``g = J.T @ r``;
:class:`~designoptpy.point.least_squares.LeastSquaresOptions` states it and the step-size stop
rule. The solver has its own residual evaluator, which counts the work and enforces
``LeastSquaresProblem.evaluation_budget``.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.least_squares import LeastSquaresProblem
>>> problem = LeastSquaresProblem(
...     residual=lambda points: points - np.array([2.0, -1.0]),
...     initial_design=np.array([0.0, 0.0]),
... )
>>> result = gauss_newton(problem)
>>> np.allclose(result.point, [2.0, -1.0], atol=1e-7)
True
>>> np.allclose(result.history[0].search_direction, [2.0, -1.0], atol=1e-7)
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    _LeastSquaresEvaluator,
)
from designoptpy.point.line_search import BacktrackingOptions, backtracking_search
from designoptpy.point.methods._gradient import (
    _bounded_step_point,
    _budget_message,
    _project_direction,
    _projected_gradient,
    _rejection_message,
)
from designoptpy.point.problem import _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    GradientIteration,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class GaussNewtonOptions(LeastSquaresOptions):
    """Options of :func:`gauss_newton`: the Armijo search and the inherited least-squares fields.

    :class:`~designoptpy.point.least_squares.LeastSquaresOptions` documents the inherited
    fields.

    Attributes
    ----------
    sufficient_decrease_fraction : float, default=1e-4
        Armijo fraction c in (0, 1). A trial step t is accepted when
        ``F(x + t p) <= F(x) + c t (g @ p)``. A trial that meets this inequality is accepted
        even when its cost equals ``F(x)``, as when ``c t (g @ p)`` is below the cost
        resolution; the stationarity test still decides success.
    step_contraction_factor : float, default=0.5
        Factor of the step after a rejected trial, in (0, 1).
    max_backtracks : int, default=30
        Largest number of step reductions after the first trial, at least 0, so each search
        evaluates at most ``max_backtracks + 1`` trials. The first trial is the full step, or
        the box limit when that is shorter.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    sufficient_decrease_fraction: float = 1e-4
    step_contraction_factor: float = 0.5
    max_backtracks: int = 30

    def __post_init__(self) -> None:
        """Validate the fields; the class docstrings state their domains."""
        _normalize_real_fields(self)
        LeastSquaresOptions.__post_init__(self)
        validate_integer(self.max_backtracks, "max_backtracks", minimum=0)
        for name in ("sufficient_decrease_fraction", "step_contraction_factor"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between zero and one.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GaussNewtonIteration(GradientIteration):
    """One Gauss-Newton step: the residual linearization, its search, and the retained design.

    ``residuals``, ``jacobian``, ``gradient``, and ``search_direction`` belong to
    ``starting_point``. ``search_direction`` is the bounded direction of the line search: the
    free-set Gauss-Newton direction after the bound projection, or the projected negative
    gradient when ``descent_fallback`` is True. ``step_size`` is zero after a rejected search.
    ``line_search`` holds the start record (step zero) and every Armijo trial. The inherited
    ``gradient_record`` stays None. The cost gradient includes the loss weights.

    Attributes
    ----------
    residuals : FloatArray
        Raw residual vector at ``starting_point``, shape (n_residuals,).
    jacobian : FloatArray
        Raw Jacobian at ``starting_point``, shape (n_residuals, n_variables). Shape (0, 0) when
        ``retain_derivatives`` is False.
    trial_point, trial_objective : FloatArray, float
        Last evaluated trial and its cost, a rejected trial included. They equal the start
        when the search evaluated no trial.
    step_accepted : bool
        True when the search accepted its step.
    jacobian_rank : int
        Rank of the free weighted Jacobian columns in the minimum-norm solve.
    jacobian_record : DerivativeResult | None
        Finite-difference record of ``jacobian`` with ``retain_derivative_records=True``; its
        ``values[0]`` equals ``jacobian``. None otherwise and for an analytic Jacobian.
    """

    residuals: FloatArray
    jacobian: FloatArray
    trial_point: FloatArray
    trial_objective: float
    step_accepted: bool
    jacobian_rank: int
    jacobian_record: DerivativeResult | None = None


class _ResidualTrials:
    """Evaluate line-search trials of the cost and keep the residuals of the last trial.

    ``backtracking_search`` calls an instance as its scalar objective. The accepted endpoint
    reuses the kept residuals when it equals the last trial exactly, so it needs no new
    residual call.

    Parameters
    ----------
    evaluator : _LeastSquaresEvaluator
        Counted residual evaluator of the solver.
    """

    __slots__ = ("_evaluator", "_last")

    def __init__(self, evaluator: _LeastSquaresEvaluator) -> None:
        """Start with no kept trial; the class docstring describes the parameters."""
        self._evaluator = evaluator
        self._last: tuple[FloatArray, FloatArray] | None = None

    def __call__(self, point: FloatArray) -> float:
        """Return the trial cost and keep the design and its raw residuals."""
        design = np.array(point, dtype=np.float64, copy=True).reshape(-1)
        residuals = self._evaluator.residual(design)
        self._last = (design, residuals)
        return self._evaluator.cost(residuals)

    def residuals_at(self, point: FloatArray) -> FloatArray:
        """Return the kept trial residuals at exactly ``point``, or evaluate ``point``.

        Parameters
        ----------
        point : FloatArray
            Accepted design, shape (n_variables,).

        Returns
        -------
        FloatArray
            Residual vector at ``point``, shape (n_residuals,).
        """
        if self._last is not None and np.array_equal(self._last[0], point):
            return self._last[1]
        return self._evaluator.residual(point)


def gauss_newton(
    problem: LeastSquaresProblem, *, options: GaussNewtonOptions | None = None
) -> LeastSquaresResult:
    """Minimize the selected residual cost with bounded Gauss-Newton steps.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`. Without a stop, the run ends with
    MAX_ITERATIONS after the last permitted step and evaluates no further Jacobian; a small
    last step still gets its stationarity pass.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Residual model with one initial design, optional analytic Jacobian, optional bounds
        (outward infinite limits allowed), and optional residual row budget.
    options : GaussNewtonOptions | None
        Solver controls; None uses the defaults.

    Returns
    -------
    LeastSquaresResult
        Final design and residuals, cost, status, counts, wall-clock ``elapsed_seconds`` of the
        solver loop, and the retained :class:`GaussNewtonIteration` records. The status is
        CONVERGED (the only success), STALLED, NO_FEASIBLE_STEP, NO_REPRESENTABLE_PROGRESS,
        MAX_ITERATIONS, MAX_EVALUATIONS, STOPPED, or NUMERICAL_ERROR (an overflowed gradient, or
        a direction or directional derivative that is not finite).

    Raises
    ------
    TypeError
        ``problem`` is not a LeastSquaresProblem, or ``options`` is not GaussNewtonOptions.
    ValueError
        A residual or Jacobian output violates its contract, the cost overflows, or
        a robust row multiplier underflows to zero.
    """
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("gauss_newton requires LeastSquaresProblem.")
    started = perf_counter()
    options = GaussNewtonOptions() if options is None else options
    if not isinstance(options, GaussNewtonOptions):
        raise TypeError("options must be GaussNewtonOptions.")
    evaluator = _LeastSquaresEvaluator(problem, options)
    bounds = problem.design_bounds
    movable = bounds.lower < bounds.upper
    search_options = BacktrackingOptions(
        sufficient_decrease_fraction=options.sufficient_decrease_fraction,
        step_contraction_factor=options.step_contraction_factor,
        max_iterations=options.max_backtracks + 1,
        initial_step=1.0,
    )
    current = problem.initial_design.copy()
    residuals: FloatArray | None = None
    current_value = initial_value = float("nan")
    history: list[GaussNewtonIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    completed_iterations = 0
    stationarity_scale: float | None = None
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    stagnant = False
    try:
        residuals = evaluator.residual(current)
        current_value = initial_value = evaluator.cost(residuals)
        iteration = 1
        # After a small accepted step, one more pass tests stationarity at the new design.
        while iteration <= options.max_iterations or stagnant:
            # Linearize the residuals at the current design: r(x + p) ≈ r + J p.
            jacobian, jacobian_record = evaluator.jacobian(
                current, residuals, retain_record=options.retain_derivative_records
            )
            model_residuals, model_jacobian = evaluator.weighted_model(residuals, jacobian)
            with np.errstate(over="ignore", invalid="ignore"):
                gradient = model_jacobian.T @ model_residuals
            if not np.all(np.isfinite(gradient)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The residual gradient overflowed; rescale the residual model."
                break
            # Converge at first-order stationarity: a small projected gradient.
            projected_gradient, blocked = _projected_gradient(gradient, current, bounds)
            gradient_norm = float(np.linalg.norm(projected_gradient, ord=np.inf))
            final_norm = gradient_norm
            if stationarity_scale is None:
                stationarity_scale = max(1.0, gradient_norm)
            if gradient_norm <= options.gradient_tolerance * stationarity_scale:
                status = OptimizationStatus.CONVERGED
                message = "Projected residual gradient is within tolerance."
                break
            if stagnant:
                status = OptimizationStatus.STALLED
                message = "Step stagnated with a nonstationary projected residual gradient."
                break
            # Solve the linear residual model on the free columns: min ||J_F p_F + r||.
            # Blocked and fixed coordinates keep p_i = 0. Dependent columns are allowed.
            free = ~blocked & movable
            direction = np.zeros_like(current)
            free_direction, _, rank, _ = np.linalg.lstsq(
                model_jacobian[:, free], -model_residuals, rcond=None
            )
            direction[free] = free_direction
            if not np.all(np.isfinite(direction)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The residual linearization produced a nonfinite direction."
                break
            # Remove outward components at active bounds; a non-descent direction falls back to
            # the projected negative gradient.
            direction, descent_fallback = _project_direction(direction, gradient, current, bounds)
            with np.errstate(over="ignore", invalid="ignore"):
                directional_derivative = float(gradient @ direction)
            if not np.isfinite(directional_derivative):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The residual linearization produced nonfinite step arithmetic."
                break
            # Armijo backtracking from the full step, limited to the box.
            trials = _ResidualTrials(evaluator)
            search = backtracking_search(
                trials,
                current,
                direction,
                float(bounds.maximum_step(current, direction)[0]),
                directional_derivative=directional_derivative,
                starting_value=current_value,
                bounds=bounds,
                options=search_options,
            )
            accepted = search.converged
            step_size = search.step_size if accepted else 0.0
            endpoint = _bounded_step_point(current, step_size, direction, bounds)
            unchanged = accepted and bool(np.array_equal(endpoint, current))
            # Keep the current state after a rejected or unchanged step. Otherwise reuse the
            # residuals of the last trial when it is exactly the endpoint, or evaluate them.
            if accepted and not unchanged:
                endpoint_residuals = trials.residuals_at(endpoint)
                endpoint_value = evaluator.cost(endpoint_residuals)
            else:
                endpoint, endpoint_residuals, endpoint_value = current, residuals, current_value
            last_trial = search.iterations[-1]
            history.append(
                GaussNewtonIteration(
                    iteration=iteration,
                    point=endpoint,
                    objective_value=endpoint_value,
                    starting_point=current,
                    residuals=residuals,
                    jacobian=jacobian if options.retain_derivatives else np.empty((0, 0)),
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    search_direction=direction if options.retain_derivatives else np.empty(0),
                    step_size=step_size,
                    line_search=search,
                    descent_fallback=descent_fallback,
                    trial_point=last_trial.point,
                    trial_objective=current_value
                    if last_trial.objective is None
                    else last_trial.objective,
                    step_accepted=accepted,
                    jacobian_rank=int(rank),
                    jacobian_record=jacobian_record,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            small_step = np.linalg.norm(endpoint - current) <= options.step_tolerance * (
                1.0 + np.linalg.norm(current)
            )
            current, residuals, current_value = endpoint, endpoint_residuals, endpoint_value
            if accepted and not unchanged:
                final_norm = None
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if not accepted:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = _rejection_message(search)
                break
            if unchanged:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "The accepted nonstationary step cannot change stored coordinates."
                break
            # A small step detects lost progress; the next pass decides convergence.
            stagnant = bool(small_step)
            iteration += 1
    except EvaluationBudgetExceededError as error:
        # A budget stop is a normal termination at the last accepted design.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)
    inliers, outliers = evaluator.residual_counts(residuals)
    return LeastSquaresResult(
        problem=problem.to_optimization_problem(loss=options.loss, loss_scale=options.loss_scale),
        least_squares_problem=problem,
        point=current,
        final_residuals=residuals,
        inlier_count=inliers,
        outlier_count=outliers,
        objective_value=current_value,
        initial_point=problem.initial_design,
        initial_objective_value=initial_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        counts=evaluator.counts(),
        history=tuple(history),
        elapsed_seconds=perf_counter() - started,
        gradient_norm=final_norm,
    )
