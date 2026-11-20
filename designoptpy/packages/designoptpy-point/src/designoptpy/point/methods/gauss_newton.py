# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded residual sum of squares with Gauss-Newton steps.

The solver accepts a LeastSquaresProblem with one initial point, optional analytic residual
Jacobian, optional design bounds, and an optional residual row budget. It returns the accepted
design, final residual vector, half-squared cost, counts, and retained step records. It
backtracks along the bounded Gauss-Newton direction until the cost satisfies the Armijo
sufficient-decrease inequality.

Only ``||pg||_inf <= gradient_tolerance * max(1, ||pg0||_inf)`` certifies the first-order
convergence check. Here ``pg`` is the projected gradient (``J.T @ r`` with each component zero
whose descent an active bound blocks) and ``pg0`` its value at the initial design. The method
tests it at the start of every pass, before the step. A small accepted step requests one more
pass, which tests the new design: ``CONVERGED`` when the test passes, ``STALLED`` otherwise.

For ``F(x) = 0.5 ||r(x)||²``, linearize ``r(x+p) ≈ r + Jp`` and solve ``min_p
||Jp+r||``.
Here, r is the residual vector and J is its Jacobian of first derivatives.
The solver solves this least-squares model directly instead of forming normal equations.
The minimum-norm solution supports rank-deficient Jacobians.
The local approximation can fail when residual curvature is large or the
initial point is unsuitable.
Each record distinguishes starting derivatives, full direction, final trial,
and accepted endpoint.

A minimum-norm solution has the shortest Euclidean step among equally good least-squares solutions.
Rank deficiency means fewer independent rows or columns than the smaller matrix dimension.
Normal equations multiply by J.T and can worsen numerical conditioning. Ill-conditioning means
small input errors can cause large solution changes.

Bounds use an active-set step (Bertsekas projected Newton). Coordinates whose descent an active
bound blocks keep ``p_i = 0``, and the model is solved on the free columns ``J_F``. The shared
bound projection then removes outward components at active bounds. Removing an outward component
cannot remove descent, because each removed term ``g_i * p_i`` is nonnegative. In exact
arithmetic ``g @ p = -||projection of r on range(J_F)||**2 < 0`` at a nonstationary design.

Rank truncation in the minimum-norm solve or rounding can still give ``g @ p >= 0``. The
direction is then replaced by the projected negative gradient, which descends at every
nonstationary design, and the record sets ``descent_fallback``.

The Armijo search (``backtracking_search``) limits the step to the box and clips each trial into
it. It accepts a trial when ``F(x + t p) <= F(x) + c t (g @ p)``. A trial that meets this
inequality with an equal cost, as when ``c t (g @ p)`` is below the cost resolution, is
accepted. The stationarity test still decides success, so this cannot give a false
``CONVERGED``. A rejected search keeps the design and stops with ``NO_FEASIBLE_STEP``. An
accepted step that cannot change the stored design stops with ``NO_REPRESENTABLE_PROGRESS``.

``LeastSquaresProblem.evaluation_budget`` caps the residual callback rows, including the
finite-difference probes; analytic Jacobian calls cost no row. A row that does not fit ends the
run with ``MAX_EVALUATIONS`` at the last accepted design; a denied initial evaluation returns the
initial design, objective NaN, and ``final_residuals=None``. No accounting boundary wraps the
solver: its own evaluator counts the residual and Jacobian work and enforces the cap.
``max_iterations`` limits the attempts. The result's ``elapsed_seconds`` is the wall-clock time of
this solver loop.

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
    _residual_cost,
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
    """Configure Gauss-Newton backtracking and inherited least-squares controls.

    The default sufficient_decrease_fraction=1e-4 requires that fraction of predicted
    first-order decrease in the Armijo inequality ``F(x + t p) <= F(x) + c t (g @ p)``. A trial
    that meets it is accepted even when its cost equals ``F(x)``. ``backtracking_search`` applies
    this one rule for Gauss-Newton and limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS).
    The default step_contraction_factor=0.5 halves a rejected step.
    Both factors must lie strictly between zero and one.
    max_backtracks=30 permits 30 reductions after the first full-step attempt, so each search
    evaluates at most ``max_backtracks + 1`` trials. The first trial is the full step, or the box
    limit when that is shorter.
    LeastSquaresOptions supplies the default 100 iterations, gradient_tolerance=1e-8 relative to
    the initial gradient, step_tolerance=1e-12, and numerical Jacobian controls.
    """

    sufficient_decrease_fraction: float = 1e-4
    step_contraction_factor: float = 0.5
    max_backtracks: int = 30

    def __post_init__(self) -> None:
        """Validate inherited residual controls and the Armijo backtracking settings.

        The method requires a nonnegative backtrack count and both search factors strictly
        between zero and one.
        Contraction shortens rejected steps.
        The decrease fraction compares actual and predicted improvement.

        No explicit inputs. The initialized fields are documented on :class:`GaussNewtonOptions`.

        Returns
        -------
        None
            The method validates and initializes this GaussNewtonOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError
            If integer controls or inherited policy objects have incompatible types.
        ValueError
            If the inherited controls, backtrack count, or search factors are invalid.
        """
        _normalize_real_fields(self)
        LeastSquaresOptions.__post_init__(self)
        validate_integer(self.max_backtracks, "max_backtracks", minimum=0)
        for name in ("sufficient_decrease_fraction", "step_contraction_factor"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between zero and one.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GaussNewtonIteration(GradientIteration):
    """Record a residual linearization, its search trials, and the retained endpoint.

    residuals, jacobian, gradient, and search_direction belong to starting_point. search_direction
    is the bounded direction of the line search: the free-set Gauss-Newton direction after the
    bound projection, or the projected negative gradient when ``descent_fallback`` is True.
    trial_point and trial_objective describe the final trial, including a rejected trial; they
    equal the start when the search evaluated no trial. step_size is zero on failure and
    otherwise scales search_direction. line_search starts with the start record (step zero) and
    retains all Armijo trials, including rejections before an accepted step. jacobian_rank is the
    rank of the free Jacobian columns in the minimum-norm least-squares solve. These separate
    fields keep sparse step histories interpretable. jacobian_record is the finite-difference
    record of jacobian with ``retain_derivative_records=True`` (its ``values[0]`` equals
    jacobian), else None; it is None for an analytic Jacobian. The inherited gradient_record
    stays None, because the gradient is ``J.T @ r``.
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

    ``backtracking_search`` calls an instance as its scalar objective. Each call evaluates the
    residual vector at the trial design and returns the cost ``0.5 * r @ r``. The instance keeps
    the last design and its residuals, so the accepted endpoint reuses them when it equals that
    trial exactly and needs no new residual call.

    Parameters
    ----------
    evaluator : _LeastSquaresEvaluator
        Counted residual evaluator of the solver.
    """

    __slots__ = ("_evaluator", "_last")

    def __init__(self, evaluator: _LeastSquaresEvaluator) -> None:
        """Initialize reusable residual evidence for the latest line-search trial.

        Parameters
        ----------
        evaluator : _LeastSquaresEvaluator
            Residual evaluator that validates residual widths and owns callback-row counts.

        Returns
        -------
        None
            The constructor initializes an empty last-trial cache. It does not evaluate the
            residual callback.
        """
        self._evaluator = evaluator
        self._last: tuple[FloatArray, FloatArray] | None = None

    def __call__(self, point: FloatArray) -> float:
        """Evaluate one trial design and return its cost.

        Parameters
        ----------
        point : FloatArray
            Trial design inside the bounds, shape (n_variables,).

        Returns
        -------
        float
            Finite cost ``0.5 * r @ r`` at ``point``.
        """
        design = np.array(point, dtype=np.float64, copy=True).reshape(-1)
        residuals = self._evaluator.residual(design)
        self._last = (design, residuals)
        return _residual_cost(residuals)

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
    """Minimize half the squared residual norm with bounded Gauss-Newton steps.

    The function uses the supplied GaussNewtonOptions or its defaults and the problem's analytic
    or numerical residual Jacobian. It solves the residual linearization on the free coordinates
    directly, projects the direction onto the bounds, then backtracks for Armijo sufficient
    decrease inside the box. It returns the accepted endpoint and final residuals with exact
    callback counts and retained search records. Only a sufficiently small projected residual
    gradient reports convergence; a small nonstationary step reports ``STALLED``.

    Each pass linearizes the residuals at the current design and tests
    ``||pg||_inf <= gradient_tolerance * max(1, ||pg0||_inf)`` before its step, with ``pg`` the
    projected gradient of ``J.T @ r``. A small accepted step (``step_tolerance``) requests one
    more pass, also after the last permitted iteration, so the test runs at the new design.
    Without that request the run ends with ``MAX_ITERATIONS`` after the last permitted step and
    evaluates no further Jacobian.

    The residual Jacobian contains first derivatives.
    Linearization replaces residual change with J times the step.
    The minimum-norm solve selects the shortest equally good model step when derivative columns are
    dependent. A blocked coordinate lies at a bound with its descent pointing out of the box; the
    free coordinates are the others with positive bound width.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Explicit residual model, optional analytic Jacobian, optional ``bounds`` (outward
        infinite limits allowed), and optional ``evaluation_budget`` on the residual rows.
    options : GaussNewtonOptions | None
        Residual-gradient convergence, finite-difference, history, and backtracking controls.

    Returns
    -------
    LeastSquaresResult
        Final residual vector, half-squared cost, callback accounting, elapsed time, and
        read-only residual-linearization histories. Status ``CONVERGED`` (the only success),
        ``STALLED``, ``NO_FEASIBLE_STEP`` (rejected search), ``NO_REPRESENTABLE_PROGRESS``,
        ``MAX_ITERATIONS``, ``MAX_EVALUATIONS`` (a denied residual row; the last accepted
        design and its residuals stay, and a denied initial evaluation gives objective NaN and
        ``final_residuals=None``), ``STOPPED``, or ``NUMERICAL_ERROR``.

    Raises
    ------
    TypeError
        ``problem`` is not a LeastSquaresProblem, or ``options`` is not GaussNewtonOptions.
    ValueError
        A residual or Jacobian output violates its contract, or the cost overflows.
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
        current_value = initial_value = _residual_cost(residuals)
        iteration = 1
        # After a small accepted step, one more pass tests stationarity at the new design.
        while iteration <= options.max_iterations or stagnant:
            # Linearize the residuals at the current design: r(x + p) ≈ r + J p.
            jacobian, jacobian_record = evaluator.jacobian(
                current, residuals, retain_record=options.retain_derivative_records
            )
            with np.errstate(over="ignore", invalid="ignore"):
                gradient = jacobian.T @ residuals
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
            free_direction, _, rank, _ = np.linalg.lstsq(jacobian[:, free], -residuals, rcond=None)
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
                endpoint_value = _residual_cost(endpoint_residuals)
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
    return LeastSquaresResult(
        problem=problem.to_optimization_problem(),
        least_squares_problem=problem,
        point=current,
        final_residuals=residuals,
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
