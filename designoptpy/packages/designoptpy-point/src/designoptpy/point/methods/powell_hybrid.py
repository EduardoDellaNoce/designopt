# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Powell's hybrid method for square systems of smooth nonlinear equations.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The dogleg path minimizes a linear model of the residual in two stages.
First it follows steepest descent for the squared residual norm to the
minimum along that ray. Then it turns toward the Newton step, or a least-squares
step for a singular Jacobian. The path stops at the trust radius. Each coordinate
is scaled by its largest observed Jacobian column norm. This gives sensitive
variables shorter steps. A zero column initially uses unit scale.

The solver fixes variables where a bound blocks descent and clips the trial
to the box. It compares actual and predicted decreases in the squared Euclidean
norm for the displacement after clipping. Poor agreement shrinks the radius.
Even a rejected trial gives a change in residuals along the displacement.
Broyden's rank-one update matches this change and preserves the model in
perpendicular directions in scaled coordinates. Repeated slow progress
triggers a fresh Jacobian, as in the MINPACK hybrid methods (Moré, Garbow
and Hillstrom, 1980).

The infinity norm tests the root independently of the model. A small gradient
can occur near a singular root while the residual is still large. The solver
checks stationarity only on a fresh Jacobian and can continue taking productive
steps with an updated model. Clipping and dependent equations can cause a stall.
A system without a root need not have a stationary point.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.equations import EquationProblem
>>> system = EquationProblem(lambda points: points**2 - 2, np.array([1.0]))
>>> result = powell_hybrid(system)
>>> result.success and np.allclose(result.point, np.sqrt(2))
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.validation import validate_integer
from designoptpy.point.equations import (
    EquationOptions,
    EquationProblem,
    EquationResult,
    _EquationEvaluator,
    _residual_norm,
)
from designoptpy.point.methods._gradient import _budget_message, _projected_gradient
from designoptpy.point.methods._least_squares_trust_region import (
    _next_radius,
    _small_step,
    _validate_radius,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    IterationRecord,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class PowellHybridOptions(EquationOptions):
    """Control the scaled trust region and Jacobian refreshes in :func:`powell_hybrid`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    :class:`~designoptpy.point.EquationOptions` documents the inherited controls.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Initial Euclidean radius in scaled coordinates, finite and positive.
    maximum_radius : float, default=1e8
        Largest radius, finite and at least ``initial_radius``.
    acceptance_threshold : float, default=1e-4
        Accept a trial if it is a root or the actual to predicted reduction ratio
        exceeds this threshold in (0, 0.25). When the residuals are identical
        and the predicted decrease is within roundoff, a smaller checked
        projected gradient norm also permits acceptance.
    restart_after : int, default=2
        Refresh after this many consecutive slow trials, at least one.
        A slow trial reduces the squared residual norm by less than 0.1% or
        gives a reduction ratio below 0.25. Tradeoff: a longer interval saves
        Jacobian evaluations but can prolong poor steps.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    initial_radius: float = 1.0
    maximum_radius: float = 1e8
    acceptance_threshold: float = 1e-4
    restart_after: int = 2

    def __post_init__(self) -> None:
        """Validate the shared controls and the hybrid method settings."""
        EquationOptions.__post_init__(self)
        _validate_radius(self.initial_radius, self.maximum_radius, self.acceptance_threshold)
        validate_integer(self.restart_after, "restart_after", minimum=1)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PowellHybridIteration(IterationRecord):
    """One dogleg trial and the design retained after the acceptance test.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The inherited objective value is the residual infinity norm at the retained design.

    Attributes
    ----------
    starting_point : FloatArray
        Design before the trial, shape (n,).
    residuals : FloatArray
        Residuals at the starting point, shape (n,).
    jacobian : FloatArray | None
        Model matrix at the starting point, shape (n, n). None when omitted.
    jacobian_refreshed : bool
        True for a newly evaluated Jacobian. False for a Broyden update.
    scale : FloatArray
        Positive diagonal factors that multiply the displacement, shape (n,).
    trust_radius, next_trust_radius : float
        Scaled Euclidean radius before and after the trial.
    trial_point, trial_residuals : FloatArray
        Trial design and observed residuals, both of shape (n,).
    agreement_ratio : float | None
        Actual reduction divided by predicted reduction. None if the model
        predicts no decrease.
    trial_gradient_norm : float | None
        Checked projected gradient norm at a trial that tied within roundoff.
        None when no tie check was needed.
    step_accepted : bool
        True if the trial became the retained design.
    """

    starting_point: FloatArray
    residuals: FloatArray
    jacobian: FloatArray | None
    jacobian_refreshed: bool
    scale: FloatArray
    trust_radius: float
    next_trust_radius: float
    trial_point: FloatArray
    trial_residuals: FloatArray
    agreement_ratio: float | None
    trial_gradient_norm: float | None
    step_accepted: bool


def _dogleg(model: FloatArray, residuals: FloatArray, radius: float) -> FloatArray:
    """Trace the dogleg in scaled free coordinates without forming normal equations."""
    newton, _, _, _ = np.linalg.lstsq(model, -residuals, rcond=None)
    if not np.all(np.isfinite(newton)):
        raise FloatingPointError
    if np.hypot.reduce(newton) <= radius:
        return newton

    # Along the unit descent direction d, the model minimum has length ||g|| / ||J d||².
    gradient = model.T @ residuals
    slope = np.hypot.reduce(gradient)
    direction: FloatArray = -gradient / slope
    speed = np.hypot.reduce(model @ direction)
    length = (slope / speed) / speed
    if length >= radius:
        return radius * direction

    # Intersect the second leg with the unit sphere. Rationalize the positive
    # quadratic root to retain precision when the turn is close to the sphere.
    turn: FloatArray = length * direction
    leg: FloatArray = newton - turn
    leg /= np.hypot.reduce(leg)
    projection = max(0.0, float((turn / radius) @ leg))
    gap = ((radius - length) / radius) * (1.0 + length / radius)
    fraction = float(gap / (np.sqrt(projection**2 + gap) + projection))
    return turn + (radius * fraction) * leg


def powell_hybrid(
    problem: EquationProblem, *, options: PowellHybridOptions | None = None
) -> EquationResult:
    """Find a root with scaled dogleg steps and Broyden updates.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : EquationProblem
        Maps design rows of shape (m, n) to residuals of the same shape.
        An optional Jacobian maps a vector of length n to an (n, n) matrix.
        The initial design and all trials must lie inside the optional bounds.
    options : PowellHybridOptions | None
        Solver controls. None uses the defaults.

    Returns
    -------
    EquationResult
        Last accepted design, residual evidence, status, counts, elapsed time
        and :class:`PowellHybridIteration` history. Each attempted dogleg solve
        counts as one subproblem, including a trial denied by the budget.

    Raises
    ------
    TypeError
        The problem or options have the wrong type.
    ValueError
        A callback returns an invalid shape or a nonfinite value.
    """
    if not isinstance(problem, EquationProblem):
        raise TypeError("powell_hybrid requires EquationProblem.")
    options = PowellHybridOptions() if options is None else options
    if not isinstance(options, PowellHybridOptions):
        raise TypeError("options must be PowellHybridOptions.")
    started = perf_counter()
    evaluator = _EquationEvaluator(problem, options)
    bounds = evaluator.bounds
    point = problem.initial_design
    residuals: FloatArray | None = None
    initial_value = float("nan")
    history: list[PowellHybridIteration] = []
    completed = subproblems = slow = 0
    radius = options.initial_radius
    scale = np.zeros_like(point)
    refresh = True
    checked_trial: tuple[FloatArray, float] | None = None
    stagnant = False
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."

    try:
        residuals = evaluator.residual(point)
        initial_value = value = _residual_norm(residuals)
        while True:
            if value <= options.residual_tolerance:
                status = OptimizationStatus.CONVERGED
                message = "Every residual is within tolerance."
                break
            if completed >= options.max_iterations and not stagnant and checked_trial is None:
                break

            if refresh:
                if checked_trial is None:
                    jacobian, norm = evaluator.jacobian(point, residuals)
                else:
                    jacobian, norm = checked_trial
                    checked_trial = None
                if norm is None:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The projected residual gradient is unavailable."
                    break
                if norm <= options.gradient_tolerance:
                    status = OptimizationStatus.RESIDUAL_STATIONARY
                    message = "The projected residual gradient is small at a non-root."
                    break
                if completed >= options.max_iterations:
                    break
                if stagnant:
                    status = OptimizationStatus.STALLED
                    message = "The small step left a nonstationary design."
                    break
                with np.errstate(over="ignore"):
                    scale = np.maximum(scale, np.hypot.reduce(jacobian, axis=0))
                if not np.all(np.isfinite(scale)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "A Jacobian column norm overflowed."
                    break
                scale[scale == 0.0] = 1.0
                slow = 0

            # A flat Broyden model requests a fresh check before any dogleg solve.
            with np.errstate(over="ignore", invalid="ignore"):
                gradient = jacobian.T @ residuals
            projected, blocked = _projected_gradient(gradient, point, bounds)
            if not np.all(np.isfinite(gradient)) or not np.any(projected):
                if not refresh:
                    refresh = True
                    continue
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The model gradient cannot resolve the checked descent direction."
                break

            free = ~blocked & (bounds.lower < bounds.upper)
            subproblems += 1
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    step = _dogleg(jacobian[:, free] / scale[free], residuals, radius)
                    trial = point.copy()
                    trial[free] += step / scale[free]
                    trial = np.clip(trial, bounds.lower, bounds.upper)
                    displacement = trial - point
                    scaled = scale * displacement
                    length = float(np.hypot.reduce(scaled))
                    change = jacobian @ displacement
            except (FloatingPointError, np.linalg.LinAlgError):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The scaled dogleg solve failed."
                break
            if length == 0.0:
                if not refresh:
                    refresh = True
                    continue
                status = OptimizationStatus.STALLED
                message = "The dogleg step cannot change the nonstationary design."
                break

            observed = evaluator.residual(trial)
            trial_value = _residual_norm(observed)
            # Scale both decreases together. The difference of squares retains
            # small changes and avoids squaring large residuals.
            unit = max(value, trial_value, _residual_norm(change))
            base = residuals / unit
            target = observed / unit
            delta = change / unit
            predicted = -float(delta @ (2.0 * base + delta))
            actual = float((base - target) @ (base + target))
            ratio = actual / predicted if predicted > 0.0 else None
            if ratio is not None and not np.isfinite(ratio):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The reduction ratio overflowed."
                break
            agreement = 0.0 if ratio is None else ratio
            accepted = (
                trial_value <= options.residual_tolerance
                or agreement > options.acceptance_threshold
            )
            next_radius = _next_radius(radius, options.maximum_radius, length, agreement)
            # When the residuals round to the same vector, a decrease smaller
            # than rounding error can still move closer to stationarity.
            tied = bool(
                0.0 < predicted <= 4 * np.finfo(float).eps * (base @ base)
                and np.array_equal(observed, residuals)
            )
            trial_norm = None
            if tied and refresh and norm is not None:
                trial_jacobian, trial_norm = evaluator.jacobian(trial, observed)
                if trial_norm is None:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The trial residual gradient is unavailable."
                    break
                if trial_norm < norm:
                    accepted = True
                    checked_trial = trial_jacobian, trial_norm
                    next_radius = radius
            completed += 1
            history.append(
                PowellHybridIteration(
                    iteration=completed,
                    point=trial if accepted else point,
                    objective_value=trial_value if accepted else value,
                    starting_point=point,
                    residuals=residuals,
                    jacobian=jacobian if options.retain_derivatives else None,
                    jacobian_refreshed=refresh,
                    scale=scale,
                    trust_radius=radius,
                    next_trust_radius=next_radius,
                    trial_point=trial,
                    trial_residuals=observed,
                    agreement_ratio=ratio,
                    trial_gradient_norm=trial_norm,
                    step_accepted=accepted,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            before = residuals
            stagnant = (
                _small_step(displacement, point, options.step_tolerance) or next_radius == 0.0
            )
            if accepted:
                point, residuals, value = trial, observed, trial_value
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break

            radius = next_radius
            slow = slow + 1 if agreement < 0.25 or actual < 0.001 * (base @ base) else 0
            refresh = tied or stagnant or slow >= options.restart_after
            if (
                refresh
                or completed >= options.max_iterations
                or value <= options.residual_tolerance
            ):
                continue

            # In scaled coordinates the secant correction is (dF - J p) (D p)ᵀ / ||D p||².
            # Multiply on the right by D to recover the unscaled Jacobian.
            with np.errstate(over="ignore", invalid="ignore"):
                correction = (observed - before - change) / length
                jacobian = jacobian + np.outer(correction, (scaled / length) * scale)
            refresh = not np.all(np.isfinite(jacobian))
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return evaluator.result(
        point=point,
        residuals=residuals,
        initial_value=initial_value,
        status=status,
        message=message,
        n_iterations=completed,
        subproblems=subproblems,
        history=history,
        started=started,
    )
