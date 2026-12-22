# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Rectangular trust-region dogleg steps for nonlinear least squares.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Dogbox limits each coordinate change by the trust radius. Intersecting that box
with the design bounds gives another box. At each design the solver fixes the
coordinates where a bound blocks descent, and those with equal bounds.
The remaining coordinates are free. They can change from one design to the next.

For differentiable residuals the local model minimizes ``||r + J p||²``, where
r and J include the loss weights of :mod:`designoptpy.point.least_squares`.
The Gauss-Newton step minimizes this model on the free columns of J.
When that step leaves the box, the first leg follows the negative gradient
to the model minimum along that ray, the Cauchy point, or to the first face.
The second leg moves from there toward the Gauss-Newton step until it meets
a face. It can improve even a truncated first leg, since the convex model
decreases toward its minimizer. This is the rectangular path of Voglis and
Lagaris (2004, section 3), with a least-squares model.

Agreement between the model reduction and the true cost reduction controls
acceptance and the next radius. A rejection reuses the same linearization.
A small projected cost gradient establishes first-order stationarity only.
Dependent columns can slow progress even with a minimum-norm Gauss-Newton step.
Repeated short steps near a corner can also stall before stationarity.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, LeastSquaresProblem
>>> problem = LeastSquaresProblem(
...     lambda points: points - np.array([3.0, -0.5]),
...     np.zeros(2),
...     bounds=Bounds(np.array([0., -1.]), np.ones(2)),
... )
>>> result = dogbox(problem)
>>> result.success and np.allclose(result.point, [1.0, -0.5])
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    _LeastSquaresEvaluator,
)
from designoptpy.point.methods._gradient import _budget_message, _projected_gradient
from designoptpy.point.methods._least_squares_trust_region import (
    _least_squares_result,
    _next_radius,
    _small_step,
    _validate_radius,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    GradientIteration,
    OptimizationStatus,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class DogboxOptions(LeastSquaresOptions):
    """Control the box size and step acceptance in :func:`dogbox`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    :class:`~designoptpy.point.LeastSquaresOptions` documents the inherited controls.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Initial limit on each coordinate change, positive and finite.
    maximum_radius : float, default=100.0
        Largest radius, finite and at least ``initial_radius``.
    acceptance_threshold : float, default=0.1
        Accept a trial when the actual to predicted reduction ratio exceeds
        this value in (0, 0.25). Below 0.25 the radius shrinks to a quarter
        of the step's infinity norm. Above 0.75 the radius doubles up to
        ``maximum_radius`` if the step used at least 95% of the radius.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    initial_radius: float = 1.0
    maximum_radius: float = 100.0
    acceptance_threshold: float = 0.1

    def __post_init__(self) -> None:
        """Validate both the least-squares options and the radius controls."""
        LeastSquaresOptions.__post_init__(self)
        _validate_radius(self.initial_radius, self.maximum_radius, self.acceptance_threshold)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DogboxIteration(GradientIteration):
    """One dogleg trial and the design retained after the agreement test.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The gradient and residual model belong to ``starting_point``.
    The search direction is the evaluated displacement. The step size is one
    on acceptance and zero on rejection.

    Attributes
    ----------
    residuals : FloatArray
        Raw residual vector, shape (n_residuals,).
    jacobian : FloatArray
        Raw Jacobian, shape (n_residuals, n_variables). With
        ``retain_derivatives=False`` the Jacobian, gradient and direction are empty.
    free_variables : BoolArray
        Mask of the columns used by the dogleg model, shape (n_variables,).
    jacobian_rank : int
        Numerical rank of the free weighted Jacobian columns.
    gradient_norm : float
        Infinity norm of the projected cost gradient at the start of the trial.
    trial_point, trial_objective : FloatArray, float
        Evaluated design of shape (n_variables,) and its cost, including rejected trials.
    trust_radius, next_trust_radius : float
        Radius of this trial and its value after the agreement test.
    predicted_reduction, actual_reduction : float
        Decreases in the weighted model and the selected cost at the trial.
    agreement_ratio : float
        Actual reduction divided by predicted reduction, or negative infinity
        when the model predicts no decrease.
    step_accepted : bool
        True if the trial became the retained design.
    jacobian_record : DerivativeResult | None
        Optional finite-difference record. None for analytic or reused Jacobians.
    """

    residuals: FloatArray
    jacobian: FloatArray
    free_variables: BoolArray
    jacobian_rank: int
    gradient_norm: float
    trial_point: FloatArray
    trial_objective: float
    trust_radius: float
    next_trust_radius: float
    predicted_reduction: float
    actual_reduction: float
    agreement_ratio: float
    step_accepted: bool
    jacobian_record: DerivativeResult | None = None


def _follow_ray(
    start: FloatArray,
    direction: FloatArray,
    limit: float,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Stop at the first face reached by a dogleg segment, including ties."""
    face = np.where(direction < 0.0, lower, upper)
    # A distant face can be unreachable in float64. It cannot limit this leg.
    with np.errstate(over="ignore"):
        distance = np.divide(
            face - start, direction, out=np.full_like(start, np.inf), where=direction != 0.0
        )
    length = min(limit, float(np.min(distance)))
    step = np.clip(start + length * direction, lower, upper)
    return np.where(distance == length, face, step)


def _dogleg(
    jacobian: FloatArray,
    gradient: FloatArray,
    newton: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Trace the dogleg inside the intersection box in free step coordinates."""
    # Rank truncation can discard the only descent direction.
    descent = gradient @ newton < 0.0
    if descent and np.all((newton >= lower) & (newton <= upper)):
        return newton

    # Along d the model minimum is at -(g @ d) / ||J d||².
    # Normalize before multiplying so that large gradients need no squaring.
    direction = -gradient / np.max(np.abs(gradient))
    slope = -float(gradient @ direction)
    speed = float(np.hypot.reduce(jacobian @ direction))
    length = (slope / speed) / speed if speed > 0.0 else np.inf
    cauchy = _follow_ray(np.zeros_like(gradient), direction, length, lower, upper)
    if not descent:
        return cauchy

    # A truncated first leg can still leave room to turn toward the minimizer.
    return _follow_ray(cauchy, newton - cauchy, 1.0, lower, upper)


def dogbox(
    problem: LeastSquaresProblem, *, options: DogboxOptions | None = None
) -> LeastSquaresResult:
    """Minimize a residual cost with rectangular trust-region dogleg steps.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The stationarity and step tests follow :class:`~designoptpy.point.LeastSquaresOptions`.
    A trial that rounds back to its nonstationary start gives STALLED.

    Parameters
    ----------
    problem : LeastSquaresProblem
        One initial design and a callback from design rows to residual rows.
        An optional Jacobian maps one design vector to a matrix with one row per residual.
        Bounds and a residual row budget are optional.
    options : DogboxOptions | None
        Solver controls. None uses the defaults.

    Returns
    -------
    LeastSquaresResult
        Retained design, residuals, cost, status, counts, elapsed time and
        :class:`DogboxIteration` history. Each dogleg solve counts as one subproblem,
        even if the budget denies its trial evaluation.

    Raises
    ------
    TypeError
        The problem or options have the wrong type.
    ValueError
        A callback violates its contract, the residual cost overflows or a loss
        weight underflows to zero.
    """
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("dogbox requires LeastSquaresProblem.")
    options = DogboxOptions() if options is None else options
    if not isinstance(options, DogboxOptions):
        raise TypeError("options must be DogboxOptions.")
    started = perf_counter()
    evaluator = _LeastSquaresEvaluator(problem, options)
    bounds = problem.design_bounds
    current = problem.initial_design.copy()
    residuals: FloatArray | None = None
    current_value = initial_value = float("nan")
    history: list[DogboxIteration] = []
    radius = options.initial_radius
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    completed = subproblems = 0
    final_norm: float | None = None
    stagnant = False
    newton: FloatArray | None = None
    try:
        residuals = evaluator.residual(current)
        current_value = initial_value = evaluator.cost(residuals)
        while completed < options.max_iterations or stagnant:
            # Reuse the model and its minimizer until a trial changes the design.
            jacobian_record = None
            if final_norm is None:
                jacobian, jacobian_record = evaluator.jacobian(
                    current, residuals, retain_record=options.retain_derivative_records
                )
                model_residuals, model_jacobian = evaluator.weighted_model(residuals, jacobian)
                with np.errstate(over="ignore", invalid="ignore"):
                    gradient = model_jacobian.T @ model_residuals
                if not np.all(np.isfinite(gradient)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The residual gradient is not finite."
                    break
                projected, blocked = _projected_gradient(gradient, current, bounds)
                final_norm = float(np.max(np.abs(projected)))
                if completed == 0:
                    tolerance = options.gradient_tolerance * max(1.0, final_norm)
                if not np.isfinite(tolerance):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The projected gradient threshold overflowed."
                    break
                if final_norm <= tolerance:
                    status = OptimizationStatus.CONVERGED
                    message = "Projected residual gradient is within tolerance."
                    break
                if stagnant or radius == 0.0:
                    status = OptimizationStatus.STALLED
                    message = "The small step left a nonstationary design."
                    break

                free = ~blocked & (bounds.lower < bounds.upper)
                free_jacobian = model_jacobian[:, free]
                with np.errstate(over="ignore"):
                    lower = bounds.lower[free] - current[free]
                    upper = bounds.upper[free] - current[free]

            # Intersect the trust box with the available displacements.
            subproblems += 1
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    if newton is None:
                        newton, _, rank, _ = np.linalg.lstsq(
                            free_jacobian, -model_residuals, rcond=None
                        )
                        if not np.all(np.isfinite(newton)):
                            status = OptimizationStatus.NUMERICAL_ERROR
                            message = "The Gauss-Newton step is not finite."
                            break
                    step = _dogleg(
                        free_jacobian,
                        gradient[free],
                        newton,
                        np.maximum(lower, -radius),
                        np.minimum(upper, radius),
                    )
                    trial = current.copy()
                    trial[free] += step
                    # Place reached bounds exactly even when adding the step loses digits.
                    trial[free] = np.where(step == lower, bounds.lower[free], trial[free])
                    trial[free] = np.where(step == upper, bounds.upper[free], trial[free])
                    trial = np.clip(trial, bounds.lower, bounds.upper)
                    displacement = trial - current
                    change = free_jacobian @ displacement[free]
                    predicted = -float(gradient @ displacement) - 0.5 * float(change @ change)
            except (FloatingPointError, np.linalg.LinAlgError):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The dogleg model solve failed."
                break
            if not np.isfinite(predicted):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The predicted reduction is not finite."
                break
            step_norm = float(np.max(np.abs(displacement)))
            if step_norm == 0.0:
                status = OptimizationStatus.STALLED
                message = "The dogleg step cannot change the nonstationary design."
                break

            trial_residuals = evaluator.residual(trial)
            trial_value = evaluator.cost(trial_residuals)
            actual = current_value - trial_value
            agreement = actual / predicted if predicted > 0.0 else -np.inf
            if predicted > 0.0 and not np.isfinite(agreement):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The reduction ratio overflowed."
                break
            accepted = agreement > options.acceptance_threshold
            next_radius = _next_radius(radius, options.maximum_radius, step_norm, agreement)
            completed += 1
            history.append(
                DogboxIteration(
                    iteration=completed,
                    point=trial if accepted else current,
                    objective_value=trial_value if accepted else current_value,
                    starting_point=current,
                    residuals=residuals,
                    jacobian=jacobian if options.retain_derivatives else np.empty((0, 0)),
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    search_direction=displacement if options.retain_derivatives else np.empty(0),
                    step_size=1.0 if accepted else 0.0,
                    free_variables=free,
                    jacobian_rank=int(rank),
                    gradient_norm=final_norm,
                    trial_point=trial,
                    trial_objective=trial_value,
                    trust_radius=radius,
                    next_trust_radius=next_radius,
                    predicted_reduction=predicted,
                    actual_reduction=actual,
                    agreement_ratio=agreement,
                    step_accepted=accepted,
                    jacobian_record=jacobian_record,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            stagnant = _small_step(displacement, current, options.step_tolerance)
            radius = next_radius
            if accepted:
                current, residuals, current_value = trial, trial_residuals, trial_value
                final_norm = None
                newton = None
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if not accepted and (stagnant or radius == 0.0):
                status = OptimizationStatus.STALLED
                message = "The trust box stagnated at a nonstationary design."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return _least_squares_result(
        evaluator,
        point=current,
        residuals=residuals,
        objective_value=current_value,
        initial_point=problem.initial_design,
        initial_objective_value=initial_value,
        status=status,
        message=message,
        n_iterations=completed,
        subproblems=subproblems,
        history=history,
        started=started,
        gradient_norm=final_norm,
    )
