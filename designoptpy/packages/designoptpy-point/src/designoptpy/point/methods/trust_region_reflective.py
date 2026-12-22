# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Trust-region reflective minimization of a bounded residual cost.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Let g be the cost gradient at an interior design x. Remove the fixed variables.
For each remaining variable, take the distance to the bound in the descent direction.
Use unit distance if that bound is infinite. Let D be the diagonal of these distances.
The first-order conditions for a box are ``D g = 0``. At a bound, the distance
vanishes only for a blocked descent direction. A small infinity norm of D g
is evidence of approximate stationarity. It does not prove a minimum.
A narrow interval can give a small product even with a large derivative.

The Coleman-Li method uses a step ``p = S z``, where ``S = sqrt(D)``.
A ball in z therefore limits motion toward nearby bounds. Differentiating D g
adds diagonal curvature C to the scaled Gauss-Newton model. Each entry is
the absolute gradient component for a finite descent bound and zero otherwise.
For the weighted residual r and Jacobian J of :mod:`designoptpy.point.least_squares`,
the subproblem minimizes ``(||r + J S z||² + z.T C z) / 2`` on the ball.
The solver needs differentiable residuals. A poor linearization can require many
small steps, especially at a solution with large residuals.

The full solve uses a singular value decomposition of the augmented matrix
``[J S; sqrt(C)]``. A positive diagonal shift shortens an oversized step
to the trust radius. The subspace alternative restricts the same solve to
the scaled gradient and an approximate Newton step.
When the step hits a bound, the method compares three model decreases.
It can stop just before the bound, continue after reversing the components
that hit the bound, or minimize along the scaled negative gradient.
The agreement test subtracts the same bound penalty from the observed
cost decrease that the model includes in its prediction.

References
----------
Coleman and Li (1996), *An Interior Trust Region Approach for Nonlinear
Minimization Subject to Bounds*. Branch, Coleman and Li (1999), *A Subspace,
Interior, and Conjugate Gradient Method for Large-Scale Bound-Constrained
Minimization Problems*, sections 2 and 4.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, LeastSquaresProblem
>>> box = Bounds(np.array([0.]), np.array([1.]))
>>> problem = LeastSquaresProblem(lambda x: x - 2., np.array([0.]), bounds=box)
>>> fit = trust_region_reflective(problem)
>>> fit.success and bool(0.999999 < fit.point[0] < 1.)
True
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.point.least_squares import (
    LeastSquaresOptions,
    LeastSquaresProblem,
    LeastSquaresResult,
    _LeastSquaresEvaluator,
)
from designoptpy.point.methods._gradient import _budget_message
from designoptpy.point.methods._least_squares_trust_region import (
    _least_squares_result,
    _next_radius,
    _small_step,
    _validate_radius,
)
from designoptpy.point.problem import Bounds
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    GradientIteration,
    OptimizationStatus,
    _retain_history,
)

type _StepKind = Literal["direct", "shortened", "reflected", "cauchy"]


@dataclass(frozen=True, slots=True, eq=False)
class TrustRegionReflectiveOptions(LeastSquaresOptions):
    """Controls for :func:`trust_region_reflective`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    :class:`~designoptpy.point.LeastSquaresOptions` defines the loss, Jacobian,
    stopping and history controls. Here the gradient test uses D g from the module docstring.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Positive finite initial Euclidean radius in scaled coordinates.
    maximum_radius : float, default=100.0
        Finite upper limit on the radius, at least ``initial_radius``.
    acceptance_threshold : float, default=0.1
        Minimum agreement ratio, exclusive, strictly between zero and 0.25.
    subproblem : {"exact", "two-dimensional"}, default="exact"
        "exact" uses all free variables. "two-dimensional" uses the gradient and a
        conjugate gradient approximation to the Newton step in scaled coordinates.
        Tradeoff: the smaller decomposition saves memory for many variables but can
        require more trials and give a worse fit within the budget.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type, value or combination.
    """

    initial_radius: float = 1.0
    maximum_radius: float = 100.0
    acceptance_threshold: float = 0.1
    subproblem: Literal["exact", "two-dimensional"] = "exact"

    def __post_init__(self) -> None:
        """Check the inherited options, the trust region and the subproblem choice."""
        LeastSquaresOptions.__post_init__(self)
        _validate_radius(self.initial_radius, self.maximum_radius, self.acceptance_threshold)
        object.__setattr__(
            self,
            "subproblem",
            parse_choice(self.subproblem, ("exact", "two-dimensional"), name="subproblem"),
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrustRegionReflectiveIteration(GradientIteration):
    """One reflective trial and the evidence for its acceptance.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The gradient holds zero on fixed variables. The search direction is the evaluated step.
    Its multiplier is one on acceptance and zero on rejection.

    Attributes
    ----------
    residuals : FloatArray
        Raw residuals at the starting point, shape (n_residuals,).
    jacobian : FloatArray
        Raw Jacobian there, shape (n_residuals, n_variables). Empty without derivative retention.
    gradient_norm : float
        Infinity norm of D g at the starting point.
    trial_point, trial_objective : FloatArray, float
        Trial design of shape (n_variables,) and its true cost.
    trust_radius, next_trust_radius : float
        Scaled radii before and after the agreement test.
    step_kind : {"direct", "shortened", "reflected", "cauchy"}
        Subproblem step, shortened step, reflection, or scaled negative gradient step.
    predicted_reduction : float
        Weighted model decrease including the bound penalty.
    actual_reduction : float
        True cost decrease before subtracting the bound penalty.
    bound_penalty : float
        Extra model cost ``z.T C z / 2`` from the changing distances to bounds.
    agreement_ratio : float
        Actual reduction less the penalty, divided by the predicted reduction.
        A nonpositive prediction gives negative infinity.
    step_accepted : bool
        True if the trial became the next design.
    jacobian_record : DerivativeResult | None
        Retained numerical differentiation record. None for an analytic or reused Jacobian,
        or without derivative record retention.
    """

    residuals: FloatArray
    jacobian: FloatArray
    gradient_norm: float
    trial_point: FloatArray
    trial_objective: float
    trust_radius: float
    next_trust_radius: float
    step_kind: _StepKind
    predicted_reduction: float
    actual_reduction: float
    bound_penalty: float
    agreement_ratio: float
    step_accepted: bool
    jacobian_record: DerivativeResult | None = None


def _interior(bounds: Bounds) -> Bounds | None:
    """Return the closed box of representable interior points, preserving fixed variables."""
    with np.errstate(over="ignore", under="ignore"):
        lower = np.nextafter(bounds.lower, bounds.upper)
        upper = np.nextafter(bounds.upper, bounds.lower)
    if np.any(lower > upper):
        return None
    lower[np.isneginf(bounds.lower)] = -np.inf
    upper[np.isposinf(bounds.upper)] = np.inf
    return Bounds(lower, upper)


def _svd_step(singular: FloatArray, rhs: FloatArray, radius: float) -> FloatArray:
    """Minimize the augmented residual norm over a ball in the singular vector basis."""
    # A small singular value can carry the entire gradient. The radius limits its step.
    keep = singular > 0.0
    coordinates = np.zeros_like(singular)
    with np.errstate(over="ignore"):
        coordinates[keep] = rhs[keep] / singular[keep]
        free_length = np.hypot.reduce(coordinates)
    if free_length <= radius:
        return coordinates

    force = singular * rhs
    if not np.isfinite(free_length):
        # Even a finite step may need a multiplier below the smallest positive float.
        # Bisect its square root on a logarithmic scale across the full exponent range.
        low = np.finfo(float).smallest_subnormal
        high = np.sqrt(np.hypot.reduce(force)) / np.sqrt(radius)
        for _ in range(80):
            root = np.sqrt(low) * np.sqrt(high)
            diagonal = np.hypot(singular, root)
            with np.errstate(over="ignore"):
                coordinates = np.asarray(((singular / diagonal) * rhs) / diagonal)
                length = np.hypot.reduce(coordinates)
            if abs(length - radius) <= 16 * np.finfo(float).eps * radius:
                return coordinates
            if length > radius:
                low = root
            else:
                high = root
        raise FloatingPointError

    # The shifted length decreases with the multiplier. Its reciprocal is concave,
    # so Newton steps from below approach the root without crossing it in exact arithmetic.
    upper = np.hypot.reduce(force) / radius
    lower = 0.0
    shift = 0.0
    for _ in range(100):
        diagonal = np.hypot(singular, np.sqrt(shift))
        if shift > 0.0:
            coordinates = (force / diagonal) / diagonal
        length = np.hypot.reduce(coordinates)
        if abs(length - radius) <= 16 * np.finfo(float).eps * radius:
            return coordinates
        if length > radius:
            lower = shift
        else:
            upper = shift
        active = diagonal > 0.0
        slope = np.hypot.reduce((coordinates[active] / length) / diagonal[active])
        shift += ((length - radius) / radius / slope) / slope
        if not lower < shift < upper:
            shift = lower + (upper - lower) / 2
    raise FloatingPointError


def _subspace(jacobian: FloatArray, curvature: FloatArray, gradient: FloatArray) -> FloatArray:
    """Span the scaled gradient and an approximate Newton step without forming J.T J."""
    step = np.zeros_like(gradient)
    residual = -gradient
    direction = residual
    squared = initial = residual @ residual
    for _ in range(min(gradient.size, 20)):
        product = jacobian.T @ (jacobian @ direction) + curvature * direction
        denominator = direction @ product
        if denominator <= 0.0:
            break
        alpha = squared / denominator
        step += alpha * direction
        residual = residual - alpha * product
        updated = residual @ residual
        if updated <= 1e-12 * initial:
            break
        direction = residual + (updated / squared) * direction
        squared = updated
    basis, triangular = np.linalg.qr(np.column_stack((gradient, step)))
    if gradient.size == 1 or abs(triangular[1, 1]) <= np.finfo(float).eps * np.hypot.reduce(step):
        return basis[:, :1]
    return basis


def _bound_fractions(point: FloatArray, step: FloatArray, bounds: Bounds) -> FloatArray:
    """Give the first face along each component of a ray. Infinity means no face."""
    distance = np.where(step > 0.0, bounds.upper, bounds.lower) - point
    with np.errstate(over="ignore"):
        return np.divide(distance, step, where=step != 0.0, out=np.full_like(step, np.inf))


def _choose_step(
    point: FloatArray,
    bounds: Bounds,
    scale: FloatArray,
    jacobian: FloatArray,
    curvature: FloatArray,
    gradient: FloatArray,
    step: FloatArray,
    radius: float,
) -> tuple[FloatArray, _StepKind]:
    """Compare feasible rays of the scaled quadratic model after the first bound hit."""
    fractions = _bound_fractions(point, scale * step, bounds)
    hit = float(np.min(fractions))
    if hit > 1.0:
        return step, "direct"

    def product(vector: FloatArray) -> FloatArray:
        return np.asarray(jacobian.T @ (jacobian @ vector) + curvature * vector)

    def minimize_ray(base: FloatArray, direction: FloatArray, limit: float) -> FloatArray:
        """Minimize a convex quadratic on the part of the ray inside both constraints."""
        linear = (gradient + product(base)) @ direction
        quadratic = direction @ product(direction)
        if linear >= 0.0:
            return base
        length = min(limit, float(-linear / quadratic)) if quadratic > 0.0 else limit
        return np.asarray(base + length * direction)

    def change(vector: FloatArray) -> float:
        return float((gradient + 0.5 * product(vector)) @ vector)

    # Back off the face to leave room for rounding and the next linearization.
    fraction = 0.995
    kind: _StepKind = "shortened"
    best = fraction * hit * step
    boundary = hit * step
    reflected = step / np.hypot.reduce(step)
    reflected[fractions == hit] *= -1.0
    # Solve ||boundary + t reflected|| = radius for the positive exit distance.
    projection = (boundary / radius) @ reflected
    slack = max(0.0, 1.0 - (boundary / radius) @ (boundary / radius))
    sphere = radius * (np.sqrt(projection**2 + slack) - projection)
    crossing = np.clip(point + scale * boundary, bounds.lower, bounds.upper)
    face = np.min(_bound_fractions(crossing, scale * reflected, bounds))
    candidate = minimize_ray(boundary, reflected, min(sphere, fraction * face))
    if not np.array_equal(candidate, boundary) and change(candidate) < change(best):
        best, kind = candidate, "reflected"

    descent = -gradient / np.hypot.reduce(gradient)
    face = np.min(_bound_fractions(point, scale * descent, bounds))
    cauchy = minimize_ray(np.zeros_like(step), descent, min(radius, fraction * face))
    if change(cauchy) < change(best):
        return cauchy, "cauchy"
    return best, kind


def trust_region_reflective(
    problem: LeastSquaresProblem, *, options: TrustRegionReflectiveOptions | None = None
) -> LeastSquaresResult:
    """Minimize a residual cost with strictly interior reflective steps.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    A start on a free bound moves inside before evaluation. The result reports that
    adjusted start. A free interval without an interior float gives NUMERICAL_ERROR.
    A single interior float requires an analytic Jacobian.

    Parameters
    ----------
    problem : LeastSquaresProblem
        Residuals map design rows to residual rows. The optional Jacobian maps one
        design vector to a matrix with one row per residual and one column per variable.
        Bounds can be infinite outward. The row budget includes numerical probes.
    options : TrustRegionReflectiveOptions | None
        Solver controls. None uses the defaults.

    Returns
    -------
    LeastSquaresResult
        Accepted design, cost, residuals, scaled stationarity norm when known, work
        counts and retained :class:`TrustRegionReflectiveIteration` records.

    Raises
    ------
    TypeError
        The problem or options have the wrong type.
    ValueError
        The residual or Jacobian violates its contract, the cost or weights cannot be
        represented, or the requested difference stencil cannot fit the interior.
    """
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("trust_region_reflective requires LeastSquaresProblem.")
    started = perf_counter()
    if options is None:
        options = TrustRegionReflectiveOptions()
    if not isinstance(options, TrustRegionReflectiveOptions):
        raise TypeError("options must be TrustRegionReflectiveOptions.")
    evaluator = _LeastSquaresEvaluator(problem, options)
    bounds = problem.design_bounds
    free = bounds.lower < bounds.upper
    interior = _interior(bounds)
    current = problem.initial_design.copy()
    initial_point = current
    current_value = initial_value = float("nan")
    residuals: FloatArray | None = None
    final_norm: float | None = None
    history: list[TrustRegionReflectiveIteration] = []
    completed = subproblems = 0
    stationarity_scale: float | None = None
    radius = options.initial_radius
    stagnant = False
    status, message = OptimizationStatus.MAX_ITERATIONS, "Maximum iterations reached."

    if interior is None:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = "A free variable has no representable interior value."
    else:
        # Leave space for rounding, even at a zero bound. A narrow box uses its midpoint.
        with np.errstate(over="ignore", under="ignore"):
            margin = np.minimum(1e-10 * np.maximum(1.0, np.abs(current)), 0.5 * bounds.width)
            at_lower = current == bounds.lower
            at_upper = current == bounds.upper
            current[at_lower] += margin[at_lower]
            current[at_upper] -= margin[at_upper]
        initial_point = current = np.clip(current, interior.lower, interior.upper)
    try:
        if interior is not None:
            residuals = evaluator.residual(current)
            current_value = initial_value = evaluator.cost(residuals)

        while interior is not None and (completed < options.max_iterations or stagnant):
            assert residuals is not None
            # Reuse the linearization after a rejected trial.
            jacobian_record = None
            new_model = final_norm is None
            if new_model:
                if problem.jacobian is None and np.any(free & (interior.lower == interior.upper)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "One interior value cannot support a numerical derivative."
                    break
                probe_bounds = (
                    interior if problem.bounds is not None and problem.jacobian is None else None
                )
                jacobian, jacobian_record = evaluator.jacobian(
                    current,
                    residuals,
                    retain_record=options.retain_derivative_records,
                    probe_bounds=probe_bounds,
                )
                model_residuals, model_jacobian = evaluator.weighted_model(residuals, jacobian)
                gradient = np.zeros_like(current)
                # The sign of each free derivative selects the bound that blocks descent.
                with np.errstate(over="ignore", invalid="ignore"):
                    gradient[free] = model_jacobian[:, free].T @ model_residuals
                    g = gradient[free]
                    limit = np.where(g < 0.0, bounds.upper[free], bounds.lower[free])
                    bounded = np.isfinite(limit)
                    distance = np.where(bounded, np.abs(current[free] - limit), 1.0)
                    norm = float(np.max(np.abs(g) * distance, initial=0.0))
                if not np.isfinite(norm) or (norm == 0.0 and np.any(g != 0.0)):
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "The scaled gradient norm is outside the float64 range."
                    break
                final_norm = norm
                if stationarity_scale is None:
                    stationarity_scale = max(1.0, norm)
                if norm == 0.0 or (
                    options.gradient_tolerance > 0.0
                    and norm / stationarity_scale <= options.gradient_tolerance
                ):
                    status = OptimizationStatus.CONVERGED
                    message = "The scaled cost gradient is within tolerance."
                    break
                if stagnant or radius == 0.0:
                    status = OptimizationStatus.STALLED
                    message = "The step stagnated with a nonstationary scaled gradient."
                    break
                space = Bounds(bounds.lower[free], bounds.upper[free])
                scale = np.sqrt(distance)
                curvature = np.where(bounded, np.abs(g), 0.0)

            assert final_norm is not None
            # The singular vectors stay valid while rejected trials shrink the ball.
            subproblems += 1
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    if new_model:
                        scaled_jacobian = model_jacobian[:, free] * scale
                        scaled_gradient = scale * g
                        basis = None
                        if options.subproblem == "exact":
                            matrix = np.vstack((scaled_jacobian, np.diag(np.sqrt(curvature))))
                        else:
                            # Project the diagonal rows without storing a full diagonal matrix.
                            basis = _subspace(scaled_jacobian, curvature, scaled_gradient)
                            matrix = np.vstack(
                                (scaled_jacobian @ basis, np.sqrt(curvature)[:, None] * basis)
                            )
                        left, singular, right = np.linalg.svd(matrix, full_matrices=False)
                        if not np.all(np.isfinite(singular)):
                            raise FloatingPointError
                        # The extra rows have target zero, so only the residual rows contribute.
                        rhs = left[: model_residuals.size].T @ (-model_residuals)
                        directions = right.T if basis is None else basis @ right.T
                    step = directions @ _svd_step(singular, rhs, radius)
                    step, kind = _choose_step(
                        current[free],
                        space,
                        scale,
                        scaled_jacobian,
                        curvature,
                        scaled_gradient,
                        step,
                        radius,
                    )
                    trial = current.copy()
                    trial[free] += scale * step
                    trial = np.clip(trial, interior.lower, interior.upper)
                    # Compare the model on the actual displacement after float rounding.
                    displacement = trial - current
                    scaled_step = displacement[free] / scale
                    length = float(np.hypot.reduce(scaled_step))
                    penalty = 0.5 * float((curvature * scaled_step) @ scaled_step)
                    change = model_jacobian[:, free] @ displacement[free]
                    predicted = -float(g @ displacement[free]) - 0.5 * float(change @ change)
                    predicted -= penalty
            except (FloatingPointError, np.linalg.LinAlgError):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The scaled trust-region solve failed."
                break
            if not np.isfinite(length) or not np.isfinite(predicted):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The reflective model produced a nonfinite step or prediction."
                break
            if length == 0.0:
                status = OptimizationStatus.STALLED
                message = "The step cannot change the nonstationary design."
                break

            trial_residuals = evaluator.residual(trial)
            trial_value = evaluator.cost(trial_residuals)
            actual = current_value - trial_value
            agreement = (actual - penalty) / predicted if predicted > 0.0 else -np.inf
            if predicted > 0.0 and not np.isfinite(agreement):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The reduction ratio overflowed."
                break
            accepted = agreement > options.acceptance_threshold
            next_radius = _next_radius(radius, options.maximum_radius, length, agreement)
            completed += 1
            history.append(
                TrustRegionReflectiveIteration(
                    iteration=completed,
                    point=trial if accepted else current,
                    objective_value=trial_value if accepted else current_value,
                    starting_point=current,
                    residuals=residuals,
                    jacobian=jacobian if options.retain_derivatives else np.empty((0, 0)),
                    gradient=gradient if options.retain_derivatives else np.empty(0),
                    search_direction=displacement if options.retain_derivatives else np.empty(0),
                    step_size=1.0 if accepted else 0.0,
                    gradient_norm=final_norm,
                    trial_point=trial,
                    trial_objective=trial_value,
                    trust_radius=radius,
                    next_trust_radius=next_radius,
                    step_kind=kind,
                    predicted_reduction=predicted,
                    actual_reduction=actual,
                    bound_penalty=penalty,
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
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if not accepted and (stagnant or radius == 0.0):
                status = OptimizationStatus.STALLED
                message = "The trust region stagnated at a nonstationary design."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return _least_squares_result(
        evaluator,
        point=current,
        residuals=residuals,
        objective_value=current_value,
        initial_point=initial_point,
        initial_objective_value=initial_value,
        status=status,
        message=message,
        n_iterations=completed,
        subproblems=subproblems,
        history=history,
        started=started,
        gradient_norm=final_norm,
    )
