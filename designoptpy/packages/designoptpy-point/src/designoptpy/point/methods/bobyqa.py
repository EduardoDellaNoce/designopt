# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bound optimization by quadratic approximation (BOBYQA).

BOBYQA interpolates objective values near the best observed design.
The first quadratic model has the smallest possible Hessian Frobenius norm.
Later models minimize the change in the Hessian to preserve curvature
that the current samples cannot determine. See
:mod:`designoptpy.point.methods._interpolation_models`.

Powell's box trust-region step (TRSBOX) uses conjugate gradients to
reduce the model within a ball of radius delta. When a coordinate reaches
a bound, the search restarts with that coordinate fixed. On the sphere,
the step can rotate in the remaining coordinates to improve the model value.
Agreement between predicted and observed reduction controls delta.

The resolution rho limits how far delta can shrink. Before reducing rho,
the alternative move (ALTMOV) replaces distant samples. It compares steps
along interpolation lines with projected gradient steps for the sample's
Lagrange polynomial. A large absolute value of this polynomial helps keep
the new interpolation conditions independent. If the set loses rank or
an update is unreliable, RESCUE builds a new set around the best design.
It restores old samples when the replacement denominator is safe, then
evaluates only the missing rows.

The method assumes a smooth deterministic objective and comparable scales
on free coordinates. It omits fixed coordinates from the model. Near a bound,
one-sided samples can keep the starting design in the set. The final resolution
measures local exploration. It cannot certify stationarity or global optimality.

References
----------
M. J. D. Powell (2009), The BOBYQA algorithm for bound constrained
optimization without derivatives, Cambridge report 2009/NA06, sections 2-6.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 3)**2 + (x[:, 1] + 1)**2,
...     [0, 0], [-2, -2], [2, 2])
>>> result = bobyqa(problem)
>>> result.success and bool(np.allclose(result.point, [2, -1], atol=1e-6))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._interpolation_models import _InterpolationSet, _Polynomial
from designoptpy.point.methods._quadratic_interpolation import (
    _initial_points,
    _next_radius,
    _next_trust_radius,
    _point_count,
    _replacement_index,
)
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class BobyqaOptions(ImmutableArrayRecord):
    """Controls for :func:`bobyqa`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Initial sample spacing and trust radius in design units. Finite and positive.
    final_radius : float, default=1e-6
        Target resolution in design units. Positive and at most ``initial_radius``.
    n_interpolation_points : int | None, default=None
        Sample count from n + 2 to (n + 1)(n + 2)/2 for n free coordinates.
        None selects 2n + 1, which fits the initial diagonal curvature.
        Fewer points save evaluations but can miss curvature.
        A fixed box requires None because it has only one design.
    max_iterations : int, default=1000
        Maximum steps after initialization, including radius reductions.
        At least zero. Zero evaluates only the starting design.
    max_evaluations : int, default=10000
        Maximum objective rows including initialization. At least one.
    history_stride : int, default=1
        Keep the first, the latest and every kth record. At least one.
    history_limit : int | None, default=None
        Maximum recent records to keep, at least one. None sets no limit.
    retain_model : bool, default=False
        Keep the interpolation data and model derivatives for each recorded step.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization policy for the objective.
    stop_callback : StopCallback | None, default=None
        Receives every completed step before the convergence test. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or value. The solver checks dimension-dependent limits.
    """

    initial_radius: float = 1.0
    final_radius: float = 1e-6
    n_interpolation_points: int | None = None
    max_iterations: int = 1000
    max_evaluations: int = 10_000
    history_stride: int = 1
    history_limit: int | None = None
    retain_model: bool = False
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check types and domains before the first objective call."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.n_interpolation_points is not None:
            validate_integer(self.n_interpolation_points, "n_interpolation_points", minimum=3)
        if not np.isfinite(self.initial_radius) or self.initial_radius <= 0:
            raise ValueError("initial_radius must be finite and positive.")
        if not 0 < self.final_radius <= self.initial_radius:
            raise ValueError("final_radius must be positive and at most initial_radius.")
        if not isinstance(self.retain_model, bool):
            raise TypeError("retain_model must be a bool.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class BobyqaIteration(IterationRecord):
    """One BOBYQA decision and the best observation after that decision.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    The center and model describe the set before the step, or the rebuilt set after
    RESCUE. Designs have n coordinates. Fixed coordinates have zero model derivatives.

    Attributes
    ----------
    radius : float
        Resolution rho before the step.
    trust_radius : float
        Trust radius delta before the step.
    step_kind : str
        "trust-region", "geometry", "rescue", "reduce-radius" or "converged".
    trial_point : FloatArray | None
        Trial design of shape (n,), or None for a rebuild or a step without a trial.
    trial_objective_value : float | None
        Merit at that design, or None without a trial.
    reduction_ratio : float | None
        Actual decrease divided by predicted decrease for a trust-region step only.
    replaced_index : int | None
        Zero-based row removed from the interpolation set, or None without replacement.
    denominator : float | None
        Powell's update denominator for that row, or None without replacement.
    rescue_evaluations : int
        Number of new observations used to rebuild the set. Zero on other steps.
    model_center : FloatArray
        Best design in the set, shape (n,).
    interpolation_points : FloatArray | None
        Sample designs, shape (m, n). None unless ``retain_model``.
    interpolation_values : FloatArray | None
        Sample merits, shape (m,). None unless ``retain_model``.
    model_gradient : FloatArray | None
        Model gradient at the center, shape (n,). None unless ``retain_model``.
    model_hessian : FloatArray | None
        Model Hessian, shape (n, n). None unless ``retain_model``.
    """

    radius: float
    trust_radius: float
    step_kind: Literal["trust-region", "geometry", "rescue", "reduce-radius", "converged"]
    trial_point: FloatArray | None
    trial_objective_value: float | None
    reduction_ratio: float | None
    replaced_index: int | None
    denominator: float | None
    rescue_evaluations: int
    model_center: FloatArray
    interpolation_points: FloatArray | None
    interpolation_values: FloatArray | None
    model_gradient: FloatArray | None
    model_hessian: FloatArray | None


def bobyqa(
    problem: OptimizationProblem, *, options: BobyqaOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a smooth objective in a finite box by quadratic interpolation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one starting design and only finite box bounds.
        Each free coordinate needs a finite width of at least twice ``initial_radius``.
        The objective returns one finite row per design.
    options : BobyqaOptions | None
        None uses ``BobyqaOptions()``.

    Returns
    -------
    ConstrainedOptimizationResult
        Best observation. A fixed box converges after its only evaluation.
        Otherwise, CONVERGED requires a short or unsuccessful step at
        the final resolution with all samples within twice that radius.
        A distinct final short step gets one last evaluation. This does not prove stationarity.
        ``counts.subproblems`` counts trust-region and geometry searches.

    Raises
    ------
    TypeError, ValueError
        The options, problem or callback results violate their contracts.
    """
    options = BobyqaOptions() if options is None else options
    if not isinstance(options, BobyqaOptions):
        raise TypeError("options must be BobyqaOptions.")
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_bobyqa(capped, options=options), problem=problem)


class _RoundedStepError(ArithmeticError):
    """A required sample cannot be represented in the current coordinates."""


def _boundary_arc(
    step: FloatArray,
    active: BoolArray,
    gradient: FloatArray,
    hessian: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Rotate the free part of a unit step along feasible arcs of descent."""
    for _ in range(2 * step.size):
        radial = np.where(active, 0.0, step)
        radius = np.hypot.reduce(radial)
        if radius == 0 or np.count_nonzero(~active) < 2:
            break
        residual = gradient + hessian @ step
        projected = np.where(active, 0.0, residual)
        unit = radial / radius
        tangent = (unit @ projected) * unit - projected
        norm = np.hypot.reduce(tangent)
        reduction = -0.5 * float(step @ (gradient + residual))
        if norm * radius <= 0.01 * reduction or norm == 0:
            break
        tangent *= radius / norm

        # The first contact with a bound limits the arc. With t = tan(angle/2)
        # each contact equation is quadratic. Reflect negative motion so that
        # only an upper bound is needed for each component.
        limit = np.where(tangent > 0, upper, -lower)
        start = np.where(tangent > 0, radial, -radial)
        discriminant = tangent**2 - (limit - start) * (limit + start)
        hits = (tangent != 0) & (discriminant > 0)
        roots = np.ones_like(step)
        roots[hits] = (limit[hits] - start[hits]) / (
            np.abs(tangent[hits]) + np.sqrt(discriminant[hits])
        )
        index = int(np.argmin(roots))
        angle = min(np.pi / 4, 2 * np.arctan(max(0.0, roots[index])))
        if angle == 0:
            active[index] = True
            continue

        # Search the short arc and interpolate around the best interior angle.
        angles = np.linspace(0.0, angle, 18)
        moves = np.outer(np.cos(angles) - 1, radial) + np.outer(np.sin(angles), tangent)
        changes = np.sum(moves * (residual + 0.5 * moves @ hessian), axis=1)
        best = int(np.argmin(changes))
        if best == 0:
            break
        move = moves[best]
        if best < len(angles) - 1:
            left = changes[best - 1] - changes[best]
            right = changes[best + 1] - changes[best]
            if left + right > 0:
                refined = angles[best] + 0.5 * angles[1] * (left - right) / (left + right)
                proposal = (np.cos(refined) - 1) * radial + np.sin(refined) * tangent
                if proposal @ (residual + 0.5 * (hessian @ proposal)) < changes[best]:
                    move = proposal
        step = np.clip(step + move, lower, upper)
        if best == len(angles) - 1 and angle < np.pi / 4:
            active[index] = True
            step[index] = upper[index] if tangent[index] > 0 else lower[index]
        elif -changes[best] <= 0.01 * reduction:
            break
    return step


def _trsbox(model: _Polynomial, delta: float, lower: FloatArray, upper: FloatArray) -> FloatArray:
    """Minimize the model approximately by active-set truncated conjugate gradients."""
    # Use a unit ball and a common scale for all model changes.
    down = np.maximum(lower - model.origin, -delta)
    up = np.minimum(upper - model.origin, delta)
    low, high = down / delta, up / delta
    step = np.zeros_like(low)
    gradient = model.gradient
    if not np.any(gradient):
        return step
    hessian = delta * model.hessian
    scale = max(np.max(np.abs(gradient)), np.max(np.abs(hessian)))
    gradient = gradient / scale
    hessian = hessian / scale
    active = ((low == 0) & (gradient >= 0)) | ((high == 0) & (gradient <= 0))
    residual = np.where(active, 0.0, gradient)
    direction = -residual
    reduction = 0.0
    # A new bound restarts the search in a space of smaller dimension.
    remaining = int(np.count_nonzero(~active))
    while remaining > 0:
        norm = np.hypot.reduce(residual)
        if norm <= 0.01 * reduction or not np.any(direction):
            break
        unit = direction / np.hypot.reduce(direction)
        slope = float(residual @ unit)
        if slope >= 0:
            break
        along = float(step @ unit)
        room = max(0.0, 1 - float(step @ step))
        sphere = float(np.sqrt(along * along + room) - along)
        limits = np.where(unit > 0, high, low)
        distances = np.full_like(step, np.inf)
        np.divide(limits - step, unit, out=distances, where=unit != 0)
        index = int(np.argmin(distances))
        length = min(sphere, distances[index])
        curvature = float(unit @ (hessian @ unit))
        if curvature * length > -slope:
            length = -slope / curvature
        step = np.clip(step + length * unit, low, high)
        gain = -length * (slope + 0.5 * length * curvature)
        reduction += gain
        if length == sphere:
            step = _boundary_arc(step, active, gradient, hessian, low, high)
            break
        if length == distances[index]:
            step[index] = limits[index]
            active[index] = True
            remaining = int(np.count_nonzero(~active))
            residual = np.where(active, 0.0, gradient + hessian @ step)
            direction = -residual
        else:
            if gain <= 0.01 * reduction:
                break
            remaining -= 1
            residual = np.where(active, 0.0, gradient + hessian @ step)
            direction = -residual + (np.hypot.reduce(residual) / norm) ** 2 * direction
    # Return exact displacements for active coordinates, also after rescaling.
    return np.where(step <= low, down, np.where(step >= high, up, delta * step))


def _cauchy(
    gradient: FloatArray, hessian: FloatArray, lower: FloatArray, upper: FloatArray
) -> FloatArray:
    """Minimize a linear model on the bounded unit ball, then include curvature."""
    step = np.zeros_like(gradient)
    moving = gradient != 0
    while np.any(moving):
        radius = np.sqrt(max(0.0, 1.0 - float(step @ step)))
        trial = -radius * (gradient[moving] / np.hypot.reduce(gradient[moving]))
        step[moving] = trial
        blocked = (step < lower) | (step > upper)
        if not np.any(blocked):
            break
        # Freeze the components that hit bounds and redistribute the remaining length.
        step[blocked] = np.clip(step[blocked], lower[blocked], upper[blocked])
        moving[blocked] = False
        step[moving] = 0.0
    curvature = float(step @ (hessian @ step))
    decrease = -float(step @ gradient)
    if curvature > decrease:
        step *= decrease / curvature
    return step


def _bounded_point(
    center: FloatArray, step: FloatArray, lower: FloatArray, upper: FloatArray
) -> FloatArray:
    """Keep exact bound contacts when adding a displacement loses low bits."""
    point = np.where(step <= lower - center, lower, center + step)
    point = np.where(step >= upper - center, upper, point)
    return np.clip(point, lower, upper)


def _altmov(
    models: _InterpolationSet, index: int, radius: float, lower: FloatArray, upper: FloatArray
) -> tuple[FloatArray, float]:
    """Compare the best interpolation line with the two constrained Cauchy steps."""
    cardinal = models.lagrange(index)
    center = models.origin
    low, high = lower - center, upper - center
    best_score = -1.0
    step = np.zeros_like(center)
    hessian_norm = np.hypot.reduce(cardinal.hessian.ravel())
    for row, direction in enumerate(models.points - center):
        distance = np.hypot.reduce(direction)
        if distance == 0:
            continue
        moving = direction != 0
        ends = np.stack((low[moving], high[moving])) / direction[moving]
        left = max(-radius / distance, np.min(ends, axis=0).max())
        right = min(radius / distance, np.max(ends, axis=0).min())

        # Along this line the cardinal is zero at the center. Its value at
        # unit argument determines the quadratic coefficient from the slope.
        slope = cardinal.gradient @ direction
        quadratic = float(row == index) - slope
        candidates = [left, right]
        if quadratic != 0 and left < -0.5 * slope / quadratic < right:
            candidates.append(-0.5 * slope / quadratic)
        alpha = max(candidates, key=lambda a: abs(a * (slope + a * quadratic)))
        squared = (alpha * (slope + alpha * quadratic)) ** 2
        # Powell (3.11) ranks the lines without a denominator solve for each one.
        bound = 0.5 * hessian_norm * (alpha * distance) * ((1 - alpha) * distance)
        score = squared * (squared + bound**2)
        if score > best_score:
            step = alpha * direction
            best_score = score

    point = _bounded_point(center, step, lower, upper)
    denominator = float(models.denominators(point)[index])
    low = np.maximum(low, -radius) / radius
    high = np.minimum(high, radius) / radius
    best_squared = denominator
    for sign in (-1.0, 1.0):
        cauchy = _cauchy(sign * cardinal.gradient, sign * radius * cardinal.hessian, low, high)
        candidate = _bounded_point(center, radius * cauchy, lower, upper)
        squared = cardinal.value(candidate) ** 2
        if squared > best_squared:
            point = candidate
            best_squared = squared
            denominator = float(models.denominators(point)[index])
    return point, denominator


def _axis_steps(
    center: FloatArray, lower: FloatArray, upper: FloatArray, radius: float, *, rescue: bool = False
) -> tuple[FloatArray, FloatArray]:
    """Choose distinct feasible axis steps even when the center is near a bound."""
    right, left = upper - center, lower - center
    first = np.where(right >= radius, radius, -radius)
    second = np.clip(-first, left, right)
    # A very short step on the opposite side would magnify rounding errors.
    one_sided = np.abs(second) < 0.5 * radius
    # Initial samples can extend past the ball. RESCUE keeps both steps inside it.
    alternative = 0.5 * first if rescue else np.clip(2 * first, left, right)
    second[one_sided] = alternative[one_sided]
    return first, second


def _rescue(
    points: FloatArray,
    values: FloatArray,
    best_index: int,
    lower: FloatArray,
    upper: FloatArray,
    radius: float,
) -> tuple[_InterpolationSet, FloatArray]:
    """Rebuild around the best sample and reinsert safe old rows, nearest first."""
    center = points[best_index]
    first, second = _axis_steps(center, lower, upper, radius, rescue=True)
    provisional = np.clip(_initial_points(center, first, second, len(points)), lower, upper)
    if len(np.unique(provisional, axis=0)) < len(points):
        raise _RoundedStepError("The RESCUE points coincide at this resolution.")
    models = _InterpolationSet(provisional, center)
    restored = np.full_like(values, np.nan)
    restored[0] = values[best_index]
    distances = np.hypot.reduce(points - center, axis=1)
    pending = list(np.argsort(distances))
    while pending:
        deferred = []
        for row in pending:
            point = points[row]
            matches = np.flatnonzero(np.all(models.points == point, axis=1))
            if matches.size:
                restored[matches[0]] = values[row]
                continue
            # Only unevaluated rows can leave. Test the best denominator
            # against the squared cardinals of all noncentral rows (5.7).
            denominators = models.denominators(point)
            denominators[np.isfinite(restored)] = 0.0
            index = int(np.argmax(denominators))
            scale = np.max(models.lagrange_values(point)[1:] ** 2)
            if denominators[index] <= max(np.finfo(float).eps, 0.01 * scale):
                deferred.append(row)
                continue
            try:
                models = models.replace(index, point)
            except FloatingPointError:
                deferred.append(row)
                continue
            restored[index] = values[row]
        if len(deferred) == len(pending):
            break
        pending = deferred
    return models, restored


@account_evaluations
def _bobyqa(
    problem: OptimizationProblem, *, options: BobyqaOptions
) -> ConstrainedOptimizationResult:
    """Run the two-radius search in the subspace of free coordinates."""
    problem.require_continuous("bobyqa")
    if len(problem.initial_design) != 1:
        raise ValueError("bobyqa requires exactly one initial design.")
    if problem.has_constraints:
        raise ValueError("bobyqa does not accept linear or nonlinear constraints.")
    with np.errstate(over="ignore"):
        widths = problem.bounds.upper - problem.bounds.lower
    if not np.isfinite(widths).all():
        raise ValueError("bobyqa requires finite bounds and finite widths.")
    free = np.flatnonzero(widths > 0)
    if np.any(widths[free] < 2 * options.initial_radius):
        raise ValueError("Every free width must be at least twice initial_radius.")
    lower, upper = problem.bounds.lower[free], problem.bounds.upper[free]
    start: FloatArray = problem.initial_design[0]
    count = _point_count(free.size, options.n_interpolation_points)
    rho = delta = options.initial_radius
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    history: list[BobyqaIteration] = []
    subproblems = 0
    best: ObjectiveEvaluation | None = None
    initial_value = np.nan
    status, message = OptimizationStatus.MAX_ITERATIONS, "Reached max_iterations."

    def expand(point: FloatArray) -> FloatArray:
        """Restore the fixed coordinates before calling the objective."""
        design = start.copy()
        design[free] = point
        return design

    try:
        best = evaluator.evaluate(start)[1][0]
        initial_value = best.objective
        if not np.isfinite(initial_value):
            raise FloatingPointError("The initial merit is nonfinite.")
        best_index = 0
        if not free.size:
            status, message = OptimizationStatus.CONVERGED, "All coordinates are fixed."
        elif options.max_iterations:
            center = start[free]
            first, second = _axis_steps(center, lower, upper, rho)
            points = np.clip(_initial_points(center, first, second, count), lower, upper)
            values = np.empty(count)
            values[0] = initial_value
            for row in range(1, count):
                if row == 2 * free.size + 1:
                    # For mixed terms use the better sample on each axis.
                    better = values[1 + free.size : row] < values[1 : 1 + free.size]
                    first[better] = second[better]
                    mixed = _initial_points(center, first, second, count)[row:]
                    points[row:] = np.clip(mixed, lower, upper)
                if np.array_equal(points[row], center):
                    raise _RoundedStepError("The initial radius cannot move a coordinate.")
                observation = evaluator.evaluate(expand(points[row]))[1][0]
                values[row] = observation.objective
                if not np.isfinite(values[row]):
                    raise FloatingPointError("A sample merit is nonfinite.")
                if observation.objective < best.objective:
                    best, best_index = observation, row

        models: _InterpolationSet | None = None
        previous_hessian = None
        failed_at_resolution = False
        just_rescued = False
        iterations = options.max_iterations if free.size else 0
        for iteration in range(1, iterations + 1):
            old_rho, old_delta = rho, delta
            index: int | None = None
            denominator: float | None = None
            ratio: float | None = None
            step: FloatArray | None = None
            trial: FloatArray | None = None
            rescue_evaluations = 0
            length = 0.0
            kind: Literal["trust-region", "geometry", "rescue", "reduce-radius", "converged"]
            kind = "rescue"
            if models is None:
                try:
                    models = _InterpolationSet(points, best.point[free])
                except FloatingPointError:
                    # A dependent set cannot supply a model for TRSBOX.
                    models = None
            if models is not None:
                model = models.fit(values, previous_hessian)
                previous_hessian = model.hessian
                center = models.origin
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    distances = np.hypot.reduce(models.points - center, axis=1)
                    farthest = int(np.argmax(distances))
                    far = float(distances[farthest])
                    if not failed_at_resolution:
                        subproblems += 1
                        step = _trsbox(model, delta, lower, upper)
                        length = min(delta, float(np.hypot.reduce(step)))
                        if length >= 0.5 * rho:
                            candidate = _bounded_point(center, step, lower, upper)
                            if np.array_equal(candidate, center):
                                raise _RoundedStepError("The trust step rounded to the center.")
                            pivot = _replacement_index(models, candidate, delta, best_index)
                            if pivot is not None:
                                kind = "trust-region"
                                trial = candidate
                                index, denominator = pivot
                        else:
                            delta = max(rho, 0.1 * delta)

                    # Short or unsuccessful steps only justify a smaller
                    # resolution when the interpolation set is already local.
                    if length < 0.5 * rho:
                        if far > 2 * rho:
                            radius = max(rho, min(0.5 * delta, 0.1 * far))
                            subproblems += 1
                            candidate, pivot_value = _altmov(models, farthest, radius, lower, upper)
                            if np.array_equal(candidate, center):
                                raise _RoundedStepError("The geometry step rounded to the center.")
                            duplicate = np.any(np.all(models.points == candidate, axis=1))
                            if not duplicate and pivot_value > np.finfo(float).eps:
                                kind = "geometry"
                                trial = candidate
                                index, denominator = farthest, pivot_value
                        elif rho > options.final_radius:
                            kind = "reduce-radius"
                            rho, delta = _next_radius(rho, options.final_radius)
                        else:
                            kind = "converged"
                            if step is not None:
                                candidate = _bounded_point(center, step, lower, upper)
                                if np.any(candidate != center):
                                    trial = candidate

            failed_at_resolution = False
            if kind == "rescue":
                if just_rescued:
                    raise FloatingPointError("RESCUE could not restore a reliable update.")
                models, values = _rescue(
                    points, values, best_index, lower, upper, min(delta, options.initial_radius)
                )
                best_index = 0
                for missing in np.flatnonzero(np.isnan(values)):
                    observation = evaluator.evaluate(expand(models.points[missing]))[1][0]
                    rescue_evaluations += 1
                    values[missing] = observation.objective
                    if not np.isfinite(values[missing]):
                        raise FloatingPointError("A RESCUE merit is nonfinite.")
                    if observation.objective < best.objective:
                        best, best_index = observation, int(missing)
                models = models.shifted(best.point[free])
                points = models.points.copy()
                model = models.fit(values, previous_hessian)
                previous_hessian = model.hessian
            just_rescued = kind == "rescue"

            trial_value = None
            if trial is not None:
                previous = best
                observation = evaluator.evaluate(expand(trial))[1][0]
                trial_value = observation.objective
                if not np.isfinite(trial_value):
                    raise FloatingPointError("The trial merit is nonfinite.")
                if trial_value < previous.objective:
                    best = observation
                    if index is not None:
                        best_index = index
                if kind == "trust-region":
                    predicted = -model.change(trial - model.origin)
                    if predicted <= 0:
                        raise FloatingPointError("The trust step predicts no decrease.")
                    ratio = (previous.objective - trial_value) / predicted
                    if not np.isfinite(ratio):
                        raise FloatingPointError("The reduction ratio is not finite.")
                    delta = _next_trust_radius(rho, delta, length, ratio)
                    failed_at_resolution = ratio <= 0 and length <= rho

            samples = gradient = hessian = None
            if options.retain_model:
                samples = np.tile(start, (count, 1))
                samples[:, free] = points
                gradient = np.zeros_like(start)
                gradient[free] = model.gradient
                hessian = np.zeros((start.size, start.size))
                hessian[np.ix_(free, free)] = model.hessian
            history.append(
                BobyqaIteration(
                    iteration=iteration,
                    point=best.point,
                    objective_value=best.objective,
                    evaluation=best,
                    radius=old_rho,
                    trust_radius=old_delta,
                    step_kind=kind,
                    trial_point=None if trial is None else expand(trial),
                    trial_objective_value=trial_value,
                    reduction_ratio=ratio,
                    replaced_index=index,
                    denominator=denominator,
                    rescue_evaluations=rescue_evaluations,
                    model_center=expand(model.origin),
                    interpolation_points=samples,
                    interpolation_values=values if options.retain_model else None,
                    model_gradient=gradient,
                    model_hessian=hessian,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if kind == "converged":
                status = OptimizationStatus.CONVERGED
                message = "The local model reached the final resolution."
                break
            if index is not None and trial is not None and trial_value is not None:
                points[index] = trial
                values[index] = trial_value
                if models is not None:
                    try:
                        models = models.replace(index, trial, best.point[free])
                    except FloatingPointError:
                        # Rebuild from the observations on the next iteration.
                        models = None

    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"Evaluation budget denied a {error.callback_kind} batch."
    except _RoundedStepError as error:
        status, message = OptimizationStatus.NO_REPRESENTABLE_PROGRESS, str(error)
    except FloatingPointError as error:
        status, message = OptimizationStatus.NUMERICAL_ERROR, str(error)

    return ConstrainedOptimizationResult(
        problem=problem,
        point=start if best is None else best.point,
        objective_value=np.nan if best is None else best.objective,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(subproblems=subproblems),
        initial_point=start,
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=None if best is None else best.constraints,
    )
