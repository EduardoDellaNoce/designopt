# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Constrained optimization by quadratic approximations (COBYQA).

COBYQA applies trust-region sequential quadratic programming without
derivatives. A common set of samples determines a quadratic model of the
objective and of each constraint. When the data leave curvature undetermined,
the model minimizes the change in its Hessian's Frobenius norm. See
:mod:`designoptpy.point.methods._interpolation_models`.

The Byrd-Omojokun split separates feasibility and descent. A normal dogleg
step reduces the Euclidean norm of the linearized equality residuals and
positive inequality residuals. A tangential step then minimizes a quadratic
model with Lagrangian curvature. It preserves the linearized equalities and
limits each inequality violation to the level reached by the normal step.
An active set handles blocking inequalities and bounds. A second-order
correction can bring a tangential move closer to a curved constraint.

The merit adds a penalty times the residual norm to the objective. The
penalty can increase to favor feasibility. Agreement between predicted
and observed merit reductions controls the trust radius. Before lowering
its minimum value, the resolution, geometry steps replace distant samples
to keep the models local. All samples respect bounds. Fixed coordinates
stay out of the models.

The method assumes smooth deterministic functions on the box and comparable
coordinate scales. Noise or a nearly singular interpolation set can spoil
the models. The final resolution measures local progress. It does not prove
stationarity or global optimality.

References
----------
T. M. Ragonneau (2022), Model-Based Derivative-Free Optimization Methods
and Software, PhD thesis.
T. M. Ragonneau and Z. Zhang (2024), COBYQA.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import NonlinearConstraints, OptimizationProblem
>>> disk = NonlinearConstraints(inequality=lambda x: np.sum(x**2, axis=1) - 1)
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: -x[:, 0] - x[:, 1], [0, 0], [-2, -2], [2, 2], constraints=disk)
>>> result = cobyqa(problem)
>>> result.success and bool(np.allclose(result.point, np.full(2, 1 / np.sqrt(2))))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._byrd_omojokun import merit_prediction, normal_step, tangential_step
from designoptpy.point.methods._interpolation_models import _InterpolationSet
from designoptpy.point.methods._quadratic_interpolation import (
    _next_radius,
    _next_trust_radius,
    _point_count,
    _replacement_index,
)
from designoptpy.point.methods.bobyqa import _altmov, _bounded_point, _RoundedStepError
from designoptpy.point.methods.lincoa import _box_samples
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class CobyqaOptions(ImmutableArrayRecord):
    """Controls for :func:`cobyqa`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Positive finite initial trust radius and sample spacing in design units.
    final_radius : float, default=1e-6
        Positive final resolution, at most initial_radius.
        Tradeoff: a larger radius saves evaluations but can miss nearby improvements.
    n_interpolation_points : int | None, default=None
        Sample count from n + 2 to (n + 1)(n + 2)/2 for n free coordinates.
        None selects 2n + 1, enough to fit diagonal curvature. A fixed box requires None.
        Tradeoff: fewer points save evaluations but can miss curvature.
    max_iterations : int, default=1000
        Nonnegative limit on steps after initialization. Zero evaluates only the start.
    max_evaluations : int, default=10000
        Positive limit on combined objective and nonlinear constraint rows.
    history_stride : int, default=1
        Positive record spacing. The first and newest records also stay.
    history_limit : int | None, default=None
        Maximum recent records to retain, at least one. None sets no limit.
    retain_model : bool, default=False
        Keep samples and model derivatives for each retained iteration.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and optional terms in the objective before the adaptive penalty.
    stop_callback : StopCallback | None, default=None
        Receives every completed record. True stops before the resolution test.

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
        """Check types and domains before the first evaluation."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if self.n_interpolation_points is not None:
            validate_integer(self.n_interpolation_points, "n_interpolation_points", minimum=3)
        if not 0 < self.initial_radius < np.inf:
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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CobyqaIteration(ConstrainedIteration):
    """One COBYQA decision and the center after the decision.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Model rows start with the objective, then equalities, then inequalities.
    There are m model rows and n free coordinates. Steps use only free coordinates.

    Attributes
    ----------
    radius, trust_radius : float
        Resolution and trust radius before the step.
    step_kind : str
        "trust-region", "geometry", "recenter", "reduce-radius" or "converged".
    penalty : float
        Weight on the Euclidean residual norm.
    normal_step, tangential_step : FloatArray | None
        Proposed steps of shape (n,) before correction.
        None when the solver checks the sample geometry directly.
    trial_point : FloatArray | None
        Evaluated design, including fixed coordinates. None without a trial.
    predicted_reduction, reduction_ratio : float | None
        Predicted merit reduction and the ratio of actual to predicted reduction.
        None without an evaluated trust-region step.
    accepted : bool
        True when the trial became the center.
    model_center : FloatArray
        Design before the step, including fixed coordinates.
    interpolation_points : FloatArray | None
        Sample designs before the step, including fixed coordinates, one per row.
        None unless retain_model is True.
    model_gradients, model_hessians : FloatArray | None
        Model derivatives at model_center, shapes (m, n) and (m, n, n).
        None unless retain_model is True.
    """

    radius: float
    trust_radius: float
    step_kind: Literal["trust-region", "geometry", "recenter", "reduce-radius", "converged"]
    penalty: float
    normal_step: FloatArray | None
    tangential_step: FloatArray | None
    trial_point: FloatArray | None
    predicted_reduction: float | None
    reduction_ratio: float | None
    accepted: bool
    model_center: FloatArray
    interpolation_points: FloatArray | None
    model_gradients: FloatArray | None
    model_hessians: FloatArray | None


def cobyqa(
    problem: OptimizationProblem, *, options: CobyqaOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a smooth constrained objective by quadratic interpolation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous start, optional infinite or fixed bounds, and optional
        linear and nonlinear constraints. Callbacks return one row per design.
    options : CobyqaOptions | None
        None uses CobyqaOptions().

    Returns
    -------
    ConstrainedOptimizationResult
        Center and its observed constraints. The objective excludes the adaptive
        penalty. CONVERGED requires a feasible design and a short or failed step
        at the final resolution with all samples within twice that radius.
        A fixed box requires only its single observation. This test does not
        prove stationarity. Each split step and geometry search counts as one
        subproblem. Model derivatives need no derivative callbacks.

    Raises
    ------
    TypeError, ValueError
        The options, problem or callback results violate their contracts.
    """
    options = CobyqaOptions() if options is None else options
    if not isinstance(options, CobyqaOptions):
        raise TypeError("options must be CobyqaOptions.")
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_cobyqa(capped, options=options), problem=problem)


def _violation(residuals: FloatArray, equalities: int) -> float:
    """The Euclidean merit charges only the positive part of each inequality."""
    excess = residuals.copy()
    excess[equalities:] = np.maximum(0.0, excess[equalities:])
    return float(np.hypot.reduce(excess))


@dataclass(frozen=True, slots=True, eq=False)
class _Sample:
    """Keep the original witness with the values used to build the models."""

    point: FloatArray
    value: float
    constraints: ConstraintValues
    residuals: FloatArray
    violation: float

    def rank(self, penalty: float) -> tuple[float, float]:
        """Prefer less violation if the merits tie."""
        with np.errstate(over="raise", invalid="raise"):
            return float(np.add(self.value, np.multiply(penalty, self.violation))), self.violation


def _observe(evaluator: ObjectiveEvaluator, point: FloatArray) -> _Sample:
    """Collect a complete observation before allowing a change of center."""
    values, constraints = evaluator.values_and_constraints(point)
    residuals = np.concatenate((constraints.equality[0], constraints.inequality[0]))
    with np.errstate(over="raise"):
        violation = _violation(residuals, constraints.equality.shape[1])
    return _Sample(point, float(values[0]), constraints, residuals, violation)


def _normal(
    residuals: FloatArray,
    jacobian: FloatArray,
    equalities: int,
    lower: FloatArray,
    upper: FloatArray,
    radius: float,
) -> FloatArray:
    """Follow a dogleg for the violated rows and restart on blocking bounds."""
    active = residuals > 0
    active[:equalities] = True
    best = np.zeros_like(lower)
    remaining = _violation(residuals, equalities)
    if not remaining:
        return best
    clipped = False

    # An inequality can start inside its limit and block the first dogleg.
    # Include newly violated rows in the next least-squares problem.
    for _ in range(len(active) - equalities + 1):
        step = np.zeros_like(lower)
        free = np.ones_like(lower, dtype=bool)
        while np.any(free):
            fixed_length = np.hypot.reduce(step[~free])
            room = radius * np.sqrt(max(0.0, 1.0 - (fixed_length / radius / 0.8) ** 2))
            if room == 0:
                break
            step[free] = normal_step(
                residuals[active] + jacobian[active][:, ~free] @ step[~free],
                jacobian[active][:, free],
                room,
            )
            blocked = (step < lower) | (step > upper)
            if not np.any(blocked):
                break
            clipped = True
            step = np.clip(step, lower, upper)
            free[blocked] = False

        linear = residuals + jacobian @ step
        error = _violation(linear, equalities)
        if error < remaining:
            best, remaining = step, error
        new = (linear > 0) & ~active
        if not np.any(new):
            break
        active |= new
    if not clipped or remaining == 0:
        return best

    # Clipping the dogleg endpoint can fix the wrong coordinates. Keep
    # the projected Cauchy step as a lower bound on feasibility improvement.
    # Including even inactive rows in the curvature bounds the squared
    # violation from above if an inequality becomes positive along the ray.
    excess = residuals.copy()
    excess[equalities:] = np.maximum(0.0, excess[equalities:])
    descent = -jacobian.T @ excess
    descent[((lower == 0) & (descent < 0)) | ((upper == 0) & (descent > 0))] = 0.0
    slope = np.hypot.reduce(descent)
    if slope > 0:
        direction = descent / slope
        moving = direction != 0
        limits = np.where(direction > 0, upper, lower)
        edge = np.min(limits[moving] / direction[moving])
        speed = np.hypot.reduce(jacobian @ direction)
        length = min(0.8 * radius, edge, (slope / speed) / speed)
        cauchy: FloatArray = np.clip(length * direction, lower, upper)
        error = _violation(residuals + jacobian @ cauchy, equalities)
        if error < remaining:
            return cauchy
    return best


def _lagrangian(
    gradients: FloatArray,
    hessians: FloatArray,
    equalities: int,
    residuals: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Estimate multipliers on active rows, including contacts with the box."""
    identity = np.eye(lower.size)
    rows = np.vstack((gradients[1:], -identity, identity))
    active = np.concatenate((residuals, lower, -upper)) >= -np.sqrt(np.finfo(float).eps)
    active[:equalities] = True
    multipliers = np.zeros(len(rows))
    indices = np.flatnonzero(active)
    # Drop inequalities whose estimated multipliers have the wrong sign.
    while indices.size:
        prices = np.linalg.lstsq(rows[indices].T, -gradients[0], rcond=None)[0]
        if np.all(prices[equalities:] >= 0):
            multipliers[indices] = prices
            break
        indices = np.delete(indices, equalities + np.argmin(prices[equalities:]))
    weights = multipliers[: len(residuals), None, None]
    hessian: FloatArray = hessians[0] + np.sum(weights * hessians[1:], axis=0)
    return hessian


def _tangent(
    gradient: FloatArray,
    hessian: FloatArray,
    normal: FloatArray,
    residuals: FloatArray,
    jacobian: FloatArray,
    equalities: int,
    lower: FloatArray,
    upper: FloatArray,
    radius: float,
) -> FloatArray:
    """Minimize the Lagrangian model on successive faces of the linearized constraints."""
    identity = np.eye(normal.size)
    rows = np.vstack((jacobian, -identity, identity))
    # Keep equality changes fixed and allow each inequality to use its slack.
    limits = jacobian @ normal
    limits[equalities:] = np.maximum(limits[equalities:], -residuals[equalities:])
    limits = np.concatenate((limits, -lower, upper))
    active = list(range(equalities))
    step = normal.copy()
    tolerance = 64 * np.finfo(float).eps * normal.size
    scales = np.hypot.reduce(rows, axis=1)
    for _ in range(2 * len(rows) + 1):
        # The closest point on this face is orthogonal to its tangent space.
        # This gives the tangential solver the remaining squared radius.
        face = rows[active]
        base = np.linalg.lstsq(face, face @ step, rcond=None)[0]
        target = base + tangential_step(gradient, hessian, face, base, radius)
        direction = target - step
        if direction @ (gradient + 0.5 * (hessian @ (step + target))) < 0:
            rates = rows @ direction
            slack = np.maximum(0.0, limits - rows @ step)
            blocking = rates > slack + tolerance * scales * radius
            blocking[active] = False
            candidates = np.flatnonzero(blocking)
            if candidates.size:
                fractions = slack[candidates] / rates[candidates]
                first = int(np.argmin(fractions))
                step += fractions[first] * direction
                active.append(int(candidates[first]))
                continue
            step = target
        # A face minimizer can still descend into the box. A negative
        # multiplier identifies a blocking row that should be released.
        if len(active) == equalities or np.hypot.reduce(step) >= (1 - tolerance) * radius:
            break
        residual = gradient + hessian @ step
        prices = np.linalg.lstsq(face.T, -residual, rcond=None)[0] * scales[active]
        release = equalities + int(np.argmin(prices[equalities:]))
        if prices[release] >= -tolerance * np.hypot.reduce(residual):
            break
        active.pop(release)
    return np.clip(step, lower, upper) - normal


def _split_step(
    center: _Sample,
    gradients: FloatArray,
    hessians: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    radius: float,
    penalty: float,
) -> tuple[FloatArray, FloatArray, FloatArray, float, float]:
    """Predict the merit reduction and correct curvature missed by linearization."""
    residuals = center.residuals
    equalities = center.constraints.equality.shape[1]
    gradient, jacobian = gradients[0], gradients[1:]
    hessian = _lagrangian(gradients, hessians, equalities, residuals, lower, upper)
    normal = _normal(residuals, jacobian, equalities, lower, upper, radius)
    tangent = _tangent(
        gradient, hessian, normal, residuals, jacobian, equalities, lower, upper, radius
    )
    step = normal + tangent
    linear = residuals + jacobian @ step
    gain = center.violation - _violation(linear, equalities)
    # Avoid an unbounded price for changes at the level of rounding noise.
    if abs(gain) <= 64 * np.finfo(float).eps * center.violation:
        gain = 0.0
    change = float(step @ (gradient + 0.5 * (hessian @ step)))
    penalty, predicted = merit_prediction(change, gain, penalty)

    # A tangent to a curved equality can leave the surface by order ||step||².
    # Use the constraint quadratics to estimate that error before calling the user.
    if len(residuals) and np.hypot.reduce(tangent) > np.hypot.reduce(normal):
        quadratic = linear + 0.5 * ((hessians[1:] @ step) @ step)
        if _violation(quadratic, equalities) > _violation(linear, equalities):
            correction = _normal(
                quadratic,
                jacobian,
                equalities,
                lower - step,
                upper - step,
                0.5 * np.hypot.reduce(step),
            )
            step = step + correction
            length = np.hypot.reduce(step)
            if length > radius:
                step *= radius / length
    if not np.isfinite(predicted) or not np.isfinite(penalty):
        raise FloatingPointError("The merit prediction is nonfinite.")
    return normal, tangent, step, penalty, predicted


@account_evaluations
def _cobyqa(
    problem: OptimizationProblem, *, options: CobyqaOptions
) -> ConstrainedOptimizationResult:
    """Update the models and trust region under the combined evaluation cap."""
    problem.require_continuous("cobyqa")
    if len(problem.initial_design) != 1:
        raise ValueError("cobyqa requires exactly one initial design.")
    start: FloatArray = problem.initial_design[0]
    free = np.flatnonzero(problem.bounds.lower < problem.bounds.upper)
    lower, upper = problem.bounds.lower[free], problem.bounds.upper[free]
    count = _point_count(free.size, options.n_interpolation_points)
    rho = delta = options.initial_radius
    penalty = 1.0
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    history: list[CobyqaIteration] = []
    subproblems = 0
    center: _Sample | None = None
    initial_value = np.nan
    status, message = OptimizationStatus.MAX_ITERATIONS, "Reached max_iterations."

    def expand(point: FloatArray) -> FloatArray:
        """Restore fixed coordinates before an evaluation."""
        design = start.copy()
        design[free] = point
        return design

    try:
        center = _observe(evaluator, start)
        initial_value = center.value
        if not np.isfinite(initial_value):
            raise FloatingPointError("The initial merit is nonfinite.")
        samples = [center]
        if not free.size:
            status, message = OptimizationStatus.CONVERGED, "All coordinates are fixed."
        elif options.max_iterations:
            points = _box_samples(start[free], lower, upper, rho, count)
            if np.unique(points, axis=0).shape[0] < count:
                raise _RoundedStepError("The initial interpolation points coincide.")
            for point in points[1:]:
                sample = _observe(evaluator, expand(point))
                if not np.isfinite(sample.value):
                    raise FloatingPointError("An interpolation value is nonfinite.")
                samples.append(sample)
                if sample.rank(penalty) < center.rank(penalty):
                    center = sample
            models = _InterpolationSet(points, center.point[free])

        previous: FloatArray | None = None
        failed = False
        iterations = options.max_iterations if free.size else 0
        for iteration in range(1, iterations + 1):
            old_rho, old_delta = rho, delta
            origin = models.origin
            starting_point = center.point
            data = np.array([np.append(s.value, s.residuals) for s in samples])
            fits = [
                models.fit(column, None if previous is None else previous[i])
                for i, column in enumerate(data.T)
            ]
            gradients = np.array([fit.gradient for fit in fits])
            hessians = np.array([fit.hessian for fit in fits])
            previous = hessians
            retained = np.array([s.point for s in samples]) if options.retain_model else None
            kind: Literal["trust-region", "geometry", "recenter", "reduce-radius", "converged"]
            kind = "reduce-radius"
            trial: FloatArray | None = None
            index: int | None = None
            predicted: float | None = None
            ratio: float | None = None
            normal = tangent = None
            accepted = False

            with np.errstate(over="raise", invalid="raise", divide="raise"):
                # Large differences in sample spacing can destroy rank even
                # when the new point has a useful replacement denominator.
                distances = np.hypot.reduce(models.points - origin, axis=1)
                farthest = int(np.argmax(distances))
                if not failed and distances[farthest] <= 10 * delta:
                    subproblems += 1
                    normal, tangent, step, penalty, prediction = _split_step(
                        center, gradients, hessians, lower - origin, upper - origin, delta, penalty
                    )
                    length = float(np.hypot.reduce(step))
                    # A zero constraint gradient can hide a feasible sample.
                    # Use its observed gain when the linear model stalls.
                    if length == 0 and not center.constraints.feasible()[0]:
                        nearest = min(samples, key=lambda s: (s.violation, s.value))
                        if nearest.violation < 0.5 * center.violation:
                            penalty, _ = merit_prediction(
                                float(np.subtract(nearest.value, center.value)),
                                center.violation - nearest.violation,
                                penalty,
                            )
                            if not np.isfinite(penalty):
                                raise FloatingPointError("The merit penalty is nonfinite.")
                    best = min(samples, key=lambda s: s.rank(penalty))
                    if best is not center:
                        # An increased penalty can favor another sample.
                        center = best
                        models = models.shifted(center.point[free])
                        kind = "recenter"
                    elif prediction > 0 and length >= 0.5 * rho:
                        candidate = _bounded_point(origin, step, lower, upper)
                        if np.array_equal(candidate, origin):
                            raise _RoundedStepError("The trust step rounded to the center.")
                        pivot = _replacement_index(models, candidate, delta, samples.index(center))
                        if pivot is None and distances[farthest] <= 2 * rho:
                            raise FloatingPointError("The trust-region update lost rank.")
                        if pivot is not None:
                            index, _ = pivot
                            trial = candidate
                            kind = "trust-region"
                            predicted = prediction
                    else:
                        delta = max(rho, 0.1 * delta)

                if kind == "reduce-radius":
                    # Localize the interpolation set before claiming that
                    # the current resolution has exhausted useful steps.
                    if distances[farthest] > 2 * rho:
                        subproblems += 1
                        radius = max(rho, min(0.5 * delta, 0.1 * distances[farthest]))
                        trial, denominator = _altmov(models, farthest, radius, lower, upper)
                        if np.array_equal(trial, origin):
                            raise _RoundedStepError("The geometry step rounded to the center.")
                        if denominator <= np.finfo(float).eps:
                            raise FloatingPointError("The geometry update lost rank.")
                        index = farthest
                        kind = "geometry"
                    elif rho > options.final_radius:
                        rho, delta = _next_radius(rho, options.final_radius)
                    else:
                        kind = "converged"
                        if not failed and prediction > 0:
                            candidate = _bounded_point(origin, step, lower, upper)
                            if not np.array_equal(candidate, origin):
                                trial = candidate
                                predicted = prediction

            failed = False
            if trial is not None:
                sample = _observe(evaluator, expand(trial))
                if not np.isfinite(sample.value):
                    raise FloatingPointError("The trial merit is nonfinite.")
                before, after = center.rank(penalty), sample.rank(penalty)
                accepted = after < before
                if accepted:
                    center = sample
                if predicted is not None:
                    ratio = (before[0] - after[0]) / predicted
                    if not np.isfinite(ratio):
                        raise FloatingPointError("The merit reduction ratio is nonfinite.")
                    delta = _next_trust_radius(rho, delta, length, ratio)
                    failed = ratio <= 0 and length <= 1.5 * rho
                if index is not None:
                    samples[index] = sample
                    models = models.replace(index, trial, center.point[free])

            history.append(
                CobyqaIteration(
                    iteration=iteration,
                    point=center.point,
                    objective_value=center.value,
                    constraints=center.constraints,
                    radius=old_rho,
                    trust_radius=old_delta,
                    step_kind=kind,
                    penalty=penalty,
                    normal_step=normal,
                    tangential_step=tangent,
                    trial_point=None if trial is None else expand(trial),
                    predicted_reduction=predicted,
                    reduction_ratio=ratio,
                    accepted=accepted,
                    model_center=starting_point,
                    interpolation_points=retained,
                    model_gradients=gradients if options.retain_model else None,
                    model_hessians=hessians if options.retain_model else None,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if kind == "converged":
                status = OptimizationStatus.CONVERGED
                message = "The local models reached the final resolution."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"Evaluation budget denied a {error.callback_kind} batch."
    except _RoundedStepError as error:
        status, message = OptimizationStatus.NO_REPRESENTABLE_PROGRESS, str(error)
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        status, message = OptimizationStatus.NUMERICAL_ERROR, str(error)

    return ConstrainedOptimizationResult(
        problem=problem,
        point=start if center is None else center.point,
        objective_value=np.nan if center is None else center.value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(subproblems=subproblems),
        initial_point=start,
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=None if center is None else center.constraints,
    )
