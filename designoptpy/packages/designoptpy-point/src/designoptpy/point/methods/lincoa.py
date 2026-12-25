# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Linearly constrained optimization by quadratic approximation (LINCOA).

Powell's method models a smooth deterministic objective from function values.
Each new quadratic interpolates the samples with the smallest change in the
Hessian's Frobenius norm. This preserves curvature information when there
are fewer samples than coefficients. The first fit starts from zero curvature.
See :mod:`designoptpy.point.methods._interpolation_models`.

A trust step seeks a lower model value in a ball about the best feasible
sample. Conjugate gradients search the null space of the active constraints.
A new blocking constraint truncates the step and joins the active set.
A negative multiplier can release a constraint to allow further descent.
The method restarts conjugate gradients after each change. The trust sphere
also truncates the search, including along directions of negative curvature.

Agreement between predicted and observed decreases controls the trust
radius delta. The resolution rho sets a lower limit on delta. When progress
slows, distant samples can distort the local model. A geometry step replaces
a sample where its Lagrange polynomial has large magnitude. This polynomial
equals one at the sample and zero at all others. A large magnitude helps
preserve independent interpolation conditions. Once the samples are local,
the method can reduce rho and refine the model.

Initialization and geometry steps can cross linear constraints to learn
curvature normal to an active face. These samples can become the center
only if they meet the linear constraints without a tolerance allowance.
This keeps off-face samples from biasing the center as rho shrinks.
Trust steps allow the specified tolerance for roundoff. All evaluations
respect the box. The method works best with comparable coordinate scales.
The last resolution measures the scale of the local search. It cannot
certify stationarity.

References
----------
M. J. D. Powell (2015), On fast trust region methods for quadratic models
with linear constraints.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import LinearConstraints, OptimizationProblem
>>> limit = LinearConstraints(2, np.array([[1., 1.]]), np.array([1.]))
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: np.sum((x - 1)**2, axis=1), [0, 0], [0, 0], [2, 2],
...     linear_constraints=limit)
>>> result = lincoa(problem)
>>> result.success and bool(np.allclose(result.point, [0.5, 0.5], atol=2e-6))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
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
from designoptpy.point.problem import LinearConstraints, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedIteration,
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class LincoaOptions(ImmutableArrayRecord):
    """Controls for :func:`lincoa`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Initial sample spacing and trust radius in design units. Finite and positive.
    final_radius : float, default=1e-6
        Target resolution in design units. Positive and at most ``initial_radius``.
        Tradeoff: a larger radius saves evaluations but can miss nearby improvements.
    n_interpolation_points : int | None, default=None
        Sample count from n + 2 to (n + 1)(n + 2)/2 for n free coordinates.
        None selects 2n + 1, which fits the initial diagonal curvature.
        A fixed box requires None because it needs no model.
        Tradeoff: fewer points save evaluations but can miss curvature.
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
        Scalarization and optional constraint terms. Sample merits must be finite.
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
class LincoaIteration(ConstrainedIteration):
    """One LINCOA decision and the best feasible observation after that decision.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    radius : float
        Resolution rho before the step.
    trust_radius : float
        Trust radius delta before the step.
    step_kind : str
        "trust-region", "geometry", "reduce-radius" or "converged".
    active_set_changes : int
        Number of rows added or released during the trust search, including bounds.
    trial_point : FloatArray | None
        Evaluated design of shape (n,), or None without a new observation.
    trial_objective_value : float | None
        Merit at that design, or None without a trial.
    reduction_ratio : float | None
        Actual decrease divided by predicted decrease for a trust-region step only.
    replaced_index : int | None
        Zero-based row removed from the interpolation set, or None without replacement.
    denominator : float | None
        Powell's update denominator for that row, or None without replacement.
    model_center : FloatArray
        Free coordinates of the best design before the step, shape (k,).
    interpolation_points : FloatArray | None
        Free coordinates of each sample, shape (m, k). None unless ``retain_model``.
    interpolation_values : FloatArray | None
        Sample merits before the step, shape (m,). None unless ``retain_model``.
    model_gradient : FloatArray | None
        Model gradient at the center, shape (k,). None unless ``retain_model``.
    model_hessian : FloatArray | None
        Model Hessian before the step, shape (k, k). None unless ``retain_model``.
    """

    radius: float
    trust_radius: float
    step_kind: Literal["trust-region", "geometry", "reduce-radius", "converged"]
    active_set_changes: int
    trial_point: FloatArray | None
    trial_objective_value: float | None
    reduction_ratio: float | None
    replaced_index: int | None
    denominator: float | None
    model_center: FloatArray
    interpolation_points: FloatArray | None
    interpolation_values: FloatArray | None
    model_gradient: FloatArray | None
    model_hessian: FloatArray | None


def lincoa(
    problem: OptimizationProblem, *, options: LincoaOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a linearly constrained objective with quadratic interpolation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous design feasible under the linear constraint tolerances.
        Bounds may be infinite or fixed. Linear equalities and inequalities
        are optional. Nonlinear constraints are unsupported. The objective
        must return one finite row per design throughout the box, including
        outside the linear constraints during initialization and geometry steps.
    options : LincoaOptions | None
        None uses ``LincoaOptions()``.

    Returns
    -------
    ConstrainedOptimizationResult
        Best feasible center and its constraint residuals. CONVERGED
        requires a short or unsuccessful step at the final resolution
        with all samples within twice that radius.
        A distinct final short step gets one last evaluation. A fixed box
        starts at the final radius. Convergence does not prove stationarity.
        NO_REPRESENTABLE_PROGRESS can mean that rounding prevents a
        feasible step. An unreliable model gives NUMERICAL_ERROR.
        ``counts.subproblems`` counts trust-region and geometry searches.

    Raises
    ------
    TypeError, ValueError
        The options, problem, starting feasibility or callback results violate their contracts.
    """
    options = LincoaOptions() if options is None else options
    if not isinstance(options, LincoaOptions):
        raise TypeError("options must be LincoaOptions.")
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_lincoa(capped, options=options), problem=problem)


class _RoundedStepError(ArithmeticError):
    """A required sample cannot be represented in the current coordinates."""


def _box_samples(
    start: FloatArray, lower: FloatArray, upper: FloatArray, radius: float, count: int
) -> FloatArray:
    """Use one-sided axis pairs if the start lies close to a bound."""
    with np.errstate(over="ignore"):
        down, up = start - lower, upper - start
    sign = np.where(up >= down, 1.0, -1.0)
    near = np.minimum(up, down)
    far = np.maximum(up, down)
    one_sided = near < 0.5 * np.minimum(radius, far)
    first = sign * np.minimum(radius, np.where(one_sided, far / 2, far))
    second = np.where(one_sided, 2 * first, -sign * np.minimum(radius, near))
    return np.clip(_initial_points(start, first, second, count), lower, upper)


def _geometry_trial(
    models: _InterpolationSet, index: int, radius: float, lower: FloatArray, upper: FloatArray
) -> FloatArray:
    """Compare clipped cardinal extrema with points on the old sample's ray."""
    center = models.origin
    extremum = models.geometry_point(index, radius)
    if np.all((extremum >= lower) & (extremum <= upper)):
        return extremum

    # Clipping the extremum can erase the step. The cardinal along the ray
    # to the old sample is a nonzero quadratic with at most one other root.
    offset = models.points[index] - center
    offset *= min(1.0, radius / np.hypot.reduce(offset))
    directions = np.array([extremum - center, center - extremum, offset])
    candidates = np.clip(center + np.vstack((directions, 0.5 * directions)), lower, upper)
    polynomial = models.lagrange(index)
    trial: FloatArray = max(candidates, key=lambda x: abs(polynomial.value(x)))
    return trial


def _trust_step(
    model: _Polynomial,
    delta: float,
    normals: FloatArray,
    slack: FloatArray,
) -> tuple[FloatArray, int]:
    """Minimize the model approximately under normals @ step <= slack."""
    # A common scale protects the conjugate gradient recurrence. Work in
    # units of delta so a sphere of radius one limits each line search.
    gradient = model.gradient
    hessian = delta * model.hessian
    scale = max(np.max(np.abs(gradient)), np.max(np.abs(hessian)))
    step = np.zeros_like(gradient)
    if not np.any(gradient):
        return step, 0
    gradient = gradient / scale
    hessian = hessian / scale
    lengths = np.hypot.reduce(normals, axis=1)
    nearby = (lengths > 0) & (slack < delta * lengths)
    normals = normals[nearby] / lengths[nearby, None]
    slack = np.maximum(0.0, slack[nearby]) / lengths[nearby] / delta
    active: list[int] = []
    tolerance = 64 * np.finfo(float).eps * step.size

    for changes in range(10 * (step.size + len(normals))):
        # The trailing columns of Q span the null space of the active rows.
        basis, triangular = np.linalg.qr(normals[active].T, mode="complete")
        rank = len(active)
        tangent = basis[:, rank:]
        residual = gradient + hessian @ step
        projected = tangent.T @ residual
        direction = -projected
        blocker = None

        for _ in range(tangent.shape[1]):
            norm = np.hypot.reduce(projected)
            if norm <= tolerance * np.hypot.reduce(residual):
                break
            unit = tangent @ (direction / np.hypot.reduce(direction))
            slope = float(residual @ unit)
            if slope >= 0.0:
                break
            # Intersect the ray with the sphere and stop earlier if the
            # model turns uphill or an inactive constraint blocks the ray.
            along = float(step @ unit)
            remaining = max(0.0, 1.0 - float(step @ step))
            boundary = float(np.sqrt(along * along + remaining) - along)
            curvature = float(unit @ (hessian @ unit))
            length = boundary if curvature * boundary <= -slope else -slope / curvature
            rates = normals @ unit
            rates[active] = 0.0
            slack_left = np.maximum(0.0, slack - normals @ step)
            blocking = np.flatnonzero((rates > tolerance) & (length * rates > slack_left))
            if blocking.size:
                distances = slack_left[blocking] / rates[blocking]
                first = int(np.argmin(distances))
                blocker = int(blocking[first])
                step += distances[first] * unit
                break
            step += length * unit
            if length == boundary:
                return delta * step, changes
            residual = gradient + hessian @ step
            projected = tangent.T @ residual
            beta = (np.hypot.reduce(projected) / norm) ** 2
            direction = -projected + beta * direction

        if blocker is not None:
            active.append(blocker)
            continue
        if not active:
            return delta * step, changes
        # A negative multiplier means that leaving this face permits descent.
        multipliers = np.linalg.solve(triangular[:rank], -basis[:, :rank].T @ residual)
        release = int(np.argmin(multipliers))
        if multipliers[release] >= -tolerance * np.hypot.reduce(residual):
            return delta * step, changes
        active.pop(release)
    raise FloatingPointError("The trust-region active set did not stabilize.")


def _trust_trial(
    model: _Polynomial,
    delta: float,
    rho: float,
    center: ObjectiveEvaluation,
    free: IntArray,
    lower: FloatArray,
    upper: FloatArray,
    linear: LinearConstraints | None,
) -> tuple[FloatArray, int]:
    """Combine the linear constraints and bounds, then check the rounded step."""
    identity = np.eye(free.size)
    normals = np.vstack((-identity, identity))
    with np.errstate(over="ignore"):
        slack = np.concatenate((model.origin - lower, upper - model.origin))
    if linear is not None:
        assert center.constraints is not None
        inequality = np.asarray(linear.inequality_matrix)[:, free]
        equality = np.asarray(linear.equality_matrix)[:, free]
        # An equality blocks motion in either direction. A pair with zero
        # slack keeps the initial residual unchanged up to roundoff.
        normals = np.vstack((normals, inequality, equality, -equality))
        slack = np.concatenate(
            (slack, -center.constraints.inequality[0], np.zeros(2 * len(equality)))
        )
    step, changes = _trust_step(model, delta, normals, slack)
    trial = center.point.copy()
    trial[free] = np.clip(model.origin + step, lower, upper)
    if linear is not None:
        # A zero tolerance can reject even a one-bit rounding error. Correct
        # the worst row along a coordinate with a large coefficient, then
        # check all rows again before spending an objective evaluation.
        for attempt in range(2 * free.size + 1):
            residuals = linear.evaluate(trial)
            if residuals.feasible()[0]:
                break
            errors = np.concatenate(
                (residuals.inequality[0], residuals.equality[0], -residuals.equality[0])
            )
            worst = int(np.argmax(errors))
            row = normals[2 * free.size + worst]
            columns = np.flatnonzero(row)
            if not columns.size:
                raise _RoundedStepError("A fixed linear constraint is violated.")
            axis = columns[np.argsort(-abs(row[columns]))[attempt % len(columns)]]
            value = trial[free[axis]]
            corrected = value - errors[worst] / row[axis]
            if value == corrected:
                corrected = np.nextafter(value, -np.copysign(np.inf, row[axis]))
            trial[free[axis]] = np.clip(corrected, lower[axis], upper[axis])
        else:
            raise _RoundedStepError("The rounded trust step violates a linear constraint.")
    if np.hypot.reduce(trial[free] - model.origin - step) > np.sqrt(np.finfo(float).eps) * rho:
        raise _RoundedStepError("Rounding changed the trust step.")
    return trial, changes


@account_evaluations
def _lincoa(
    problem: OptimizationProblem, *, options: LincoaOptions
) -> ConstrainedOptimizationResult:
    """Run the two-radius search under the shared callback budget."""
    problem.require_continuous("lincoa")
    if len(problem.initial_design) != 1:
        raise ValueError("lincoa requires exactly one initial design.")
    if problem.constraints is not None:
        raise ValueError("lincoa does not accept nonlinear constraints.")
    linear = problem.linear_constraints
    start = problem.initial_design[0]
    if linear is not None and not linear.evaluate(start).feasible()[0]:
        raise ValueError("lincoa requires a feasible initial design.")
    free = np.flatnonzero(problem.bounds.lower < problem.bounds.upper)
    lower = problem.bounds.lower[free]
    upper = problem.bounds.upper[free]
    count = _point_count(free.size, options.n_interpolation_points)
    rho = delta = options.initial_radius if free.size else options.final_radius
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    history: list[LincoaIteration] = []
    completed = subproblems = 0
    best: ObjectiveEvaluation | None = None
    initial_value = np.nan
    status, message = OptimizationStatus.MAX_ITERATIONS, "Reached max_iterations."
    try:
        # Keep each admitted feasible observation if a budget interrupts initialization.
        best = evaluator.evaluate(start)[1][0]
        initial_value = best.objective
        if not np.isfinite(initial_value):
            raise FloatingPointError("The initial merit is nonfinite.")
        best_index = 0
        values = np.empty(count)
        values[0] = initial_value
        models = None
        if options.max_iterations and free.size:
            points = _box_samples(start[free], lower, upper, rho, count)
            for row in range(1, count):
                if np.any(np.all(points[:row] == points[row], axis=1)):
                    raise _RoundedStepError("The initial radius cannot separate the samples.")
                point = start.copy()
                point[free] = points[row]
                observation = evaluator.evaluate(point)[1][0]
                values[row] = observation.objective
                if not np.isfinite(values[row]):
                    raise FloatingPointError("An interpolation merit is nonfinite.")
                assert observation.constraints is not None
                if (
                    observation.constraints.feasible(0.0)[0]
                    and observation.objective < best.objective
                ):
                    best = observation
                    best_index = row
            models = _InterpolationSet(points, best.point[free])
        previous_hessian = None
        failed_at_resolution = False

        for iteration in range(1, options.max_iterations + 1):
            old_rho, old_delta = rho, delta
            index: int | None = None
            denominator: float | None = None
            ratio: float | None = None
            trial: FloatArray | None = None
            candidate: FloatArray | None = None
            kind: Literal["trust-region", "geometry", "reduce-radius", "converged"] = "converged"
            changes = 0
            center = best.point[free]
            model = None
            if models is not None:
                model = models.fit(values, previous_hessian)
                previous_hessian = model.hessian
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    distances = np.hypot.reduce(models.points - center, axis=1)
                    farthest = int(np.argmax(distances))
                    far = float(distances[farthest])

                    # After failure at the current resolution, check geometry
                    # before starting another trust search.
                    if not failed_at_resolution:
                        subproblems += 1
                        candidate, changes = _trust_trial(
                            model, delta, rho, best, free, lower, upper, linear
                        )
                        length = min(delta, float(np.hypot.reduce(candidate[free] - center)))
                        if length < 0.5 * rho:
                            delta = max(rho, 0.1 * delta)
                        else:
                            trial = candidate
                            pivot = _replacement_index(models, trial[free], delta, best_index)
                            if pivot is not None:
                                index, denominator = pivot

                    if index is not None:
                        kind = "trust-region"
                    elif trial is not None or far > 2 * rho:
                        # Only a geometry trial may cross a linear constraint.
                        kind = "geometry"
                        index = farthest
                        radius = max(rho, min(0.5 * delta, 0.1 * far))
                        subproblems += 1
                        point = _geometry_trial(models, index, radius, lower, upper)
                        if np.any(np.all(models.points == point, axis=1)):
                            raise _RoundedStepError("The geometry step duplicated a sample.")
                        denominator = float(models.denominators(point)[index])
                        if denominator <= np.finfo(float).eps:
                            raise FloatingPointError("The geometry denominator is too small.")
                        trial = best.point.copy()
                        trial[free] = point
                    elif rho > options.final_radius:
                        kind = "reduce-radius"
                        rho, delta = _next_radius(rho, options.final_radius)
                    elif candidate is not None and np.any(candidate != best.point):
                        # Test a distinct short step at the final resolution.
                        trial = candidate

            failed_at_resolution = False
            trial_value = None
            if trial is not None:
                previous = best
                observation = evaluator.evaluate(trial)[1][0]
                trial_value = observation.objective
                if not np.isfinite(trial_value):
                    raise FloatingPointError("Quadratic interpolation needs a finite trial merit.")
                assert observation.constraints is not None
                tolerance = 0.0 if kind == "geometry" else None
                if (
                    observation.constraints.feasible(tolerance)[0]
                    and trial_value < previous.objective
                ):
                    best = observation
                    if index is not None:
                        best_index = index
                if kind == "trust-region":
                    assert model is not None
                    displacement = trial[free] - center
                    predicted = -model.change(displacement)
                    if predicted <= 0:
                        raise FloatingPointError("The trust step predicts no decrease.")
                    ratio = (previous.objective - trial_value) / predicted
                    if not np.isfinite(ratio):
                        raise FloatingPointError("The reduction ratio is not finite.")
                    delta = _next_trust_radius(rho, delta, length, ratio)
                    failed_at_resolution = ratio <= 0 and length <= rho

            assert best.constraints is not None
            history.append(
                LincoaIteration(
                    iteration=iteration,
                    point=best.point,
                    objective_value=best.objective,
                    evaluation=best,
                    constraints=best.constraints,
                    active_set_changes=changes,
                    radius=old_rho,
                    trust_radius=old_delta,
                    step_kind=kind,
                    trial_point=trial,
                    trial_objective_value=trial_value,
                    reduction_ratio=ratio,
                    replaced_index=index,
                    denominator=denominator,
                    model_center=center,
                    interpolation_points=models.points
                    if options.retain_model and models is not None
                    else None,
                    interpolation_values=values
                    if options.retain_model and models is not None
                    else None,
                    model_gradient=model.gradient
                    if options.retain_model and model is not None
                    else None,
                    model_hessian=model.hessian
                    if options.retain_model and model is not None
                    else None,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            completed = iteration
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                break
            if kind == "converged":
                status = OptimizationStatus.CONVERGED
                message = "The local model reached the final resolution."
                break

            if index is not None and trial is not None and trial_value is not None:
                assert models is not None
                models = models.replace(index, trial[free], best.point[free])
                values[index] = trial_value

    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"Evaluation budget denied a {error.callback_kind} batch."
    except _RoundedStepError as error:
        status, message = OptimizationStatus.NO_REPRESENTABLE_PROGRESS, str(error)
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        status, message = OptimizationStatus.NUMERICAL_ERROR, str(error)

    return ConstrainedOptimizationResult(
        problem=problem,
        point=start if best is None else best.point,
        objective_value=np.nan if best is None else best.objective,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=subproblems),
        initial_point=start,
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=None if best is None else best.constraints,
    )
