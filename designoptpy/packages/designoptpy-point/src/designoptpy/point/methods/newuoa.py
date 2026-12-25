# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Powell's NEWUOA method for unconstrained optimization without derivatives.

A full quadratic model needs a sample for every coefficient. NEWUOA
can start with fewer samples. Many Hessians then fit the same observations.
At each update, the method interpolates the new set with the smallest
change in the Hessian's Frobenius norm. This preserves curvature information
that the current samples cannot determine. The first fit starts from zero
curvature. See :mod:`designoptpy.point.methods._interpolation_models`.

The trust-region subproblem asks for a small model value within distance
delta of the best sample. Powell's approximate solver (TRSAPP) uses
conjugate gradients. It truncates the search at the sphere and can then
improve the step along a circle on that sphere. Agreement between the
predicted and observed decreases controls delta.

The resolution rho sets a lower limit on delta. A short step or a failed
prediction at this scale can mean that distant samples bias the model.
A geometry step moves such a sample closer. It maximizes the magnitude of
the sample's Lagrange polynomial. This polynomial is one at that sample
and zero at the others. Its squared value gives a lower bound on Powell's
update denominator. A small denominator warns that a replacement may lose
independent interpolation conditions and also prompts a geometry step.
Once the samples are local, the method can reduce rho and refine the model.

The method assumes a smooth, deterministic objective and comparable scales
on all coordinates. It accepts no bounds or constraints. The final resolution
measures the scale explored near the best sample. It cannot certify
stationarity or exclude a better minimum elsewhere.

References
----------
M. J. D. Powell (2006), The NEWUOA software for unconstrained optimization
without derivatives.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 2)**2 + (x[:, 1] + 1)**2,
...     [0, 0], [-np.inf, -np.inf], [np.inf, np.inf])
>>> result = newuoa(problem)
>>> result.success and bool(np.allclose(result.point, [2, -1], atol=1e-6))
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
class NewuoaOptions(ImmutableArrayRecord):
    """Controls for :func:`newuoa`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Initial sample spacing and trust radius in design units. Finite and positive.
    final_radius : float, default=1e-6
        Target resolution in design units. Positive and at most ``initial_radius``.
    n_interpolation_points : int | None, default=None
        Sample count from n + 2 to (n + 1)(n + 2)/2 for n coordinates.
        None selects 2n + 1, which fits the initial diagonal curvature.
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
class NewuoaIteration(IterationRecord):
    """One NEWUOA decision and the best observation after that decision.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    radius : float
        Resolution rho before the step.
    trust_radius : float
        Trust radius delta before the step.
    step_kind : str
        "trust-region", "geometry", "reduce-radius" or "converged".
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
        Best design before the step, shape (n,).
    interpolation_points : FloatArray | None
        Sample designs before the step, shape (m, n). None unless ``retain_model``.
    interpolation_values : FloatArray | None
        Sample merits before the step, shape (m,). None unless ``retain_model``.
    model_gradient : FloatArray | None
        Model gradient at the center, shape (n,). None unless ``retain_model``.
    model_hessian : FloatArray | None
        Model Hessian before the step, shape (n, n). None unless ``retain_model``.
    """

    radius: float
    trust_radius: float
    step_kind: Literal["trust-region", "geometry", "reduce-radius", "converged"]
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


def newuoa(
    problem: OptimizationProblem, *, options: NewuoaOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a smooth unconstrained objective with quadratic interpolation.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one starting design, unbounded coordinates and
        no constraints. The objective returns one finite row per design.
    options : NewuoaOptions | None
        None uses ``NewuoaOptions()``.

    Returns
    -------
    ConstrainedOptimizationResult
        Best observation. CONVERGED requires a short or unsuccessful step at
        the final resolution with all samples within twice that radius.
        A distinct final short step gets one last evaluation. This does not prove stationarity.
        ``counts.subproblems`` counts trust-region and geometry searches.

    Raises
    ------
    TypeError, ValueError
        The options, problem or callback results violate their contracts.
    """
    options = NewuoaOptions() if options is None else options
    if not isinstance(options, NewuoaOptions):
        raise TypeError("options must be NewuoaOptions.")
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_newuoa(capped, options=options), problem=problem)


class _RoundedStepError(ArithmeticError):
    """A required sample cannot be represented in the current coordinates."""


def _trsapp(model: _Polynomial, delta: float) -> FloatArray:
    """Truncate conjugate gradients and refine a boundary step along great circles."""
    # Solve on the unit ball. A common model scale keeps squared gradients in range.
    gradient = model.gradient
    hessian = delta * model.hessian
    scale = max(np.max(np.abs(gradient)), np.max(np.abs(hessian)))
    step = np.zeros_like(gradient)
    if not np.any(gradient):
        return step
    gradient = gradient / scale
    hessian = hessian / scale
    residual = gradient
    direction = -residual
    initial_norm = np.hypot.reduce(gradient)
    reduction = 0.0
    remaining_iterations = iter(range(gradient.size))
    for _ in remaining_iterations:
        unit = direction / np.hypot.reduce(direction)
        slope = float(residual @ unit)
        if slope >= 0:
            return delta * step
        # The positive root of ||step + t * unit|| = 1 limits the line search.
        along = float(step @ unit)
        remaining = max(0.0, 1 - float(step @ step))
        boundary = float(np.sqrt(along * along + remaining) - along)
        curvature = float(unit @ (hessian @ unit))
        if curvature * boundary <= -slope:
            step += boundary * unit
            break
        length = -slope / curvature
        step += length * unit
        gain = -0.5 * length * slope
        reduction += gain
        updated = gradient + hessian @ step
        norm = np.hypot.reduce(updated)
        if gain <= 0.01 * reduction or norm <= 0.01 * initial_norm:
            return delta * step
        direction = -updated + (norm / np.hypot.reduce(residual)) ** 2 * direction
        residual = updated
    else:
        return delta * step

    # On a sphere the tangential gradient gives a direction of descent.
    # Sample the circle and refine its best angle by parabolic interpolation.
    for _ in remaining_iterations:
        product = hessian @ step
        residual = gradient + product
        tangent = (step @ residual) * step - residual
        norm = np.hypot.reduce(tangent)
        if norm <= 0.01 * np.hypot.reduce(residual):
            break
        tangent /= norm
        spacing = 2 * np.pi / 50
        angles = spacing * np.arange(50)
        cosine, sine = np.cos(angles), np.sin(angles)
        changes = (
            cosine * (gradient @ step)
            + sine * (gradient @ tangent)
            + 0.5 * cosine**2 * (step @ product)
            + cosine * sine * (tangent @ product)
            + 0.5 * sine**2 * (tangent @ (hessian @ tangent))
        )
        best = int(np.argmin(changes))
        left = changes[best - 1] - changes[best]
        right = changes[(best + 1) % len(angles)] - changes[best]
        if left + right == 0:
            break
        angle = spacing * (best + 0.5 * (left - right) / (left + right))
        candidate = np.cos(angle) * step + np.sin(angle) * tangent
        change = float(candidate @ (gradient + 0.5 * (hessian @ candidate)))
        if change >= changes[0]:
            break
        step = candidate
        if changes[0] - change <= -0.01 * change:
            break
    return delta * step


@account_evaluations
def _newuoa(
    problem: OptimizationProblem, *, options: NewuoaOptions
) -> ConstrainedOptimizationResult:
    """Run the two-radius search under the shared callback budget."""
    problem.require_continuous("newuoa")
    if len(problem.initial_design) != 1:
        raise ValueError("newuoa requires exactly one initial design.")
    if problem.has_constraints:
        raise ValueError("newuoa does not accept linear or nonlinear constraints.")
    if np.isfinite(problem.bounds.lower).any() or np.isfinite(problem.bounds.upper).any():
        raise ValueError("newuoa requires unbounded coordinates and rejects finite bounds.")
    start = problem.initial_design[0]
    count = _point_count(start.size, options.n_interpolation_points)
    rho = delta = options.initial_radius
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    history: list[NewuoaIteration] = []
    completed = subproblems = 0
    best: ObjectiveEvaluation | None = None
    initial_value = np.nan
    status, message = OptimizationStatus.MAX_ITERATIONS, "Reached max_iterations."
    try:
        # Keep each admitted observation if the budget interrupts initialization.
        best = evaluator.evaluate(start)[1][0]
        initial_value = best.objective
        best_index = 0
        if options.max_iterations:
            first = np.full_like(start, rho)
            points = _initial_points(start, first, -first, count)
            values = np.empty(count)
            values[0] = initial_value
            for row in range(1, count):
                if row == 2 * start.size + 1:
                    # The mixed terms use the better sign on each coordinate axis.
                    better = values[1 + start.size : row] < values[1 : 1 + start.size]
                    first[better] *= -1
                    points[row:] = _initial_points(start, first, -first, count)[row:]
                if np.array_equal(points[row], start):
                    raise _RoundedStepError("The initial radius cannot move a coordinate.")
                observation = evaluator.evaluate(points[row])[1][0]
                values[row] = observation.objective
                if observation.objective < best.objective:
                    best = observation
                    best_index = row
            if not np.isfinite(values).all():
                raise FloatingPointError("Quadratic interpolation needs finite sample merits.")
            models = _InterpolationSet(points, best.point)
        previous_hessian = None
        failed_at_resolution = False

        for iteration in range(1, options.max_iterations + 1):
            # Interpolate with the least Frobenius-norm change in curvature.
            model = models.fit(values, previous_hessian)
            previous_hessian = model.hessian
            old_rho, old_delta = rho, delta
            index: int | None = None
            denominator: float | None = None
            ratio: float | None = None
            step: FloatArray | None = None
            trial: FloatArray | None = None
            kind: Literal["trust-region", "geometry", "reduce-radius", "converged"]
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                distances = np.hypot.reduce(models.points - best.point, axis=1)
                farthest = int(np.argmax(distances))
                far = float(distances[farthest])

                # After an unsuccessful step at the resolution limit, first
                # check the local model geometry before trying a finer scale.
                if not failed_at_resolution:
                    step = _trsapp(model, delta)
                    subproblems += 1
                    length = min(delta, float(np.hypot.reduce(step)))
                    if length < 0.5 * rho:
                        delta = max(rho, 0.1 * delta)
                    else:
                        trial = best.point + step
                        if np.array_equal(trial, best.point):
                            raise _RoundedStepError("The trust step rounded to the center.")
                        pivot = _replacement_index(models, trial, delta, best_index)
                        if pivot is not None:
                            index, denominator = pivot

                if index is not None:
                    kind = "trust-region"
                elif trial is not None or far > 2 * rho:
                    # An unreliable denominator or a distant sample calls
                    # for a fresh observation in a better geometric position.
                    kind = "geometry"
                    index = farthest
                    radius = max(rho, min(0.5 * delta, 0.1 * far))
                    trial = models.geometry_point(index, radius)
                    subproblems += 1
                    if np.any(np.all(models.points == trial, axis=1)):
                        raise _RoundedStepError("The geometry step duplicated a sample.")
                    denominator = float(models.denominators(trial)[index])
                    if denominator <= np.finfo(float).eps:
                        raise FloatingPointError("The geometry step has a small denominator.")
                elif rho > options.final_radius:
                    kind = "reduce-radius"
                    rho, delta = _next_radius(rho, options.final_radius)
                else:
                    kind = "converged"
                    # At the final resolution, test the last short step once.
                    if step is not None and np.any(best.point + step != best.point):
                        trial = best.point + step

            failed_at_resolution = False
            trial_value = None
            if trial is not None:
                previous = best
                observation = evaluator.evaluate(trial)[1][0]
                trial_value = observation.objective
                if not np.isfinite(trial_value):
                    raise FloatingPointError("Quadratic interpolation needs a finite trial merit.")
                if trial_value < previous.objective:
                    best = observation
                    if index is not None:
                        best_index = index
                if kind == "trust-region":
                    displacement = trial - previous.point
                    predicted = -model.change(displacement)
                    if predicted <= 0:
                        raise FloatingPointError("The trust step predicts no decrease.")
                    ratio = (previous.objective - trial_value) / predicted
                    if not np.isfinite(ratio):
                        raise FloatingPointError("The reduction ratio is not finite.")
                    delta = _next_trust_radius(rho, delta, length, ratio)
                    failed_at_resolution = ratio <= 0 and length <= rho

            history.append(
                NewuoaIteration(
                    iteration=iteration,
                    point=best.point,
                    objective_value=best.objective,
                    evaluation=best,
                    radius=old_rho,
                    trust_radius=old_delta,
                    step_kind=kind,
                    trial_point=trial,
                    trial_objective_value=trial_value,
                    reduction_ratio=ratio,
                    replaced_index=index,
                    denominator=denominator,
                    model_center=model.origin,
                    interpolation_points=models.points if options.retain_model else None,
                    interpolation_values=values if options.retain_model else None,
                    model_gradient=model.gradient if options.retain_model else None,
                    model_hessian=model.hessian if options.retain_model else None,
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
                models = models.replace(index, trial, best.point)
                values[index] = trial_value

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
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=subproblems),
        initial_point=start,
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=None if best is None else best.constraints,
    )
