# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Unconstrained optimization by quadratic approximation (UOBYQA).

Powell's method fits a complete quadratic through (n + 1)(n + 2)/2 observations
in n variables. Two displacements along each axis determine slopes and diagonal
curvatures. A displacement along each pair determines the mixed curvatures.
The fit is unique while no nonzero quadratic vanishes at all sample points.

The best observation centers a ball called the trust region. A Moré-Sorensen
step minimizes the model in this ball. Agreement between predicted and observed
decreases controls its radius. A second radius sets the current resolution and
limits how far the trust region can shrink.

Each sample has a Lagrange polynomial equal to one there and zero at all other
samples. Its magnitude at a trial measures how strongly the sample affects the
prediction. Replacement favors large magnitudes and distant samples, since
Taylor errors can grow cubically with distance. After short or unsuccessful
steps, a geometry step brings a distant sample closer. It maximizes the absolute
Lagrange polynomial over the resolution ball to keep the new fit well determined.
This implementation refreshes distant samples before reducing the resolution,
without estimating a bound on third derivatives.

The method assumes a smooth, deterministic objective with no bounds or other
constraints. Variables should have comparable scales because all directions
share one radius. Reaching the final resolution measures local progress and
does not prove stationarity. Noise can dominate the fit at small radii. Updating all
Lagrange polynomials costs O(n^4) per iteration, so UOBYQA suits small n.
The initial dense factorization and periodic rebuilds cost O(n^6).

See M. J. D. Powell (2002), *UOBYQA: unconstrained optimization by quadratic
approximation*, Mathematical Programming 92, 555-582.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] + x[:, 1])**2 + (x[:, 1] - 1)**2,
...     [0, 0], [-np.inf, -np.inf], [np.inf, np.inf])
>>> result = uobyqa(problem)
>>> result.success and bool(np.allclose(result.point, [-1, 1], atol=1e-6))
True
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._interpolation_models import _InterpolationSet
from designoptpy.point.methods._more_sorensen import _more_sorensen_step
from designoptpy.point.methods._quadratic_interpolation import _next_radius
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
class UobyqaOptions(ImmutableArrayRecord):
    """Controls for :func:`uobyqa`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Positive finite starting resolution and trust radius in design units.
    final_radius : float, default=1e-6
        Last resolution in (0, initial_radius].
        Tradeoff: a larger radius can save evaluations but miss nearby improvements.
    max_iterations : int, default=1000
        Maximum iterations after initialization, at least zero. Zero evaluates only the start.
    max_evaluations : int, default=10000
        Maximum objective rows including initialization, at least one.
    retain_model : bool, default=False
        Keep interpolation data and model derivatives. Tradeoff: O(n^3) space per record.
    history_stride : int, default=1
        Keep the first, latest and every kth iteration, with k at least one.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least one. None sets no limit.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization policy for objective rows.
    stop_callback : StopCallback | None, default=None
        Receives every completed iteration before the convergence test. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or lies outside its domain.
    """

    initial_radius: float = 1.0
    final_radius: float = 1e-6
    max_iterations: int = 1000
    max_evaluations: int = 10_000
    retain_model: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate radii, limits and diagnostics."""
        _normalize_real_fields(self)
        if not 0 < self.initial_radius < np.inf:
            raise ValueError("initial_radius must be finite and positive.")
        if not 0 < self.final_radius <= self.initial_radius:
            raise ValueError("final_radius must lie in (0, initial_radius].")
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not isinstance(self.retain_model, bool):
            raise TypeError("retain_model must be a boolean.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class UobyqaIteration(IterationRecord):
    """One UOBYQA decision and the best observation after it.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    radius, trust_radius : float
        Resolution and trust radius before the decision, in design units.
    step_kind : str
        "trust-region" tests a model minimum. "geometry" moves a distant sample.
        "reduce-radius" refines the resolution. "converged" marks the final resolution test.
    trial_point, trial_objective_value : FloatArray | None, float | None
        Evaluated design of shape (n,) and merit. Both are None without a new observation.
    reduction_ratio : float | None
        Observed decrease divided by predicted decrease for a trust-region trial.
        None for other decisions.
    replaced_index : int | None
        Zero-based sample row replaced, or None without a replacement.
    denominator : float | None
        Squared Lagrange value of the replaced row at the trial, or None without replacement.
    model_center : FloatArray
        Best design before this decision, shape (n,).
    interpolation_points, interpolation_values : FloatArray | None
        Sample rows and merits before this decision, shapes (m, n) and (m,).
        Both are None unless retain_model is True.
    model_gradient, model_hessian : FloatArray | None
        Model derivatives at model_center, shapes (n,) and (n, n).
        Both are None unless retain_model is True.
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


def uobyqa(
    problem: OptimizationProblem, *, options: UobyqaOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a smooth unconstrained objective with a complete quadratic model.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design with infinite bounds and no constraints.
        The objective receives design rows and returns one output row per design.
    options : UobyqaOptions | None
        None selects the defaults of :class:`UobyqaOptions`.

    Returns
    -------
    ConstrainedOptimizationResult
        Best observation, including partial initialization. CONVERGED requires a short
        or unsuccessful step at final_radius with every sample within twice that radius.
        A distinct short final trial is evaluated before this verdict.
        ``counts.subproblems`` counts completed trust-region and geometry problems.
        Model derivatives require no gradient or Hessian calls.

    Raises
    ------
    TypeError, ValueError
        The options, problem or callback results violate their contracts.
    """
    options = UobyqaOptions() if options is None else options
    if not isinstance(options, UobyqaOptions):
        raise TypeError("options must be UobyqaOptions.")
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_uobyqa(capped, options=options), problem=problem)


class _RoundedStepError(ArithmeticError):
    """A required displacement vanished in floating-point arithmetic."""


def _initial_samples(
    start: ObjectiveEvaluation,
    radius: float,
    observe: Callable[[FloatArray], ObjectiveEvaluation],
) -> tuple[FloatArray, FloatArray]:
    """Sample each coordinate twice and combine the preferred signs in pairs."""
    n = start.point.size
    observations = [start]
    preferred = start.point.copy()
    for i in range(n):
        point = start.point.copy()
        with np.errstate(over="raise"):
            point[i] += radius
        if point[i] == start.point[i]:
            raise _RoundedStepError("An initial displacement rounded to zero.")
        first = observe(point)
        # Continue downhill or probe the opposite side.
        downhill = first.objective < start.objective
        point = start.point.copy()
        with np.errstate(over="raise"):
            point[i] += 2 * radius if downhill else -radius
        if point[i] in (start.point[i], first.point[i]):
            raise _RoundedStepError("An initial displacement duplicated a sample.")
        second = observe(point)
        observations.extend((first, second))
        use_first = downhill or first.objective <= second.objective
        preferred[i] = first.point[i] if use_first else second.point[i]
    for i, j in combinations(range(n), 2):
        point = start.point.copy()
        point[[i, j]] = preferred[[i, j]]
        observations.append(observe(point))
    points = np.stack([sample.point for sample in observations])
    values = np.array([sample.objective for sample in observations])
    return points, values


def _trust_radius(radius: float, trust: float, length: float, ratio: float) -> float:
    """Expand on good agreement and contract on a poor prediction."""
    if ratio <= 0.1:
        trust = 0.5 * length
    elif ratio <= 0.7:
        trust = max(0.5 * trust, length)
    else:
        trust = max(trust, 1.25 * length, radius + length)
    return radius if trust <= 1.5 * radius else trust


@account_evaluations
def _uobyqa(
    problem: OptimizationProblem, *, options: UobyqaOptions
) -> ConstrainedOptimizationResult:
    """Run the trust-region and geometry steps under the shared row budget."""
    problem.require_continuous("uobyqa")
    if len(problem.initial_design) != 1:
        raise ValueError("uobyqa requires exactly one initial design.")
    if problem.has_constraints:
        raise ValueError("uobyqa does not support linear or nonlinear constraints.")
    if np.isfinite(problem.bounds.lower).any() or np.isfinite(problem.bounds.upper).any():
        raise ValueError("uobyqa requires unbounded coordinates with no finite bounds.")

    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    initial = problem.initial_design[0]
    initial_value = np.nan
    best: ObjectiveEvaluation | None = None
    history: list[UobyqaIteration] = []
    completed = subproblems = 0
    radius = trust = options.initial_radius
    status, message = OptimizationStatus.MAX_ITERATIONS, "Reached max_iterations."

    def observe(point: FloatArray) -> ObjectiveEvaluation:
        """Keep improvements even if the next sample or model update fails."""
        nonlocal best
        if not np.isfinite(point).all():
            raise FloatingPointError("The trial point is nonfinite.")
        observation = evaluator.evaluate(point)[1][0]
        if best is None or observation.objective < best.objective:
            best = observation
        if not np.isfinite(observation.objective):
            raise FloatingPointError("The interpolation model requires finite merits.")
        return observation

    try:
        best = observe(initial)
        initial_value = best.objective
        if options.max_iterations:
            points, values = _initial_samples(best, radius, observe)
            samples = _InterpolationSet(points, best.point)

        check_geometry = False
        for iteration in range(1, options.max_iterations + 1):
            center = best
            model = samples.fit(values)
            old_radius, old_trust = radius, trust
            trial: ObjectiveEvaluation | None = None
            ratio: float | None = None
            index: int | None = None
            denominator: float | None = None
            kind: Literal["trust-region", "geometry", "reduce-radius", "converged"]
            with np.errstate(over="raise", invalid="raise"):
                distances = np.hypot.reduce(samples.points - center.point, axis=1)
            step = None
            if not check_geometry:
                step = _more_sorensen_step(model.hessian, model.gradient, trust).step
                subproblems += 1
                # A boundary step can exceed the ball by a rounding error.
                # Treat it as a boundary step so a failed trial cannot repeat forever.
                length = min(trust, float(np.hypot.reduce(step)))
                check_geometry = length < 0.5 * radius

            if check_geometry:
                check_geometry = False
                farthest = int(np.argmax(distances))
                if distances[farthest] > 2 * radius:
                    kind = "geometry"
                    index = farthest
                    point = samples.geometry_point(index, radius)
                    subproblems += 1
                    if np.any(np.all(samples.points == point, axis=1)):
                        raise _RoundedStepError("A geometry step duplicated a sample.")
                    trial = observe(point)
                elif radius > options.final_radius:
                    kind = "reduce-radius"
                    radius, trust = _next_radius(radius, options.final_radius)
                else:
                    kind = "converged"
                    if step is not None:
                        with np.errstate(over="raise"):
                            point = center.point + step
                        if np.any(point != center.point):
                            trial = observe(point)
            else:
                kind = "trust-region"
                assert step is not None
                with np.errstate(over="raise"):
                    point = center.point + step
                    displacement = point - center.point
                if not np.any(displacement):
                    raise _RoundedStepError("The trust-region trial rounded to the center.")
                predicted = -model.change(displacement)
                if predicted <= 0:
                    raise FloatingPointError("The model failed to predict a decrease.")
                trial = observe(point)
                ratio = (center.objective - trial.objective) / predicted
                if not np.isfinite(ratio):
                    raise FloatingPointError("The reduction ratio is nonfinite.")
                trust = _trust_radius(radius, trust, length, ratio)
                if not np.isfinite(trust):
                    raise FloatingPointError("The trust radius is nonfinite.")

                # A nonimproving trial must improve geometry and preserve the best sample.
                improved = trial.objective < center.objective
                with np.errstate(over="raise", invalid="raise"):
                    weights = np.maximum(1.0, distances / radius) ** 3
                    scores = weights * np.abs(samples.lagrange_values(point))
                if not improved:
                    scores[distances == 0] = 0
                candidate = int(np.argmax(scores))
                if improved or scores[candidate] > 1:
                    index = candidate
                check_geometry = (
                    not improved
                    and length <= radius
                    and (index is None or distances[index] <= 2 * radius)
                )

            previous_samples, previous_values = samples, values
            if index is not None and trial is not None:
                denominator = float(samples.denominators(trial.point)[index])
                if denominator <= 0:
                    raise FloatingPointError("The Lagrange replacement denominator vanished.")
                samples = samples.replace(index, trial.point, best.point)
                values = values.copy()
                values[index] = trial.objective

            history.append(
                UobyqaIteration(
                    iteration=iteration,
                    point=best.point,
                    objective_value=best.objective,
                    evaluation=best,
                    radius=old_radius,
                    trust_radius=old_trust,
                    step_kind=kind,
                    trial_point=None if trial is None else trial.point,
                    trial_objective_value=None if trial is None else trial.objective,
                    reduction_ratio=ratio,
                    replaced_index=index,
                    denominator=denominator,
                    model_center=center.point,
                    interpolation_points=previous_samples.points if options.retain_model else None,
                    interpolation_values=previous_values if options.retain_model else None,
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
                message = "The interpolation set is local at the final radius."
                break
    except EvaluationBudgetExceededError as error:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = f"Evaluation budget denied a {error.callback_kind} batch."
    except _RoundedStepError as error:
        status, message = OptimizationStatus.NO_REPRESENTABLE_PROGRESS, str(error)
    except FloatingPointError as error:
        status, message = OptimizationStatus.NUMERICAL_ERROR, str(error)

    return ConstrainedOptimizationResult(
        problem=problem,
        point=initial if best is None else best.point,
        objective_value=np.nan if best is None else best.objective,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=subproblems),
        initial_point=initial,
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=None if best is None else best.constraints,
    )
