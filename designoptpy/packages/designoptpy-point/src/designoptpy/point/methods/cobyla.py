# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Constrained optimization by linear approximations (COBYLA).

Powell's method fits an affine model to the objective and each constraint.
In n free coordinates, the n + 1 vertices of a simplex determine each model.
It assumes that nearby function values give meaningful slope estimates.
Noise and nearly dependent simplex edges can spoil those estimates.

Powell writes constraints as c >= 0. Here c <= 0, so positive residuals
measure violation. An equality h = 0 supplies the pair h <= 0 and -h <= 0.
The trust region is a Euclidean ball about the best simplex vertex. First
minimize the largest positive predicted residual in the ball. Then minimize
the predicted objective without increasing that violation. Both stages
enforce the box exactly. Fixed coordinates stay out of the models.

The merit f + sigma * violation compares observations. Here f includes
any terms requested in the evaluation policy. An increase in sigma lets
a predicted improvement in feasibility outweigh a rise in f. A successful
trial moves the center. A rejected trial can still improve the simplex.
After poor progress, long edges or small altitudes call for a geometry step.
A vertex moves along a normal to the opposite face to restore its altitude.
Only a sufficiently regular simplex supports a reduction in radius.

Reaching the final radius measures the resolution of this local search.
It does not prove stationarity. Feasibility uses the stored observation
and the problem's constraint tolerances.

References
----------
Powell (1994), A direct search optimization method that models the objective
and constraint functions by linear interpolation, doi:10.1007/978-94-015-8330-5_4.
Powell (1998), Direct search algorithms for optimization calculations.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import NonlinearConstraints, OptimizationProblem
>>> disk = NonlinearConstraints(inequality=lambda x: np.sum(x**2, axis=1) - 1)
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: -x[:, 0], [0.0, 0.0], [-2, -2], [2, 2], constraints=disk)
>>> result = cobyla(problem)
>>> result.success and bool(np.allclose(result.point, [1, 0], atol=1e-4))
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
from designoptpy.point.methods._interpolation_models import _InterpolationSet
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
class CobylaOptions(ImmutableArrayRecord):
    """Controls for :func:`cobyla`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_radius : float, default=1.0
        Positive finite initial trust radius in design units.
    final_radius : float, default=1e-6
        Last radius in (0, initial_radius].
        Tradeoff: a larger radius saves evaluations but can miss nearby improvements.
    max_iterations : int, default=1000
        Maximum number of trust and geometry iterations, at least zero.
    max_evaluations : int, default=10000
        Maximum combined objective and nonlinear constraint rows, at least one.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and optional terms in f. COBYLA models constraints separately.
    history_stride : int, default=1
        Keep the first, latest and every kth iteration, with k at least one.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least one. None sets no limit.
    retain_simplex : bool, default=False
        Keep vertex coordinates. Tradeoff: quadratic storage per retained iteration.
    stop_callback : StopCallback | None, default=None
        Receives every completed iteration. True requests a stop before the radius test.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or lies outside its domain.
    """

    initial_radius: float = 1.0
    final_radius: float = 1e-6
    max_iterations: int = 1000
    max_evaluations: int = 10_000
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_simplex: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check types, limits and the order of the radii."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not 0.0 < self.initial_radius < np.inf:
            raise ValueError("initial_radius must be finite and positive.")
        if not 0.0 < self.final_radius <= self.initial_radius:
            raise ValueError("final_radius must be in (0, initial_radius].")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if not isinstance(self.retain_simplex, bool):
            raise TypeError("retain_simplex must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CobylaIteration(ConstrainedIteration):
    """One trust or geometry step and the resulting center.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    radius : float
        Trust radius in design units before any reduction.
    penalty : float
        Weight sigma on the largest positive residual in the merit comparison.
    step_type : {"trust", "geometry"}
        A trust step seeks a lower merit. A geometry step repairs the simplex.
    accepted : bool
        True if the trial became the center.
    simplex : FloatArray | None
        Vertex rows after the step, shape (n_free + 1, n_variables).
        None unless ``retain_simplex`` is True.
    """

    radius: float
    penalty: float
    step_type: Literal["trust", "geometry"]
    accepted: bool
    simplex: FloatArray | None


def _minimize_maximum(
    slopes: FloatArray, offsets: FloatArray, count: int, step: FloatArray
) -> FloatArray:
    """Minimize the maximum of the first count affine rows on the unit ball.

    The remaining rows must stay nonpositive. Start from a feasible step.
    The active maximum rows have equal values. Subtracting the first active
    row eliminates that common level and leaves affine equations in the step.
    """
    active = [int(np.argmax(offsets[:count] + slopes[:count] @ step))]
    tolerance = 64 * np.finfo(float).eps * step.size
    for _ in range(10 * (len(offsets) + step.size)):
        base = active[0]
        gradient = slopes[base]
        normals = slopes.copy()
        constants = offsets.copy()
        normals[:count] -= gradient
        constants[:count] -= offsets[base]

        # Intersect the unit ball with the active planes. The result is a
        # smaller ball centered on the normal projection of the current step.
        rows = normals[active[1:]]
        rank = len(rows)
        lengths = np.hypot.reduce(rows, axis=1)
        if rank > step.size or np.any(lengths == 0):
            raise FloatingPointError("Dependent active constraints.")
        basis, triangular = np.linalg.qr((rows / lengths[:, None]).T, mode="complete")
        normal, tangent = basis[:, :rank], basis[:, rank:]
        center = normal @ (normal.T @ step)
        radius = np.sqrt(max(0.0, 1.0 - float(center @ center)))
        reduced = tangent.T @ gradient
        slope = np.hypot.reduce(reduced)
        multiplier = 0.0
        target = step
        if slope > tolerance * np.hypot.reduce(gradient):
            target = center - radius * (tangent @ (reduced / slope))
            multiplier = slope / max(radius, tolerance)

        # Stop at the first new plane that would exclude the target.
        change = normals @ (target - step)
        slack = -(constants + normals @ step)
        blocking = change - slack > tolerance * (np.hypot.reduce(normals, axis=1) + abs(constants))
        blocking &= change > 0
        blocking[active] = False
        indices = np.flatnonzero(blocking)
        if indices.size:
            fractions = np.maximum(slack[indices], 0.0) / change[indices]
            first = int(np.argmin(fractions))
            step = step + fractions[first] * (target - step)
            # Keep a maximum row first even if a later release removes the base.
            blocker = int(indices[first])
            if blocker < count:
                active.insert(1, blocker)
            else:
                active.append(blocker)
            continue

        # A negative multiplier releases a plane. The weights on the
        # maximum rows sum to one, including the eliminated base row.
        step = target
        prices = (
            np.linalg.solve(triangular[:rank], -normal.T @ (gradient + multiplier * step)) / lengths
        )
        base_price = 1.0 - np.sum(prices[np.asarray(active[1:], dtype=int) < count])
        weights = np.append(base_price, prices)
        release = int(np.argmin(weights))
        if weights[release] >= -tolerance * np.max(abs(weights)):
            return step
        active.pop(release)
    raise FloatingPointError("The trust-region active set did not stabilize.")


def _trust_step(
    gradient: FloatArray,
    jacobian: FloatArray,
    residuals: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    radius: float,
) -> FloatArray:
    """Solve both stages in units of the trust radius, keeping bounds hard."""
    dimension = gradient.size
    identity = np.eye(dimension)
    bounds = np.vstack((-identity, identity))
    offsets = np.concatenate((lower, -upper))
    nearby = offsets > -radius
    bounds = bounds[nearby]
    offsets = offsets[nearby] / radius
    slopes = radius * jacobian

    # Stage one includes the constant zero among the residuals.
    step = np.zeros(dimension)
    violation = 0.0
    if np.any(residuals > 0.0):
        step = _minimize_maximum(
            np.vstack((slopes, step, bounds)),
            np.concatenate((residuals, [0.0], offsets)),
            residuals.size + 1,
            step,
        )
        violation = float(np.max(residuals + slopes @ step, initial=0.0))

    # Stage two has a single objective row. Lock in the first stage's
    # violation by imposing that upper limit on every original residual.
    scale = np.max(abs(gradient))
    if scale == 0:
        return np.clip(radius * step, lower, upper)
    step = _minimize_maximum(
        np.vstack((gradient / scale, slopes, bounds)),
        np.concatenate(([0.0], residuals - violation, offsets)),
        1,
        step,
    )
    return np.clip(radius * step, lower, upper)


@dataclass(frozen=True, slots=True, eq=False)
class _Vertex:
    """A complete observation, with equalities expanded for interpolation."""

    point: FloatArray
    value: float
    constraints: ConstraintValues
    residuals: FloatArray
    violation: float

    def rank(self, penalty: float) -> tuple[float, float]:
        """Break ties in merit by the smaller violation."""
        with np.errstate(over="raise", invalid="raise"):
            merit = np.add(self.value, np.multiply(penalty, self.violation))
        return float(merit), self.violation


def _observe(evaluator: ObjectiveEvaluator, point: FloatArray) -> _Vertex:
    """Keep the original witness alongside both signs of each equality."""
    values, constraints = evaluator.values_and_constraints(point)
    equality = constraints.equality[0]
    residuals = np.concatenate((constraints.inequality[0], equality, -equality))
    return _Vertex(
        point, float(values[0]), constraints, residuals, float(np.max(residuals, initial=0.0))
    )


def _trust_trial(
    models: _InterpolationSet,
    vertices: list[_Vertex],
    center: _Vertex,
    lower: FloatArray,
    upper: FloatArray,
    radius: float,
    penalty: float,
) -> tuple[FloatArray, float, float]:
    """Fit the affine models and predict merit reduction at the new penalty."""
    gradient = models.fit(np.array([v.value for v in vertices])).gradient
    columns = np.array([v.residuals for v in vertices]).T
    jacobian = np.empty((len(columns), gradient.size))
    for j, column in enumerate(columns):
        jacobian[j] = models.fit(column).gradient
    step = _trust_step(gradient, jacobian, center.residuals, lower, upper, radius)

    # Give a decrease in violation at least twice the weight of the
    # opposing increase in the objective.
    change = gradient @ step
    residuals = center.residuals + jacobian @ step
    gain = center.violation - np.max(residuals, initial=0.0)
    # When opposing rows nearly tie, rounding can create a one-bit
    # decrease in violation and an arbitrarily large penalty ratio.
    if gain > 64 * np.finfo(float).eps * center.violation and change > 0.5 * penalty * gain:
        penalty = float(2.0 * change / gain)
    return step, penalty, float(penalty * gain - change)


def _geometry_step(
    models: _InterpolationSet,
    best: int,
    lower: FloatArray,
    upper: FloatArray,
    radius: float,
) -> tuple[int, FloatArray] | None:
    """Repair a long edge or a small altitude, accounting for narrow intervals."""
    distance = np.hypot.reduce(models.points - models.origin, axis=1)
    # The gradient of a Lagrange polynomial is normal to the opposite
    # face. Its norm is the reciprocal altitude in the chosen coordinates.
    scale = np.minimum(radius, np.maximum(-lower, upper))
    normals = np.array([models.lagrange(i).gradient for i in range(len(distance))]) * scale
    inverse_height = np.hypot.reduce(normals, axis=1)
    inverse_height[best] = 0.0
    if np.max(distance) / radius > 2.1:
        index = int(np.argmax(distance))
    elif np.max(inverse_height) > 4.0:
        index = int(np.argmax(inverse_height))
    else:
        return None

    # Clipping can remove most of one direction at a bound. Keep the
    # sign that gives the larger altitude after clipping.
    normal = normals[index] / inverse_height[index]
    forward = np.clip(0.75 * scale * normal, lower, upper)
    backward = np.clip(-0.75 * scale * normal, lower, upper)
    if (forward + backward) @ (normal / scale) < 0:
        return index, backward
    return index, forward


def cobyla(
    problem: OptimizationProblem, *, options: CobylaOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a constrained objective without derivatives using COBYLA.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous design. Bounds may be infinite. Linear and nonlinear
        equalities each become two inequalities. Callbacks take design rows
        and return one objective or constraint row per design.
    options : CobylaOptions | None
        None selects the defaults of :class:`CobylaOptions`.

    Returns
    -------
    ConstrainedOptimizationResult
        Best simplex vertex under the current penalty and its observed constraints.
        The objective excludes the adaptive penalty. CONVERGED requires a feasible
        center at the final radius. A fixed box starts at that radius. This test
        does not prove stationarity. A collapsed step due to rounding gives
        NO_REPRESENTABLE_PROGRESS. A nonfinite merit or unreliable linear model
        gives NUMERICAL_ERROR. Each two-stage trust solve counts as one subproblem.

    Raises
    ------
    TypeError, ValueError
        The options, initial design or callback outputs violate their contracts.
    """
    options = CobylaOptions() if options is None else options
    if not isinstance(options, CobylaOptions):
        raise TypeError("options must be CobylaOptions.")
    result = _cobyla(with_row_cap(problem, options.max_evaluations), options=options)
    return replace(result, problem=problem)


@account_evaluations
def _cobyla(
    problem: OptimizationProblem, *, options: CobylaOptions
) -> ConstrainedOptimizationResult:
    """Maintain the interpolation simplex under counted evaluations."""
    problem.require_continuous("cobyla")
    if len(problem.initial_design) != 1:
        raise ValueError("cobyla requires exactly one initial design.")
    start = problem.initial_design[0]
    free = np.flatnonzero(problem.bounds.lower < problem.bounds.upper)
    lower = problem.bounds.lower[free]
    upper = problem.bounds.upper[free]
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    radius = options.initial_radius if free.size else options.final_radius
    penalty = 1.0
    history: list[CobylaIteration] = []
    subproblems = 0
    initial_value = np.nan
    center: _Vertex | None = None
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."

    try:
        center = _observe(evaluator, start)
        initial_value = center.value
        if not np.isfinite(initial_value):
            raise FloatingPointError("The initial merit is nonfinite.")

        # Use the longer available coordinate step near a bound.
        vertices = [center]
        models: _InterpolationSet | None = None
        if options.max_iterations and free.size:
            with np.errstate(over="ignore"):
                left = np.maximum(lower, start[free] - radius)
                right = np.minimum(upper, start[free] + radius)
                ends = np.where(start[free] - left > right - start[free], left, right)
            for axis, end in zip(free, ends, strict=True):
                if end == start[axis]:
                    status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                    message = "An initial simplex edge rounded to zero."
                    break
                if not np.isfinite(end):
                    raise FloatingPointError("An initial vertex is nonfinite.")
                point = start.copy()
                point[axis] = end
                vertex = _observe(evaluator, point)
                if not np.isfinite(vertex.value):
                    raise FloatingPointError("A simplex merit is nonfinite.")
                vertices.append(vertex)
                if vertex.rank(penalty) < center.rank(penalty):
                    center = vertex
            else:
                points = np.array([v.point[free] for v in vertices])
                models = _InterpolationSet(points, center.point[free])

        repair: tuple[int, FloatArray] | None = None
        for iteration in range(1, options.max_iterations + 1):
            if status is OptimizationStatus.NO_REPRESENTABLE_PROGRESS:
                break
            accepted = False
            stalled = True
            step_type: Literal["trust", "geometry"] = "trust"
            if models is not None:
                origin = models.origin
                with np.errstate(over="ignore"):
                    down, up = lower - origin, upper - origin
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    if repair is not None:
                        step_type = "geometry"
                        index, step = repair
                        repair = None
                        predicted = 0.0
                    else:
                        subproblems += 1
                        step, penalty, predicted = _trust_trial(
                            models, vertices, center, down, up, radius, penalty
                        )
                    trial_point = center.point.copy()
                    trial_point[free] = np.clip(origin + step, lower, upper)

                # If the new penalty changes the best vertex, solve again
                # from there before judging progress at this radius.
                best_vertex = min(vertices, key=lambda v: v.rank(penalty))
                moved = not np.array_equal(trial_point, center.point)
                if best_vertex is not center:
                    center = best_vertex
                    models = models.shifted(center.point[free])
                    stalled = False
                elif not moved and (
                    step_type == "geometry" or np.hypot.reduce(step) >= 0.5 * radius
                ):
                    status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                    message = "The simplex step rounded back to its center."
                    break
                elif moved and (step_type == "geometry" or predicted > 0.0):
                    trial = _observe(evaluator, trial_point)
                    if not np.isfinite(trial.value):
                        raise FloatingPointError("The trial merit is nonfinite.")
                    previous, candidate = center.rank(penalty), trial.rank(penalty)
                    accepted = candidate < previous
                    replace_vertex = True
                    if step_type == "geometry":
                        stalled = False
                    else:
                        with np.errstate(over="raise", invalid="raise"):
                            reduction = np.subtract(previous[0], candidate[0])
                        stalled = reduction < 0.1 * predicted
                        # The absolute cardinal is the volume ratio after
                        # replacement. Protect the center on rejection.
                        weights = abs(models.lagrange_values(trial_point[free]))
                        if not accepted:
                            weights[vertices.index(center)] = 0.0
                        index = int(np.argmax(weights))
                        replace_vertex = accepted or weights[index] > 1.1
                    if replace_vertex:
                        if accepted:
                            center = trial
                        vertices[index] = trial
                        models = models.replace(index, trial_point[free], center.point[free])

                # Before reducing the radius, restore the model geometry.
                if stalled:
                    with np.errstate(over="ignore"):
                        down, up = lower - models.origin, upper - models.origin
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        repair = _geometry_step(models, vertices.index(center), down, up, radius)

            history.append(
                CobylaIteration(
                    iteration=iteration,
                    point=center.point,
                    objective_value=center.value,
                    constraints=center.constraints,
                    radius=radius,
                    penalty=penalty,
                    step_type=step_type,
                    accepted=accepted,
                    simplex=np.array([v.point for v in vertices])
                    if options.retain_simplex
                    else None,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if stalled and repair is None:
                if radius == options.final_radius:
                    status = OptimizationStatus.CONVERGED
                    message = "The trust region reached its final radius."
                    break
                radius = max(0.5 * radius, options.final_radius)
    except EvaluationBudgetExceededError:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = "The evaluation budget denied a callback batch."
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        status = OptimizationStatus.NUMERICAL_ERROR
        message = str(error)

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
