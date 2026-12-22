# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Implicit filtering for a bounded problem with noise around a smooth trend.

The stencil consists of the designs one scale away from the center along each coordinate.
Central differences over a wide stencil reduce the effect of small, rapid oscillations.
Halving the scale then resolves finer features. Very small scales can amplify noise again.
This method assumes that comparing individual observations is meaningful.

Each scale is a fraction of the bound width. Clipping shortens the stencil at a bound.
Differences use the actual separation of the two ends, with the center as one end at a bound.
The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update estimates inverse curvature from successive
gradients at the same scale. Backtracking halves the step and projects each trial into the
box until the merit decreases or the trial limit is reached. The solver keeps the best
stencil design unless a quasi-Newton trial improves on it.

A stencil failure means that no stencil design improves on the center. Only a failure at
the smallest scale supports convergence. It proves neither stationarity nor optimality.
Constraints other than bounds affect comparisons through the scalar merit policy only.
The final feasibility check uses the constraint values observed with the accepted merit.

See Gilmore and Kelley (1995), doi:10.1137/0805015, and Kelley, *Implicit Filtering*, chapter 4.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 0.3)**2 + 1e-6 * np.sin(500 * x[:, 0]),
...     initial_design=[0.9], lower=[0.0], upper=[1.0],
... )
>>> result = implicit_filtering(problem)
>>> result.success and bool(abs(result.point[0] - 0.3) < 0.002)
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import bfgs_inverse_update
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    ConstrainedOptimizationResult,
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class ImplicitFilteringOptions(ImmutableArrayRecord):
    """Controls for :func:`implicit_filtering`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_scale : float, default=0.125
        First stencil step as a fraction of each bound width, in (0, 1].
    minimum_scale : float, default=1e-6
        Last step fraction, in (0, initial_scale]. The last halving stops at this value.
        Tradeoff: a larger value saves evaluations but can miss nearby improvements.
    max_backtracks : int, default=10
        Maximum step halvings after a full step, at least 0.
        Tradeoff: fewer halvings can select a stencil point over a better short step.
    max_iterations : int, default=500
        Maximum number of stencils, at least 0.
    max_evaluations : int, default=10000
        Maximum combined objective and nonlinear constraint rows, at least 1.
        The initial design counts. Each stencil is one batch per callback.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint terms. The default merit ignores constraints.
    history_stride : int, default=1
        Keep the first, latest and every such iteration, at least 1.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least 1. None sets no limit.
    retain_stencil : bool, default=False
        Keep the stencil points and merits. Tradeoff: quadratic storage per retained iteration.
    stop_callback : StopCallback | None, default=None
        Receives every completed iteration before the stop tests. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    initial_scale: float = 0.125
    minimum_scale: float = 1e-6
    max_backtracks: int = 10
    max_iterations: int = 500
    max_evaluations: int = 10_000
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_stencil: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check field types, limits and scale order."""
        _normalize_real_fields(self)
        validate_integer(self.max_backtracks, "max_backtracks", minimum=0)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not 0.0 < self.initial_scale <= 1.0:
            raise ValueError("initial_scale must lie in (0, 1].")
        if not 0.0 < self.minimum_scale <= self.initial_scale:
            raise ValueError("minimum_scale must lie in (0, initial_scale].")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if not isinstance(self.retain_stencil, bool):
            raise TypeError("retain_stencil must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ImplicitFilteringIteration(IterationRecord):
    """One stencil and the resulting center in physical coordinates.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    starting_point : FloatArray
        Center before this iteration, shape (n_variables,).
    scale : float
        Stencil step fraction before any halving.
    gradient : FloatArray
        Difference gradient at the starting point in bound-width units, zero on fixed axes.
    update_applied : bool
        True when the inverse BFGS update ran and passed its curvature and arithmetic checks.
    line_search_evaluations : int
        Number of evaluated step lengths.
    step_size : float
        Accepted quasi-Newton step multiplier. Zero indicates a stencil move or no move.
    stencil_failure : bool
        True when no stencil point improved on the starting point.
    stencil_points, stencil_objectives : FloatArray | None
        Physical stencil rows and corresponding merits. None unless ``retain_stencil`` is True.
    """

    starting_point: FloatArray
    scale: float
    gradient: FloatArray
    update_applied: bool
    line_search_evaluations: int
    step_size: float
    stencil_failure: bool
    stencil_points: FloatArray | None
    stencil_objectives: FloatArray | None


def implicit_filtering(
    problem: OptimizationProblem, *, options: ImplicitFilteringOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a scalar merit by implicit filtering on a finite box.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design. Callbacks take shape (n_samples, n_variables)
        and return one output row per design. The default merit requires one objective per row.
    options : ImplicitFilteringOptions | None
        None selects the defaults of :class:`ImplicitFilteringOptions`.

    Returns
    -------
    ConstrainedOptimizationResult
        Last accepted center and its constraint witness. CONVERGED requires a complete
        unsuccessful stencil at the minimum scale. A fixed box has an empty stencil.
        A denied initial observation leaves a NaN merit. An interrupted line search keeps
        the best stencil design. NUMERICAL_ERROR indicates a nonfinite center merit,
        stencil merit or difference gradient. A lost stencil direction due to rounding
        gives NO_REPRESENTABLE_PROGRESS.

    Raises
    ------
    ValueError
        A bound or width is nonfinite, a variable is integer, or several designs are supplied.
    """
    options = ImplicitFilteringOptions() if options is None else options
    capped = with_row_cap(problem, options.max_evaluations)
    result = _implicit_filtering(capped, options=options)
    return replace(result, problem=problem)


@account_evaluations
def _implicit_filtering(
    problem: OptimizationProblem, *, options: ImplicitFilteringOptions
) -> ConstrainedOptimizationResult:
    """Run :func:`implicit_filtering` with counted objective and constraint callbacks."""
    problem.require_continuous("implicit_filtering")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("implicit_filtering requires exactly one initial design.")
    lower, upper = problem.bounds.lower, problem.bounds.upper
    with np.errstate(over="ignore", invalid="ignore"):
        width = upper - lower
    if not np.all(np.isfinite(width)):
        raise ValueError("implicit_filtering requires finite bounds and widths.")
    free = np.flatnonzero(width > 0.0)
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = problem.initial_design[0]
    value = initial_value = np.nan
    witness: ConstraintValues | None = None
    history: list[ImplicitFilteringIteration] = []
    gradients = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    scale = options.initial_scale if free.size else options.minimum_scale
    previous_gradient: FloatArray | None = None
    previous_point = current

    try:
        values, witness = evaluator.values_and_constraints(current)
        value = initial_value = float(values[0])
        for iteration in range(1, options.max_iterations + 1):
            center = current
            # At a bound, the center supplies the missing end of the difference.
            with np.errstate(over="ignore", under="ignore"):
                left = np.maximum(lower, center - scale * width)
                right = np.minimum(upper, center + scale * width)
            if np.any((left == center) & (center > lower)) or np.any(
                (right == center) & (center < upper)
            ):
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "A stencil step rounded back to its center."
                break
            down, up = np.flatnonzero(left < center), np.flatnonzero(right > center)
            axes = np.concatenate((down, up))
            points = np.tile(center, (axes.size, 1))
            points[np.arange(axes.size), axes] = np.concatenate((left[down], right[up]))
            gradient = np.zeros_like(center)
            if axes.size:
                values, constraints = evaluator.values_and_constraints(points)
                left_values = np.full(center.size, value)
                right_values = left_values.copy()
                left_values[down], right_values[up] = values[: down.size], values[down.size :]
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    span = (right[free] - left[free]) / width[free]
                    gradient[free] = (right_values[free] - left_values[free]) / span
                gradients += 1
            else:
                values = np.empty(0)
                constraints = ConstraintValues.empty(0)
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The center merit or stencil gradient is nonfinite."
                break

            failure = not np.any(values < value)
            updated = False
            step_size = 0.0
            trials = 0
            if not failure:
                if previous_gradient is None:
                    inverse = np.eye(free.size)
                else:
                    step = (center[free] - previous_point[free]) / width[free]
                    with np.errstate(over="ignore"):
                        change = gradient[free] - previous_gradient[free]
                    inverse, updated = bfgs_inverse_update(inverse, step, change)
                previous_point, previous_gradient = center, gradient
                # Keep the best stencil observation even if no trial fits the budget.
                best = int(np.argmin(values))
                starting_value = value
                current = points[best].copy()
                value, witness = float(values[best]), constraints.row(best)
                with np.errstate(over="ignore", invalid="ignore"):
                    direction = -inverse @ gradient[free]
                # If the product overflows, the stencil still supplies a finite move.
                multiplier = 1.0 if np.all(np.isfinite(direction)) else 0.0
                last_trial: FloatArray | None = None
                for _ in range(options.max_backtracks + 1):
                    if multiplier == 0.0:
                        break
                    trial = center.copy()
                    with np.errstate(over="ignore"):
                        trial[free] = np.clip(
                            center[free] + multiplier * direction * width[free],
                            lower[free],
                            upper[free],
                        )
                    if np.array_equal(trial, center):
                        break
                    # Several step lengths can project onto the same bound.
                    if last_trial is not None and np.array_equal(trial, last_trial):
                        multiplier *= 0.5
                        continue
                    merit, residuals = evaluator.values_and_constraints(trial)
                    trials += 1
                    if merit[0] < starting_value:
                        if merit[0] < value:
                            current, value, witness = trial, float(merit[0]), residuals
                            step_size = multiplier
                        break
                    last_trial = trial
                    multiplier *= 0.5

            history.append(
                ImplicitFilteringIteration(
                    iteration=iteration,
                    point=current,
                    objective_value=value,
                    starting_point=center,
                    scale=scale,
                    gradient=gradient,
                    update_applied=updated,
                    line_search_evaluations=trials,
                    step_size=step_size,
                    stencil_failure=failure,
                    stencil_points=points if options.retain_stencil else None,
                    stencil_objectives=values if options.retain_stencil else None,
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            if options.stop_callback is not None and options.stop_callback(history[-1]):
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if failure:
                if scale == options.minimum_scale:
                    status = OptimizationStatus.CONVERGED
                    message = "No stencil point improved the merit at the minimum scale."
                    break
                scale = max(0.5 * scale, options.minimum_scale)
                # Changing the difference scale would contaminate a secant pair.
                previous_gradient = None
    except EvaluationBudgetExceededError:
        status = OptimizationStatus.MAX_EVALUATIONS
        message = "The evaluation budget denied a callback batch."

    return ConstrainedOptimizationResult(
        problem=problem,
        point=current,
        objective_value=value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(gradient=gradients),
        initial_point=problem.initial_design[0],
        initial_objective_value=initial_value,
        history=tuple(history),
        final_constraints=witness,
    )
