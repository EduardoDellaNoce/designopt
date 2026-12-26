# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Stochastic global optimization (StoGO) by subdivision and local search.

StoGO combines branch and bound with random local starts
(Madsen, Zertchaninov and Žilinskas, 1998). This variant samples the
supplied point in the root box and the midpoint in each child.
Independent uniform draws start projected limited-memory Broyden-Fletcher-
Goldfarb-Shanno (BFGS) searches inside each box. The scalar merit must
be finite and differentiable. Only continuous box constraints apply.

Let x be the sample and d[j] its distance to the farther face on axis j.
If M[j] bounds the absolute partial derivative throughout the box, integrating
along the segment from x to any point gives a lower bound
``f(x) - sum(M * d)``. We estimate M from the sample gradient and the
gradients at the starts of local steps. A steeper region can go unseen.
The estimated bounds are heuristic and give no optimality certificate.

The box with the lowest estimate splits along its longest usable side.
With finite differences each child needs room for a three-point stencil.
Both children get local searches before the next split. Older boxes win ties.
An estimate sets the search order only. Discarding boxes on this evidence
alone could exclude a better basin. A local minimum on a new face need
not even be stationary in the original box.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 0.25)**2, [0.8], [0.0], [1.0])
>>> result = stogo(problem, options=StogoOptions(max_iterations=3, rng=3))
>>> [box.bounds.width.tolist() for box in result.history]
[[1.0], [0.5], [0.5]]
>>> abs(result.point[0] - 0.25) < 1e-5 and not result.success
True
"""

from __future__ import annotations

import copy
import heapq
import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.differentiation import DEFAULT_GRADIENT_STEP, _positive_coordinate_control
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _LineGradients,
    _single_initial_point,
)
from designoptpy.point.methods._local_run import LocalRunRecord
from designoptpy.point.methods.limited_memory_bfgs import (
    LimitedMemoryBFGSOptions,
    limited_memory_bfgs,
)
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import Bounds, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class StogoOptions(ImmutableArrayRecord):
    """Control box visits and projected local searches in :func:`stogo`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=31
        Maximum boxes to visit. Zero evaluates only the supplied design.
    max_evaluations : int, default=100000
        Nonnegative cap on all objective rows, including local runs and derivative probes.
        The smaller of this cap and the problem budget applies.
    starts_per_box : int, default=2
        Positive number of uniform local starts per box.
        Tradeoff: fewer starts save work but can miss a basin.
    local_max_iterations : int, default=40
        Positive step limit per local run. A shorter run may stop far from a minimum.
    gradient_tolerance : float, default=1e-6
        Finite nonnegative projected gradient tolerance of each local run.
        See :class:`~designoptpy.point.LimitedMemoryBFGSOptions`.
    gradient_step : float | FloatArray, default=cbrt(eps)
        Positive finite relative step for bound-aware three-point differences.
        Supply a scalar or one entry per variable.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization shared by all observations and local searches.
    rng : Generator | int | None, default=None
        Generator, nonnegative integer seed or None for fresh entropy.
    history_stride : int, default=1
        Positive spacing of retained box records. Keep the first and latest as well.
    history_limit : int | None, default=None
        Positive cap on recent box records. None keeps all selected records.
    stop_callback : StopCallback | None, default=None
        Called after each recorded box, including an interrupted local search.
        True requests a stop.

    Raises
    ------
    TypeError, ValueError
        An option has the wrong type or violates a domain above.
    """

    max_iterations: int = 31
    max_evaluations: int = 100_000
    starts_per_box: int = 2
    local_max_iterations: int = 40
    gradient_tolerance: float = 1e-6
    gradient_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check the search controls before drawing any starts."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.starts_per_box, "starts_per_box", minimum=1)
        validate_integer(self.local_max_iterations, "local_max_iterations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not math.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        object.__setattr__(
            self, "gradient_step", _positive_coordinate_control(self.gradient_step, "gradient_step")
        )
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StogoIteration(IterationRecord):
    """One visited box and the best observation across all boxes so far.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    bounds : Bounds
        Design box used by every local run of this visit.
    parent_iteration, split_dimension : int | None
        Visit that produced the parent box and zero-based axis cut to make this child.
        Both are None for the root.
    sample, sample_value, sample_gradient : FloatArray, float, FloatArray
        Reference point, merit and gradient for the box estimate.
    gradient_limits : FloatArray
        Largest observed absolute derivative per coordinate used in the estimate.
    estimated_lower_bound : float | None
        Heuristic priority of the box. None if the calculation overflowed.
    starts : FloatArray
        Local starting points in call order, one row per attempted run.
    local_run_indices : tuple[int, ...]
        Zero-based indices of these runs in :attr:`StogoResult.local_runs`.
    """

    bounds: Bounds
    parent_iteration: int | None
    split_dimension: int | None
    sample: FloatArray
    sample_value: float
    sample_gradient: FloatArray
    gradient_limits: FloatArray
    estimated_lower_bound: float | None
    starts: FloatArray
    local_run_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StogoResult(OptimizationResult):
    """Best observed merit and the separate local evidence of a StoGO search.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    point, objective_value : FloatArray, float
        Best observation, including local trials and derivative probes.
        A denied initial row leaves the supplied point with NaN merit.
    local_runs : tuple[LocalRunRecord, ...]
        All local searches in call order, including interrupted runs.
        Local convergence never gives global success.
    history : tuple[StogoIteration, ...]
        Selected box visits. Each visit with a complete sample gradient counts in
        n_iterations, even if a budget then interrupts a local search.
    status : OptimizationStatus
        MAX_ITERATIONS counts boxes. MAX_EVALUATIONS counts objective rows and
        takes precedence over simultaneous box limits and callback stops.
        NO_REPRESENTABLE_PROGRESS means no usable split or stencil remains.
        NUMERICAL_ERROR means a box estimate overflowed.
        No status reports success.
    """

    local_runs: tuple[LocalRunRecord, ...]
    history: tuple[StogoIteration, ...] = ()


def _midpoint(bounds: Bounds) -> FloatArray:
    """Form the midpoint without adding two large endpoints."""
    with np.errstate(under="ignore"):
        return np.clip(bounds.lower + bounds.width / 2, bounds.lower, bounds.upper)


def _stencil_width(bounds: Bounds) -> FloatArray:
    """Reserve enough width for the nominal offset check in point.differentiation."""
    # At any start the longer side offers at least half the box width.
    # Two probes on that side allow a step of at least one quarter of the
    # width. One unit of rounding must then fit the relative 1e-6 allowance.
    with np.errstate(under="ignore"):
        spacing = np.maximum(
            np.nextafter(bounds.lower, bounds.upper) - bounds.lower,
            bounds.upper - np.nextafter(bounds.upper, bounds.lower),
        )
    return (4 / 1e-6) * spacing


def _split(bounds: Bounds, finite_differences: bool) -> tuple[int, Bounds, Bounds] | None:
    """Bisect the longest side with room for two usable children."""
    middle = _midpoint(bounds)
    usable = (bounds.lower < middle) & (middle < bounds.upper)
    if finite_differences:
        usable &= np.minimum(middle - bounds.lower, bounds.upper - middle) >= _stencil_width(bounds)
    widths = np.where(usable, bounds.width, 0.0)
    axis = int(np.argmax(widths))
    if widths[axis] == 0:
        return None
    left_upper = bounds.upper.copy()
    right_lower = bounds.lower.copy()
    left_upper[axis] = right_lower[axis] = middle[axis]
    return axis, Bounds(bounds.lower, left_upper), Bounds(right_lower, bounds.upper)


def stogo(
    problem: OptimizationProblem,
    *,
    options: StogoOptions | None = None,
    gradient_function: GradientFunction | None = None,
) -> StogoResult:
    """Minimize a smooth merit by splitting boxes and running random local searches.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous initial design in a finite box with finite widths.
        The objective receives design rows. Additional constraints are unsupported.
    options : StogoOptions | None
        None selects the defaults.
    gradient_function : GradientFunction | None
        Optional ``(scalar, point) -> gradient`` callback for the scalarized objective.
        Return one finite derivative per coordinate of the copied design vector.
        None uses bound-aware finite differences.

    Returns
    -------
    StogoResult
        Best observation, work counts and search history. Sampled gradients give
        heuristic bounds only. They cannot certify global optimality.

    Raises
    ------
    TypeError, ValueError
        Invalid inputs, callback outputs or finite-difference probes.
    """
    controls = StogoOptions() if options is None else options
    if not isinstance(controls, StogoOptions):
        raise TypeError("options must be StogoOptions.")
    if gradient_function is not None and not callable(gradient_function):
        raise TypeError("gradient_function must be callable.")
    result = _search(
        with_row_cap(problem, controls.max_evaluations),
        options=controls,
        gradient_function=gradient_function,
        caller_problem=problem,
    )
    return replace(result, problem=problem)


@account_evaluations
def _search(
    problem: OptimizationProblem,
    *,
    options: StogoOptions,
    gradient_function: GradientFunction | None,
    caller_problem: OptimizationProblem,
) -> StogoResult:
    """Keep local runs and box samples inside the same row budget."""
    initial = _single_initial_point(problem)
    if problem.has_constraints:
        raise ValueError("stogo accepts only box constraints.")
    bounds = problem.bounds
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(bounds.width)):
            raise ValueError("stogo requires finite bounds and widths.")
    if isinstance(options.gradient_step, np.ndarray) and options.gradient_step.size != initial.size:
        raise ValueError("gradient_step must have one entry per variable.")

    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    limit = budget.total
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    generator = np.random.default_rng(options.rng)
    initial_state = None
    point = initial
    value = initial_value = math.nan
    gradient_count = 0
    runs: list[LocalRunRecord] = []
    history: list[StogoIteration] = []

    def observe(points: FloatArray) -> FloatArray:
        """Scalarize each row once and retain improvements even from interrupted sweeps."""
        nonlocal point, value
        if not np.all(bounds.contains(points)):
            raise ValueError("A gradient probe left the current stogo box.")
        values = evaluator.values(points)
        if not np.all(np.isfinite(values)):
            raise ValueError("stogo requires finite merit values.")
        best = int(np.argmin(values))
        if math.isnan(value) or values[best] < value:
            point, value = points[best].copy(), float(values[best])
        return values

    # The local solver receives the scalar values from observe. This keeps
    # even rejected trials comparable without reevaluating a local endpoint.
    local_options = LimitedMemoryBFGSOptions(
        max_iterations=options.local_max_iterations,
        gradient_step=options.gradient_step,
        gradient_tolerance=options.gradient_tolerance,
        retain_line_search=False,
        retain_evaluations=False,
    )
    queue: list[tuple[float, int, Bounds]] = []
    pending: list[tuple[Bounds, int | None, int | None]] = []
    if np.any(bounds.width > 0) and (
        gradient_function is not None or np.all(bounds.width >= _stencil_width(bounds))
    ):
        pending.append((bounds, None, None))
    status = OptimizationStatus.MAX_ITERATIONS
    try:
        initial_value = float(observe(initial[None, :])[0])
        for iteration in range(1, options.max_iterations + 2):
            if evaluator.objective_evaluations == limit:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if iteration > options.max_iterations:
                break
            # Visit both children before ranking this split against the other leaves.
            while not pending and queue:
                _, parent, box = heapq.heappop(queue)
                children = _split(box, gradient_function is None)
                if children is not None:
                    axis, left, right = children
                    pending.extend(((right, parent, axis), (left, parent, axis)))
            if not pending:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                break
            bounds, parent_iteration, split_dimension = pending.pop()
            sample = initial if parent_iteration is None else _midpoint(bounds)
            sample_value = (
                initial_value if parent_iteration is None else float(observe(sample[None, :])[0])
            )
            box_problem = replace(problem, bounds=bounds, initial_design=sample, objective=observe)
            gradients = _LineGradients(
                ObjectiveEvaluator(box_problem), bounds, local_options, gradient_function
            )
            try:
                sample_gradient, _ = gradients.evaluate(sample, sample_value)
            finally:
                gradient_count += gradients.calls
            limits = np.abs(sample_gradient)
            before = len(runs)
            for _ in range(options.starts_per_box):
                remaining = limit - evaluator.objective_evaluations
                if not remaining:
                    status = OptimizationStatus.MAX_EVALUATIONS
                    break
                if initial_state is None:
                    initial_state = copy.deepcopy(generator.bit_generator.state)
                start = np.clip(
                    bounds.lower + generator.random(initial.size) * bounds.width,
                    bounds.lower,
                    bounds.upper,
                )
                local = limited_memory_bfgs(
                    replace(with_row_cap(box_problem, remaining), initial_design=start),
                    options=local_options,
                    gradient_function=gradient_function,
                )
                # Restore the original objective for later inspection outside this run.
                local = replace(
                    local,
                    problem=replace(local.problem, objective=caller_problem.objective),
                    evaluation_options=options.evaluation,
                )
                runs.append(LocalRunRecord(start, local, local.counts))
                gradient_count += local.counts.gradient or 0
                for step in local.history:
                    assert isinstance(step, GradientIteration)
                    np.maximum(limits, np.abs(step.gradient), out=limits)
                if local.status == OptimizationStatus.MAX_EVALUATIONS:
                    status = OptimizationStatus.MAX_EVALUATIONS
                    break

            distance = np.maximum(sample - bounds.lower, bounds.upper - sample)
            with np.errstate(over="ignore", under="ignore"):
                estimate = sample_value - float(limits @ distance)
            history.append(
                StogoIteration(
                    iteration=iteration,
                    point=point,
                    objective_value=value,
                    bounds=bounds,
                    parent_iteration=parent_iteration,
                    split_dimension=split_dimension,
                    sample=sample,
                    sample_value=sample_value,
                    sample_gradient=sample_gradient,
                    gradient_limits=limits,
                    estimated_lower_bound=estimate if math.isfinite(estimate) else None,
                    starts=np.array([r.start for r in runs[before:]]).reshape(-1, initial.size),
                    local_run_indices=tuple(range(before, len(runs))),
                )
            )
            _retain_history(history, options.history_stride, options.history_limit)
            stopped = options.stop_callback is not None and options.stop_callback(history[-1])
            if (
                status == OptimizationStatus.MAX_EVALUATIONS
                or evaluator.objective_evaluations == limit
            ):
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            if stopped:
                status = OptimizationStatus.STOPPED
                break
            if not math.isfinite(estimate):
                status = OptimizationStatus.NUMERICAL_ERROR
                break
            heapq.heappush(queue, (estimate, iteration, bounds))
    except EvaluationBudgetExceededError:
        status = OptimizationStatus.MAX_EVALUATIONS

    messages = {
        OptimizationStatus.MAX_ITERATIONS: "The search reached the box limit.",
        OptimizationStatus.MAX_EVALUATIONS: "The objective row budget ended the search.",
        OptimizationStatus.STOPPED: "The callback stopped the search.",
        OptimizationStatus.NO_REPRESENTABLE_PROGRESS: "No box has room for another search.",
        OptimizationStatus.NUMERICAL_ERROR: "The box estimate exceeded the finite range.",
    }
    return StogoResult(
        problem=problem,
        point=point,
        objective_value=value,
        initial_point=initial,
        initial_objective_value=initial_value,
        status=status,
        success=False,
        message=messages[status],
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(gradient=gradient_count, subproblems=len(runs)),
        history=tuple(history),
        initial_rng_state=initial_state,
        local_runs=tuple(runs),
    )
