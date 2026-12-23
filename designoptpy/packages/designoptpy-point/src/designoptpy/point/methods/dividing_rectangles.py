# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Global search by dividing rectangles (DIRECT) in a finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

DIRECT maps the free coordinates to a unit cube and samples its center. For
each rectangle, a small center value f favors local search. A large normalized
center-to-corner distance d favors exploration. A potentially optimal rectangle
minimizes f - K d for some positive slope K and beats the incumbent by the
required margin. These rectangles lie on the lower-right convex hull of (d, f).
The slope can differ between rectangles. The search needs no derivative or
known Lipschitz constant.

The method probes both outer thirds of every longest side. It cuts first along
the side with the best probe, leaving that probe in a large rectangle. Each cut
trisects only the remaining central piece. Locally biased DIRECT (DIRECT-L)
uses longest side length for d and selects one rectangle per size. This reduces
exploration when many rectangles have the same size or value.

The barrier skips the objective at infeasible centers. If every largest
rectangle lacks a value, the search also explores the oldest one. This keeps
the search moving without treating missing values as ties. Jones's auxiliary function
instead uses the objective throughout the box. For a target t below the best
feasible value, the score is (max(f - t, 0) + v) / d. Here v sums constraint
excesses beyond their tolerances, weighted by observed objective-to-residual
slope ratios. The search considers all targets that meet the margin. Before
finding a feasible center it minimizes v / d. Both policies can miss a narrow
feasible region. An equality can exclude every sampled center.

A certificate needs a valid Lipschitz constant L for the scalarized objective
throughout the original box. Within each rectangle the objective is at least
f - L r, where r is the farthest corner distance from the sampled point in
physical coordinates. The minimum over the whole partition bounds the global
minimum. This argument requires deterministic, accurate values. The code
allows for center rounding and rounds the bound down and the gap up. It cannot
check the supplied constant or correct errors in callback values.

References
----------
Jones, Perttunen and Stuckman (1993), Lipschitzian optimization without the
Lipschitz constant. Gablonsky and Kelley (2001), A locally-biased form of
the DIRECT algorithm. Jones (2001), The DIRECT global optimization algorithm.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: abs(x[:, 0] - 2), [0], [0], [6])
>>> options = DividingRectanglesOptions(lipschitz_constant=1, gap_tolerance=0.01)
>>> result = dividing_rectangles(problem, options=options)
>>> result.success and result.gap <= 0.01
True
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class DividingRectanglesOptions(ImmutableArrayRecord):
    """Options for :func:`dividing_rectangles`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=100
        Maximum number of partition updates, at least zero.
    max_evaluations : int, default=10000
        Maximum total objective and nonlinear constraint rows, at least zero.
        Each trisection reserves room for both probes, including both objectives.
    epsilon : float, default=1e-4
        Finite nonnegative fraction of the absolute best feasible value required
        as predicted improvement. Larger fractions favor exploration.
    locally_biased : bool, default=False
        True uses DIRECT-L. Tradeoff: fewer probes can miss distant minima.
    lipschitz_constant : float | None, default=None
        Finite nonnegative bound on objective change per unit Euclidean distance
        in physical coordinates. None disables the certificate.
    gap_tolerance : float, default=1e-6
        Maximum certified absolute gap, finite and nonnegative.
    constraint_handling : {"barrier", "auxiliary-function"}, default="barrier"
        The barrier evaluates only feasible centers. The auxiliary function
        uses all objectives and requires consistent residual columns across batches.
        The absolute slope sums and weighted violations must fit in float64.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization policy. Penalty, multiplier and merit weights must be zero.
    history_stride : int, default=1
        Keep the first, latest and every k-th update, with k at least one.
    history_limit : int | None, default=None
        Retain at most this many recent records, at least one. None has no limit.
    retain_trials : bool, default=False
        Keep all probe points and values in each retained iteration.
    stop_callback : StopCallback | None, default=None
        Called after each update, including those later dropped. True stops the run.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    max_iterations: int = 100
    max_evaluations: int = 10_000
    epsilon: float = 1e-4
    locally_biased: bool = False
    lipschitz_constant: float | None = None
    gap_tolerance: float = 1e-6
    constraint_handling: Literal["barrier", "auxiliary-function"] = "barrier"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_trials: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate all controls before any callback runs."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for name in ("locally_biased", "retain_trials"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        for name in ("epsilon", "gap_tolerance", "lipschitz_constant"):
            value = getattr(self, name)
            if value is None and name == "lipschitz_constant":
                continue
            if value is None or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        object.__setattr__(
            self,
            "constraint_handling",
            parse_choice(
                self.constraint_handling,
                ("barrier", "auxiliary-function"),
                name="constraint_handling",
            ),
        )
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.evaluation.penalty_constant or any(
            np.any(getattr(self.evaluation, name) != 0)
            for name in (
                "inequality_lagrange",
                "equality_lagrange",
                "inequality_merit_weight",
                "equality_merit_weight",
            )
        ):
            raise ValueError("evaluation must have zero penalty, multipliers and merit weights.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DividingRectanglesIteration(IterationRecord):
    """One partition update and the resulting incumbent.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    rectangle_count : int
        Number of rectangles after the update.
    potentially_optimal_centers : FloatArray
        Selected centers in physical coordinates before the cuts, one per row.
        A budget can restrict the cuts to a prefix of this selection.
    potentially_optimal_sizes : FloatArray
        Normalized size of each selected rectangle before the cuts.
    trial_points, trial_objectives : FloatArray | None
        New physical centers and scalarized values in probe order when
        ``retain_trials`` is True. A skipped objective has value positive infinity.
    lower_bound, gap : float | None
        Certificate after this update, as in :class:`DividingRectanglesResult`.
    """

    rectangle_count: int
    potentially_optimal_centers: FloatArray
    potentially_optimal_sizes: FloatArray
    trial_points: FloatArray | None
    trial_objectives: FloatArray | None
    lower_bound: float | None
    gap: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DividingRectanglesResult(OptimizationResult):
    """Result of :func:`dividing_rectangles` and its optional global certificate.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    rectangle_count : int
        Final partition size, zero if the center could not be sampled.
    final_constraints : ConstraintValues | None
        Residuals observed at the returned center. None without a sample.
    lower_bound : float | None
        Global lower bound in objective units. None without a supplied constant,
        finite values at every center or a representable bound.
    gap : float | None
        Upper bound on the difference between the feasible incumbent and the
        lower bound. None if either is missing or the difference overflows.
        OPTIMAL requires a gap within tolerance and depends on the validity of
        ``lipschitz_constant``. By default only a budget or stop condition ends the search.
    """

    rectangle_count: int
    final_constraints: ConstraintValues | None
    lower_bound: float | None
    gap: float | None


def dividing_rectangles(
    problem: OptimizationProblem, *, options: DividingRectanglesOptions | None = None
) -> DividingRectanglesResult:
    """Search a finite box with DIRECT or its locally biased variant.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous variables with finite bounds. The box center replaces the
        supplied starting designs. Fixed coordinates stay at their bounds.
    options : DividingRectanglesOptions | None
        None uses :class:`DividingRectanglesOptions` defaults.

    Returns
    -------
    DividingRectanglesResult
        Best finite feasible observation, or the least violating center if none
        was found. A skipped objective is positive infinity. Without a sample
        the point is the box center and its objective is NaN.

    Raises
    ------
    ValueError
        A variable is integer, a bound is infinite or a callback violates its contract.
    """
    options = DividingRectanglesOptions() if options is None else options
    capped = with_row_cap(problem, options.max_evaluations)
    return replace(_divide(capped, options=options), problem=problem)


# An axis cell (i, n) spans [i / n, (i + 1) / n] in the unit cube.
# Integer indices keep equal lengths tied after any number of trisections.
type _Cell = tuple[int, int]
type _Axis = tuple[int, Fraction, Fraction]


@dataclass(slots=True, eq=False)
class _Rectangle:
    """One partition member, its center observation and its cached geometric evidence."""

    cells: list[_Cell]
    point: FloatArray
    value: float
    residuals: FloatArray
    excesses: FloatArray
    size: float = 0.0
    bound: float | None = None


def _round_up(value: Fraction) -> float:
    """Round a rational number toward positive infinity."""
    try:
        rounded = float(value)
    except OverflowError:
        return math.inf
    return math.nextafter(rounded, math.inf) if rounded < value else rounded


def _measure(rectangle: _Rectangle, axes: list[_Axis], options: DividingRectanglesOptions) -> None:
    """Update the normalized size and the separate physical lower bound after a cut."""
    if axes:
        counts = [n for _, n in rectangle.cells]
        longest = min(counts)
        long_count = counts.count(longest)
        # Each short side is one third as long as a longest side.
        rectangle.size = 1 / longest
        if not options.locally_biased:
            rectangle.size *= math.sqrt(long_count + (len(axes) - long_count) / 9) / 2

    constant = options.lipschitz_constant
    if constant is None or not math.isfinite(rectangle.value):
        return
    # Compute the exact squared distance to the farthest corner. The callback
    # received a rounded point, which may be off center by an appreciable fraction
    # of a narrow cell. Fixed coordinates contribute zero.
    squared = Fraction(0)
    for (column, lower, width), (index, count) in zip(axes, rectangle.cells, strict=True):
        radius = width / (2 * count)
        midpoint = lower + (2 * index + 1) * radius
        error = abs(Fraction(float(rectangle.point[column])) - midpoint)
        squared += (radius + error) ** 2
    squared *= Fraction(constant) ** 2
    # Round the square root up to a multiple of the smallest positive float.
    # ceil(sqrt(x)) = 1 + floor(sqrt(ceil(x) - 1)) for positive x.
    unit = 1 << 1074
    steps = 0
    if squared:
        steps = 1 + math.isqrt((squared.numerator * unit**2 - 1) // squared.denominator)
    bound = -_round_up(Fraction(steps, unit) - Fraction(rectangle.value))
    rectangle.bound = bound if math.isfinite(bound) else None


def _certificate(
    partition: list[_Rectangle], incumbent: float
) -> tuple[float | None, float | None]:
    """Use every cell and only a feasible finite upper bound."""
    lower = math.inf
    for rectangle in partition:
        if rectangle.bound is None:
            return None, None
        lower = min(lower, rectangle.bound)
    if not math.isfinite(incumbent):
        return lower, None
    gap = _round_up(Fraction(incumbent) - Fraction(lower))
    return lower, gap if math.isfinite(gap) and gap >= 0 else None


def _hull(
    classes: dict[float, tuple[float, list[int]]],
    target: float,
    start: float,
    end: float,
) -> list[int]:
    """Find all lower-right hull members supported by a slope in [start, end]."""
    hull: list[tuple[float, float, float]] = []
    for size in sorted(classes):
        value = classes[size][0]
        # The supporting slopes must increase along the lower hull. Preserve
        # collinear points, which minimize the same prediction at the same slope.
        slope = 0.0
        while hull:
            previous_size, previous_value, previous_slope = hull[-1]
            slope = (value - previous_value) / (size - previous_size)
            if slope > 0 and slope >= previous_slope:
                break
            hull.pop()
        hull.append((size, value, slope if hull else 0.0))

    selected: list[int] = []
    for i, (size, value, slope) in enumerate(hull):
        next_slope = hull[i + 1][2] if i + 1 < len(hull) else math.inf
        # The largest supporting slope gives the best prediction. The
        # epsilon test therefore needs just this end of the slope interval.
        upper = min(end, next_slope)
        if max(start, slope, (value - target) / size) <= upper:
            selected.extend(classes[size][1])
    return selected


def _potentially_optimal(
    partition: list[_Rectangle],
    incumbent: float,
    rates: FloatArray,
    options: DividingRectanglesOptions,
) -> list[_Rectangle]:
    """Select DIRECT rectangles, including Jones's piecewise linear auxiliary scores."""
    sizes = np.array([r.size for r in partition])
    if np.any(sizes == 0):
        return []
    values = np.array([r.value for r in partition])
    finite = np.isfinite(values)
    costs = np.zeros(len(partition))
    auxiliary = options.constraint_handling == "auxiliary-function" and rates.size > 1
    if auxiliary:
        # Normalize violation units by the observed absolute rates of change.
        # With a constant objective use a positive unit rate for feasibility search.
        if not np.all(np.isfinite(rates)):
            return []
        with np.errstate(over="ignore", invalid="ignore"):
            weights = (rates[0] or 1.0) / np.maximum(rates[1:], 1e-30)
            costs = np.stack([r.excesses for r in partition]) @ weights
        if not np.all(np.isfinite(costs)):
            return []

    scale = max(float(np.max(np.abs(values[finite]), initial=0)), float(np.max(costs)), 1e-300)
    with np.errstate(over="ignore"):
        activation = (costs / scale) / sizes
    if not np.all(np.isfinite(activation)):
        return []
    if not np.any(finite) or not math.isfinite(incumbent):
        if not auxiliary:
            return [partition[int(np.argmax(sizes))]]
        selected = np.flatnonzero(activation == np.min(activation)).tolist()
    else:
        # For a target t and slope K, the auxiliary score is <= K exactly when
        # v <= K d and f + v - K d <= t. Thus each line enters the hull at K = v/d.
        # Feasible centers enter together at zero, giving the usual DIRECT hull.
        target = incumbent / scale - options.epsilon * abs(incumbent / scale)
        heights = values / scale + costs / scale
        order = np.flatnonzero(finite)
        if auxiliary:
            # At equal activation the flat parts of several curves can tie.
            # Admit higher objective values first to retain every such tie.
            order = order[np.lexsort((-values[order], activation[order]))]
        classes: dict[float, tuple[float, list[int]]] = {}
        eligible: dict[int, None] = {}
        start = 0.0
        for row in order.tolist():
            size, height = float(sizes[row]), float(heights[row])
            if size in classes and height > classes[size][0]:
                continue
            if activation[row] > 0:
                eligible.update(
                    dict.fromkeys(_hull(classes, target, start, float(activation[row])))
                )
                start = float(activation[row])
            if size in classes and height == classes[size][0]:
                classes[size][1].append(row)
            else:
                classes[size] = height, [row]
        eligible.update(dict.fromkeys(_hull(classes, target, start, math.inf)))
        selected = list(eligible)
        # If every largest rectangle was blocked, still explore this scale.
        largest = int(np.argmax(sizes))
        if sizes[largest] > np.max(sizes[finite]):
            selected.append(largest)

    unique: list[_Rectangle] = []
    used_sizes: set[float] = set()
    for index in selected:
        rectangle = partition[index]
        if options.locally_biased and rectangle.size in used_sizes:
            continue
        unique.append(rectangle)
        used_sizes.add(rectangle.size)
    return unique


def _probes(
    selected: list[_Rectangle], axes: list[_Axis], pairs: int
) -> tuple[FloatArray, list[tuple[_Rectangle, int]]]:
    """Plan a batch of symmetric probes, keeping each trisection indivisible."""
    points: list[FloatArray] = []
    cuts: list[tuple[_Rectangle, int]] = []
    for parent in selected:
        longest = min(n for _, n in parent.cells)
        for axis, (index, count) in enumerate(parent.cells):
            if count != longest:
                continue
            column, lower, width = axes[axis]
            for offset in (1, 5):
                sample = parent.point.copy()
                sample[column] = float(lower + width * Fraction(6 * index + offset, 6 * count))
                points.append(sample)
            cuts.append((parent, axis))
            if len(cuts) == pairs:
                return np.stack(points), cuts
    return np.stack(points), cuts


def _subdivide(
    partition: list[_Rectangle],
    axes: list[_Axis],
    cuts: list[tuple[_Rectangle, int]],
    children: list[_Rectangle],
    rates: FloatArray,
    options: DividingRectanglesOptions,
) -> None:
    """Trisect each selected rectangle in ascending order of its best probe values."""
    by_parent: dict[_Rectangle, list[tuple[int, _Rectangle, _Rectangle]]] = {}
    for pair, (parent, axis) in enumerate(cuts):
        left, right = children[2 * pair : 2 * pair + 2]
        by_parent.setdefault(parent, []).append((axis, left, right))
        if rates.size > 1:
            step = 1 / (3 * parent.cells[axis][1])
            if not step:
                rates[0] = math.inf
                continue
            for child in (left, right):
                if math.isfinite(parent.value) and math.isfinite(child.value):
                    with np.errstate(over="ignore"):
                        rates[0] += abs(child.value - parent.value) / step
                        rates[1:] += np.abs(child.residuals - parent.residuals) / step

    for parent, trials in by_parent.items():
        trials.sort(key=lambda trial: min(trial[1].value, trial[2].value))
        for axis, left, right in trials:
            index, count = parent.cells[axis]
            # Each later cut acts only on the current middle rectangle.
            for child, offset in ((left, 0), (right, 2)):
                child.cells = parent.cells.copy()
                child.cells[axis] = 3 * index + offset, 3 * count
                _measure(child, axes, options)
                partition.append(child)
            parent.cells[axis] = 3 * index + 1, 3 * count
        _measure(parent, axes, options)


@account_evaluations
def _divide(
    problem: OptimizationProblem, *, options: DividingRectanglesOptions
) -> DividingRectanglesResult:
    """Run the search under the smaller of the problem and solver row budgets."""
    problem.require_continuous("dividing_rectangles")
    lower, upper = problem.bounds.lower, problem.bounds.upper
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("dividing_rectangles requires finite bounds.")
    axes: list[_Axis] = []
    center = lower.copy()
    for column in np.flatnonzero(lower < upper).tolist():
        start = Fraction(float(lower[column]))
        width = Fraction(float(upper[column])) - start
        axes.append((column, start, width))
        center[column] = float(start + width / 2)

    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    callbacks = 0 if problem.constraints is None else problem.constraints.callback_count
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    limit = budget.total

    def remaining() -> int:
        """Reserve all callback rows even when the barrier may save an objective row."""
        used = evaluator.objective_evaluations + evaluator.constraint_evaluations
        return (limit - used) // (1 + callbacks)

    history: list[DividingRectanglesIteration] = []
    partition: list[_Rectangle] = []
    initial_value = math.nan
    point, value = center, math.nan
    violation = math.inf
    witness: ConstraintValues | None = None
    bound: float | None = None
    gap: float | None = None

    def observe(points: FloatArray) -> tuple[list[_Rectangle], FloatArray]:
        """Keep the exact witness of the best observed center, even during feasibility search."""
        nonlocal point, value, violation, witness
        if options.constraint_handling == "barrier":
            values, constraints, _ = evaluator.constraints_then_feasible_values(points)
        else:
            values, constraints = evaluator.values_and_constraints(points)

        violations = constraints.violation(None)
        best = int(np.lexsort((values, violations))[0])
        if witness is None or (violations[best], values[best]) < (violation, value):
            point, value = points[best], float(values[best])
            violation = float(violations[best])
            witness = constraints.row(best)

        if options.constraint_handling == "auxiliary-function":
            residuals = np.hstack((constraints.inequality, constraints.equality))
            excesses = np.hstack(constraints._excesses(None))
        else:
            residuals = excesses = np.empty((len(points), 0))
        rectangles = [
            _Rectangle([], x, float(y), g, excess)
            for x, y, g, excess in zip(points, values, residuals, excesses, strict=True)
        ]
        return rectangles, values

    status = OptimizationStatus.MAX_EVALUATIONS
    message = "The evaluation budget cannot admit the center."
    try:
        if remaining():
            partition, values = observe(center[None, :])
            initial_value = float(values[0])
            root = partition[0]
            root.cells = [(0, 1)] * len(axes)
            _measure(root, axes, options)
            rates = np.zeros(1 + root.residuals.size)
            incumbent = value if violation == 0 else math.inf
            bound, gap = _certificate(partition, incumbent)

            for iteration in range(1, options.max_iterations + 2):
                if gap is not None and gap <= options.gap_tolerance:
                    status = OptimizationStatus.OPTIMAL
                    message = "The certified global gap meets the tolerance."
                    break
                if iteration > options.max_iterations:
                    status = OptimizationStatus.MAX_ITERATIONS
                    message = "The partition reached the iteration limit."
                    break
                if not axes:
                    status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                    message = "The box has no free coordinate."
                    break
                pairs = remaining() // 2
                if not pairs:
                    message = "The evaluation budget cannot admit another trisection."
                    break
                selected = _potentially_optimal(partition, incumbent, rates, options)
                if not selected:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = "A rectangle selection score exceeded the finite range."
                    break
                sizes = np.array([r.size for r in selected])
                points, cuts = _probes(selected, axes, pairs)
                children, values = observe(points)
                _subdivide(partition, axes, cuts, children, rates, options)
                incumbent = value if violation == 0 else math.inf
                bound, gap = _certificate(partition, incumbent)
                history.append(
                    DividingRectanglesIteration(
                        iteration=iteration,
                        point=point,
                        objective_value=value,
                        rectangle_count=len(partition),
                        potentially_optimal_centers=np.stack([r.point for r in selected]),
                        potentially_optimal_sizes=sizes,
                        trial_points=points if options.retain_trials else None,
                        trial_objectives=values if options.retain_trials else None,
                        lower_bound=bound,
                        gap=gap,
                    )
                )
                _retain_history(history, options.history_stride, options.history_limit)
                if options.stop_callback is not None and options.stop_callback(history[-1]):
                    status = OptimizationStatus.STOPPED
                    message = "Stopped by callback."
                    break
    except EvaluationBudgetExceededError:
        message = "The evaluation budget denied a callback batch."

    return DividingRectanglesResult(
        problem=problem,
        point=point,
        objective_value=value,
        initial_point=center,
        initial_objective_value=initial_value,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(),
        history=tuple(history),
        rectangle_count=len(partition),
        final_constraints=witness,
        lower_bound=bound,
        gap=gap,
    )
