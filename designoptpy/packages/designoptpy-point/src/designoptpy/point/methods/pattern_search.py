# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded pattern search for a scalar objective.

Each poll evaluates nearby designs without derivatives. Coordinate search tries both signs
of each coordinate step. Mesh adaptive direct search (MADS) varies the directions to find
descent between the axes. Its mesh spaces the possible steps. Its frame limits their reach.
Both sizes are fractions of each free coordinate's bound width.

Following Abramson, Audet, Dennis and Le Digabel (2009), both MADS variants start at
level L = 0. For initial size s, the mesh is s min(1, 4**(-L)) and the frame is s 2**(-L).
A success decreases L by one. A complete failure increases L by one. The mesh thus
refines faster than the frame, which lets integer directions approximate more angles.

- Lower triangular MADS (LTMADS, Audet and Dennis, 2006) saves one random column
  per level. A permuted triangular matrix completes the basis. Each column has
  maximum absolute entry 2**abs(L).
- Orthogonal MADS (OrthoMADS) scales and rounds a centered Halton point to a vector q.
  Its squared length is as close to 2**abs(L) as the rounding permits from below.
  The integer Householder matrix (qᵀq)I - 2qqᵀ supplies orthogonal directions.

Both variants poll both signs of every basis column, multiplied by the mesh size.
Clipping can move a trial off the mesh at a bound. The poll drops unchanged and duplicate
points. A first-improvement poll stops at the first qualifying row. A complete poll ranks
all qualifying rows.

The default constraint rule ranks designs feasibility first.

- A feasible design ranks before an infeasible design.
- Of two feasible designs, the one with the lower objective ranks first.
- Of two infeasible designs, the one with the lower overall violation ranks first. The overall
  violation is the sum of the positive inequality excesses and the absolute equality excesses
  beyond the constraint tolerances. When the violations are close, the lower objective ranks
  first.

An infeasible start therefore moves toward feasibility first. The overall violation counts every
violated constraint, so a step that repairs one of several violations ranks better, even when the
largest violation stays the same. Without a feasible design, the search returns the infeasible
design that it accepted last.

The progressive barrier (Audet and Dennis, 2009) can cross an infeasible region.
It polls the best feasible design and the best objective among infeasible designs
within a violation limit h_max. Ties favor smaller overall violation h. A feasible
improvement or a decrease in h or objective without increasing the other gives a
dominating poll. It expands the frame. If only a smaller positive h is available,
the frame stays unchanged and h_max drops to the largest observed h below the old
infeasible incumbent's h. Otherwise h_max takes that incumbent's h. Without an
infeasible incumbent the limit starts unbounded. Only an unsuccessful poll shrinks
the frame. The feasible incumbent takes precedence in the result.

The MADS convergence theorem concerns a refining subsequence of unsuccessful polls.
Under local Lipschitz continuity, constraint regularity and dense refining directions,
a feasible limit is Clarke stationary. No feasible direction has a negative generalized
directional derivative there. A finite run cannot establish those assumptions.
Reaching the mesh tolerance after a complete unsuccessful poll proves neither
stationarity nor global optimality.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designoptpy.point import pattern_search
>>> result = pattern_search(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first_poll = result.history[0]
>>> bool(np.any(first_poll.accepted))
True
>>> from designoptpy.point import PatternSearchOptions
>>> options = PatternSearchOptions(poll="orthomads", constraint_handling="progressive-barrier")
>>> pattern_search(problem, options=options).success
True
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from math import isfinite, ldexp

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods._mads import _MadsDirections
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class PatternSearchOptions(ImmutableArrayRecord):
    """Options of :func:`pattern_search`.

    Attributes
    ----------
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th poll record, at least 1.
        ``stop_callback`` still receives every poll.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 1. None keeps all.
        ``n_iterations`` and the counts include every poll either way.
    max_iterations : int, default=100
        Largest number of polls, at least 0.
    max_evaluations : int, default=10000
        Largest number of objective rows (evaluated designs), at least 1. The start design
        counts. Reused observations cost no rows.
    initial_mesh_size : float, default=0.1
        Mesh size of the first poll, as a fraction of each bound width. Finite and positive.
    mesh_expansion : float, default=2.0
        Coordinate mesh growth factor. Finite and greater than 1. MADS requires the default.
    mesh_contraction : float, default=0.5
        Coordinate mesh reduction factor in (0, 1). MADS requires the default.
    mesh_tolerance : float, default=1e-6
        Convergence tolerance of the mesh size. Finite and positive.
    objective_tolerance : float, default=0.0
        Objective decrease that a candidate must exceed when the objective decides its rank
        against the current design: both feasible, or both infeasible with close violations.
        The progressive barrier applies it to feasible comparisons and equal violations.
        Finite and at least 0. It is not a convergence test.
    complete_poll : bool, default=False
        True selects the complete poll, False the first-improvement poll (module docstring). A
        complete poll compares the candidates that rank before the current design with each
        other without ``objective_tolerance``. Tradeoff: a complete poll costs more rows per
        poll. Neither policy leads to a better basin in general.
    batch_poll : bool, default=False
        True evaluates all new rows of a poll in one callback batch. It
        requires ``complete_poll=True``, because a first-improvement poll stops early. It suits
        a vectorized or parallel model. A deterministic model gives the same values, accepted
        rows, and row counts. Tradeoff: ``counts`` report fewer batches, and an
        ``evaluation_budget`` of the problem denies the whole batch instead of the first row
        beyond the budget, so the rows evaluated before a budget stop can differ. A stateful or
        noisy model can return other values in one batch.
    randomize_poll : bool, default=False
        True shuffles the rows after the method constructs the poll.
    rng : Generator | int | None, default=None
        A NumPy Generator, a nonnegative seed, or None for fresh entropy.
        LTMADS and ``randomize_poll=True`` draw from it.
    stop_callback : StopCallback | None, default=None
        Called after each poll. A True return stops the run with STOPPED.
    poll : {"coordinate", "ltmads", "orthomads"}, default="coordinate"
        Coordinate steps, random triangular bases or deterministic orthogonal bases.
        MADS uses the level updates in the module docstring.
    constraint_handling : {"current", "progressive-barrier"}, default="current"
        Feasibility-first ranking or separate feasible and infeasible poll centers.
    reuse_poll_values : bool, default=False
        True stores the objective and constraint values of each design for this run.
        A bitwise identical design reuses the pair. For example, clipping can give
        the same point at a bound in several polls. This saves callback rows and can
        change budget stops. It costs memory and skips new samples of noisy or stateful
        callbacks. Use it only for deterministic callbacks with independent rows.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or value, batch polling lacks a complete poll,
        or a MADS poll specifies custom mesh factors.
    """

    history_stride: int = 1
    history_limit: int | None = None
    max_iterations: int = 100
    max_evaluations: int = 10_000
    initial_mesh_size: float = 0.1
    mesh_expansion: float = 2.0
    mesh_contraction: float = 0.5
    mesh_tolerance: float = 1e-6
    objective_tolerance: float = 0.0
    complete_poll: bool = False
    batch_poll: bool = False
    randomize_poll: bool = False
    rng: Generator | int | None = None
    stop_callback: StopCallback | None = None
    poll: str = "coordinate"
    constraint_handling: str = "current"
    reuse_poll_values: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        if self.initial_mesh_size <= 0.0 or not np.isfinite(self.initial_mesh_size):
            raise ValueError("initial_mesh_size must be finite and positive.")
        if self.mesh_expansion <= 1.0 or not np.isfinite(self.mesh_expansion):
            raise ValueError("mesh_expansion must be finite and greater than one.")
        if not 0.0 < self.mesh_contraction < 1.0:
            raise ValueError("mesh_contraction must lie in (0, 1).")
        if self.mesh_tolerance <= 0.0 or not np.isfinite(self.mesh_tolerance):
            raise ValueError("mesh_tolerance must be finite and positive.")
        if self.objective_tolerance < 0.0 or not np.isfinite(self.objective_tolerance):
            raise ValueError("objective_tolerance must be finite and nonnegative.")
        if (
            not isinstance(self.complete_poll, bool)
            or not isinstance(self.batch_poll, bool)
            or not isinstance(self.randomize_poll, bool)
        ):
            raise TypeError("complete_poll, batch_poll, and randomize_poll must be booleans.")
        if self.batch_poll and not self.complete_poll:
            raise ValueError("batch_poll requires complete_poll=True.")
        if not isinstance(self.reuse_poll_values, bool):
            raise TypeError("reuse_poll_values must be a bool.")
        object.__setattr__(
            self,
            "poll",
            parse_choice(self.poll, ("coordinate", "ltmads", "orthomads"), name="poll"),
        )
        object.__setattr__(
            self,
            "constraint_handling",
            parse_choice(
                self.constraint_handling,
                ("current", "progressive-barrier"),
                name="constraint_handling",
            ),
        )
        if self.poll != "coordinate" and (self.mesh_expansion != 2 or self.mesh_contraction != 0.5):
            raise ValueError("MADS requires mesh_expansion=2 and mesh_contraction=0.5.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PatternSearchIteration(IterationRecord):
    """One completed poll. ``point`` and ``objective_value`` describe the design after the poll.

    Attributes
    ----------
    mesh_size : float
        Mesh size of this poll, before the update that follows it.
    poll_points : FloatArray
        Points with new or reused values in poll order, shape (n_evaluated, n_variables).
        A first-improvement poll or a budget stop can leave points out.
    poll_objectives : FloatArray
        Objective value of each row of ``poll_points``.
    poll_violations : FloatArray
        Overall violation of each row of ``poll_points``, without tolerance allowance:
        :meth:`ConstraintValues.total_violation` with tolerance 0.
    accepted : BoolArray
        True marks each row selected as an incumbent. The barrier can select two rows
        or restore a previously observed infeasible incumbent.
    frame_size : float
        Poll radius before the update. It equals the mesh size for coordinate search.
    h_max : float | None
        Barrier limit after the poll, infinity while unbounded. None without a barrier.
    infeasible_point : FloatArray | None
        Infeasible barrier incumbent after the poll, shape (n_variables,), if available.
    n_reused_values : int
        Number of rows of ``poll_points`` that reused an observation without callbacks.
    """

    mesh_size: float
    poll_points: FloatArray
    poll_objectives: FloatArray
    poll_violations: FloatArray
    accepted: BoolArray
    frame_size: float
    h_max: float | None = None
    infeasible_point: FloatArray | None = None
    n_reused_values: int = 0


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PatternSearchResult(OptimizationResult):
    """Result of :func:`pattern_search`, with the residuals of the returned design.

    Attributes
    ----------
    final_constraints : ConstraintValues
        One-row residuals of the returned design, observed in the same callback batch as its
        objective value.
    """

    final_constraints: ConstraintValues


@account_evaluations
def pattern_search(
    problem: OptimizationProblem, *, options: PatternSearchOptions | None = None
) -> PatternSearchResult:
    """Minimize a scalar objective by polling a bounded mesh without derivatives.

    The module docstring explains the method and its limits.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous starting design in a box with finite bounds. Constraints are optional.
    options : PatternSearchOptions | None
        None uses ``PatternSearchOptions()``.

    Returns
    -------
    PatternSearchResult
        The selected incumbent, its residuals, the counts, and the poll records.
        :class:`~designoptpy.point.OptimizationStatus` defines each status. Specific to this
        solver: a box where every coordinate is fixed gives CONVERGED without a poll. A poll
        where every step rounds to the current design gives NO_REPRESENTABLE_PROGRESS.
        An unsuccessful adaptive poll also stops there if rounding prevents any
        motion in a free coordinate at one of its centers. The same status applies
        when a MADS basis can exceed the exact integer range of float64.

    Raises
    ------
    ValueError
        The problem has integer variables, more than one initial design, or an infinite bound.
    """

    options = PatternSearchOptions() if options is None else options
    problem.require_continuous("pattern_search")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("pattern_search requires exactly one initial design.")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("pattern_search requires finite bounds.")
    generator = np.random.default_rng(options.rng)
    uses_rng = options.randomize_poll or options.poll == "ltmads"
    initial_rng_state = copy.deepcopy(generator.bit_generator.state) if uses_rng else None
    evaluator = ObjectiveEvaluator(problem)
    start = problem.initial_design[0].copy()
    values, constraints = evaluator.values_and_constraints(start)
    initial = _observation(start, float(values[0]), constraints)
    known: dict[bytes, tuple[float, ConstraintValues]] = {}
    if options.reuse_poll_values:
        known[start.tobytes()] = (initial.objective, initial.constraints)
    current = initial
    barrier = _Barrier(initial) if options.constraint_handling == "progressive-barrier" else None
    # Keep the original coordinate method's termination rules for its existing callers.
    adaptive = options.poll != "coordinate" or barrier is not None
    free = problem.bounds.upper > problem.bounds.lower
    mads = None
    if options.poll != "coordinate" and np.any(free):
        mads = _MadsDirections(int(np.count_nonzero(free)), options.poll, generator)
    level = 0
    mesh_size = frame_size = options.initial_mesh_size
    history: list[PatternSearchIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."

    for iteration in range(1, options.max_iterations + 1):
        remaining = options.max_evaluations - evaluator.objective_evaluations
        if remaining <= 0:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break
        if adaptive and not current.finite:
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The initial objective or overall violation is not finite."
            break
        if not np.any(free):
            status = OptimizationStatus.CONVERGED
            message = "Every coordinate is fixed, so no bounded design motion exists."
            break
        directions = None
        if mads is not None:
            # Beyond this level float64 cannot represent every integer in the basis.
            if abs(level) > 53:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "The poll basis exceeds the exact integer range of float64."
                break
            directions = mads.directions(level)
        centers = [current.point]
        if barrier is not None and barrier.feasible is not None and barrier.infeasible is not None:
            centers.append(barrier.infeasible.point)
        with np.errstate(over="ignore", invalid="ignore"):
            scale = mesh_size * problem.bounds.width
            if adaptive and not np.all(np.isfinite(scale)):
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The scaled mesh exceeds the float64 range."
                break
            frames = [_poll_points(problem, center, scale, directions, free) for center in centers]
        if any(len(frame) == 0 for frame in frames):
            status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
            message = "No different bounded poll point is representable."
            break
        poll_points = frames[0] if len(frames) == 1 else _distinct_rows(np.vstack(frames))
        if not np.all(np.isfinite(poll_points)):
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "The bounded poll points are not finite."
            break
        if options.randomize_poll:
            poll_points = poll_points[generator.permutation(len(poll_points))]
        # A poll contains distinct rows. Only the first missing row beyond the
        # budget cuts the poll short. Earlier repeats keep their poll positions.
        if options.reuse_poll_values:
            missing = [i for i, point in enumerate(poll_points) if point.tobytes() not in known]
            poll_complete = len(missing) <= remaining
            if not poll_complete:
                poll_points = poll_points[: missing[remaining]]
            new_points = poll_points[missing[:remaining]] if options.batch_poll else None
        else:
            poll_complete = len(poll_points) <= remaining
            poll_points = poll_points[:remaining]
            new_points = poll_points if options.batch_poll else None
        trials: list[_Observation] = []
        best: _Observation | None = None
        batch = None
        if new_points is not None and len(new_points):
            batch = evaluator.values_and_constraints(new_points)
        reused = 0
        for index, point in enumerate(poll_points):
            stored = known.get(point.tobytes()) if options.reuse_poll_values else None
            if stored is not None:
                objective, constraints = stored
                reused += 1
            else:
                if batch is None:
                    values, constraints = evaluator.values_and_constraints(point)
                    objective = float(values[0])
                else:
                    objective = float(batch[0][index - reused])
                    constraints = batch[1].row(index - reused)
                if options.reuse_poll_values:
                    known[point.tobytes()] = (objective, constraints)
            candidate = _observation(point, objective, constraints)
            trials.append(candidate)
            if barrier is not None:
                qualifies = barrier.consider(candidate, options.objective_tolerance)
            else:
                qualifies = _improves(candidate, current, options.objective_tolerance)
                if qualifies and (best is None or _improves(candidate, best, 0.0)):
                    # Qualify against the incumbent once, then rank qualified candidates.
                    best = candidate
            if qualifies and not options.complete_poll:
                break

        if barrier is None:
            expand = best is not None
            changed = expand
            if best is not None:
                current = best
            infeasible = None
        else:
            current, expand, changed = barrier.update()
            infeasible = barrier.infeasible
        accepted = np.array([row is current or row is infeasible for row in trials])
        history.append(
            PatternSearchIteration(
                iteration=iteration,
                point=current.point,
                objective_value=current.objective,
                mesh_size=mesh_size,
                frame_size=frame_size,
                h_max=barrier.h_max if barrier is not None else None,
                infeasible_point=infeasible.point if infeasible is not None else None,
                poll_points=poll_points[: len(trials)],
                poll_objectives=np.array([row.objective for row in trials]),
                poll_violations=np.array([row.raw_violation for row in trials]),
                n_reused_values=reused,
                accepted=accepted,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if not changed and not poll_complete:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached before completing the poll."
            break
        if adaptive and not all(row.finite for row in trials):
            status = OptimizationStatus.NUMERICAL_ERROR
            message = "A poll objective or overall violation is not finite."
            break

        # A nonempty frame can still lose every trial along one free coordinate.
        # Check each center separately before using a failed poll to refine the mesh.
        if (
            adaptive
            and not changed
            and any(
                np.any(free & np.all(frame == center, axis=0))
                for center, frame in zip(centers, frames, strict=True)
            )
        ):
            status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
            message = "A free coordinate cannot move in this poll frame."
            break

        if mads is None:
            if expand:
                mesh_size *= options.mesh_expansion
            elif not changed:
                mesh_size *= options.mesh_contraction
            frame_size = mesh_size
        else:
            if expand:
                level -= 1
            elif not changed:
                level += 1
            mesh_size = ldexp(options.initial_mesh_size, -2 * max(level, 0))
            frame_size = options.initial_mesh_size * 2.0 ** (-level)
        if adaptive and (not isfinite(frame_size) or mesh_size == 0.0):
            status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
            message = "The next mesh or frame size is outside the float64 range."
            break
        if not changed and mesh_size <= options.mesh_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "A complete unsuccessful poll reduced the mesh to its tolerance."
            break
        if evaluator.objective_evaluations >= options.max_evaluations:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break

    if not current.feasible and not adaptive:
        message = "No feasible point was found; returning the least-violating poll point."
    elif not current.feasible:
        message += " No feasible point was found."
    return PatternSearchResult(
        problem=problem,
        point=current.point,
        objective_value=current.objective,
        status=status,
        success=status is OptimizationStatus.CONVERGED and current.feasible,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=initial.point,
        initial_objective_value=initial.objective,
        history=tuple(history),
        final_constraints=current.constraints,
        initial_rng_state=initial_rng_state,
    )


def _distinct_rows(points: FloatArray) -> FloatArray:
    """Drop duplicates from clipping and overlapping frames without changing poll order."""
    _, indices = np.unique(points, axis=0, return_index=True)
    return points[np.sort(indices)]


def _poll_points(
    problem: OptimizationProblem,
    current: FloatArray,
    scale: FloatArray,
    directions: IntArray | None,
    free: BoolArray,
) -> FloatArray:
    """Construct a bounded frame from the MADS basis or the ordered coordinate steps."""
    if directions is not None:
        points = np.tile(current, (len(directions), 1))
        points[:, free] += directions * scale[free]
        if not np.all(np.isfinite(points)):
            return points
        np.clip(points, problem.bounds.lower, problem.bounds.upper, out=points)
        return _distinct_rows(points[np.any(points != current, axis=1)])

    coordinates = np.arange(current.size)
    # Row i of each block is a copy of the current design with only coordinate i moved by its
    # step, down for the minus block and up for the plus block. Clipping keeps the rows inside
    # the bounds; a row that clipping or rounding returns to the current design is dropped.
    minus = np.tile(current, (current.size, 1))
    minus[coordinates, coordinates] -= scale
    minus = problem.bounds.clip(minus)
    plus = np.tile(current, (current.size, 1))
    plus[coordinates, coordinates] += scale
    plus = problem.bounds.clip(plus)[::-1]
    # The current design lies inside the bounds, so each kept row differs from it in exactly one
    # coordinate: lower in a minus row, higher in a plus row. The lexicographic row order is
    # therefore the minus rows by increasing coordinate, then the plus rows by decreasing
    # coordinate, and no two rows are equal.
    return np.vstack(
        (minus[np.any(minus != current, axis=1)], plus[np.any(plus != current, axis=1)])
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Observation:
    """One evaluated row and its constraint witness, retained together across polls."""

    point: FloatArray
    objective: float
    constraints: ConstraintValues
    feasible: bool
    violation: float
    raw_violation: float

    @property
    def finite(self) -> bool:
        """Only finite ranking data support a claim about a failed poll."""
        return isfinite(self.objective) and isfinite(self.violation)


def _observation(
    point: FloatArray, objective: float, constraints: ConstraintValues
) -> _Observation:
    """Measure violation beyond each constraint's own tolerance."""
    with np.errstate(over="ignore"):
        violation = float(constraints.total_violation(None)[0])
        raw_violation = float(constraints.total_violation()[0])
    return _Observation(
        point.copy(),
        objective,
        constraints,
        bool(constraints.feasible()[0]),
        violation,
        raw_violation,
    )


class _Barrier:
    """Keep both poll centers and the observations available when the threshold falls."""

    def __init__(self, initial: _Observation) -> None:
        self.feasible = initial if initial.feasible else None
        self.infeasible = None if initial.feasible else initial
        self.h_max = float("inf")
        self._next_feasible = self.feasible
        self._archive = {} if initial.feasible else {initial.violation: initial}

    def consider(self, row: _Observation, tolerance: float) -> bool:
        """Save eligible observations and report whether an opportunistic poll can stop."""
        if row.feasible:
            if self.feasible is not None and row.objective >= self.feasible.objective - tolerance:
                return False
            if self._next_feasible is None or row.objective < self._next_feasible.objective:
                self._next_feasible = row
            return True

        # No future threshold can exceed the old incumbent's violation.
        old = self.infeasible
        h = row.violation
        if not isfinite(h) or h > self.h_max:
            return False
        if old is not None and (
            h > old.violation or (h == old.violation and row.objective >= old.objective - tolerance)
        ):
            return False
        # The best objective at each smaller violation may become the next
        # incumbent even if a different point wins this poll.
        if h not in self._archive or row.objective < self._archive[h].objective:
            self._archive[h] = row
        return True

    def update(self) -> tuple[_Observation, bool, bool]:
        """Return the chosen observation, whether to expand, and whether either center changed."""
        old = self.infeasible
        limit = float("inf") if old is None else old.violation
        eligible = {h: row for h, row in self._archive.items() if h <= limit}
        best = min(eligible.values(), key=lambda row: (row.objective, row.violation), default=None)
        # A lower objective at equal violation or no worse objective at lower
        # violation dominates. A feasible gain also dominates independently.
        dominates = self.feasible is not self._next_feasible or best is not old
        if not dominates and any(h < limit for h in eligible):
            # A pure feasibility gain keeps the frame but excludes the old center.
            del eligible[limit]
            limit = max(eligible)
            best = min(eligible.values(), key=lambda row: (row.objective, row.violation))
        self.h_max = limit
        self._archive = eligible
        self.feasible = self._next_feasible
        self.infeasible = best
        selected = self.feasible if self.feasible is not None else best
        assert selected is not None
        return selected, dominates, dominates or best is not old


def _improves(candidate: _Observation, current: _Observation, objective_tolerance: float) -> bool:
    """Return whether a candidate ranks before the current design.

    The module docstring states the feasibility-first rule. A lower violation must be lower by
    more than the float64 machine epsilon. Two violations are close when they differ by at most
    ``1e-8 + 1e-5 * |current violation|``; the objective then decides.

    Parameters
    ----------
    candidate, current : _Observation
        Ranking data of the candidate and of the current design.
    objective_tolerance : float
        Objective decrease that the candidate must exceed, at least 0.

    Returns
    -------
    bool
        True when the candidate ranks before the current design.
    """

    if candidate.feasible != current.feasible:
        return candidate.feasible
    if candidate.feasible:
        return candidate.objective < current.objective - objective_tolerance
    if candidate.violation < current.violation - np.finfo(np.float64).eps:
        return True
    # The near-tie band has a fixed absolute part 1e-8 in violation units and a relative part
    # 1e-5. The absolute part dominates below a violation of 1e-3. Below about 1e-8, all
    # violations are close, so the objective ranks them.
    return bool(
        np.isclose(candidate.violation, current.violation, rtol=1e-5, atol=1e-8)
        and candidate.objective < current.objective - objective_tolerance
    )
