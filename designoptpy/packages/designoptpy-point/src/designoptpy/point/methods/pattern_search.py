# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded coordinate pattern search for a scalar objective.

Pattern search compares objective values only, so it needs no derivatives. Each iteration polls
the current design: it evaluates one step down and one step up along each coordinate. The step
of a coordinate is the mesh size times its bound width. A step that leaves the box is clipped to
the bound, and a step that does not change the design is dropped. The mesh grows after a poll
accepts a design, and it shrinks after a poll that evaluated every poll point without success.

The poll ranks designs feasibility first:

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

A first-improvement poll accepts the first candidate that ranks before the current design, so the
poll order changes the path. A complete poll evaluates every candidate and accepts the best one.

Convergence needs evidence: an unsuccessful poll that evaluated every poll point and shrank the
mesh to its tolerance. A poll that the evaluation budget cut short is no such evidence. A small
mesh shows only that the nearby coordinate steps do not improve the design. It does not prove
stationarity, and it does not prove a global minimum.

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
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.evaluation import ObjectiveEvaluator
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
        counts. A poll is cut to the remaining rows.
    initial_mesh_size : float, default=0.1
        Mesh size of the first poll, as a fraction of each bound width. Finite and positive.
    mesh_expansion : float, default=2.0
        Factor of the mesh size after an accepted poll. Finite and greater than 1.
    mesh_contraction : float, default=0.5
        Factor of the mesh size after an unsuccessful poll that evaluated every poll point, in
        (0, 1).
    mesh_tolerance : float, default=1e-6
        Convergence tolerance of the mesh size. Finite and positive.
    objective_tolerance : float, default=0.0
        Objective decrease that a candidate must exceed when the objective decides its rank
        against the current design: both feasible, or both infeasible with close violations.
        Finite and at least 0. It is not a convergence test.
    complete_poll : bool, default=False
        True selects the complete poll, False the first-improvement poll (module docstring). A
        complete poll compares the candidates that rank before the current design with each
        other without ``objective_tolerance``. Tradeoff: a complete poll costs more rows per
        poll. Neither policy leads to a better basin in general.
    batch_poll : bool, default=False
        True evaluates the whole poll in one callback batch instead of one call per row. It
        requires ``complete_poll=True``, because a first-improvement poll stops early. It suits
        a vectorized or parallel model. A deterministic model gives the same values, accepted
        rows, and row counts. Tradeoff: ``counts`` report fewer batches, and an
        ``evaluation_budget`` of the problem denies the whole batch instead of the first row
        beyond the budget, so the rows evaluated before a budget stop can differ. A stateful or
        noisy model can return other values in one batch.
    randomize_poll : bool, default=False
        True shuffles the poll order at each poll. False keeps the fixed order of
        :func:`_poll_points`.
    rng : Generator | int | None, default=None
        Source of the poll order: a NumPy Generator, a seed (an integer, at least 0), or None
        for fresh entropy from the operating system. Only ``randomize_poll=True`` draws from it.
    stop_callback : StopCallback | None, default=None
        Called after each poll. A True return stops the run with STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain, or ``batch_poll`` is True
        without ``complete_poll``.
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
        Evaluated poll points in poll order, shape (n_evaluated, n_variables). A first-improvement
        poll or a budget stop can leave points unevaluated; they do not appear.
    poll_objectives : FloatArray
        Objective value of each row of ``poll_points``.
    poll_violations : FloatArray
        Overall violation of each row of ``poll_points``, without tolerance allowance:
        :meth:`ConstraintValues.total_violation` with tolerance 0.
    accepted : BoolArray
        One flag per row of ``poll_points``. True marks the accepted row. All False means that
        the poll kept the current design.
    """

    mesh_size: float
    poll_points: FloatArray
    poll_objectives: FloatArray
    poll_violations: FloatArray
    accepted: BoolArray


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
    """Minimize a scalar objective with bounded, feasibility-first coordinate polling.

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
        The last accepted design, its residuals, the counts, and the poll records.
        :class:`~designoptpy.point.OptimizationStatus` defines each status. Specific to this
        solver: a box where every coordinate is fixed gives CONVERGED without a poll. A poll
        where every step rounds to the current design gives NO_REPRESENTABLE_PROGRESS.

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
    # Convert the rng control once. Only a randomized poll order draws from it, so the
    # result records the state before the first draw only in that case.
    generator = np.random.default_rng(options.rng)
    initial_rng_state = (
        copy.deepcopy(generator.bit_generator.state) if options.randomize_poll else None
    )
    evaluator = ObjectiveEvaluator(problem)
    current = problem.initial_design[0].copy()
    # The poll reads only the merit and the constraint values, so it builds no evaluation records.
    current_values, current_constraints = evaluator.values_and_constraints(current)
    current_objective_value = float(current_values[0])
    current_standing = _standing(current_objective_value, current_constraints)
    initial_objective_value = current_objective_value
    initial_point = current.copy()
    mesh_size = options.initial_mesh_size
    history: list[PatternSearchIteration] = []
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."

    for iteration in range(1, options.max_iterations + 1):
        if evaluator.objective_evaluations >= options.max_evaluations:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break
        poll_points = _poll_points(problem, current, mesh_size)
        if poll_points.shape[0] == 0:
            # Only a fixed box has no motion to test. Rounding collapse proves nothing.
            if np.all(problem.bounds.width == 0.0):
                status = OptimizationStatus.CONVERGED
                message = "Every coordinate is fixed, so no bounded design motion exists."
            else:
                status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                message = "No different bounded poll point is representable."
            break
        if options.randomize_poll:
            poll_points = poll_points[generator.permutation(poll_points.shape[0])]
        remaining = options.max_evaluations - evaluator.objective_evaluations
        poll_complete = poll_points.shape[0] <= remaining
        poll_points = poll_points[:remaining]
        poll_objectives: list[float] = []
        poll_violations: list[float] = []
        poll_constraints: list[ConstraintValues] = []
        poll_standings: list[_Standing] = []
        accepted_index: int | None = None
        best_index: int | None = None
        # A batch poll evaluates every row in one callback call; otherwise each row is one call.
        batch = evaluator.values_and_constraints(poll_points) if options.batch_poll else None
        for index, point in enumerate(poll_points):
            if batch is None:
                values, candidate_constraints = evaluator.values_and_constraints(point)
                candidate_fun = float(values[0])
            else:
                candidate_fun = float(batch[0][index])
                candidate_constraints = batch[1].row(index)
            candidate = _standing(candidate_fun, candidate_constraints)
            poll_objectives.append(candidate_fun)
            poll_constraints.append(candidate_constraints)
            poll_standings.append(candidate)
            poll_violations.append(float(candidate_constraints.total_violation()[0]))
            if _improves(candidate, current_standing, options.objective_tolerance):
                if best_index is None or _improves(candidate, poll_standings[best_index], 0.0):
                    # Qualify against the incumbent once, then rank qualified candidates.
                    best_index = index
                if not options.complete_poll:
                    accepted_index = index
                    break
        if options.complete_poll:
            accepted_index = best_index
        evaluated_points = poll_points[: len(poll_objectives)]
        accepted = np.zeros(len(poll_objectives), dtype=bool)
        if accepted_index is not None:
            accepted[accepted_index] = True
            current = evaluated_points[accepted_index].copy()
            current_objective_value = poll_objectives[accepted_index]
            current_constraints = poll_constraints[accepted_index]
            current_standing = poll_standings[accepted_index]
        history.append(
            PatternSearchIteration(
                iteration=iteration,
                point=current.copy(),
                objective_value=current_objective_value,
                mesh_size=mesh_size,
                poll_points=evaluated_points.copy(),
                poll_objectives=np.asarray(poll_objectives, dtype=np.float64),
                poll_violations=np.asarray(poll_violations, dtype=np.float64),
                accepted=accepted,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if accepted_index is not None:
            mesh_size *= options.mesh_expansion
        elif poll_complete:
            mesh_size *= options.mesh_contraction
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if accepted_index is None and not poll_complete:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached before completing the poll."
            break
        if accepted_index is None and mesh_size <= options.mesh_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "A complete unsuccessful poll reduced the mesh to its tolerance."
            break
        if evaluator.objective_evaluations >= options.max_evaluations:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break

    feasible = bool(current_constraints.feasible()[0])
    if not feasible:
        message = "No feasible point was found; returning the least-violating poll point."
    return PatternSearchResult(
        problem=problem,
        point=current,
        objective_value=current_objective_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED and feasible,
        message=message,
        n_iterations=history[-1].iteration if history else 0,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_objective_value,
        history=tuple(history),
        final_constraints=current_constraints,
        initial_rng_state=initial_rng_state,
    )


def _poll_points(problem: OptimizationProblem, current: FloatArray, mesh_size: float) -> FloatArray:
    """Return the poll points of the current design: one step down and up per coordinate.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.
    current : FloatArray
        Current design inside the bounds, shape (n_variables,).
    mesh_size : float
        Positive mesh size, a fraction of each bound width.

    Returns
    -------
    FloatArray
        Distinct points inside the bounds that differ from ``current``, shape
        (n_points, n_variables) with ``0 <= n_points <= 2 * n_variables``. The rows are in
        lexicographic order: the down steps by increasing coordinate, then the up steps by
        decreasing coordinate.
    """

    scale = mesh_size * problem.bounds.width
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


@dataclass(frozen=True, slots=True)
class _Standing:
    """Ranking data of one evaluated design.

    Attributes
    ----------
    objective : float
        Objective value of the design.
    feasible : bool
        True when every constraint meets its source tolerance.
    violation : float
        Overall violation beyond the source tolerances, ``total_violation(None)``.
    """

    objective: float
    feasible: bool
    violation: float


def _standing(objective: float, constraints: ConstraintValues) -> _Standing:
    """Return the ranking data of one design, computed once for all its comparisons.

    Parameters
    ----------
    objective : float
        Objective value of the design.
    constraints : ConstraintValues
        One-row residuals of the design. A problem without constraints gives zero-column groups,
        which are feasible.

    Returns
    -------
    _Standing
        Objective, feasibility, and violation of the design.
    """

    return _Standing(
        objective,
        bool(constraints.feasible()[0]),
        # None measures the summed overall violation beyond each source tolerance.
        float(constraints.total_violation(None)[0]),
    )


def _improves(candidate: _Standing, current: _Standing, objective_tolerance: float) -> bool:
    """Return whether a candidate ranks before the current design.

    The module docstring states the feasibility-first rule. A lower violation must be lower by
    more than the float64 machine epsilon. Two violations are close when they differ by at most
    ``1e-8 + 1e-5 * |current violation|``; the objective then decides.

    Parameters
    ----------
    candidate, current : _Standing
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
