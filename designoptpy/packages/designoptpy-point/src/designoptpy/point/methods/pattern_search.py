# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Minimize a bounded scalar objective by polling coordinate directions on an adaptive mesh.

The method accepts one continuous initial design, finite bounds, and optional general
constraints. It returns the retained design, objective, actual residuals, termination evidence,
and evaluated-poll history. It prefers feasible candidates over infeasible candidates. Among
feasible candidates, it requires objective improvement beyond objective_tolerance. Among
infeasible candidates, it prefers lower violation and then an improving objective when
violations are close. Complete polling selects the best improving evaluated candidate; default
polling stops at the first improvement. The mesh expands after acceptance and reduces after a
complete unsuccessful poll. The search stops on mesh tolerance, no remaining bounded motion, a
callback, or an evaluation or iteration budget. An infeasible endpoint cannot report convergence
success.

Mesh convergence needs evidence: an unsuccessful complete poll that reduces the mesh to
mesh_tolerance. A small start mesh or an accepted poll is no such evidence. A poll without a
direction reports CONVERGED only when every coordinate is fixed, because no design motion exists.
In every other case rounding made each poll step vanish. The search then reports
NO_REPRESENTABLE_PROGRESS, because the rounding collapse does not prove stationarity.

The method polls positive and negative coordinate steps scaled by mesh_size and design-bound
widths. This comparison requires no derivatives. A small mesh describes limited explored motion
and does not prove global optimality. PatternSearchIteration stores only evaluated polls and
their accepted mask.
Its mesh_size is the size used before the update. ObjectiveEvaluator supplies the scalar through its
default evaluation policy.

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

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Configure bounded coordinate polling, mesh changes, and stopping.

    The defaults are 100 iterations, 10000 objective rows, and initial_mesh_size=0.1. An accepted
    mesh expands by 2, and a complete unsuccessful mesh reduces by 0.5. mesh_tolerance=1e-6
    controls geometric stopping; objective_tolerance=0 controls required feasible objective
    improvement. Default polling stops at the first improving point and keeps a fixed poll order.
    History limits do not change callback visibility or actual evaluation counts.

    Attributes
    ----------
    history_stride : int
        The history retains the first, latest, and each stride-th iteration; callbacks still see
        every iteration. A positive integer.
    history_limit : int | None
        Maximum retained iteration records after stride thinning; None retains all selected records.
        A positive integer when supplied.
    max_iterations : int
        Maximum number of algorithm iterations. A nonnegative integer.
    max_evaluations : int
        Maximum number of objective evaluations. A positive integer.
    initial_mesh_size : float
        Starting step size of the coordinate poll mesh, relative to the
        bounded search-space extent.
    mesh_expansion : float
        Factor by which the mesh size grows after a successful poll.
    mesh_contraction : float
        Factor by which the mesh size shrinks after a complete unsuccessful poll.
        Strictly between zero and one.
    mesh_tolerance : float
        The search converges when a complete unsuccessful poll reduces the mesh size to this
        value or below. Finite and positive.
    objective_tolerance : float
        Required objective decrease for a feasible candidate; this is not a separate convergence
        check. Finite and nonnegative.
    complete_poll : bool
        Whether every poll direction is evaluated before choosing the best,
        instead of stopping at the first improving direction.
        The ranking of qualifying candidates does not reapply objective_tolerance.
        Complete polling compares all qualifying directions at higher evaluation cost.
        First improvement depends on poll order and can follow a different trajectory.
        Neither policy guarantees a better global basin.
    batch_poll : bool
        Whether a complete poll evaluates all its rows in one callback batch, default False.
        It requires ``complete_poll=True``, because the first-improvement poll stops early by
        design. One batch call suits a vectorized or parallel model: it replaces up to
        ``2 * n_variables`` calls of one row each. A deterministic row-wise model gives the same
        values, the same accepted row, and the same row counts. Tradeoff: the batch counts
        drop, and a problem ``evaluation_budget`` denies the whole poll batch instead of the
        first row beyond the budget, so the rows evaluated before a budget stop can differ. A
        stateful or noisy model can return other values in one batch.
    randomize_poll : bool
        Whether the order in which poll directions are tried is randomized
        each iteration.
    rng : Generator | int | None
        Random generator of the poll order: a NumPy Generator, a nonnegative integer seed, or
        None for fresh operating-system entropy. Only ``randomize_poll=True`` draws from it.
    stop_callback : StopCallback | None
        Optional callback called after each iteration. A true return value requests termination.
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
        """Validate mesh, budget, retention, and callback controls before polling.

        The method requires expansion above one and contraction between zero and one.
        These factors enlarge successful polls and reduce complete unsuccessful polls.
        The method freezes the validated configuration, so later caller changes cannot alter it.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`PatternSearchOptions`.

        Returns
        -------
        None
            The method validates and initializes this PatternSearchOptions instance in place. It
            returns no value.

        Raises
        ------
        TypeError, ValueError
            A poll control has an unsupported type or value, or ``batch_poll`` is True without
            ``complete_poll``.
        """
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
    """Record one evaluated bounded coordinate poll and its selected endpoint.

    mesh_size is the relative mesh before its next expansion or contraction. poll_points,
    poll_objectives, and poll_violations contain only evaluated rows. accepted identifies the chosen
    row or remains all false when the current design is retained. These records distinguish trial
    comparison from accepted design motion.

    Attributes
    ----------
    mesh_size : float
        Relative mesh used to generate this poll, before its subsequent update.
    poll_points : FloatArray
        Evaluated candidate designs, shape (n_evaluated_poll_points, n_variables).
    poll_objectives : FloatArray
        Evaluator scalar at each evaluated poll point.
    poll_violations : FloatArray
        Summed overall constraint violation at each evaluated poll point, the sum of positive
        inequality and absolute equality residuals (:meth:`ConstraintValues.total_violation`).
    accepted : BoolArray
        Mask selecting the accepted poll point; all false when the incumbent (best candidate so far)
        is kept.
    """

    mesh_size: float
    poll_points: FloatArray
    poll_objectives: FloatArray
    poll_violations: FloatArray
    accepted: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PatternSearchResult(OptimizationResult):
    """Return the pattern-search endpoint with final constraint residuals.

    Feasibility qualifies geometric convergence before success.
    The result can retain a least-violating endpoint when no feasible design was
    found.

    Attributes
    ----------
    final_constraints : ConstraintValues
        Combined constraint residuals at the returned design.
    """

    final_constraints: ConstraintValues


@account_evaluations
def pattern_search(
    problem: OptimizationProblem, *, options: PatternSearchOptions | None = None
) -> PatternSearchResult:
    """Minimize a bounded scalar through feasibility-first adaptive coordinate polling.

    The method uses the supplied PatternSearchOptions or its defaults.
    It evaluates positive and negative bounded coordinate directions until the selected
    polling policy is complete.
    It returns the retained endpoint, actual residuals, counts, and mesh and poll history.
    Objective comparisons select feasible improvements; lower constraint violation
    guides an infeasible starting design.

    Polling evaluates trial designs in selected directions. The mesh sets their relative step
    spacing. Expanding after improvement explores farther; contraction tests nearer designs after
    unsuccessful polls. A budget-truncated unsuccessful poll cannot justify mesh convergence.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem containing the objective, constraints, bounds, and initial design.
    options : PatternSearchOptions | None
        Initial mesh, mesh changes, tolerances, budgets, and polling controls.
        If omitted, the method uses :class:`PatternSearchOptions` defaults.

    Returns
    -------
    PatternSearchResult
        Final design, objective, constraint residuals, status, and evaluation counts.
        The result includes retained mesh and poll records. A fixed box gives CONVERGED without
        a poll. A free box whose poll steps all round to the current design gives
        NO_REPRESENTABLE_PROGRESS.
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
    """Return unique bounded positive and negative coordinate trial rows.

    The function scales each coordinate displacement by mesh_size times its bound width.
    It clips proposals and omits zero motion. The kept rows are distinct.
    It returns a zero-row matrix when no coordinate has nonzero bounded motion.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem with finite bounds.
    current : FloatArray
        Current design inside the bounds, shape (n_variables,).
    mesh_size : float
        Positive relative mesh size.

    Returns
    -------
    FloatArray
        Unique trial rows inside the bounds that differ from ``current``, shape
        (n_trials, n_variables) with ``0 <= n_trials <= 2 * n_variables``. The rows are in
        lexicographic order, the order of ``numpy.unique``.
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
    """Hold the ranking data of one evaluated design for the feasibility-first poll ordering.

    Attributes
    ----------
    objective : float
        Scalar objective of the design.
    feasible : bool
        Whether every constraint meets its source tolerance.
    violation : float
        Summed overall violation beyond each source tolerance,
        ``ConstraintValues.total_violation(None)``.
    """

    objective: float
    feasible: bool
    violation: float


def _standing(objective: float, constraints: ConstraintValues) -> _Standing:
    """Return the ranking data of one evaluated design.

    The poll compares each candidate with the current design and with the best candidate. The
    function computes the feasibility and the violation of a design once, so these comparisons
    do not compute them again.

    Parameters
    ----------
    objective : float
        Scalar objective of the design.
    constraints : ConstraintValues
        One-row residuals of the design. A problem without constraints gives zero-column groups,
        which are feasible.

    Returns
    -------
    _Standing
        Objective, feasibility under the source tolerances, and violation beyond them.
    """

    return _Standing(
        objective,
        bool(constraints.feasible()[0]),
        # None measures the summed overall violation beyond each source tolerance.
        float(constraints.total_violation(None)[0]),
    )


def _improves(candidate: _Standing, current: _Standing, objective_tolerance: float) -> bool:
    """Return whether a candidate improves the feasibility-first poll ordering.

    A feasible candidate beats an infeasible current design. If both are feasible, the function
    requires an objective decrease larger than objective_tolerance. If both are infeasible, it
    prefers lower overall violation beyond machine epsilon. When violations are close, an
    objective improvement can also qualify. Feasibility and violation use the tolerance of each
    constraint source.

    The overall violation of this ranking rule is the sum of the positive inequality and absolute
    equality excesses (:meth:`ConstraintValues.total_violation`). Every violated constraint adds
    to it, so a candidate that repairs one of several violations ranks better even when the
    largest violation stays the same.

    Parameters
    ----------
    candidate, current : _Standing
        Ranking data of the candidate and of the current design.
    objective_tolerance : float
        Nonnegative decrease that a feasible candidate must exceed.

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
    return bool(
        np.isclose(candidate.violation, current.violation)
        and candidate.objective < current.objective - objective_tolerance
    )
