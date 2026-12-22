# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded Subplex search with adaptive groups of coordinates.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Rowan's Subplex method groups coordinates that moved similar distances in the last
cycle. It orders them by decreasing absolute displacement. Each group maximizes the
difference between its mean displacement magnitude and that of the remaining coordinates.
This keeps active coordinates together without building a simplex in the full space.
Strong interactions across groups can slow progress.

Each group starts a fresh Nelder-Mead simplex at the current best design. Its search
ends when the distance between the best and worst vertices falls to a fraction of its
initial value. The next group starts from that search's best vertex. A cycle visits
each free coordinate once. The next steps follow the displacement and reverse where
there was no motion. Their scale follows the ratio of displacement to step length in
the sum norm. With one group, each restart simply reduces the scale.

This variant works in fractions of the finite bound widths. Initial offsets turn inward
when necessary, and subsequent trials reflect at the bounds. Constraints affect the
search only through the merit terms of the evaluation policy. The final feasibility
check uses the constraint values observed with the accepted merit.

The convergence test checks both the cycle displacement and the reduced simplex steps.
Small steps alone cannot establish stationarity. A flat region or noise can stop progress
away from a minimum.

References
----------
T. Rowan, Functional Stability Analysis of Numerical Algorithms, PhD thesis,
University of Texas at Austin, 1990.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda rows: np.sum(rows**2, axis=1), [0.8] * 6, [-1.] * 6, [1.] * 6)
>>> result = subplex(problem)
>>> result.success and bool(np.allclose(result.point, 0., atol=1e-5))
True
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods.nelder_mead import NelderMeadOptions, _nelder_mead_step
from designoptpy.point.problem import ConstraintValues, OptimizationProblem, _normalize_real_fields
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
class SubplexOptions(ImmutableArrayRecord):
    """Controls for :func:`subplex`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    max_iterations : int, default=500
        Maximum number of full cycles, at least zero.
    max_evaluations : int, default=10000
        Maximum number of objective and nonlinear constraint rows combined, at least one.
    initial_step : float, default=0.05
        Starting step as a fraction of each free bound width, in (0, 1].
    step_tolerance : float, default=1e-7
        Finite nonnegative upper limit on :attr:`SubplexIteration.step_norm` at convergence.
    simplex_reduction : float, default=0.25
        Target fraction of the initial best-to-worst vertex distance, in (0, 1).
        Tradeoff: a larger fraction can save evaluations but reduces local refinement.
    step_reduction : float, default=0.1
        Minimum step scale factor for multiple groups, in (0, 1). Its reciprocal limits
        growth. Steps never exceed the bound width.
    history_stride : int, default=1
        Keep the first, the latest and every such cycle, at least one.
    history_limit : int | None, default=None
        Maximum number of recent records, at least one. None keeps all selected records.
    retain_evaluations : bool, default=False
        Keep the accepted merit decomposition at each recorded cycle end.
        Tradeoff: more memory and merit-policy work.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Merit policy. The default gives constraints zero weight during the search.
    stop_callback : StopCallback | None, default=None
        Receives each completed :class:`SubplexIteration` before the convergence test.
        True stops the search. None disables the callback.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or lies outside its domain.
    """

    max_iterations: int = 500
    max_evaluations: int = 10_000
    initial_step: float = 0.05
    step_tolerance: float = 1e-7
    simplex_reduction: float = 0.25
    step_reduction: float = 0.1
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate cycle controls and the evaluation policy."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not 0.0 < self.initial_step <= 1.0:
            raise ValueError("initial_step must lie in (0, 1].")
        if not np.isfinite(self.step_tolerance) or self.step_tolerance < 0:
            raise ValueError("step_tolerance must be finite and nonnegative.")
        for name in ("simplex_reduction", "step_reduction"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie in (0, 1).")
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a bool.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SubplexIteration(IterationRecord):
    """One completed cycle of subspace searches.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    subspaces : tuple[tuple[int, ...], ...]
        Groups in search order. Each holds two to five zero-based coordinate indices,
        or one index when only one coordinate is free.
    displacement : FloatArray
        Signed change in each coordinate divided by its bound width. Fixed entries are zero.
    steps : FloatArray
        Signed steps proposed for this cycle, in the same units as displacement.
    step_norm : float
        Larger of the maximum absolute displacement and the maximum absolute step
        times ``simplex_reduction``.
    """

    subspaces: tuple[tuple[int, ...], ...]
    displacement: FloatArray
    steps: FloatArray
    step_norm: float


def _partition(free: IntArray, displacement: FloatArray) -> tuple[tuple[int, ...], ...]:
    """Apply Rowan's mean-gap rule, choosing the shorter group on a tie."""
    order = free[np.argsort(-np.abs(displacement[free]), kind="stable")]
    changes = np.abs(displacement[order])
    # Equal initial steps then give exactly equal means for every partition.
    if changes[0] > 0:
        changes /= changes[0]
    suffix = np.cumsum(changes[::-1])[::-1]
    groups: list[tuple[int, ...]] = []
    start = 0
    while start < len(order):
        size = min(2, len(order) - start)
        best_gap = -np.inf
        for end in range(start + size, min(start + 5, len(order)) + 1):
            remaining = len(order) - end
            if remaining == 1:
                continue  # Every other positive remainder fits groups of two and three.
            rest_mean = suffix[end] / remaining if remaining else 0.0
            gap = np.mean(changes[start:end]) - rest_mean
            if gap > best_gap:
                best_gap, size = gap, end - start
        groups.append(tuple(int(index) for index in order[start : start + size]))
        start += size
    return tuple(groups)


def subplex(
    problem: OptimizationProblem, *, options: SubplexOptions | None = None
) -> ConstrainedOptimizationResult:
    """Minimize a scalar merit by repeated Nelder-Mead searches in adaptive subspaces.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        One continuous start with finite bounds and widths. The objective and any constraint
        callbacks take physical design rows and return one output row per design.
    options : SubplexOptions | None
        None uses ``SubplexOptions()``.

    Returns
    -------
    ConstrainedOptimizationResult
        Best observation with its constraint witness. Each iteration covers a complete
        cycle. ``counts.subproblems`` counts subspace searches started, including interrupted
        searches. Convergence requires a finite merit and a small normalized step norm
        or a finite merit with all coordinates fixed.

    Raises
    ------
    ValueError
        The problem has integer variables, lacks a single start or has nonfinite widths.
    """
    controls = SubplexOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    result = _bounded_subplex(capped, options=controls)
    return replace(result, problem=problem)


@account_evaluations
def _bounded_subplex(
    problem: OptimizationProblem, *, options: SubplexOptions
) -> ConstrainedOptimizationResult:
    """Run the cycle loop with one budget and one evaluator across all subspaces."""
    problem.require_continuous("subplex")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("subplex requires exactly one initial design.")
    lower, upper = problem.bounds.lower, problem.bounds.upper
    with np.errstate(over="ignore"):
        width = problem.bounds.width
    if not np.all(np.isfinite(width)):
        raise ValueError("subplex requires finite bounds and widths.")
    free = np.flatnonzero(width > 0)
    initial = problem.initial_design[0]
    point = initial.copy()
    value = initial_value = float("nan")
    witness: ConstraintValues | None = None
    record: ObjectiveEvaluation | None = None
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    simplex_options = NelderMeadOptions()
    rows = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    limit = budget.total
    history: list[SubplexIteration] = []
    completed = subproblems = 0

    def remaining_designs() -> int:
        """Count whole observations so that no trial can lose its constraint witness."""
        return (limit - evaluator.objective_evaluations - evaluator.constraint_evaluations) // rows

    def evaluate(
        designs: FloatArray,
    ) -> tuple[FloatArray, ConstraintValues, list[ObjectiveEvaluation | None]]:
        """Keep merit and constraint values from the same observation."""
        if options.retain_evaluations:
            merits, constraints, decompose = evaluator.values_constraints_and_records(designs)
            return merits, constraints, [decompose(i) for i in range(len(merits))]
        merits, constraints = evaluator.values_and_constraints(designs)
        return merits, constraints, [None] * len(merits)

    def search_subspace(indices: IntArray, steps: FloatArray) -> OptimizationStatus | None:
        """Reduce one simplex, retaining its best observation even on a budget stop."""
        nonlocal point, value, witness, record
        assert witness is not None
        base = (point[indices] - lower[indices]) / width[indices]

        def physical(vertices: FloatArray) -> FloatArray:
            """Expand normalized vertices into designs with the other coordinates fixed."""
            designs = np.tile(point, (len(vertices), 1))
            coordinates = np.where(
                vertices <= 0.5,
                lower[indices] + vertices * width[indices],
                upper[indices] - (1 - vertices) * width[indices],
            )
            designs[:, indices] = np.where(
                vertices == base,
                point[indices],
                np.clip(coordinates, lower[indices], upper[indices]),
            )
            return designs

        def trial(
            candidate: FloatArray,
        ) -> tuple[FloatArray, float, ConstraintValues, ObjectiveEvaluation | None]:
            """Reflect the trial inside the box before calling the evaluator."""
            folded = np.remainder(candidate, 2.0)
            vertex = np.minimum(folded, 2.0 - folded)
            merits, constraints, records = evaluate(physical(vertex[None, :]))
            return vertex, float(merits[0]), constraints, records[0]

        count = min(len(indices), remaining_designs())
        offsets = steps[indices][:count]
        shifted = base[:count] + offsets
        outside = (shifted < 0) | (shifted > 1)
        shifted[outside] = base[:count][outside] - offsets[outside]
        simplex = np.tile(base, (count + 1, 1))
        diagonal = np.arange(count)
        simplex[diagonal + 1, diagonal] = np.clip(shifted, 0.0, 1.0)
        designs = physical(simplex[1:])
        if np.any(designs[diagonal, indices[:count]] == point[indices[:count]]):
            return OptimizationStatus.NO_REPRESENTABLE_PROGRESS
        merits, constraints, records = evaluate(designs)
        values = np.concatenate(([value], merits))
        witnesses = [witness, *(constraints.row(i) for i in range(count))]
        records.insert(0, record)
        target: float | None = None
        status: OptimizationStatus | None = None
        try:
            while True:
                order = np.argsort(values, kind="stable")
                simplex, values = simplex[order], values[order]
                witnesses = [witnesses[i] for i in order]
                records = [records[i] for i in order]
                distance = float(np.hypot.reduce(simplex[-1] - simplex[0]))
                if target is None:
                    target = options.simplex_reduction * distance
                elif distance <= target:
                    break
                if not remaining_designs():
                    status = OptimizationStatus.MAX_EVALUATIONS
                    break
                operation = _nelder_mead_step(
                    simplex, values, witnesses, records, trial, remaining_designs, simplex_options
                )
                if operation == "partial_shrink":
                    status = OptimizationStatus.MAX_EVALUATIONS
                    break
        finally:
            best = int(np.argmin(values))
            point = physical(simplex[best : best + 1])[0]
            value, witness, record = float(values[best]), witnesses[best], records[best]
        return status

    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum cycles reached."
    try:
        if remaining_designs():
            merits, witness, records = evaluate(initial[None, :])
            value = initial_value = float(merits[0])
            record = records[0]
        if witness is None:
            status = OptimizationStatus.MAX_EVALUATIONS
        elif not len(free):
            status, message = OptimizationStatus.CONVERGED, "All coordinates are fixed."
        else:
            steps = np.zeros_like(point)
            steps[free] = options.initial_step
            displacement = steps.copy()
            for iteration in range(1, options.max_iterations + 1):
                groups = _partition(free, displacement)
                start = point.copy()
                for group in groups:
                    if not remaining_designs():
                        status = OptimizationStatus.MAX_EVALUATIONS
                        break
                    subproblems += 1
                    stop = search_subspace(np.asarray(group), steps)
                    if stop is not None:
                        status = stop
                        message = "A simplex offset cannot change the design."
                        break
                if status is not OptimizationStatus.MAX_ITERATIONS:
                    break

                displacement[free] = (point[free] - start[free]) / width[free]
                reduced = options.simplex_reduction * float(np.max(np.abs(steps)))
                step_norm = max(float(np.max(np.abs(displacement))), reduced)
                history.append(
                    SubplexIteration(
                        iteration=iteration,
                        point=point,
                        objective_value=value,
                        evaluation=record,
                        subspaces=groups,
                        displacement=displacement,
                        steps=steps,
                        step_norm=step_norm,
                    )
                )
                _retain_history(history, options.history_stride, options.history_limit)
                completed = iteration
                if options.stop_callback is not None and options.stop_callback(history[-1]):
                    status, message = OptimizationStatus.STOPPED, "Stopped by callback."
                    break
                if reduced == 0:
                    status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
                    message = "The simplex reduction underflowed."
                    break
                if step_norm <= options.step_tolerance:
                    status, message = OptimizationStatus.CONVERGED, "Step norm within tolerance."
                    break
                if not remaining_designs():
                    status = OptimizationStatus.MAX_EVALUATIONS
                    break

                factor = options.simplex_reduction
                if len(groups) > 1:
                    ratio = float(np.sum(np.abs(displacement))) / float(np.sum(np.abs(steps)))
                    factor = min(max(ratio, options.step_reduction), 1 / options.step_reduction)
                magnitude = np.minimum(np.abs(steps) * factor, 1.0)
                direction = np.where(displacement == 0, -steps, displacement)
                steps = np.copysign(magnitude, direction)
    except EvaluationBudgetExceededError:
        status = OptimizationStatus.MAX_EVALUATIONS
    if status is OptimizationStatus.MAX_EVALUATIONS:
        message = "Evaluation budget exhausted before the next complete observation."
    if status is OptimizationStatus.CONVERGED and not np.isfinite(value):
        status, message = OptimizationStatus.NO_FINITE_CANDIDATE, "No finite merit observed."
    return ConstrainedOptimizationResult(
        problem=problem,
        point=point,
        objective_value=value,
        final_constraints=witness,
        initial_point=initial,
        initial_objective_value=initial_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed,
        counts=EvaluationCounts(subproblems=subproblems),
        history=tuple(history),
    )
