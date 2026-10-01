"""Derivative-free coordinate polling with an adaptive mesh.

Poll positive and negative coordinate directions around the current design,
scaled by the mesh and bound widths. Prefer feasible points over infeasible
ones, then improve objective or violation as appropriate. Complete polling
selects the best improving poll point; opportunistic polling accepts the first.
Expand the mesh on acceptance and contract it otherwise. No derivatives are
needed, and termination is based on mesh size or evaluation/iteration budgets.

PatternSearchIteration stores only evaluated poll points, their scalar objective
and constraint violation, the accepted mask, and the resulting current design.
mesh_size is the mesh used for that poll, before expansion or contraction.
The scalar comes from ObjectiveEvaluator with its default evaluation policy.

Examples
--------
>>> import numpy as np
>>> from designopt.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0],
... )
>>> from designopt.point import pattern_search
>>> result = pattern_search(problem)
>>> np.allclose(result.point, [1.0], atol=1e-3)
True
>>> first_poll = result.history[0]
>>> bool(np.any(first_poll.accepted))
True

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator, default_rng

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point._accounting import account_evaluations
from designopt.point.evaluation import ObjectiveEvaluator
from designopt.point.options import _validate_integer
from designopt.point.problem import (
    BoolArray,
    ConstraintValues,
    FloatArray,
    OptimizationProblem,
    _normalize_real_fields,
)
from designopt.point.results import (
    EvaluationCounts,
    IterationRecord,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True)
class PatternSearchOptions(ImmutableArrayRecord):
    """Bounded coordinate pattern-search controls.

    Attributes
    ----------
    history_stride : int
        Retain the first, latest and each stride-th iteration; callbacks still see every iteration.
    history_limit : int | None
        Maximum retained iteration records after stride thinning; None retains all selected records.
    max_iterations : int
        Maximum number of algorithm iterations.
    max_evaluations : int
        Maximum number of objective evaluations.
    initial_mesh_size : float
        Starting step size of the coordinate poll mesh, relative to the
        bounded search-space extent.
    mesh_expansion : float
        Factor by which the mesh size grows after a successful poll.
    mesh_contraction : float
        Factor by which the mesh size shrinks after an unsuccessful poll.
    mesh_tolerance : float
        Mesh size below which the search is considered converged.
    objective_tolerance : float
        Absolute objective-change convergence tolerance.
    complete_poll : bool
        Whether every poll direction is evaluated before choosing the best,
        instead of stopping at the first improving direction.
    randomize_poll : bool
        Whether the order in which poll directions are tried is randomized
        each iteration.
    generator : Generator | None
        NumPy Generator controlling stochastic operations; integer seeds are not accepted.
    stop_callback : StopCallback | None
        Optional user callback invoked each iteration to request early termination.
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
    randomize_poll: bool = False
    generator: Generator | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        _normalize_real_fields(self)
        _validate_integer(self.max_iterations, "max_iterations", 0)
        _validate_integer(self.history_stride, "history_stride", 1)
        if self.history_limit is not None:
            _validate_integer(self.history_limit, "history_limit", 1)
        _validate_integer(self.max_evaluations, "max_evaluations", 1)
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
        if not isinstance(self.complete_poll, bool) or not isinstance(self.randomize_poll, bool):
            raise TypeError("complete_poll and randomize_poll must be booleans.")
        if self.generator is not None and not isinstance(self.generator, Generator):
            raise TypeError("generator must be a numpy.random.Generator when supplied.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternSearchIteration(IterationRecord):
    """One bounded coordinate-poll iteration.

    Attributes
    ----------
    mesh_size : float
        Relative mesh used to generate this poll, before its subsequent update.
    poll_points : FloatArray
        Evaluated candidate designs, shape (n_evaluated_poll_points, n_variables).
    poll_objectives : FloatArray
        Evaluator scalar at each evaluated poll point.
    poll_violations : FloatArray
        Constraint-violation measure at each evaluated poll point.
    accepted : BoolArray
        Mask selecting the accepted poll point; all false when the incumbent is kept.
    """

    mesh_size: float
    poll_points: FloatArray
    poll_objectives: FloatArray
    poll_violations: FloatArray
    accepted: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternSearchResult(OptimizationResult):
    """Pattern-search result including final constraint residuals.

    Attributes
    ----------
    final_constraints : ConstraintValues
        Nonlinear constraint residuals at the returned design.
    """

    final_constraints: ConstraintValues


@account_evaluations
def pattern_search(
    problem: OptimizationProblem, *, options: PatternSearchOptions | None = None
) -> PatternSearchResult:
    """Minimize a bounded scalar merit through adaptive coordinate polling.

    Parameters
    ----------
    problem : OptimizationProblem
        Optimization problem defining the objective, constraints, and bounds.
    options : PatternSearchOptions | None
        Initial mesh, expansion/contraction, tolerance, iteration, evaluation,
        and polling controls; :class:`PatternSearchOptions` defaults are used
        when omitted.

    Returns
    -------
    PatternSearchResult
        Final design/objective/constraint residuals, termination status,
        evaluation counts, and mesh/poll history.

    """

    options = PatternSearchOptions() if options is None else options
    problem.require_continuous("pattern_search")
    if problem.initial_design.shape[0] != 1:
        raise ValueError("pattern_search requires exactly one initial design.")
    if not np.all(np.isfinite(problem.bounds.lower)) or not np.all(
        np.isfinite(problem.bounds.upper)
    ):
        raise ValueError("pattern_search requires finite bounds.")
    generator = default_rng() if options.generator is None else options.generator
    evaluator = ObjectiveEvaluator(problem)
    current = problem.initial_design[0].copy()
    current_values, initial_records = evaluator.evaluate(current)
    current_objective_value = float(current_values[0])
    current_constraints = _constraints(initial_records[0].constraints)
    initial_objective_value = current_objective_value
    initial_point = current.copy()
    mesh_size = options.initial_mesh_size
    history: list[PatternSearchIteration] = []
    constraint_tolerance = 0.0 if problem.constraints is None else problem.constraints.tolerance
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."

    for iteration in range(1, options.max_iterations + 1):
        if evaluator.objective_evaluations >= options.max_evaluations:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break
        poll_points = _poll_points(problem, current, mesh_size)
        if poll_points.shape[0] == 0:
            status = OptimizationStatus.CONVERGED
            message = "No nonzero bounded poll direction remains."
            break
        if options.randomize_poll:
            poll_points = poll_points[generator.permutation(poll_points.shape[0])]
        remaining = options.max_evaluations - evaluator.objective_evaluations
        poll_points = poll_points[:remaining]
        poll_objectives: list[float] = []
        poll_violations: list[float] = []
        poll_constraints: list[ConstraintValues] = []
        accepted_index: int | None = None
        best_index: int | None = None
        for index, point in enumerate(poll_points):
            values, records = evaluator.evaluate(point)
            candidate_fun = float(values[0])
            candidate_constraints = _constraints(records[0].constraints)
            poll_objectives.append(candidate_fun)
            poll_constraints.append(candidate_constraints)
            poll_violations.append(float(candidate_constraints.violation()[0]))
            if _improves(
                candidate_fun,
                candidate_constraints,
                current_objective_value,
                current_constraints,
                options.objective_tolerance,
                constraint_tolerance,
            ):
                if best_index is None or _improves(
                    candidate_fun,
                    candidate_constraints,
                    poll_objectives[best_index],
                    poll_constraints[best_index],
                    options.objective_tolerance,
                    constraint_tolerance,
                ):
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
        mesh_size *= (
            options.mesh_expansion if accepted_index is not None else options.mesh_contraction
        )
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if mesh_size <= options.mesh_tolerance:
            status = OptimizationStatus.CONVERGED
            message = "Mesh size is within tolerance."
            break
        if evaluator.objective_evaluations >= options.max_evaluations:
            status = OptimizationStatus.MAX_EVALUATIONS
            message = "Maximum objective evaluations reached."
            break

    feasible = bool(current_constraints.feasible(constraint_tolerance)[0])
    if not feasible and status in (
        OptimizationStatus.CONVERGED,
        OptimizationStatus.MAX_ITERATIONS,
        OptimizationStatus.MAX_EVALUATIONS,
    ):
        status = OptimizationStatus.INFEASIBLE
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
    )


def _poll_points(problem: OptimizationProblem, current: FloatArray, mesh_size: float) -> FloatArray:
    """Return unique bounded positive and negative coordinate polls."""

    scale = mesh_size * problem.bounds.width
    points: list[FloatArray] = []
    for index, delta in enumerate(scale):
        if delta <= 0.0:
            continue
        for sign in (-1.0, 1.0):
            candidate = current.copy()
            candidate[index] += sign * delta
            candidate = problem.bounds.clip(candidate)[0]
            if not np.array_equal(candidate, current):
                points.append(candidate)
    if not points:
        return np.empty((0, problem.bounds.dimension), dtype=np.float64)
    return np.unique(np.vstack(points), axis=0)


def _constraints(value: ConstraintValues | None) -> ConstraintValues:
    """Normalize optional objective-evaluation constraints."""

    return ConstraintValues.empty(1) if value is None else value


def _improves(
    candidate_fun: float,
    candidate_constraints: ConstraintValues,
    current_objective_value: float,
    current_constraints: ConstraintValues,
    objective_tolerance: float,
    constraint_tolerance: float,
) -> bool:
    """Apply feasibility-first pattern-search ordering."""

    candidate_feasible = bool(candidate_constraints.feasible(constraint_tolerance)[0])
    current_feasible = bool(current_constraints.feasible(constraint_tolerance)[0])
    if candidate_feasible != current_feasible:
        return candidate_feasible
    if candidate_feasible:
        return candidate_fun < current_objective_value - objective_tolerance
    candidate_violation = float(candidate_constraints.violation(constraint_tolerance)[0])
    current_violation = float(current_constraints.violation(constraint_tolerance)[0])
    if candidate_violation < current_violation - np.finfo(np.float64).eps:
        return True
    return bool(
        np.isclose(candidate_violation, current_violation)
        and candidate_fun < current_objective_value - objective_tolerance
    )
