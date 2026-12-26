# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Simplicial homology global optimization (SHGO) on a finite continuous box.

The Freudenthal (Kuhn) triangulation splits each grid cell into simplices.
Each ordering of the free coordinates defines a path from the lower to
the upper corner. Each step increases one coordinate by one grid interval.
The vertices along a path form one simplex. Two distinct vertices share
an edge exactly when all index differences are zero or one in some direction.
This rule gives the neighbor graph without listing the coordinate permutations.

A vertex enters the minimizer pool if its rank is strictly better than
every neighbor's rank. Equal neighbors exclude each other. Each pool vertex
starts a local run. An empty pool starts one run at the best finite vertex.
Each refinement bisects all intervals and reuses the old vertex observations.
This assumes deterministic, row-independent evaluations. The number of
vertices grows exponentially with the number of free coordinates.

Vertex ranks and freshly evaluated local endpoints use the comparison of
:mod:`designoptpy.point.methods.population`. The local solver uses its own
merit policy. Its stopping test need not prove a local minimum.

The pool size estimates the number of separate regions that appear as the
objective threshold rises. A stable count is a heuristic. Undetected basins
can remain between samples. The guarantee in Endres, Sandrock and Focke
(2018, theorem 5) assumes Lipschitz continuity, finitely many local minima
and adequate sampling. This solver does not verify those assumptions.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0]**2 - 1)**2, [0], [-2], [2])
>>> options = SimplicialHomologyOptions(initial_subdivisions=4, max_iterations=1)
>>> result = simplicial_homology_global_optimization(problem, options=options)
>>> sorted(round(float(run.result.point[0])) for run in result.candidates)
[-1, 1]
>>> result.success
False
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.methods._local_run import (
    LocalRunRecord,
    _run_local,
    _validate_local_solver,
)
from designoptpy.point.methods.multistart import _distinct
from designoptpy.point.methods.population import _best_index, _evaluate_batch, _selection_excess
from designoptpy.point.options import ConstraintSelection, _validate_constraint_selection
from designoptpy.point.problem import (
    Bounds,
    ConstraintValues,
    OptimizationProblem,
    _normalize_real_fields,
)
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    IterationRecord,
    ObjectiveEvaluation,
    OptimizationResult,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)
from designoptpy.point.workflow_dispatch import SolverOptions, describe_solver


@dataclass(frozen=True, slots=True, eq=False)
class SimplicialHomologyOptions(ImmutableArrayRecord):
    """Controls for :func:`simplicial_homology_global_optimization`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    initial_subdivisions : int, default=2
        Initial intervals per free coordinate, from one to ``2**53``. With d free coordinates,
        the first grid has ``(initial_subdivisions + 1)**d`` vertices.
    stable_iterations : int | None, default=2
        Consecutive refinements with unchanged pool size, at least one.
        None disables this stop. Tradeoff: a smaller count can miss narrow basins.
    max_iterations : int, default=6
        Maximum number of grids, including the first, at least one.
    max_evaluations : int, default=100000
        Combined objective and nonlinear constraint rows, at least zero.
        Includes local runs and one outer observation per usable endpoint.
    local_solver : str, default="nelder-mead"
        Registered local scalar solver.
    local_options : SolverOptions | None, default=None
        Local solver controls. None uses the solver defaults.
    candidate_tolerance : float, default=1e-6
        Finite nonnegative Euclidean distance for merging endpoints in design units.
    constraint_selection : {"feasible-first", "scalar-merit"}, default="feasible-first"
        Compare constraint excess before merit, or compare only the outer merit.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Outer scalarization and merit. Constraint terms require "scalar-merit".
    history_stride : int, default=1
        Keep the first, latest and every such iteration. At least one.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least one. None keeps all retained records.
    retain_evaluations : bool, default=False
        Keep incumbent merit decompositions in history. This evaluates penalty and
        barrier functions even at zero weight.
    stop_callback : StopCallback | None, default=None
        Called after each completed grid and its local runs. True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or violates a domain or combination above.
    """

    initial_subdivisions: int = 2
    stable_iterations: int | None = 2
    max_iterations: int = 6
    max_evaluations: int = 100_000
    local_solver: str = "nelder-mead"
    local_options: SolverOptions | None = None
    candidate_tolerance: float = 1e-6
    constraint_selection: ConstraintSelection = "feasible-first"
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    history_stride: int = 1
    history_limit: int | None = None
    retain_evaluations: bool = False
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the grid, comparison and local solver before sampling."""
        _normalize_real_fields(self)
        validate_integer(self.initial_subdivisions, "initial_subdivisions", minimum=1)
        if self.initial_subdivisions > 2**53:
            raise ValueError("initial_subdivisions exceeds the exact integer range of float64.")
        if self.stable_iterations is not None:
            validate_integer(self.stable_iterations, "stable_iterations", minimum=1)
        validate_integer(self.max_iterations, "max_iterations", minimum=1)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not math.isfinite(self.candidate_tolerance) or self.candidate_tolerance < 0:
            raise ValueError("candidate_tolerance must be finite and nonnegative.")
        name = _validate_local_solver(self.local_solver, self.local_options)
        object.__setattr__(self, "local_solver", name)
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        object.__setattr__(
            self,
            "constraint_selection",
            _validate_constraint_selection(self.constraint_selection, self.evaluation),
        )
        if not isinstance(self.retain_evaluations, bool):
            raise TypeError("retain_evaluations must be a boolean.")
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplicialHomologyIteration(IterationRecord):
    """One completed triangulation and the best outer observation so far.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    subdivisions : int
        Intervals per free coordinate.
    vertex_count : int
        Total vertices, including those from previous grids.
    pool_size : int
        Strict minimizers of the vertex graph, excluding any fallback start.
    stable_iterations : int
        Consecutive refinements with unchanged pool size.
    starts : FloatArray
        Local starts in outer rank order, one row per run.
    """

    subdivisions: int
    vertex_count: int
    pool_size: int
    stable_iterations: int
    starts: FloatArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimplicialHomologyResult(OptimizationResult):
    """Best outer observation and local evidence from the triangulations.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    final_constraints : ConstraintValues | None
        Residuals from the accepted observation, or None when no observation fit.
    local_runs : tuple[LocalRunRecord, ...]
        Every attempted run with its own status, including interrupted runs.
    candidate_indices : tuple[int, ...]
        Indices of finite local endpoints with finite outer observations.
        In outer rank order, keep each endpoint farther than ``candidate_tolerance``
        from every previously retained endpoint.
    candidates : tuple[LocalRunRecord, ...]
        Representative runs with their local merits and evidence.
    """

    final_constraints: ConstraintValues | None
    local_runs: tuple[LocalRunRecord, ...]
    candidate_indices: tuple[int, ...]

    @property
    def candidates(self) -> tuple[LocalRunRecord, ...]:
        """Return the representative runs in outer rank order."""
        return tuple(self.local_runs[index] for index in self.candidate_indices)


def _minimizer_pool(ranks: IntArray, shape: tuple[int, ...]) -> IntArray:
    """Find strict graph minima by comparing each direction one axis at a time."""
    grid = ranks.reshape(shape)
    strict = np.ones(shape, dtype=bool)
    for direction in (1, -1):
        # A neighbor differs by one step on any nonempty subset of axes.
        # Before each axis, best includes all subsets of the earlier axes,
        # including the empty subset. Shifting it now adds the current axis.
        best = grid.copy()
        for axis in range(len(shape)):
            here = np.moveaxis(grid, axis, 0)[::direction]
            eligible = np.moveaxis(strict, axis, 0)[::direction]
            nearby = np.moveaxis(best, axis, 0)[::direction]
            eligible[:-1] &= here[:-1] < nearby[1:]
            nearby[:-1] = np.minimum(nearby[:-1], nearby[1:])
    return np.flatnonzero(strict)


def _vertices(
    bounds: Bounds, free: IntArray, intervals: int, size: int, first: bool
) -> tuple[FloatArray, IntArray] | None:
    """Decode only the admitted prefix of the grid in lexicographic order."""
    points = np.broadcast_to(bounds.lower, (size, bounds.dimension)).copy()
    indices = np.arange(size)
    new = np.full(size, first, dtype=bool)
    for axis in free[::-1]:
        indices, coordinate = np.divmod(indices, intervals + 1)
        new |= coordinate % 2 != 0
        lower, upper = bounds.lower[axis], bounds.upper[axis]
        with np.errstate(over="ignore"):
            values = lower + (upper - lower) * (coordinate / intervals)
        points[:, axis] = np.where(coordinate == intervals, upper, np.clip(values, lower, upper))
        # A rounded duplicate is not an edge. It could remove a strict graph minimum.
        if np.any((coordinate[1:] > coordinate[:-1]) & (points[1:, axis] <= points[:-1, axis])):
            return None
    return points, np.flatnonzero(new)


def simplicial_homology_global_optimization(
    problem: OptimizationProblem, *, options: SimplicialHomologyOptions | None = None
) -> SimplicialHomologyResult:
    """Search a finite box by refining a triangulation and solving from its graph minima.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous variables with finite bounds and widths. The grid starts at the lower
        corner, independent of supplied designs. Local starts may be infeasible.
        A fixed box needs only its single observation. Refinement stops when adjacent
        grid coordinates coincide in float64 arithmetic.
    options : SimplicialHomologyOptions | None
        None uses ``SimplicialHomologyOptions()``.

    Returns
    -------
    SimplicialHomologyResult
        Best vertex or rescored endpoint, including observations on a partial grid.
        When no observation fits, the objective is NaN and the point is the first
        supplied design or the lower corner. No stop certifies global optimality.

    Raises
    ------
    TypeError, ValueError
        The problem, local solver or callbacks violate their contracts.
    """
    controls = SimplicialHomologyOptions() if options is None else options
    capped = with_row_cap(problem, controls.max_evaluations)
    result = _search(capped, options=controls, caller_problem=problem)
    return replace(result, problem=problem)


@account_evaluations
def _search(
    problem: OptimizationProblem,
    *,
    options: SimplicialHomologyOptions,
    caller_problem: OptimizationProblem,
) -> SimplicialHomologyResult:
    """Refine the grid and run local solves within one accounting boundary."""
    problem.require_continuous("simplicial-homology")
    bounds = problem.bounds
    with np.errstate(over="ignore"):
        width = bounds.width
    if not np.all(np.isfinite(width)):
        raise ValueError("simplicial-homology requires finite bounds and widths.")
    free = np.flatnonzero(width)
    budget = problem.evaluation_budget
    assert budget is not None and budget.total is not None
    remaining = budget.total
    cost = 1 if problem.constraints is None else 1 + problem.constraints.callback_count
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    initial = problem.initial_design[0] if len(problem.initial_design) else bounds.lower
    initial_value = math.nan
    best_point = initial
    best_rank = (math.inf, math.nan)
    witness: ConstraintValues | None = None
    evaluation: ObjectiveEvaluation | None = None
    history: list[SimplicialHomologyIteration] = []
    runs: list[LocalRunRecord] = []
    endpoints: dict[int, tuple[float, float]] = {}
    observations = np.empty((0, 2))
    intervals = options.initial_subdivisions
    previous_size = None
    stable = 0
    status = OptimizationStatus.MAX_ITERATIONS
    local_options = options.local_options
    if local_options is None:
        # The local solver can have a default row cap independent of the outer budget.
        _, options_type = describe_solver(options.local_solver).load()
        if options_type is not None:
            local_options = options_type()
    local_cap = getattr(local_options, "max_evaluations", None)

    def observe(points: FloatArray) -> FloatArray:
        """Score vertices and endpoints with the same outer policy and retain the witness."""
        nonlocal remaining, best_rank, best_point, witness, evaluation
        values, constraints, records = _evaluate_batch(
            evaluator,
            points,
            skip_infeasible_objectives=False,
            retain_evaluations=options.retain_evaluations,
        )
        remaining -= len(points) * cost
        excess = _selection_excess(constraints, options.constraint_selection)
        excess = np.where(np.isfinite(values), excess, np.inf)
        row = _best_index(values, excess)
        rank = float(excess[row]), float(values[row])
        if witness is None or rank < best_rank:
            best_point, best_rank = points[row], rank
            witness = constraints.row(row)
            evaluation = None if records is None else records[row]
        return np.column_stack((excess, values))

    for iteration in range(1, options.max_iterations + 1):
        allowance = remaining // cost
        if allowance == 0:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        size = (intervals + 1) ** len(free)
        # At most len(observations) positions in this prefix belong to the old grid.
        prefix = min(size, len(observations) + allowance)
        decoded = _vertices(bounds, free, intervals, prefix, iteration == 1)
        if decoded is None:
            status = OptimizationStatus.NO_REPRESENTABLE_PROGRESS
            break
        vertices, new = decoded
        try:
            observed = observe(vertices[new[:allowance]])
        except EvaluationBudgetExceededError:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        if iteration == 1:
            initial, initial_value = vertices[0], float(observed[0, 1])
        if prefix < size:
            status = OptimizationStatus.MAX_EVALUATIONS
            break

        # Bisection places each old vertex at an all-even index.
        grid = np.empty((size, 2))
        old = np.ones(size, dtype=bool)
        old[new] = False
        grid[old] = observations
        grid[new] = observed
        observations = grid
        if not np.any(np.isfinite(grid[:, 1])):
            status = OptimizationStatus.NO_FINITE_CANDIDATE
            break
        if not len(free):
            status = (
                OptimizationStatus.MAX_EVALUATIONS
                if remaining == 0
                else OptimizationStatus.EVALUATIONS_COMPLETED
            )
            break

        # Equal pairs get the same rank, including ties on a plateau.
        _, ranks = np.unique(grid, axis=0, return_inverse=True)
        ranks = ranks.reshape(-1)
        pool = _minimizer_pool(ranks, (intervals + 1,) * len(free))
        if len(pool):
            starts = vertices[pool[np.argsort(ranks[pool], kind="stable")]]
        else:
            starts = vertices[[np.argmin(ranks)]]
        stable = stable + 1 if previous_size == len(pool) else 0
        previous_size = len(pool)

        for start in starts:
            # Reserve one fresh outer observation. A local merit can use another scalarizer.
            if remaining < 2 * cost:
                status = OptimizationStatus.MAX_EVALUATIONS
                break
            local_limit = remaining - cost
            run = _run_local(
                with_row_cap(problem, local_limit),
                start,
                solver=options.local_solver,
                options=local_options,
                caller_problem=caller_problem,
            )
            runs.append(run)
            remaining -= run.counts.objective + run.counts.constraints
            local = run.result
            if math.isfinite(local.objective_value) and problem.domain_contains(local.point)[0]:
                try:
                    endpoint = observe(local.point[None, :])[0]
                except EvaluationBudgetExceededError:
                    status = OptimizationStatus.MAX_EVALUATIONS
                    break
                if math.isfinite(endpoint[1]):
                    endpoints[len(runs) - 1] = float(endpoint[0]), float(endpoint[1])
            if local.status == OptimizationStatus.MAX_EVALUATIONS and (
                local_cap is None or local_cap >= local_limit
            ):
                status = OptimizationStatus.MAX_EVALUATIONS
                break
        if status == OptimizationStatus.MAX_EVALUATIONS:
            break

        history.append(
            SimplicialHomologyIteration(
                iteration=iteration,
                point=best_point,
                objective_value=best_rank[1],
                evaluation=evaluation,
                subdivisions=intervals,
                vertex_count=size,
                pool_size=len(pool),
                stable_iterations=stable,
                starts=starts,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            status = OptimizationStatus.STOPPED
            break
        if remaining == 0:
            status = OptimizationStatus.MAX_EVALUATIONS
            break
        if options.stable_iterations is not None and stable >= options.stable_iterations:
            status = OptimizationStatus.POOL_SIZE_STABLE
            break
        intervals *= 2

    counts = [run.counts for run in runs]
    return SimplicialHomologyResult(
        problem=problem,
        point=best_point,
        objective_value=best_rank[1],
        final_constraints=witness,
        initial_point=initial,
        initial_objective_value=initial_value,
        status=status,
        success=False,
        message={
            OptimizationStatus.MAX_ITERATIONS: "Reached the grid limit.",
            OptimizationStatus.MAX_EVALUATIONS: "The row budget stopped the search.",
            OptimizationStatus.EVALUATIONS_COMPLETED: "Evaluated the only design.",
            OptimizationStatus.STOPPED: "The callback stopped the search.",
            OptimizationStatus.NO_FINITE_CANDIDATE: "No vertex had a finite outer merit.",
            OptimizationStatus.NO_REPRESENTABLE_PROGRESS: "Adjacent grid coordinates coincide.",
            OptimizationStatus.POOL_SIZE_STABLE: "The minimizer pool size stayed constant.",
        }[status],
        n_iterations=history[-1].iteration if history else 0,
        history=tuple(history),
        counts=EvaluationCounts(
            gradient=None
            if any(c.gradient is None for c in counts)
            else sum(c.gradient or 0 for c in counts),
            hessian=None
            if any(c.hessian is None for c in counts)
            else sum(c.hessian or 0 for c in counts),
            hessian_vector_products=sum(c.hessian_vector_products for c in counts),
            subproblems=sum(1 + c.subproblems for c in counts),
        ),
        local_runs=tuple(runs),
        candidate_indices=_distinct(
            runs, sorted(endpoints, key=endpoints.__getitem__), options.candidate_tolerance
        ),
    )
