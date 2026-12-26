# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Branch-and-bound for mixed-integer linear programs.

The root tightens each integer interval to its first and last integers.
Dropping integrality then gives a linear program (LP) that includes every
integer solution. If a relaxed coordinate is fractional, each integer lies
either below its floor or above its ceiling, including the endpoints.
The two children impose these respective bounds. A parent's simplex basis
often remains dual feasible, so dual pivots can restore primal feasibility.
Pseudo-costs estimate the increase in the bound per unit of movement from
the increases seen in earlier children. They only guide the search.

Branch-and-cut adds inequalities that separate the relaxed design from
all feasible integer designs in the node. A Gomory mixed-integer cut
uses the fractional part of a basis row in the original coordinates.
The row is reconstructed exactly. Directed rounding weakens the cut
to cover coefficient errors over the node box. Descendants inherit
the cut because their boxes can only shrink. See
:mod:`designoptpy.point.methods._gomory` for the derivation.

For a vector of row multipliers, add the weighted row residuals to the
objective. Nonnegative inequality multipliers ensure this affine function
underestimates the objective at feasible points. Its box minimum uses
the lower endpoint of every positive slope and the upper endpoint of
every negative slope. Without the objective, a strictly positive minimum
proves infeasibility (a Farkas certificate).

The simplex method proposes a basis or multipliers. The search recomputes
bounds in exact arithmetic on the supplied binary coefficients. Rounding
an integer assignment can violate a constraint. The search fixes that
assignment, solves again and checks the original rows. If a near tie defeats
the basis check, exact row intersections can repair a single cost coordinate
at the proposed values of the other variables. This gives a candidate only.
The smallest bound
among the remaining and completed leaves bounds the global minimum.
A numerical failure can leave a node unresolved. Infinite integer ranges
can require an infinite search. See Land and Doig (1960), Dakin (1965)
and Achterberg, Koch and Martin (2005).

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import Bounds, LinearProgram
>>> program = LinearProgram(
...     np.array([-3., -2.]), 0., Bounds([0., 0.], [1., 1.]),
...     inequality_matrix=np.array([[2., 2.]]), inequality_rhs=np.array([3.]),
...     integer_variables=np.array([0, 1]))
>>> result = branch_and_bound(program)
>>> result.status.value, result.point.tolist(), result.absolute_gap
('optimal', [1.0, 0.0], 0.0)
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.point.methods._gap import _round_up, checked_gaps
from designoptpy.point.methods._gomory import gomory_cut
from designoptpy.point.methods._rational_basis import active_basis, solve_exact
from designoptpy.point.methods.simplex import SimplexOptions, simplex
from designoptpy.point.problem import Bounds, OptimizationProblem, _normalize_real_fields
from designoptpy.point.program_models import LinearProgram, typed_program_to_problem
from designoptpy.point.results import (
    EvaluationCounts,
    IterationRecord,
    LinearProgrammingResult,
    OptimizationResult,
    OptimizationStatus,
    SimplexBasis,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class BranchAndBoundOptions(ImmutableArrayRecord):
    """Controls for :func:`branch_and_bound`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    node_selection : {"best-bound", "depth-first"}, default="best-bound"
        Visit the smallest inherited bound or the deepest pending node first.
    branching : {"most-fractional", "pseudo-costs"}, default="most-fractional"
        Split the coordinate farthest from an integer or the one with the
        largest estimated improvement in the weaker child.
    cuts : {"none", "gomory"}, default="none"
        Use branching alone or add Gomory mixed-integer cuts before branching.
        Tradeoff: cuts can reduce the node count but require more LP solves per node.
    cut_rounds : int, default=5
        Maximum cut trials per node with "gomory", at least zero. A failed
        trial ends the rounds and leaves the previous relaxation in use.
    absolute_gap, relative_gap : float, default=1e-9
        Finite nonnegative gap limits. Either limit can close the search.
        Tradeoff: larger limits can save nodes but permit a larger objective error.
    max_nodes : int, default=10000
        Maximum number of visited nodes, at least zero. The root counts as one.
    max_pivots : int, default=1000
        Maximum simplex pivots per LP, at least zero.
    integrality_tolerance : float, default=1e-9
        Try fixing the integers if each is within this distance of its nearest
        integer. Must lie in [0, 0.5). The fixed values are exact integers.
    history_stride : int, default=1
        Keep the first, latest and every such node. At least one.
    history_limit : int | None, default=None
        Maximum number of retained nodes, at least zero. None imposes no limit.
    stop_callback : StopCallback | None, default=None
        Receives every completed node. True stops before testing the gap.

    Raises
    ------
    TypeError, ValueError
        A field has an invalid type or lies outside its domain.
    """

    node_selection: Literal["best-bound", "depth-first"] = "best-bound"
    branching: Literal["most-fractional", "pseudo-costs"] = "most-fractional"
    cuts: Literal["none", "gomory"] = "none"
    cut_rounds: int = 5
    absolute_gap: float = 1e-9
    relative_gap: float = 1e-9
    max_nodes: int = 10_000
    max_pivots: int = 1000
    integrality_tolerance: float = 1e-9
    history_stride: int = 1
    history_limit: int | None = None
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check the search rules and limits."""
        _normalize_real_fields(self)
        selection = parse_choice(
            self.node_selection, ("best-bound", "depth-first"), name="node_selection"
        )
        rule = parse_choice(self.branching, ("most-fractional", "pseudo-costs"), name="branching")
        object.__setattr__(self, "node_selection", selection)
        object.__setattr__(self, "branching", rule)
        object.__setattr__(self, "cuts", parse_choice(self.cuts, ("none", "gomory"), name="cuts"))
        validate_integer(self.cut_rounds, "cut_rounds", minimum=0)
        for key in ("absolute_gap", "relative_gap"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative.")
        if not 0 <= self.integrality_tolerance < 0.5:
            raise ValueError("integrality_tolerance must lie in [0, 0.5).")
        validate_integer(self.max_nodes, "max_nodes", minimum=0)
        validate_integer(self.max_pivots, "max_pivots", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=0)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BranchAndBoundIteration(IterationRecord):
    """One processed node and the best checked design so far.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    depth : int
        Number of splits from the root.
    node_bound, lower_bound : float | None
        Checked lower bounds for this node and the whole program, when available.
    incumbent : float | None
        Best checked objective. Before the first incumbent, this is None,
        ``point`` is the initial design and ``objective_value`` is NaN.
    open_nodes : int
        Number of pending and unresolved nodes.
    branch_variable : int | None
        Zero-based variable index used to split this node. None without a split.
    global_cuts, local_cuts : int
        Accepted cuts at this node. Root cuts apply globally. Other cuts apply
        only to the node and its descendants.
    relaxation_status : OptimizationStatus | None
        Final node LP status. None when the inherited bound suffices or LP setup fails.
    """

    depth: int
    node_bound: float | None
    lower_bound: float | None
    incumbent: float | None
    open_nodes: int
    branch_variable: int | None
    global_cuts: int
    local_cuts: int
    relaxation_status: OptimizationStatus | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BranchAndBoundResult(OptimizationResult):
    """Best checked integer design and the evidence for the global gap.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    OPTIMAL requires a closed gap and no unresolved node. INFEASIBLE requires
    a Farkas certificate at every leaf. MAX_ITERATIONS means the node limit
    interrupted the search. NUMERICAL_ERROR leaves a node without enough
    evidence. UNBOUNDED requires an improving ray and a feasible integer
    design. DUAL_INFEASIBLE proves dual infeasibility of the relaxation
    alone. It leaves integer feasibility open.

    Attributes
    ----------
    point, objective_value : FloatArray, float
        Incumbent rounded to float64 and its objective rounded upward from
        the exact witness. Without one, the initial design and NaN.
    feasible : bool | None
        True for a checked incumbent, False for a proved empty tree, else None.
    n_iterations : int
        Number of visited nodes. ``counts.subproblems`` counts LP solves,
        including rejected cut trials and solves with fixed integer assignments.
    global_cuts, local_cuts : int
        Total cuts accepted at the root and below it, independent of history retention.
    lower_bound : float | None
        Global lower bound rounded downward, or None without a finite bound.
    absolute_gap, relative_gap : float | None
        Objective minus lower bound, and this difference divided by the larger
        of one and the absolute objective. Rounded upward. None if unavailable.
    infeasible_leaves : int
        Number of leaves with a verified Farkas certificate.
    unresolved_nodes : int
        Number of nodes without sufficient evidence to split or close.
    open_nodes : int
        Pending nodes plus unresolved nodes.
    improving_ray : FloatArray | None
        Verified improving direction in the supplied coordinates, if found.
        A common integer multiple preserves integrality because its entries
        are rational.
    """

    lower_bound: float | None
    absolute_gap: float | None
    relative_gap: float | None
    infeasible_leaves: int
    unresolved_nodes: int
    open_nodes: int
    global_cuts: int
    local_cuts: int
    improving_ray: FloatArray | None


@dataclass(slots=True)
class _Node:
    program: LinearProgram
    lower: float = -math.inf
    depth: int = 0
    basis: SimplexBasis | None = None
    variable: int | None = None
    movement: float = 0.0


def _solve(
    program: LinearProgram, basis: SimplexBasis | None, options: SimplexOptions
) -> LinearProgrammingResult | None:
    """Keep the node open when the scaled LP exceeds the supported range."""
    try:
        return simplex(
            program.linear,
            program.constant,
            program.inequality_matrix,
            program.inequality_rhs,
            program.equality_matrix,
            program.equality_rhs,
            program.bounds.lower,
            program.bounds.upper,
            options=options,
            warm_start=basis,
            integer_variables=program.integer_variables,
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None


def _rows(program: LinearProgram) -> tuple[FloatArray, FloatArray]:
    """Stack rows in simplex order."""
    return (
        np.vstack((np.asarray(program.inequality_matrix), np.asarray(program.equality_matrix))),
        np.concatenate((np.asarray(program.inequality_rhs), np.asarray(program.equality_rhs))),
    )


def _dot(row: FloatArray, values: list[Fraction]) -> Fraction:
    """Accumulate a supplied row exactly, including products that would underflow."""
    total = Fraction()
    for j in np.flatnonzero(row):
        total += Fraction(float(row[j])) * values[j]
    return total


def _box_minimum(
    program: LinearProgram,
    rows: FloatArray,
    rhs: FloatArray,
    weights: list[Fraction],
    *,
    include_objective: bool,
) -> Fraction | None:
    """Minimize a weighted sum of row residuals and optionally the objective."""
    offset = Fraction(program.constant) if include_objective else Fraction()
    slopes = [Fraction(float(c)) if include_objective else Fraction() for c in program.linear]
    count = np.asarray(program.inequality_rhs).size
    for i, weight in enumerate(weights):
        if i < count and weight < 0:
            return None
        if weight:
            offset -= weight * Fraction(float(rhs[i]))
            for column in np.flatnonzero(rows[i]):
                slopes[column] += weight * Fraction(float(rows[i, column]))
    for j, slope in enumerate(slopes):
        if slope:
            endpoint = program.bounds.lower[j] if slope > 0 else program.bounds.upper[j]
            if not math.isfinite(endpoint):
                return None
            offset += slope * Fraction(float(endpoint))
    return offset


def _excludes(program: LinearProgram, solved: LinearProgrammingResult) -> bool:
    """Require a strict contradiction over the entire node box."""
    proof = solved.infeasibility_certificate
    if proof is None:
        return False
    weights = np.concatenate((proof.inequality_multipliers, proof.equality_multipliers))
    if not np.all(np.isfinite(weights)):
        return False
    minimum = _box_minimum(
        program, *_rows(program), [Fraction(float(w)) for w in weights], include_objective=False
    )
    return minimum is not None and minimum > 0


def _lower_bound(program: LinearProgram, solved: LinearProgrammingResult) -> float:
    """Recover exact dual weights so a free variable can have exactly zero slope."""
    rows, rhs = _rows(program)
    if solved.basis is not None:
        active, basic = active_basis(program, solved.basis)
        dual = solve_exact(
            rows[np.ix_(active, basic)].T,
            [-Fraction(float(c)) for c in program.linear[basic]],
        )
        if dual is not None:
            weights = [Fraction()] * rhs.size
            for i, weight in zip(active, dual, strict=True):
                weights[i] = weight
            bound = _box_minimum(program, rows, rhs, weights, include_objective=True)
            if bound is not None and (rounded := _round_up(-bound)) is not None:
                return -rounded
    # Redundant rows can leave the simplex without a usable basis.
    if solved.inequality_multipliers is None or solved.equality_multipliers is None:
        return -math.inf
    multipliers = np.concatenate((solved.inequality_multipliers, solved.equality_multipliers))
    weights = [Fraction(float(w)) for w in multipliers]
    bound = _box_minimum(program, rows, rhs, weights, include_objective=True)
    if bound is None or (rounded := _round_up(-bound)) is None:
        return -math.inf
    return -rounded


def _basis_point(program: LinearProgram, solved: LinearProgrammingResult) -> list[Fraction]:
    """Reconstruct the basic coordinates after fixing every nonbasic value."""
    basis = solved.basis
    if basis is not None:
        active, basic = active_basis(program, basis)
        rows, rhs = _rows(program)
        endpoints = np.where(basis.at_upper, program.bounds.upper, program.bounds.lower)
        endpoints[basic] = 0
        point = [Fraction(float(x)) if math.isfinite(x) else Fraction() for x in endpoints]
        values = solve_exact(
            rows[np.ix_(active, basic)],
            [Fraction(float(rhs[i])) - _dot(rows[i], point) for i in active],
        )
        if values is not None:
            for j, value in zip(basic, values, strict=True):
                point[j] = value
            return point
    return [Fraction(float(x)) for x in solved.point]


def _interval_point(fixed: LinearProgram, proposed: FloatArray) -> list[Fraction] | None:
    """Intersect the original rows along one coordinate of a proposed design."""
    lo, hi = fixed.bounds.lower, fixed.bounds.upper
    free = np.flatnonzero(lo < hi)
    if not free.size:
        return [Fraction(float(x)) for x in lo]
    if free.size > 1:
        # In an outer approximation master, several nearly parallel cuts can
        # disagree on the last bit of the cost at the same proposed design.
        free = free[fixed.linear[free] != 0.0]
        if free.size != 1 or not np.all(np.isfinite(proposed)):
            return None
        lo = np.clip(proposed, lo, hi)
        lo[free] = fixed.bounds.lower[free]
    j = int(free[0])
    point = [Fraction(float(x)) if i != j else Fraction() for i, x in enumerate(lo)]
    lower: Fraction | float = float(lo[j])
    upper: Fraction | float = float(hi[j])
    rows, rhs = _rows(fixed)
    count = np.asarray(fixed.inequality_rhs).size
    for i, row in enumerate(rows):
        if row[j]:
            limit = (Fraction(float(rhs[i])) - _dot(row, point)) / Fraction(float(row[j]))
            # An equality bounds the coordinate from both sides.
            if row[j] < 0 or i >= count:
                lower = max(lower, limit)
            if row[j] > 0 or i >= count:
                upper = min(upper, limit)
    if lower > upper:
        return None
    endpoint = lower if fixed.linear[j] > 0 else upper
    if fixed.linear[j] == 0:
        endpoint = min(upper, max(lower, Fraction()))
    if isinstance(endpoint, float) and not math.isfinite(endpoint):
        return None
    point[j] = Fraction(endpoint)
    return point


def _checked_design(
    program: LinearProgram, problem: OptimizationProblem, bounds: Bounds, values: list[Fraction]
) -> tuple[FloatArray, float] | None:
    """Check exact feasibility and the float64 design supplied to the caller."""
    for j, value in enumerate(values):
        if not float(bounds.lower[j]) <= value <= float(bounds.upper[j]):
            return None
    integers = np.asarray(program.integer_variables)
    if any(values[j].denominator != 1 for j in integers):
        return None
    rows, rhs = _rows(program)
    count = np.asarray(program.inequality_rhs).size
    for i, row in enumerate(rows):
        residual = _dot(row, values) - Fraction(float(rhs[i]))
        if residual > 0 or (i >= count and residual):
            return None
    upper = _round_up(Fraction(program.constant) + _dot(program.linear, values))
    if upper is None:
        return None
    try:
        point = np.asarray(values, dtype=np.float64)
        # Above 2**53 the nearest float can represent a different integer assignment.
        if any(float(point[j]) != values[j] for j in integers):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            if (
                problem.domain_contains(point)[0]
                and problem.evaluate_constraints(point).feasible()[0]
            ):
                return point, upper
    except (ValueError, ArithmeticError):
        return None
    return None


def _improves(program: LinearProgram, ray: FloatArray) -> bool:
    """Check a descent direction against every homogeneous row and bound."""
    if not np.all(np.isfinite(ray)):
        return False
    if np.any((ray > 0) & np.isfinite(program.bounds.upper)) or np.any(
        (ray < 0) & np.isfinite(program.bounds.lower)
    ):
        return False
    direction = [Fraction(float(x)) for x in ray]
    return (
        _dot(program.linear, direction) < 0
        and all(_dot(row, direction) <= 0 for row in np.asarray(program.inequality_matrix))
        and all(_dot(row, direction) == 0 for row in np.asarray(program.equality_matrix))
    )


def _within_gap(upper: float, lower: float | None, controls: BranchAndBoundOptions) -> bool:
    """Require at least one finite gap within its limit."""
    absolute, relative = checked_gaps(upper, lower)
    return (absolute is not None and absolute <= controls.absolute_gap) or (
        relative is not None and relative <= controls.relative_gap
    )


def _branch_variable(point: FloatArray, integers: IntArray, costs: FloatArray | None) -> int | None:
    """Choose a fractional variable, including near integers after a failed rounding."""
    values = point[integers]
    down, up = values - np.floor(values), np.ceil(values) - values
    scores = np.minimum(down, up)
    if costs is not None:
        estimates = np.minimum(down * costs[integers, 0], up * costs[integers, 1])
        if np.any(estimates):
            scores = estimates
    return int(integers[np.argmax(scores)]) if np.any(scores) else None


def branch_and_bound(
    program: LinearProgram, *, options: BranchAndBoundOptions | None = None
) -> BranchAndBoundResult:
    """Minimize a linear objective with integer and continuous variables.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    program : LinearProgram
        At least one integer variable. Infinite outward bounds are allowed.
    options : BranchAndBoundOptions | None, default=None
        None uses the default search controls.

    Returns
    -------
    BranchAndBoundResult
        Best checked design, global bounds and retained node history.

    Raises
    ------
    TypeError, ValueError
        The program or options have the wrong type or the program has no integer variables.
    """
    started = perf_counter()
    if not isinstance(program, LinearProgram):
        raise TypeError("program must be a LinearProgram.")
    if not program.has_integer_variables:
        raise ValueError("branch_and_bound requires integer_variables.")
    if options is not None and not isinstance(options, BranchAndBoundOptions):
        raise TypeError("options must be BranchAndBoundOptions or None.")
    controls = options or BranchAndBoundOptions()
    lp_options = SimplexOptions(
        max_iterations=controls.max_pivots, history_limit=0, retain_tableau=False
    )
    integers = np.asarray(program.integer_variables)
    lo, hi = program.bounds.lower.copy(), program.bounds.upper.copy()
    lo[integers], hi[integers] = np.ceil(lo[integers]), np.floor(hi[integers])
    root = replace(program, integer_variables=None, bounds=Bounds(lo, hi))
    initial = root.bounds.clip(np.zeros(lo.size))[0]
    problem = typed_program_to_problem(
        program, name="branch_and_bound", initial_design=initial, tolerance=lp_options.tolerance
    )
    best = initial
    upper = math.inf
    lower: float | None = None
    ray: FloatArray | None = None
    # The serial number resolves ties without comparing arrays.
    pending = [(-math.inf, 0, _Node(root))]
    serial = completed = subproblems = unresolved = infeasible = 0
    global_cuts = local_cuts = 0
    cut_limit = controls.cut_rounds if controls.cuts == "gomory" else 0
    original_rows = np.asarray(root.inequality_rhs).size
    finished_lower = math.inf
    history: list[BranchAndBoundIteration] = []
    costs = np.ones((lo.size, 2)) if controls.branching == "pseudo-costs" else None
    observations = np.zeros((lo.size, 2), dtype=np.int64)
    status = OptimizationStatus.MAX_ITERATIONS
    message = "The search reached the node limit."
    while pending and completed < controls.max_nodes:
        _, _, node = heapq.heappop(pending)
        relaxation = node.program
        bound = node.lower
        excluded = False
        closed = bound >= upper
        variable: int | None = None
        solved = None
        added = 0
        if not closed:
            solved = _solve(relaxation, node.basis, lp_options)
            subproblems += 1
        if solved is not None and solved.status is OptimizationStatus.INFEASIBLE:
            excluded = _excludes(relaxation, solved)

        while solved is not None and solved.status is OptimizationStatus.OPTIMAL:
            bound = max(bound, _lower_bound(relaxation, solved))
            if bound >= upper or added >= cut_limit or solved.basis is None:
                break
            cut = gomory_cut(relaxation, solved.basis, solved.point, integers)
            if cut is None:
                break
            row, limit = cut
            trial = replace(
                relaxation,
                inequality_matrix=np.vstack((np.asarray(relaxation.inequality_matrix), row)),
                inequality_rhs=np.append(np.asarray(relaxation.inequality_rhs), limit),
            )
            strengthened = _solve(trial, solved.basis, lp_options)
            subproblems += 1
            # A failed optional cut supplies no evidence. The previous relaxation
            # still covers the whole node and can guide an ordinary split.
            if strengthened is None:
                break
            if strengthened.status is OptimizationStatus.INFEASIBLE:
                excluded = _excludes(trial, strengthened)
            if not excluded and strengthened.status is not OptimizationStatus.OPTIMAL:
                break
            relaxation, solved = trial, strengthened
            added += 1
        if node.depth == 0:
            global_cuts += added
        else:
            local_cuts += added
        if solved is not None and solved.status is OptimizationStatus.UNBOUNDED:
            direction = solved.unbounded_ray
            if direction is not None and _improves(relaxation, direction):
                ray = direction
                origin = _checked_design(
                    program, problem, relaxation.bounds, _basis_point(relaxation, solved)
                )
                if origin is not None and origin[1] < upper:
                    best, upper = origin
                closed = math.isfinite(upper)
        elif solved is not None and solved.status is OptimizationStatus.OPTIMAL:
            if costs is not None and node.variable is not None and math.isfinite(node.lower):
                j, side = node.variable, int(node.movement > 0)
                estimate = (bound - node.lower) / abs(node.movement)
                if math.isfinite(estimate):
                    observations[j, side] += 1
                    costs[j, side] += (estimate - costs[j, side]) / observations[j, side]

            point = relaxation.bounds.clip(solved.point)[0]
            rounded = np.rint(point[integers])
            near = bool(np.all(np.abs(point[integers] - rounded) <= controls.integrality_tolerance))
            if bound < upper and near:
                # A rounded assignment can move the continuous optimum or make it infeasible.
                lo, hi = relaxation.bounds.lower.copy(), relaxation.bounds.upper.copy()
                lo[integers] = hi[integers] = rounded
                # Cut rows are redundant for this assignment. Their basis can select
                # a nearly tight cut instead of an original constraint.
                fixed = replace(root, bounds=Bounds(lo, hi))
                has_cuts = np.asarray(relaxation.inequality_rhs).size > original_rows
                checked = _solve(fixed, None if has_cuts else solved.basis, lp_options)
                subproblems += 1
                candidate = None
                if checked is not None and checked.status is OptimizationStatus.OPTIMAL:
                    candidate = _checked_design(
                        program, problem, fixed.bounds, _basis_point(fixed, checked)
                    )
                # This independent assignment solve supplies only a feasible design.
                # The node relaxation still has to supply its own bound.
                if (
                    candidate is None
                    and checked is not None
                    and checked.status
                    in (OptimizationStatus.OPTIMAL, OptimizationStatus.NUMERICAL_ERROR)
                    and (exact := _interval_point(fixed, checked.point)) is not None
                ):
                    candidate = _checked_design(program, problem, fixed.bounds, exact)
                if candidate is not None and candidate[1] < upper:
                    best, upper = candidate

            closed = bound >= upper or _within_gap(upper, bound, controls)
            if not closed:
                variable = _branch_variable(point, integers, costs)
                if variable is not None:
                    # Each child inherits the parent's proof until it obtains a stronger one.
                    value = float(point[variable])
                    for endpoint in (math.floor(value), math.ceil(value)):
                        lo, hi = relaxation.bounds.lower.copy(), relaxation.bounds.upper.copy()
                        if endpoint < value:
                            hi[variable] = endpoint
                        else:
                            lo[variable] = endpoint
                        child = _Node(
                            replace(relaxation, bounds=Bounds(lo, hi)),
                            bound,
                            node.depth + 1,
                            solved.basis,
                            variable,
                            endpoint - value,
                        )
                        priority = (
                            bound if controls.node_selection == "best-bound" else -child.depth
                        )
                        serial += 1
                        heapq.heappush(pending, (priority, serial, child))

        # Infeasible leaves have no objective. Every other leaf contributes a lower bound,
        # including a missing bound (-infinity) when a solve fails.
        if excluded:
            infeasible += 1
        elif variable is None:
            finished_lower = min(finished_lower, bound)
            if not closed:
                unresolved += 1
        if pending and controls.node_selection == "best-bound":
            pending_lower = pending[0][2].lower
        else:
            pending_lower = min((entry[2].lower for entry in pending), default=math.inf)
        minimum = min(finished_lower, pending_lower)
        lower = minimum if math.isfinite(minimum) and minimum <= upper else None
        completed += 1
        record = BranchAndBoundIteration(
            iteration=completed,
            point=best,
            objective_value=upper if math.isfinite(upper) else math.nan,
            incumbent=upper if math.isfinite(upper) else None,
            depth=node.depth,
            node_bound=bound if math.isfinite(bound) else None,
            lower_bound=lower,
            open_nodes=len(pending) + unresolved,
            branch_variable=variable,
            global_cuts=added if node.depth == 0 else 0,
            local_cuts=added if node.depth > 0 else 0,
            relaxation_status=None if solved is None else solved.status,
        )
        history.append(record)
        _retain_history(history, controls.history_stride, controls.history_limit)
        if controls.stop_callback is not None and controls.stop_callback(record):
            status = OptimizationStatus.STOPPED
            message = "Stopped by callback."
            break
        if ray is not None:
            if math.isfinite(upper):
                status = OptimizationStatus.UNBOUNDED
                message = "A checked ray improves a feasible integer design without limit."
            else:
                status = OptimizationStatus.DUAL_INFEASIBLE
                message = "A checked relaxation ray gives no proof of integer feasibility."
            break
        if not unresolved and _within_gap(upper, lower, controls):
            status = OptimizationStatus.OPTIMAL
            message = "The checked global gap meets the tolerance."
            break
        if not pending:
            if not unresolved and finished_lower == math.inf:
                status = OptimizationStatus.INFEASIBLE
                message = "A Farkas certificate excludes every leaf."
            else:
                status = OptimizationStatus.NUMERICAL_ERROR
                message = "The search could not verify a closed tree or gap."

    absolute, relative = checked_gaps(upper, lower)
    feasible = True if math.isfinite(upper) else None
    if status is OptimizationStatus.INFEASIBLE:
        feasible = False
    return BranchAndBoundResult(
        problem=problem,
        point=best,
        objective_value=upper if math.isfinite(upper) else math.nan,
        feasible=feasible,
        status=status,
        success=status is OptimizationStatus.OPTIMAL,
        message=message,
        n_iterations=completed,
        initial_point=initial,
        initial_objective_value=float(program.linear @ initial + program.constant),
        counts=EvaluationCounts(subproblems=subproblems),
        history=tuple(history),
        elapsed_seconds=perf_counter() - started,
        lower_bound=lower,
        absolute_gap=absolute,
        relative_gap=relative,
        infeasible_leaves=infeasible,
        unresolved_nodes=unresolved,
        open_nodes=len(pending) + unresolved,
        global_cuts=global_cuts,
        local_cuts=local_cuts,
        improving_ray=ray,
    )
