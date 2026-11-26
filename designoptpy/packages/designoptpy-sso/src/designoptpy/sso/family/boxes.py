# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Find shared intervals and boxes and optimize box product families.

When every variant's solution space is a box, sharing is exact. A group of boxes has a common
design exactly when every coordinate interval intersection is nonempty. That intersection is
again a box. These functions therefore need no witness search.

Interval arrays have shape ``(2, n_variants)`` and box arrays ``(2, n_dimensions, n_variants)``.
The first axis selects lower or upper bounds; the last axis selects product variants. A component
is a tuple of coordinate indices whose values the members of one group share. Group labels and
indices are zero based.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.sso.family.assignments import (
    AssignmentScheme,
    _pattern_matrix,
    _validate_evaluation_budget,
    all_commonality_patterns,
    canonicalize_assignment,
    iter_assignment_schemes,
)
from designoptpy.sso.family.polyhedral import (
    DEFAULT_FEASIBILITY_TOLERANCE,
    _validate_feasibility_tolerance,
)
from designoptpy.sso.family.search_adapters import (
    AssignmentLinearRows,
    BoundedOptimizer,
    LinearRows,
    _assignment_linear_rows,
    _family_constraint_values,
    _inequality_values,
    _remembered,
    _solve_bounded_subproblem,
    _validate_reuse_observations,
    scipy_bounded_optimizer,
)
from designoptpy.sso.family.search_state import (
    CERTIFIED_INFEASIBLE_GROUP_RESULT,
    BoxExhaustiveResult,
    ExhaustiveFamilyResult,
    FamilyConstraint,
    FamilyCostFunction,
    FamilyOptimizationCandidate,
    FamilyStopReason,
    SearchDiagnostics,
    SubproblemResult,
    VariantConstraint,
    _retained,
)


@dataclass(frozen=True, slots=True, eq=False)
class IntervalGrouping(ImmutableArrayRecord):
    """Interval assignment and the shared interval of every group.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label of each interval.
    bounds : FloatArray
        Shared lower and upper bounds of each group, shape ``(2, n_groups)``, in label order.
    """

    assignment: AssignmentScheme
    bounds: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class BoxCommonality(ImmutableArrayRecord):
    """Feasible sharing patterns of one component and their box intersections.

    Attributes
    ----------
    patterns : BoolArray
        Feasible pattern rows, shape ``(n_patterns, n_variants)``.
    lower_bounds, upper_bounds : FloatArray
        Intersection bounds of each pattern, shape ``(n_patterns, n_component_variables)``.
    """

    patterns: BoolArray
    lower_bounds: FloatArray
    upper_bounds: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class BoxGrouping(ImmutableArrayRecord):
    """Box assignment and the shared box of every group of one component.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label of each box variant.
    bounds : FloatArray
        Shared bounds with shape ``(2, n_component_variables, n_groups)``, in label order.
    """

    assignment: AssignmentScheme
    bounds: FloatArray


def interval_commonality(
    intervals: FloatArray,
    patterns: BoolArray | None = None,
) -> tuple[BoolArray, FloatArray]:
    """Decide which sharing patterns have a nonempty interval intersection.

    For each pattern, the intersection runs from the largest selected lower bound to the
    smallest selected upper bound. It is empty when the lower end exceeds the upper end. The
    function computes both ends of every pattern at once, with masked maxima and minima over
    the selected variants. Adding a variant can only raise the lower end and lower the upper
    end, so every superset of an empty intersection is empty too (monotonicity).

    Parameters
    ----------
    intervals : FloatArray
        Finite ordered bounds with shape ``(2, n_variants)``.
    patterns : BoolArray | None
        Pattern rows with one column per variant. ``None`` enumerates all ``2**n - 1`` nonempty
        patterns without an item cap, so memory grows as ``2**n``.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Feasibility mask, and intersections of shape ``(n_patterns, 2)`` with ``NaN`` rows for
        infeasible patterns.

    Raises
    ------
    ValueError
        Interval bounds or pattern rows are invalid.
    MemoryError
        The automatic pattern matrix does not fit in memory.
    """
    values = _interval_array(intervals)
    query = (
        all_commonality_patterns(values.shape[1]) if patterns is None else _pattern_matrix(patterns)
    )
    _check_interval_patterns(query, values.shape[1])
    return _interval_intersections(values, query)


def _check_interval_patterns(query: BoolArray, n_variants: int) -> None:
    """Require nonempty Boolean pattern rows with one column per variant.

    Parameters
    ----------
    query : BoolArray
        Pattern matrix.
    n_variants : int
        Number of variants.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If the matrix is not two-dimensional, has another width, or has an empty row.
    """
    if query.ndim != 2 or query.shape[1] != n_variants or np.any(np.sum(query, axis=1) == 0):
        raise ValueError("patterns must be nonempty binary rows matching the variants")


def _interval_intersections(values: FloatArray, query: BoolArray) -> tuple[BoolArray, FloatArray]:
    """Return the feasibility mask and the intersections of checked patterns.

    Parameters
    ----------
    values : FloatArray, shape (2, n_variants)
        Finite ordered interval bounds.
    query : BoolArray, shape (n_patterns, n_variants)
        Checked nonempty pattern rows.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Feasibility mask, and intersections of shape ``(n_patterns, 2)`` with ``NaN`` rows for
        infeasible patterns. Maxima and minima are exact, so the ends are input values.
    """
    # The masked reductions read the selected bounds of each row without a float copy of the
    # pattern matrix. A pattern has at least one selected variant, so no initial value remains.
    lower = np.max(np.broadcast_to(values[0], query.shape), axis=1, where=query, initial=-np.inf)
    upper = np.min(np.broadcast_to(values[1], query.shape), axis=1, where=query, initial=np.inf)
    valid = lower <= upper
    intersections = np.where(valid[:, None], np.column_stack((lower, upper)), np.nan)
    return valid, intersections


def group_intervals(intervals: FloatArray) -> IntervalGrouping:
    """Group intervals with the fewest shared points, by the greedy stabbing rule.

    The rule selects the largest remaining lower endpoint and groups all remaining intervals
    that contain it. It repeats on the rest. Each group shares a stabbing point: a value inside
    all of its intervals.

    Parameters
    ----------
    intervals : FloatArray
        Finite ordered bounds with shape ``(2, n_variants)``.

    Returns
    -------
    IntervalGrouping
        Canonical assignment and the shared interval of every group.

    Raises
    ------
    ValueError
        Interval bounds are not finite ordered rows with shape ``(2, n_variants)``.

    Notes
    -----
    Exchange argument for optimality: any solution must hit the interval with the largest lower
    endpoint at or right of that endpoint. Move its hitting point left to the endpoint. Every
    remaining interval hit by the old point still contains the endpoint: its lower bound is no
    larger, and its upper bound reaches the old point. Removing all intervals hit there and
    repeating proves that the greedy group count is minimal for one-dimensional intervals.
    """
    values = _interval_array(intervals)
    remaining = np.arange(values.shape[1])
    groups = np.full(values.shape[1], -1, dtype=np.int64)
    bounds: list[tuple[float, float]] = []
    current = 0
    while remaining.size:
        lower = float(np.max(values[0, remaining]))
        selected = values[1, remaining] >= lower
        upper = float(np.min(values[1, remaining[selected]]))
        groups[remaining[selected]] = current
        bounds.append((lower, upper))
        remaining = remaining[~selected]
        current += 1
    assignment = canonicalize_assignment(groups)
    group_order = tuple(dict.fromkeys(groups.tolist()))
    return IntervalGrouping(
        assignment,
        np.asarray([bounds[index] for index in group_order], dtype=np.float64).reshape(-1, 2).T,
    )


def group_boxes(
    boxes: ArrayLike,
    component_indices: tuple[tuple[int, ...], ...] | None = None,
) -> tuple[BoxGrouping, ...]:
    """Greedily group intersecting product boxes for each component.

    Each group starts with all remaining variants. The function processes the component
    coordinates in the given order. In each coordinate, it chooses the largest lower endpoint
    among the selected boxes and drops the boxes whose upper endpoint lies below it. The kept
    boxes form the group. The function removes them and repeats. Each kept box contains every
    chosen endpoint, so the vector of chosen endpoints, a stabbing point, lies in the group
    intersection. The reported shared box is that exact intersection: the largest lower and
    the smallest upper bound of the kept boxes. In more than one dimension this greedy rule
    does not guarantee the fewest groups. The coordinate order can change the grouping.

    Parameters
    ----------
    boxes : array_like
        Finite ordered bounds with shape ``(2, n_dimensions, n_variants)``.
    component_indices : tuple[tuple[int, ...], ...] | None
        Coordinate tuples of each component, in pruning order. ``None`` or empty makes each
        coordinate its own component.

    Returns
    -------
    tuple[BoxGrouping, ...]
        One canonical grouping per component, in ``component_indices`` order. Each group's
        bounds are the exact intersection of its member boxes.

    Raises
    ------
    ValueError
        Box bounds or component coordinates are invalid.

    Notes
    -----
    Take ``A = [0, 3] x [0, 3]``, ``B = [2, 3] x [0, 1]``, and ``C = [0, 1] x [2, 3]``.
    Coordinate order ``(0, 1)`` groups A with B first. Order ``(1, 0)`` groups A with C first.
    Both intersections are nonempty.

    A later coordinate can drop the box that set an earlier chosen endpoint. The chosen endpoint
    is then larger than the lower bound of the intersection. Take ``A = [0, 3] x [2, 3]``,
    ``B = [2, 3] x [0, 1]``, and ``C = A``. The first coordinate chooses 2 from B, and the
    second drops B. The group ``{A, C}`` therefore shares ``[0, 3] x [2, 3]``, not
    ``[2, 3] x [2, 3]``. This function therefore reports the intersection, not the chosen
    endpoints.
    """
    values = _box_array(boxes)
    components = component_indices or tuple((index,) for index in range(values.shape[1]))
    _validate_components(components, values.shape[1])
    results: list[BoxGrouping] = []
    for component in components:
        component_boxes = np.take(values, component, axis=1)
        remaining = np.ones(values.shape[2], dtype=np.bool_)
        groups = np.full(values.shape[2], -1, dtype=np.int64)
        shared_bounds: list[FloatArray] = []
        while np.any(remaining):
            # Select the group: the boxes that contain the stabbing point of chosen endpoints.
            selected = remaining.copy()
            for dimension in range(len(component)):
                endpoint = np.max(component_boxes[0, dimension, selected])
                selected &= component_boxes[1, dimension] >= endpoint
            # Report the exact intersection of the kept boxes. It contains the stabbing point.
            lower = np.max(component_boxes[0][:, selected], axis=1)
            upper = np.min(component_boxes[1][:, selected], axis=1)
            groups[selected] = len(shared_bounds)
            shared_bounds.append(np.vstack((lower, upper)))
            remaining[selected] = False
        group_order = tuple(dict.fromkeys(groups.tolist()))
        bounds = (
            np.stack([shared_bounds[index] for index in group_order], axis=2)
            if shared_bounds
            else np.empty((2, len(component), 0))
        )
        results.append(BoxGrouping(canonicalize_assignment(groups), bounds))
    return tuple(results)


def box_commonality(
    boxes: FloatArray,
    component_indices: tuple[tuple[int, ...], ...] | None = None,
    patterns: BoolArray | None = None,
) -> tuple[BoxCommonality, ...]:
    """Find the patterns whose boxes intersect in every coordinate of a component.

    An axis-aligned box intersection is the Cartesian product of the coordinate interval
    intersections, so a pattern is feasible exactly when :func:`interval_commonality` accepts it in
    every component coordinate.

    Parameters
    ----------
    boxes : FloatArray
        Finite ordered bounds with shape ``(2, n_dimensions, n_variants)``.
    component_indices : tuple[tuple[int, ...], ...] | None
        Coordinate tuples of each component. ``None`` or empty makes each coordinate its own
        component.
    patterns : BoolArray | None
        Pattern rows with one column per variant. ``None`` enumerates all ``2**n - 1`` nonempty
        patterns without an item cap, so memory grows as ``2**n``.

    Returns
    -------
    tuple[BoxCommonality, ...]
        Feasible patterns and their intersection bounds for each component.

    Raises
    ------
    ValueError
        Box bounds, component indices, or pattern rows are invalid.
    MemoryError
        The automatic pattern matrix does not fit in memory.
    """
    values = _box_array(boxes)
    components = component_indices or tuple((index,) for index in range(values.shape[1]))
    query = (
        all_commonality_patterns(values.shape[2]) if patterns is None else _pattern_matrix(patterns)
    )
    output: list[BoxCommonality] = []
    for component in components:
        if not component or any(index < 0 or index >= values.shape[1] for index in component):
            raise ValueError("component indices must be nonempty and in range")
        # The pattern check is the same for every coordinate, so it runs once, at the first one.
        if not output:
            _check_interval_patterns(query, values.shape[2])
        lowers = np.full((query.shape[0], len(component)), np.nan)
        uppers = np.full_like(lowers, np.nan)
        valid = np.ones(query.shape[0], dtype=np.bool_)
        for local, dimension in enumerate(component):
            interval_valid, intersections = _interval_intersections(values[:, dimension, :], query)
            valid &= interval_valid
            lowers[:, local] = intersections[:, 0]
            uppers[:, local] = intersections[:, 1]
        output.append(BoxCommonality(query[valid].copy(), lowers[valid], uppers[valid]))
    return tuple(output)


def optimize_box_product_family_exhaustive(
    cost_function: FamilyCostFunction,
    boxes: ArrayLike,
    *,
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    component_indices: tuple[tuple[int, ...], ...] | None = None,
    assignment_schemes_by_component: Sequence[Sequence[AssignmentScheme]] | None = None,
    assignment_bounds_by_component: Sequence[Sequence[tuple[ArrayLike, ArrayLike]]] | None = None,
    initial_designs_by_component: Sequence[Sequence[ArrayLike]] | None = None,
    linear_inequalities_by_component: Sequence[AssignmentLinearRows | None] | None = None,
    linear_equalities_by_component: Sequence[AssignmentLinearRows | None] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    family_constraint_function: FamilyConstraint | None = None,
    family_constraint_options: Mapping[str, object] | None = None,
    evaluation_budget: int | None = None,
    cancellation_function: Callable[[], bool] | None = None,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
    reuse_observations: bool = True,
    keep_solver_output: bool = True,
    keep_evidence: bool = True,
) -> BoxExhaustiveResult:
    """Optimize the shared designs of every requested assignment, independently per component.

    For each component and each assignment:

    1. The function intersects the member boxes of every group in the component coordinates. An
       empty intersection makes the assignment unavailable without a solve.
    2. It starts at the supplied initial design, else at the midpoint of the group boxes, and
       optimizes the concatenated group design blocks.
    3. It verifies the start and the proposal with the raw values. A point passes with exact
       bounds, the linear rows of the assignment (every residual finite, inequality and absolute
       equality residuals at most ``feasibility_tolerance``), inequality residuals (the
       per-group and complete-family inequalities) at most ``feasibility_tolerance``, absolute
       complete-family equalities at most ``feasibility_tolerance``, and a finite recomputed
       cost. The proposal replaces the start only for a strictly lower recomputed cost.

    Exhaustive means traversal of the requested assignments. Exact box intersections reject empty
    groups, but the default local SLSQP solver can miss a better design, so complete traversal does
    not certify a global optimum.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        ``cost_function(design, assignment)`` returns the scalar family cost. ``design`` holds one
        component-width block per group, in group-label order.
    boxes : array_like
        Finite ordered bounds with shape ``(2, n_dimensions, n_variants)``.
    optimizer : BoundedOptimizer | Callable[..., SubproblemResult]
        Continuous optimizer; default SciPy SLSQP.
    optimizer_options : Mapping[str, object] | None
        Keyword arguments of ``optimizer``.
    component_indices : tuple[tuple[int, ...], ...] | None
        Coordinate tuples of each component. ``None`` or empty makes each coordinate its own
        component.
    assignment_schemes_by_component : Sequence[Sequence[AssignmentScheme]] | None
        Schemes of each component, in component order. ``None`` enumerates every partition
        lazily, without an item cap.
    assignment_bounds_by_component : Sequence[Sequence[tuple[array_like, array_like]]] | None
        One ``(lower, upper)`` pair per explicit scheme, in the same order. The bounds must lie
        inside the group box intersections.
    initial_designs_by_component : Sequence[Sequence[array_like]] | None, default=None
        One packed start vector per explicit scheme, nested like
        ``assignment_bounds_by_component``. Each must be finite, have the design width, and lie
        inside its bounds. ``None`` starts at the midpoint.
    linear_inequalities_by_component : Sequence[Mapping[AssignmentScheme, tuple]] | None
        One mapping per component, in component order, from a canonical assignment to the rows
        ``(A, b)`` of ``A @ x <= b`` on its packed design: one block of the component's
        coordinates per group, in group-label order. ``A`` needs ``len(component) *
        key.number_of_groups`` columns and one ``b`` per row. An assignment without an entry, or
        a component whose mapping is ``None``, has no rows. The mapping serves explicit schemes
        and the lazy enumeration alike. The solver receives the rows as residual columns, and
        the verification applies them with ``feasibility_tolerance`` (reasons
        ``"nonfinite-linear-residual"`` and ``"linear-inequality"``). Default ``None``.
    linear_equalities_by_component : Sequence[Mapping[AssignmentScheme, tuple]] | None
        The rows ``(E, e)`` of ``E @ x = e`` per component and assignment, as
        ``linear_inequalities_by_component`` (reason ``"linear-equality"``). Default ``None``.
    constraint_function : VariantConstraint | None
        Inequality residual array for one group block. Negative infinity is inactive; positive
        infinity rejects the design. A tuple raises ``TypeError``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    family_constraint_function : FamilyConstraint | None, default=None
        Constraint of the complete packed design of one component, called as
        ``family_constraint_function(design, assignment, **family_constraint_options)``. It
        returns an inequality array or an ``(inequality, equality)`` tuple; the solver receives
        the equalities as equalities.
    family_constraint_options : Mapping[str, object] | None, default=None
        Keyword arguments of ``family_constraint_function``.
    evaluation_budget : int | None, default=None
        Maximum number of processed assignments across all components, checked before each
        assignment; every processed assignment is retained. ``0`` returns empty partial results.
        ``None`` means no limit.
    cancellation_function : callable | None
        Predicate checked between assignments. A partial result cannot be resumed.
    feasibility_tolerance : float, default=1e-6
        Absolute residual allowance of the verification. Bounds have none.
    reuse_observations : bool, default=True
        Whether a cost subproblem reuses an exact observation at the same design instead of a
        new call. Within one solve, ``constraint_function`` runs once per distinct group block:
        a finite-difference step of the solver changes one block and repeats the others. One
        ``family_constraint_function`` call per design serves its inequalities and equalities,
        and the checks of the start and the proposal read the cost and the residuals that the
        solver observed at the same design. The reuse assumes deterministic callbacks whose
        values depend on the design alone. Results are then identical, and only the callback
        calls drop. Set False for fully independent checks, for a model that can change
        between calls, or for a callback that must see every request.
    keep_solver_output : bool, default=True
        Whether each solved candidate keeps the raw optimizer output in ``output``. False
        stores ``None`` there, so a large enumeration keeps the assignment, the design, the
        cost, and the evidence only. Results and statuses do not change.
    keep_evidence : bool, default=True
        Whether each candidate keeps its verification evidence (``SubproblemEvidence`` with
        the check records of the start and the proposal). False stores ``None``, also for
        assignments without a solve, so the rejection reasons are lost. Results do not change.

    Returns
    -------
    BoxExhaustiveResult
        Candidates, their verification evidence, and diagnostics per component. ``complete``
        describes the discrete traversal; ``stop_reason`` is ``"completed"``,
        ``"evaluation-budget"``, or ``"cancelled"``. A stop also marks every later component
        with that reason. ``best_by_component`` returns each component's
        lowest-cost candidate with a design.

    Raises
    ------
    TypeError
        A constraint function returns the wrong type, ``evaluation_budget`` is neither an
        integer nor None, or a linear-row mapping is not a mapping with ``AssignmentScheme``
        keys.
    ValueError
        Bounds, prepared inputs, initial designs, schemes, residuals, or the budget violate their
        input rules. Also if a linear-row sequence does not hold one mapping per component, a key
        has another width than the variant count, a pair is malformed, or a matrix has another
        column count than the packed design of its assignment. The rows are checked before the
        first assignment, so before any cost or cancellation callback.

    Notes
    -----
    The packed box bounds already hold every member's requirement, so the verification needs no
    separate membership check. Feasibility is decided once, at verification, with
    ``feasibility_tolerance``.

    Linear rows are requirements of every family design of their assignment. The verification
    checks them with the one allowance of the search, so every returned design meets them within
    ``feasibility_tolerance``. The rows never certify infeasibility: rows that exclude every
    checked point give ``design=None`` and ``cost=inf``, a search miss.
    """
    values = _box_array(boxes)
    if values.shape[2] == 0:
        raise ValueError("at least one product variant is required")
    components = component_indices or tuple((index,) for index in range(values.shape[1]))
    _validate_components(components, values.shape[1])
    evaluation_budget = _validate_evaluation_budget(evaluation_budget, "evaluation_budget")
    tolerance = _validate_feasibility_tolerance(feasibility_tolerance)
    reuse = _validate_reuse_observations(reuse_observations)
    if not isinstance(keep_solver_output, bool) or not isinstance(keep_evidence, bool):
        raise TypeError("keep_solver_output and keep_evidence must be booleans")
    schemes_by_component: tuple[Iterable[AssignmentScheme], ...]
    if assignment_schemes_by_component is None:
        schemes_by_component = tuple(iter_assignment_schemes(values.shape[2]) for _ in components)
    else:
        schemes_by_component = tuple(tuple(schemes) for schemes in assignment_schemes_by_component)
        if len(schemes_by_component) != len(components):
            raise ValueError("assignment scheme lists must match the number of components")
    prepared_bounds = _nested_per_scheme(
        assignment_bounds_by_component,
        assignment_schemes_by_component,
        len(components),
        "assignment bounds",
    )
    prepared_initial = _nested_per_scheme(
        initial_designs_by_component,
        assignment_schemes_by_component,
        len(components),
        "initial designs",
    )
    inequality_rows = _component_linear_rows(
        linear_inequalities_by_component,
        "linear_inequalities_by_component",
        components,
        values.shape[2],
    )
    equality_rows = _component_linear_rows(
        linear_equalities_by_component,
        "linear_equalities_by_component",
        components,
        values.shape[2],
    )

    component_results: list[ExhaustiveFamilyResult] = []
    evaluated_total = 0
    # One stop ends the traversal of this and every later component.
    stop_reason: FamilyStopReason = "completed"
    for component_index, (component, schemes) in enumerate(
        zip(components, schemes_by_component, strict=True)
    ):
        diagnostics = SearchDiagnostics()
        candidates: list[FamilyOptimizationCandidate] = []
        component_boxes = values[:, list(component), :]
        # A group box depends on its members only, not on the rest of the assignment, so each
        # distinct member set of this component is intersected once.
        group_boxes: dict[tuple[int, ...], tuple[FloatArray, FloatArray] | None] = {}
        for assignment_index, assignment in enumerate(schemes):
            if stop_reason != "completed":
                break
            if cancellation_function is not None and cancellation_function():
                stop_reason = "cancelled"
                break
            if evaluation_budget is not None and evaluated_total >= evaluation_budget:
                stop_reason = "evaluation-budget"
                break
            evaluated_total += 1
            if len(assignment.groups) != values.shape[2]:
                raise ValueError("assignment width must match the number of product variants")
            diagnostics.assignment_evaluations += 1
            bounds = _box_assignment_bounds(component_boxes, assignment, group_boxes)
            if prepared_bounds is not None:
                bounds = _prepared_box_bounds(
                    prepared_bounds[component_index][assignment_index],
                    len(component) * assignment.number_of_groups,
                    bounds,
                )
            if bounds is None:
                optimization = CERTIFIED_INFEASIBLE_GROUP_RESULT
            else:
                lower, upper = bounds
                start = (
                    np.asarray((lower + upper) / 2.0, dtype=np.float64)
                    if prepared_initial is None
                    else _box_initial_design(
                        prepared_initial[component_index][assignment_index], lower, upper
                    )
                )

                def objective(
                    design: FloatArray,
                    current_assignment: AssignmentScheme = assignment,
                ) -> float:
                    """Return the family cost of one design for this assignment.

                    Parameters
                    ----------
                    design : FloatArray
                        Concatenated group designs, one block of component coordinates per
                        assignment group.
                    current_assignment : AssignmentScheme
                        Assignment bound when the function is created.

                    Returns
                    -------
                    float
                        Value of ``cost_function(design, current_assignment)``.
                    """
                    return float(cost_function(design, current_assignment))

                inequality, equality = _box_constraints(
                    assignment,
                    len(component),
                    constraint_function,
                    constraint_options,
                    family_constraint_function,
                    family_constraint_options,
                    reuse_observations=reuse,
                )
                optimization = _solve_bounded_subproblem(
                    optimizer,
                    optimizer_options,
                    objective,
                    start,
                    lower,
                    upper,
                    inequality,
                    equality,
                    feasibility_tolerance=tolerance,
                    reuse_observations=reuse,
                    linear_inequalities=inequality_rows[component_index].get(assignment),
                    linear_equalities=equality_rows[component_index].get(assignment),
                )
            optimization = _retained(
                optimization, keep_solver_output=keep_solver_output, keep_evidence=keep_evidence
            )
            candidates.append(FamilyOptimizationCandidate(assignment, optimization))
        component_results.append(
            ExhaustiveFamilyResult(
                tuple(candidates),
                diagnostics.snapshot(),
                stop_reason == "completed",
                stop_reason,
            )
        )
    return BoxExhaustiveResult(tuple(component_results))


def _component_linear_rows(
    value: Sequence[AssignmentLinearRows | None] | None,
    name: str,
    components: Sequence[tuple[int, ...]],
    variant_count: int,
) -> tuple[dict[AssignmentScheme, LinearRows], ...]:
    """Validate the per-component linear rows of the box search.

    Parameters
    ----------
    value : Sequence[Mapping[AssignmentScheme, tuple] | None] | None
        One mapping per component, or ``None`` for no rows anywhere.
    name : str
        Argument name used in error messages.
    components : Sequence[tuple[int, ...]]
        Coordinate tuples of the components; a component's width is its tuple length.
    variant_count : int
        Number of product variants.

    Returns
    -------
    tuple[dict[AssignmentScheme, tuple[FloatArray, FloatArray]], ...]
        One dictionary of validated rows per component; empty without rows.

    Raises
    ------
    TypeError
        If an entry is not a mapping with ``AssignmentScheme`` keys.
    ValueError
        If the sequence length differs from the number of components, or an entry fails the
        checks of :func:`~designoptpy.sso.family.search_adapters._assignment_linear_rows`.
    """
    if value is None:
        return tuple({} for _ in components)
    entries = tuple(value)
    if len(entries) != len(components):
        raise ValueError(f"{name} must hold one mapping per component")
    return tuple(
        _assignment_linear_rows(entry, name, variant_count=variant_count, width=len(component))
        or {}
        for entry, component in zip(entries, components, strict=True)
    )


def _interval_array(intervals: ArrayLike) -> FloatArray:
    """Return finite ordered interval bounds with shape ``(2, n_variants)``.

    Parameters
    ----------
    intervals : ArrayLike
        Lower bounds in row 0 and upper bounds in row 1, one column per product variant.

    Returns
    -------
    FloatArray, shape (2, n_variants)
        The validated bounds.

    Raises
    ------
    ValueError
        If the shape is wrong, a bound is not finite, or a lower bound exceeds its upper bound.
    """
    values = as_float_array(intervals, name="intervals")
    if (
        values.ndim != 2
        or values.shape[0] != 2
        or not np.all(np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("intervals must have shape (2, n_variants) and ordered bounds")
    return values


def _box_array(boxes: ArrayLike) -> FloatArray:
    """Return finite ordered box bounds with shape ``(2, n_dimensions, n_variants)``.

    Parameters
    ----------
    boxes : ArrayLike
        Lower bounds in ``boxes[0]`` and upper bounds in ``boxes[1]``; one column per variant.

    Returns
    -------
    FloatArray, shape (2, n_dimensions, n_variants)
        The validated bounds.

    Raises
    ------
    ValueError
        If the shape is wrong, a bound is not finite, or a lower bound exceeds its upper bound.
    """
    values = as_float_array(boxes, name="boxes")
    if (
        values.ndim != 3
        or values.shape[0] != 2
        or not np.all(np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError(
            "boxes must have finite ordered bounds with shape (2, n_dimensions, n_variants)"
        )
    return values


def _validate_components(components: tuple[tuple[int, ...], ...], dimension: int) -> None:
    """Require nonempty components of unique in-range coordinates.

    Different components may share a coordinate; one component may not repeat it.

    Parameters
    ----------
    components : tuple[tuple[int, ...], ...]
        Zero-based coordinate indices of each component.
    dimension : int
        Number of design coordinates.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If a component is empty, repeats an index, or has an index outside
        ``[0, dimension)``.
    """
    for component in components:
        if (
            not component
            or len(set(component)) != len(component)
            or any(index < 0 or index >= dimension for index in component)
        ):
            raise ValueError("component indices must be unique, nonempty, and in range")


def _box_assignment_bounds(
    component_boxes: FloatArray,
    assignment: AssignmentScheme,
    group_boxes: dict[tuple[int, ...], tuple[FloatArray, FloatArray] | None],
) -> tuple[FloatArray, FloatArray] | None:
    """Return the concatenated group box intersections of one assignment, or ``None`` if empty.

    The variants of one group share one design, so the design must lie in the intersection
    of their boxes. The intersection runs from the largest lower bound to the smallest upper
    bound in each coordinate.

    Parameters
    ----------
    component_boxes : FloatArray, shape (2, n_component_variables, n_variants)
        Finite ordered variant boxes in the component coordinates.
    assignment : AssignmentScheme
        Grouping of the product variants.
    group_boxes : dict[tuple[int, ...], tuple[FloatArray, FloatArray] | None]
        Intersections of the member sets met earlier in this component, or ``None`` for an
        empty one. The function adds the new member sets of ``assignment``.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Lower and upper bounds of length ``n_component_variables * number_of_groups`` in group
        order, or ``None`` when a group intersection is empty (the assignment is infeasible).
    """
    lower_parts: list[FloatArray] = []
    upper_parts: list[FloatArray] = []
    for members in assignment.memberships:
        if members not in group_boxes:
            variants = np.asarray(members, dtype=np.int64)
            lower = np.max(component_boxes[0][:, variants], axis=1)
            upper = np.min(component_boxes[1][:, variants], axis=1)
            group_boxes[members] = None if np.any(lower > upper) else (lower, upper)
        group = group_boxes[members]
        if group is None:
            return None
        lower_parts.append(group[0])
        upper_parts.append(group[1])
    return np.concatenate(lower_parts), np.concatenate(upper_parts)


def _prepared_box_bounds(
    prepared: tuple[ArrayLike, ArrayLike],
    width: int,
    intersection: tuple[FloatArray, FloatArray] | None,
) -> tuple[FloatArray, FloatArray]:
    """Return caller-prepared assignment bounds after checking that they restrict the boxes.

    The bounds must be finite ordered vectors of the design width and lie inside the group box
    intersections, so they cannot extend a variant's solution space.

    Parameters
    ----------
    prepared : tuple[ArrayLike, ArrayLike]
        Caller lower and upper bound vectors for one assignment.
    width : int
        Assignment design width, ``len(component) * number_of_groups``.
    intersection : tuple[FloatArray, FloatArray] | None
        Group box intersections from :func:`_box_assignment_bounds`, or ``None`` when empty.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The validated prepared bounds.

    Raises
    ------
    ValueError
        If the bounds are malformed, or the intersection is empty or does not contain them.
    """
    lower = np.asarray(prepared[0], dtype=np.float64)
    upper = np.asarray(prepared[1], dtype=np.float64)
    if (
        lower.ndim != 1
        or upper.shape != lower.shape
        or lower.size != width
        or np.any(~np.isfinite(lower))
        or np.any(~np.isfinite(upper))
        or np.any(lower > upper)
    ):
        raise ValueError(
            "prepared assignment bounds must be finite ordered vectors "
            "matching the assignment design width"
        )
    if intersection is None or np.any(lower < intersection[0]) or np.any(upper > intersection[1]):
        raise ValueError("prepared assignment bounds must restrict the variant box intersections")
    return lower, upper


def _nested_per_scheme[T](
    values: Sequence[Sequence[T]] | None,
    schemes: Sequence[Sequence[AssignmentScheme]] | None,
    number_components: int,
    name: str,
) -> tuple[tuple[T, ...], ...] | None:
    """Return per-component, per-scheme inputs after checking that they align with the schemes.

    Parameters
    ----------
    values : Sequence[Sequence[T]] | None
        One sequence per component with one entry per explicit scheme, or ``None``.
    schemes : Sequence[Sequence[AssignmentScheme]] | None
        Explicit schemes of each component, or ``None`` for automatic enumeration.
    number_components : int
        Number of components.
    name : str
        Input name used in error messages.

    Returns
    -------
    tuple[tuple[T, ...], ...] | None
        The nested inputs as tuples, or ``None``.

    Raises
    ------
    ValueError
        If inputs are given without explicit schemes, or the nesting does not match them.
    """
    if values is None:
        return None
    if schemes is None:
        raise ValueError(f"{name} require explicit assignment schemes")
    nested = tuple(tuple(component_values) for component_values in values)
    if len(nested) != number_components:
        raise ValueError(f"{name} lists must match the number of components")
    if any(len(entry) != len(component) for entry, component in zip(nested, schemes, strict=True)):
        raise ValueError(f"{name} must contain one entry per assignment scheme")
    return nested


def _box_initial_design(value: ArrayLike, lower: FloatArray, upper: FloatArray) -> FloatArray:
    """Return a supplied packed start after its width, finiteness, and bound checks.

    Parameters
    ----------
    value : ArrayLike
        Supplied start vector.
    lower, upper : FloatArray
        Effective bounds of the assignment.

    Returns
    -------
    FloatArray
        The start as a float vector.

    Raises
    ------
    ValueError
        If the start is not a finite vector of the bound width inside the bounds.
    """
    start = as_float_array(value, name="initial design")
    if (
        start.shape != lower.shape
        or not np.all(np.isfinite(start))
        or np.any(start < lower)
        or np.any(start > upper)
    ):
        raise ValueError("initial designs must be finite in-bound packed vectors")
    return start


def _box_constraints(
    assignment: AssignmentScheme,
    dimension: int,
    constraint_function: VariantConstraint | None,
    constraint_options: Mapping[str, object] | None,
    family_constraint_function: FamilyConstraint | None,
    family_constraint_options: Mapping[str, object] | None,
    *,
    reuse_observations: bool,
) -> tuple[Callable[[FloatArray], FloatArray] | None, Callable[[FloatArray], FloatArray] | None]:
    """Return the raw inequality and equality residual functions of one box assignment.

    The inequalities are the per-group residuals of every group block, in group order, then the
    complete-family inequalities. The equalities are the complete-family equalities. No residual
    contains a tolerance; the verification applies it once.

    With ``reuse_observations``, each group keeps the residuals of its recent blocks. A
    finite-difference step of the solver changes one coordinate, so it repeats every other
    group block, and a repeated block costs no ``constraint_function`` call (exact observation
    reuse). The memo keeps ``2 * (dimension + 1)`` blocks per group.

    Parameters
    ----------
    assignment : AssignmentScheme
        Grouping of the product variants.
    dimension : int
        Number of component coordinates in each group block.
    constraint_function : VariantConstraint | None
        Inequality constraint called on one group design, or ``None``.
    constraint_options : Mapping[str, object] | None
        Keywords passed to ``constraint_function``.
    family_constraint_function : FamilyConstraint | None
        Constraint of the complete packed design and its assignment, or ``None``.
    family_constraint_options : Mapping[str, object] | None
        Keywords passed to ``family_constraint_function``.
    reuse_observations : bool, keyword-only
        Whether repeated group blocks reuse their stored residuals.

    Returns
    -------
    tuple[callable | None, callable | None]
        Inequality function, or ``None`` without constraints; equality function, or ``None``
        without a family constraint.
    """
    if constraint_function is None and family_constraint_function is None:
        return None, None
    constraint_kwargs = dict(constraint_options or {})
    family_kwargs = dict(family_constraint_options or {})

    def group_residuals(block: FloatArray) -> FloatArray:
        """Return the raw ``constraint_function`` residuals of one group block.

        Parameters
        ----------
        block : FloatArray, shape (dimension,)
            Design of one group.

        Returns
        -------
        FloatArray
            Flat residuals without NaN; nonpositive values satisfy the constraint.
        """
        assert constraint_function is not None
        return _inequality_values(
            constraint_function(block, **constraint_kwargs), "constraint_function"
        )

    blocks = tuple(
        _remembered(group_residuals, 2 * (dimension + 1)) if reuse_observations else group_residuals
        for _ in range(assignment.number_of_groups)
    )

    def family_pair(design: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the raw complete-family inequality and equality residuals of one design.

        Parameters
        ----------
        design : FloatArray
            Packed group designs of the checked width.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Flat inequality and equality residuals without NaN.
        """
        assert family_constraint_function is not None
        return _family_constraint_values(
            family_constraint_function(design, assignment, **family_kwargs)
        )

    # The inequality and the equality callbacks read one family call per design with reuse.
    family_values = (
        _remembered(family_pair, 2 * (dimension * assignment.number_of_groups + 1))
        if reuse_observations
        else family_pair
    )

    def packed(design: FloatArray) -> FloatArray:
        """Return the design as a flat vector after its width check.

        Parameters
        ----------
        design : ndarray
            Packed group designs, with dimension * assignment.number_of_groups values.

        Returns
        -------
        ndarray of shape (dimension * n_groups,)
            Float64 flattened coordinates in group order. The helper raises ValueError for a
            wrong width. It checks width only; it does not check finite values or feasibility.
        """
        values = np.asarray(design, dtype=np.float64).reshape(-1)
        if values.size != dimension * assignment.number_of_groups:
            raise ValueError("design width does not match assignment component variants")
        return values

    def inequality(design: FloatArray) -> FloatArray:
        """Concatenate the raw residuals of every group block and the family inequalities.

        Parameters
        ----------
        design : ndarray
            Packed group coordinates accepted by the enclosing packed helper.

        Returns
        -------
        ndarray
            Flat raw inequality residuals: each group's physical constraints, followed
            by complete-family inequalities. Nonpositive values satisfy constraints.
            The vector is empty when neither callback supplies inequalities.
        """
        values = packed(design)
        parts: list[FloatArray] = []
        if constraint_function is not None:
            parts.extend(
                block(values[group * dimension : (group + 1) * dimension])
                for group, block in enumerate(blocks)
            )
        if family_constraint_function is not None:
            parts.append(family_values(values)[0])
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

    if family_constraint_function is None:
        return inequality, None

    def equality(design: FloatArray) -> FloatArray:
        """Return the raw complete-family equality residuals.

        Parameters
        ----------
        design : ndarray
            Packed group coordinates accepted by the enclosing packed helper.

        Returns
        -------
        ndarray
            Flat complete-family equality residuals. Zero is exact satisfaction; the
            solver applies its feasibility tolerance separately.
        """
        return family_values(packed(design))[1]

    return inequality, equality
