"""Find box commonality and optimize shared product-family designs.

The functions compare intervals or boxes for each product variant and derive normalized assignment
schemes.
Optimization uses the common box intersection for each assignment group.
Box arrays have shape ``(2, n_dimensions, n_variants)``. The first axis selects lower or upper
bounds.
The last axis selects product variants. Group labels and variable and component indices are zero
based.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_float_array
from designopt.sso.family.assignment_enumeration import (
    DEFAULT_MAXIMUM_PATTERNS,
    DEFAULT_MAXIMUM_SCHEMES,
    _enforce_work_limit,
    _validate_work_limit,
    all_assignment_schemes,
    all_commonality_patterns,
    canonicalize_assignment,
    iter_assignment_schemes,
)
from designopt.sso.family.assignment_models import AssignmentScheme, _pattern_matrix
from designopt.sso.family.component_feasibility import _run_bounded_optimizer
from designopt.sso.family.component_regions import _constraint_values
from designopt.sso.family.search_adapters import (
    BoundedOptimizer,
    _validate_optimizer_candidate,
    scipy_bounded_optimizer,
)
from designopt.sso.family.search_state import (
    BoxExhaustiveResult,
    ExhaustiveFamilyResult,
    FamilyCostFunction,
    FamilyOptimizationCandidate,
    OptimizationResult,
    SearchDiagnostics,
    VariantConstraint,
)


@dataclass(frozen=True, slots=True, eq=False)
class IntervalGrouping(ImmutableArrayRecord):
    """Assignment and shared scalar interval bounds.

    Equal assignment labels identify intervals with a nonempty common intersection. The bounds store
    that intersection in canonical group order.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label for each interval variant.
    bounds : FloatArray
        Shared lower and upper group bounds, shape ``(2, n_groups)``.
    """

    assignment: AssignmentScheme
    bounds: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class BoxCommonality(ImmutableArrayRecord):
    """Feasible sharing patterns and their multidimensional intersections.

    Each retained pattern selects variants whose component boxes have a nonempty coordinate-wise
    intersection. The bound rows correspond to the same retained pattern rows.

    Attributes
    ----------
    patterns : BoolArray
        Feasible sharing rows, shape (n_patterns, n_variants).
    lower_bounds : FloatArray
        Intersection lower bounds, shape (n_patterns, n_component_variables).
    upper_bounds : FloatArray
        Intersection upper bounds with the same shape as lower_bounds.
    """

    patterns: BoolArray
    lower_bounds: FloatArray
    upper_bounds: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class BoxGrouping(ImmutableArrayRecord):
    """Assignment and shared box bounds for one component.

    Each assignment group shares one component design inside the stored box intersection. Group
    relabeling also reorders the bounds.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label for each box variant.
    bounds : FloatArray
        Shared bounds with shape ``(2, n_component_variables, n_groups)``.
    """

    assignment: AssignmentScheme
    bounds: FloatArray


def interval_commonality(
    intervals: FloatArray,
    patterns: BoolArray | None = None,
    *,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> tuple[BoolArray, FloatArray]:
    """Evaluate nonempty sharing patterns against interval intersections.

    For each pattern, take the largest selected lower bound and smallest selected upper bound. If
    lower exceeds upper, the intersection is empty and containing patterns are also infeasible.

    Parameters
    ----------
    intervals : FloatArray
        Finite ordered interval bounds with shape (2, n_variants).
        Row 0 contains lower bounds; row 1 contains upper bounds.
    patterns : BoolArray | None
        Boolean sharing rows with one column per variant; ``None`` enumerates all.
    maximum_patterns : int | None, default=100000
        Maximum pattern count for the complete result; ``None`` explicitly disables the guard.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Pattern-feasibility mask and intersection bounds. Intersections have
        shape ``(n_patterns, 2)`` and use ``NaN`` rows for infeasible patterns.

    Raises
    ------
    ValueError
        Interval bounds, pattern rows, or maximum_patterns are invalid.
    OverflowError
        The pattern count exceeds maximum_patterns.
    """
    values = as_float_array(intervals, name="intervals")
    if (
        values.ndim != 2
        or values.shape[0] != 2
        or not np.all(np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("intervals must have shape (2, n_variants) and ordered bounds")
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    if patterns is not None:
        _enforce_work_limit(len(patterns), maximum_patterns, "interval commonality")
    query = (
        all_commonality_patterns(values.shape[1], maximum_patterns=maximum_patterns)
        if patterns is None
        else _pattern_matrix(patterns)
    )
    _enforce_work_limit(query.shape[0], maximum_patterns, "interval commonality")
    if query.ndim != 2 or query.shape[1] != values.shape[1] or np.any(np.sum(query, axis=1) == 0):
        raise ValueError("patterns must be nonempty binary rows matching the variants")
    intersections = np.full((query.shape[0], 2), np.nan)
    valid = np.zeros(query.shape[0], dtype=np.bool_)
    order = np.argsort(np.sum(query, axis=1), kind="stable")
    failed: list[BoolArray] = []
    for row in order:
        pattern = query[row]
        if any(np.all(previous <= pattern) for previous in failed):
            continue
        lower = float(np.max(values[0, pattern]))
        upper = float(np.min(values[1, pattern]))
        if lower <= upper:
            valid[row] = True
            intersections[row] = (lower, upper)
        else:
            failed.append(pattern.copy())
    return valid, intersections


def group_intervals(intervals: FloatArray) -> IntervalGrouping:
    """Greedily find the minimum stabbing-point grouping for intervals.

    Select the largest remaining lower endpoint and group all remaining intervals that contain it.
    Repeat on the remaining intervals. Each group has a shared stabbing point: a scalar contained
    in every interval assigned to that group.

    Any solution must hit the interval with the largest lower endpoint at or to the right of that
    endpoint. Move its hitting point left to the endpoint. Every remaining interval hit by the old
    point still contains the endpoint: its lower bound is no larger, and its upper bound reaches
    the old point. Remove all intervals hit there, then apply the same argument to the remainder.
    This exchange argument proves the minimum group count for one-dimensional intervals.

    Parameters
    ----------
    intervals : FloatArray
        Finite ordered interval bounds with shape (2, n_variants).
        Row 0 contains lower bounds; row 1 contains upper bounds.

    Returns
    -------
    IntervalGrouping
        Canonical variant assignment and shared bounds for every group.

    Raises
    ------
    ValueError
        Interval bounds are not finite ordered rows with shape (2, n_variants).
    """
    values = as_float_array(intervals, name="intervals")
    if (
        values.ndim != 2
        or values.shape[0] != 2
        or not np.all(np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("intervals must have shape (2, n_variants) and ordered bounds")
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
    boxes: object,
    component_indices: tuple[tuple[int, ...], ...] | None = None,
) -> tuple[BoxGrouping, ...]:
    """Greedily group intersecting product boxes for each component.

    Start each group with all remaining variants. Process coordinates in the supplied component
    order. In each coordinate, choose the largest lower endpoint among currently selected boxes.
    Remove boxes whose upper endpoint is smaller than that endpoint. Group the retained boxes,
    remove them from the remaining variants, and repeat.
    The component coordinate order affects the grouping because earlier removals change later
    endpoint choices.

    Every retained box contains each chosen endpoint: its lower endpoint is no larger, and its
    upper endpoint survived the pruning check. Later removals preserve these earlier checks.
    The vector of chosen endpoints therefore lies in the group's shared intersection.
    This multidimensional greedy rule does not guarantee a minimum number of groups.

    Parameters
    ----------
    boxes : object
        Finite ordered bounds with shape (2, n_dimensions, n_variants).
        Axis 0 selects lower or upper bounds.
    component_indices : tuple[tuple[int, ...], ...] | None
        Coordinate-index tuples selecting each component and its sequential pruning order.
        Reordering coordinates within a component can change its sharing assignment.
        If omitted or empty, treat each coordinate as a separate component.

    Returns
    -------
    tuple[BoxGrouping, ...]
        One canonical grouping per component, in ``component_indices`` order.

    Raises
    ------
    ValueError
        Box bounds or component coordinate selections are invalid.

    Notes
    -----
    Consider ``A = [0, 3] x [0, 3]``, ``B = [2, 3] x [0, 1]``, and
    ``C = [0, 1] x [2, 3]``. Coordinate order ``(0, 1)`` groups A with B first.
    Coordinate order ``(1, 0)`` groups A with C first. Both choices have nonempty intersections.
    """

    values = as_float_array(boxes, name="boxes")
    if (
        values.ndim != 3
        or values.shape[0] != 2
        or not np.all(np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("boxes must have shape (2, n_dimensions, n_variants)")
    components = component_indices or tuple((index,) for index in range(values.shape[1]))
    _validate_components(components, values.shape[1])
    results: list[BoxGrouping] = []
    for component in components:
        component_boxes = np.take(values, component, axis=1)
        remaining = np.ones(values.shape[2], dtype=np.bool_)
        groups = np.full(values.shape[2], -1, dtype=np.int64)
        shared_bounds: list[FloatArray] = []
        while np.any(remaining):
            selected = remaining.copy()
            lower = np.empty(len(component), dtype=np.float64)
            for dimension in range(len(component)):
                lower[dimension] = np.max(component_boxes[0, dimension, selected])
                selected &= component_boxes[1, dimension] >= lower[dimension]
            upper = np.min(component_boxes[1][:, selected], axis=1)
            group = len(shared_bounds)
            groups[selected] = group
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
    *,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> tuple[BoxCommonality, ...]:
    """Find patterns whose boxes intersect for every variable of a component.

    Intersect the selected intervals in every component coordinate. A pattern is feasible only when
    every coordinate intersection is nonempty, because an axis-aligned box is their Cartesian
    product.

    Parameters
    ----------
    boxes : FloatArray
        Finite ordered bounds with shape (2, n_dimensions, n_variants).
        Axis 0 selects lower or upper bounds.
    component_indices : tuple[tuple[int, ...], ...] | None
        Coordinate-index tuples selecting each component.
        If omitted or empty, treat each coordinate as a separate component.
    patterns : BoolArray | None
        Boolean sharing rows with one column per variant; ``None`` enumerates all.
    maximum_patterns : int | None, default=100000
        Maximum pattern count for the complete result; ``None`` explicitly disables the guard.

    Returns
    -------
    tuple[BoxCommonality, ...]
        Feasible pattern rows and aligned intersection bounds for each component.

    Raises
    ------
    ValueError
        Box bounds, component indices, pattern rows, or maximum_patterns are invalid.
    OverflowError
        The pattern count exceeds maximum_patterns.
    """
    values = as_float_array(boxes, name="boxes")
    if (
        values.ndim != 3
        or values.shape[0] != 2
        or not np.all(np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("boxes must have shape (2, n_dimensions, n_variants)")
    components = component_indices or tuple((index,) for index in range(values.shape[1]))
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    if patterns is not None:
        _enforce_work_limit(len(patterns), maximum_patterns, "box commonality")
    query = (
        all_commonality_patterns(values.shape[2], maximum_patterns=maximum_patterns)
        if patterns is None
        else _pattern_matrix(patterns)
    )
    _enforce_work_limit(query.shape[0], maximum_patterns, "box commonality")
    output: list[BoxCommonality] = []
    for component in components:
        if not component or any(index < 0 or index >= values.shape[1] for index in component):
            raise ValueError("component indices must be nonempty and in range")
        lowers = np.full((query.shape[0], len(component)), np.nan)
        uppers = np.full_like(lowers, np.nan)
        valid = np.ones(query.shape[0], dtype=np.bool_)
        for local, dimension in enumerate(component):
            interval_valid, intersections = interval_commonality(
                values[:, dimension, :],
                query,
                maximum_patterns=maximum_patterns,
            )
            valid &= interval_valid
            lowers[:, local] = intersections[:, 0]
            uppers[:, local] = intersections[:, 1]
        output.append(BoxCommonality(query[valid].copy(), lowers[valid], uppers[valid]))
    return tuple(output)


def optimize_box_product_family_exhaustive(
    cost_function: FamilyCostFunction,
    boxes: object,
    *,
    optimizer: BoundedOptimizer | Callable[..., OptimizationResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    component_indices: tuple[tuple[int, ...], ...] | None = None,
    assignment_schemes_by_component: Sequence[Sequence[AssignmentScheme]] | None = None,
    assignment_bounds_by_component: Sequence[Sequence[tuple[object, object]]] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    evaluation_budget: int | None = None,
    result_budget: int | None = None,
    cancellation_function: Callable[[], bool] | None = None,
) -> BoxExhaustiveResult:
    """Process requested discrete assignment schemes independently for each box component.

    Intersect member boxes for each assignment group, concatenate the group design blocks, and
    optimize the family cost. Empty intersections reject assignments before continuous optimization.
    User arrays represent inequalities; two-item tuples contain inequality and equality arrays.
    Final inequality residuals and absolute equality residuals each have a 1e-8 allowance.
    Normalize those allowances once, then qualify the proposal against zero adjusted residuals.

    ``boxes`` has shape ``(2, n_dimensions, n_product_variants)``.
    Each component selects dimensions. Each assignment membership contributes one flattened
    common-intersection design block.

    Exhaustive means traversal of the requested discrete assignments. Exact box intersections reject
    empty groups, but the continuous solve can still miss a better design. The default solver uses
    local Sequential Least Squares Programming (SLSQP), which does not certify a global minimum.
    Complete traversal therefore does not certify global continuous optimality.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        Function that receives a continuous design and its assignment scheme, then returns the
        scalar family cost.
    boxes : object
        Finite ordered bounds with shape (2, n_dimensions, n_variants).
        Axis 0 selects lower or upper bounds.
    optimizer : BoundedOptimizer | Callable[..., OptimizationResult]
        Bounded continuous optimization strategy.
    optimizer_options : Mapping[str, object] | None
        Keyword options forwarded to the bounded continuous optimizer.
    component_indices : tuple[tuple[int, ...], ...] | None
        Coordinate-index tuples selecting each component.
        If omitted or empty, treat each coordinate as a separate component.
    assignment_schemes_by_component : Sequence[Sequence[AssignmentScheme]] | None
        Assignment schemes for each component, in ``component_indices`` order. ``None`` generates
        the schemes.
    assignment_bounds_by_component : Sequence[Sequence[tuple[object, object]]] | None
        Lower and upper bound pairs for each component assignment scheme, in the same order.
    constraint_function : VariantConstraint | None
        Optional constraint function. Values at or below zero are feasible.
        Negative infinity is inactive. Positive infinity rejects the design.
        Solver-only finite placeholders do not change final raw qualification.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    maximum_schemes : int | None, default=100000
        Maximum component-assignment optimization count; ``None`` explicitly
        disables the guard.
    evaluation_budget, result_budget : int | None
        Hard total assignment work and retained-result caps across components.
        Either cap enables partial execution that generates assignments only as needed with truthful
        completion fields.
    cancellation_function : callable | None
        Checked between assignments. Partial output does not provide durable resume.

    Returns
    -------
    BoxExhaustiveResult
        Per-component candidates and diagnostics. Completion describes discrete traversal only.
        ``best_by_component`` selects each component's lowest-cost eligible finite candidate.
        It raises ValueError if a component has none.

    Raises
    ------
    ValueError
        Bounds, prepared inputs, assignments, or work limits violate their documented rules.
    OverflowError
        Complete assignment enumeration exceeds maximum_schemes.
    """

    values = as_float_array(boxes, name="boxes")
    if (
        values.ndim != 3
        or values.shape[0] != 2
        or not np.all(np.isfinite(values))
        or np.any(values[0] > values[1])
    ):
        raise ValueError("boxes must contain finite ordered (2, dimension, variant) bounds")
    if values.shape[2] == 0:
        raise ValueError("at least one product variant is required")
    components = component_indices or tuple((index,) for index in range(values.shape[1]))
    _validate_components(components, values.shape[1])
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    evaluation_budget = _validate_work_limit(evaluation_budget, "evaluation_budget")
    result_budget = _validate_work_limit(result_budget, "result_budget")
    partial_mode = (
        evaluation_budget is not None
        or result_budget is not None
        or cancellation_function is not None
    )
    schemes_by_component: tuple[Iterable[AssignmentScheme], ...]
    if partial_mode and assignment_schemes_by_component is None:
        schemes_by_component = tuple(
            iter_assignment_schemes(values.shape[2], maximum_schemes=None) for _ in components
        )
    elif assignment_schemes_by_component is None:
        if components:
            per_component_limit = (
                None if maximum_schemes is None else maximum_schemes // len(components)
            )
            if per_component_limit == 0:
                raise OverflowError(
                    f"box-family exhaustive optimization exceeds the {maximum_schemes}-item limit"
                )
            shared_schemes = all_assignment_schemes(
                values.shape[2],
                maximum_schemes=per_component_limit,
            )
        else:
            shared_schemes = ()
        schemes_by_component = tuple(shared_schemes for _ in components)
    else:
        if not partial_mode:
            _enforce_work_limit(
                sum(len(schemes) for schemes in assignment_schemes_by_component),
                maximum_schemes,
                "box-family exhaustive optimization",
            )
        schemes_by_component = tuple(tuple(schemes) for schemes in assignment_schemes_by_component)
        if len(schemes_by_component) != len(components):
            raise ValueError("assignment scheme lists must match the number of components")
    if assignment_bounds_by_component is not None and assignment_schemes_by_component is None:
        raise ValueError("assignment bounds require explicit assignment schemes")
    if assignment_bounds_by_component is None:
        prepared_bounds: tuple[tuple[tuple[object, object], ...], ...] | None = None
    else:
        prepared_bounds = tuple(
            tuple(component_bounds) for component_bounds in assignment_bounds_by_component
        )
        if len(prepared_bounds) != len(components):
            raise ValueError("assignment bound lists must match the number of components")
        if any(
            len(bounds) != len(schemes)
            for bounds, schemes in zip(
                prepared_bounds, assignment_schemes_by_component or (), strict=True
            )
        ):
            raise ValueError("assignment bounds must contain one pair per assignment scheme")

    component_results: list[ExhaustiveFamilyResult] = []
    evaluated_total = 0
    stop_reason = None
    for component, schemes in zip(components, schemes_by_component, strict=True):
        diagnostics = SearchDiagnostics()
        candidates: list[FamilyOptimizationCandidate] = []
        for assignment_index, assignment in enumerate(schemes):
            if stop_reason is not None:
                break
            if cancellation_function is not None and cancellation_function():
                stop_reason = "cancelled"
                break
            limits = (evaluation_budget, result_budget, maximum_schemes if partial_mode else None)
            if any(limit is not None and evaluated_total >= limit for limit in limits):
                stop_reason = "budget-exhausted"
                break
            evaluated_total += 1
            if len(assignment.groups) != values.shape[2]:
                raise ValueError("assignment width must match the number of product variants")
            diagnostics.assignment_evaluations += 1
            if prepared_bounds is None:
                bounds = _box_assignment_bounds(values, component, assignment)
            else:
                raw_lower, raw_upper = prepared_bounds[len(component_results)][assignment_index]
                lower = np.asarray(raw_lower, dtype=np.float64)
                upper = np.asarray(raw_upper, dtype=np.float64)
                expected = len(component) * assignment.number_of_groups
                if (
                    lower.ndim != 1
                    or upper.shape != lower.shape
                    or lower.size != expected
                    or np.any(~np.isfinite(lower))
                    or np.any(~np.isfinite(upper))
                    or np.any(lower > upper)
                ):
                    raise ValueError(
                        "prepared assignment bounds must be finite ordered vectors "
                        "matching the assignment design width"
                    )
                actual_bounds = _box_assignment_bounds(values, component, assignment)
                if (
                    actual_bounds is None
                    or np.any(lower < actual_bounds[0])
                    or np.any(upper > actual_bounds[1])
                ):
                    raise ValueError(
                        "prepared assignment bounds must restrict the variant box intersections"
                    )
                bounds = lower, upper
            if bounds is None:
                optimization = OptimizationResult(None, np.inf)
            else:
                lower, upper = bounds
                initial = np.asarray((lower + upper) / 2.0, dtype=np.float64)

                def objective(
                    design: FloatArray,
                    current_assignment: AssignmentScheme = assignment,
                ) -> float:
                    """Return family cost for this fixed assignment scheme.

                    Parameters
                    ----------
                    design : FloatArray
                        One candidate design vector.
                    current_assignment : AssignmentScheme
                        Fixed restricted-growth assignment for this subproblem.

                    Returns
                    -------
                    float
                        Scalar family cost for ``design`` and the fixed assignment.
                    """
                    return float(cost_function(design, current_assignment))

                constraint = _box_constraint(
                    assignment,
                    len(component),
                    constraint_function,
                    constraint_options,
                )
                optimization = _run_bounded_optimizer(
                    optimizer,
                    objective,
                    initial,
                    lower,
                    upper,
                    constraint,
                    optimizer_options,
                )
                optimization = _validate_optimizer_candidate(
                    optimization,
                    lower,
                    upper,
                    constraint,
                    constraint_tolerance=0.0,
                )
                if optimization.design is not None:
                    value = objective(optimization.design)
                    optimization = OptimizationResult(
                        optimization.design if np.isfinite(value) else None,
                        value if np.isfinite(value) else np.inf,
                        optimization.output,
                    )
                if constraint is None or np.all(constraint(initial) <= 0):
                    initial_cost = objective(initial)
                    if np.isfinite(initial_cost) and (
                        optimization.design is None or initial_cost < optimization.cost
                    ):
                        optimization = OptimizationResult(
                            initial, initial_cost, optimization.output
                        )
            candidates.append(FamilyOptimizationCandidate(assignment, optimization))
        component_results.append(
            ExhaustiveFamilyResult(
                tuple(candidates), diagnostics.snapshot(), stop_reason is None, stop_reason
            )
        )
    return BoxExhaustiveResult(tuple(component_results))


def _box_assignment_bounds(
    boxes: FloatArray,
    component: tuple[int, ...],
    assignment: AssignmentScheme,
) -> tuple[FloatArray, FloatArray] | None:
    """Return concatenated intersection bounds for one component assignment.

    For each group, take the largest lower bound and smallest upper bound in every selected
    coordinate. If any interval is empty, return None. Otherwise concatenate group bounds in
    assignment-label order.
    """
    lower_parts: list[FloatArray] = []
    upper_parts: list[FloatArray] = []
    dimensions = np.asarray(component, dtype=np.int64)
    for members in assignment.memberships:
        variants = np.asarray(members, dtype=np.int64)
        lower = np.max(boxes[0, dimensions][:, variants], axis=1)
        upper = np.min(boxes[1, dimensions][:, variants], axis=1)
        if np.any(lower > upper):
            return None
        lower_parts.append(np.asarray(lower, dtype=np.float64))
        upper_parts.append(np.asarray(upper, dtype=np.float64))
    return np.concatenate(lower_parts), np.concatenate(upper_parts)


def _box_constraint(
    assignment: AssignmentScheme,
    dimension: int,
    constraint_function: VariantConstraint | None,
    constraint_options: Mapping[str, object] | None,
) -> Callable[[FloatArray], FloatArray] | None:
    """Build a constraint configured function for the assignment's design blocks.

    If no user constraint is supplied, return None. Otherwise split each design into one block per
    group and concatenate normalized user residuals. Apply the 1e-8 inequality
    and equality allowances here. Final qualification compares these residuals
    with zero. Each group receives the same constraint options.
    """
    if constraint_function is None:
        return None
    constraint_kwargs = dict(constraint_options or {})

    def evaluate(design: FloatArray) -> FloatArray:
        """Evaluate user constraints for each assignment-group design block.

        Parameters
        ----------
        design : FloatArray
            One candidate design vector.

        Returns
        -------
        FloatArray
            Concatenated user-constraint values for every assignment group.
        """
        values = np.asarray(design, dtype=np.float64).reshape(-1)
        expected = dimension * assignment.number_of_groups
        if values.size != expected:
            raise ValueError("design width does not match assignment component variants")
        parts = [
            _constraint_values(
                constraint_function(
                    values[group * dimension : (group + 1) * dimension],
                    **constraint_kwargs,
                ),
                inequality_tolerance=1e-8,
            )
            for group in range(assignment.number_of_groups)
        ]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

    return evaluate


def _validate_components(components: tuple[tuple[int, ...], ...], dimension: int) -> None:
    """Require nonempty coordinate selections with unique in-range indices.

    Validate each component independently. A component may share coordinates with another component,
    but it cannot repeat a coordinate within its own selection.
    """
    for component in components:
        if (
            not component
            or len(set(component)) != len(component)
            or any(index < 0 or index >= dimension for index in component)
        ):
            raise ValueError("component indices must be unique, nonempty, and in range")
