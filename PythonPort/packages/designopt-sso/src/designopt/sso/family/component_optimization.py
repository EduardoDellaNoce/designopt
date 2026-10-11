"""Optimize component-family designs and discrete assignments.

Exhaustive search evaluates allowed assignments. The metaheuristic searches their reduced integer
representation.
Continuous subproblems find shared component designs. Verified cached results prevent repeated
subproblem work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray
from designopt.sso.family.assignment_enumeration import (
    DEFAULT_MAXIMUM_SCHEMES,
    _enforce_work_limit,
    _validate_work_limit,
    all_assignment_schemes,
    canonicalize_assignment,
    iter_assignment_schemes,
)
from designopt.sso.family.assignment_genetic import (
    AssignmentGeneticOptions,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
    genetic_assignment_metaheuristic,
)
from designopt.sso.family.assignment_models import AssignmentScheme
from designopt.sso.family.component_feasibility import (
    CommonDesignFinder,
    CommonDesignOptions,
    _run_bounded_optimizer,
    component_cumulative_score,
)
from designopt.sso.family.component_regions import (
    CandidateRegion,
    _candidate_vector,
    _constraint_values,
    _region_bounds,
    _region_classification,
    _validate_regions,
)
from designopt.sso.family.component_search import (
    _common_problem_key,
    _configured_subproblem_finder,
    _evaluate_common_pattern,
    _resolve_search_cache,
    _result_bounds,
)
from designopt.sso.family.search_adapters import (
    BoundedOptimizer,
    _validate_optimizer_candidate,
    scipy_bounded_optimizer,
)
from designopt.sso.family.search_state import (
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyCostFunction,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    OptimizationResult,
    SearchCache,
    VariantConstraint,
    _configuration_key,
)


def component_product_family_constraints(
    designs: object,
    regions: Sequence[CandidateRegion],
    assignment: AssignmentScheme,
    *,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    use_variant_score: bool = True,
) -> FloatArray:
    """Build component-region scores and normalized user constraint residuals.

    Split each design row into one block per assignment group. Append the group's cumulative region
    score and optional user residuals. Keep positive engineering scores in the
    returned matrix. Rejected membership with a nonpositive score produces
    positive infinity. Final family qualification also checks membership independently.
    A shared block must satisfy the constraints for its selected variants.

    Parameters
    ----------
    designs : object
        Design values with one candidate design per row.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    assignment : AssignmentScheme
        Restricted-growth assignment selecting a region group for each variant.
    constraint_function : VariantConstraint | None
        Return an inequality array or a two-item inequality/equality tuple for one group block.
        This public matrix keeps inequalities strict and normalizes equalities with tolerance 1e-8.
        Final family optimization applies its separate documented inequality allowance.
        Negative infinity is inactive. Positive infinity rejects the design.
        Solver-only finite placeholders do not change final raw qualification.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    use_variant_score : bool
        Whether to transform region deficits before aggregating their ranking scores.
        This setting does not change native region membership.

    Returns
    -------
    FloatArray
        Matrix with one row per design and one region-score column per group,
        followed by each group's user residual columns, when supplied.
        Adjusted residuals at or below zero are satisfied.
        Raw positive infinity rejects a design. Negative infinity is inactive.
        Rejected region membership cannot be overridden by a negative ranking score.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Designs, assignments, region data, or user residual shapes are invalid.
    """

    values = np.asarray(designs, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or np.any(~np.isfinite(values)):
        raise ValueError("designs must be a finite sample-major matrix")
    if len(assignment.groups) != len(regions):
        raise ValueError("assignment width must match the number of regions")
    if assignment.number_of_groups == 0 or values.shape[1] % assignment.number_of_groups:
        raise ValueError("design width must divide evenly into assignment groups")
    width = values.shape[1] // assignment.number_of_groups
    constraint_kwargs = dict(constraint_options or {})
    score_parts: list[FloatArray] = []
    constraint_parts: list[FloatArray] = []
    for group, members in enumerate(assignment.memberships):
        block = values[:, group * width : (group + 1) * width]
        score_parts.append(
            component_cumulative_score(
                block,
                [regions[index] for index in members],
                use_variant_score=use_variant_score,
            )[:, None]
        )
        if constraint_function is not None:
            extra_rows = [
                _constraint_values(constraint_function(row, **constraint_kwargs)) for row in block
            ]
            if extra_rows:
                size = extra_rows[0].size
                if any(row.size != size for row in extra_rows):
                    raise ValueError("constraint_function returned inconsistent row sizes")
                constraint_parts.append(np.vstack(extra_rows))
    return np.column_stack((*score_parts, *constraint_parts))


def optimize_component_product_family_exhaustive(
    cost_function: FamilyCostFunction,
    regions: Sequence[CandidateRegion],
    *,
    optimizer: BoundedOptimizer | Callable[..., OptimizationResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    assignment_bounds: Sequence[tuple[object, object]] | None = None,
    initial_designs: Sequence[object] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    use_variant_score: bool | None = None,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    commonality_optimizer: Callable[..., OptimizationResult] | None = None,
    commonality_optimizer_options: Mapping[str, object] | None = None,
    cache: SearchCache | None = None,
    subproblem_optimization_cache: MutableMapping[tuple[int, ...], OptimizationResult]
    | None = None,
    partial_commonality_pattern_cache: MutableMapping[tuple[int, ...], CommonDesignResult]
    | None = None,
    rng: np.random.Generator | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    evaluation_budget: int | None = None,
    result_budget: int | None = None,
    cancellation_function: Callable[[], bool] | None = None,
) -> ExhaustiveFamilyResult:
    """Process the requested discrete component-family assignment schemes.

    Evaluate assignments in order and solve their continuous design subproblems. By default,
    common-design witnesses initialize group blocks. Supplied assignment bounds replace that witness
    preparation. Independent validation checks returned candidates before caching or comparison.
    Every group must pass native region membership, independently of its ranking score.
    User arrays represent inequalities; two-item tuples contain inequality and equality arrays.
    Final qualification permits inequality residuals through 1e-8 and absolute equality residuals
    through 1e-8. Each allowance is applied once. Common-design inequalities remain strict.

    Exhaustive means traversal of the requested discrete assignments. A bounded common-design search
    can miss a feasible group and prevent its continuous solve. The default continuous solver uses
    local Sequential Least Squares Programming (SLSQP). Its result need not be a global minimum.
    Complete traversal therefore gives neither global optimality nor proof that all rejected groups
    are infeasible. Search quality depends on the common-design budget and the supplied solvers.

    The continuous cost solver and commonality-search solver have independent configured functions
    and option mappings. The two cache mappings can also be reused independently across searches.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        Called as ``cost_function(design, assignment)`` and returns a scalar family cost.
        ``design`` is a one-dimensional vector with
        ``n_region_variables * assignment.number_of_groups`` entries.
        Concatenate one region-variable block per canonical group, in group-label order.
        Each block follows the region-variable order. See the layout example below.
    regions : Sequence[CandidateRegion]
        One candidate region per product variant, in variant order.
        All regions use the same region-variable order and width.
    optimizer : BoundedOptimizer | Callable[..., OptimizationResult]
        Bounded continuous optimization strategy.
    optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to the continuous family optimizer.
    assignment_schemes : Sequence[AssignmentScheme] | None
        Schemes to optimize in caller order; ``None`` enumerates every scheme.
    assignment_bounds : Sequence[tuple[object, object]] | None
        Optional lower/upper vector pairs, one pair per explicit ``assignment_schemes`` entry.
        Each vector uses the cost-function block order and requires
        ``n_region_variables * assignment.number_of_groups`` entries for that scheme.
        Supplying bounds skips common-design witness preparation.
        Without ``initial_designs``, use each bound pair's midpoint as the initial design.
        Final region membership and constraints still qualify the optimizer result.
    initial_designs : Sequence[object] | None
        Optional starting vectors, one per explicit ``assignment_schemes`` entry, in scheme order.
        Each vector uses the cost-function block order and requires
        ``n_region_variables * assignment.number_of_groups`` entries for that scheme.
        Each starting vector must lie within its assignment bounds.
        Without supplied bounds, common-design witnesses still establish those bounds.
    constraint_function : VariantConstraint | None
        Optional constraint function. Values at or below zero are feasible.
        Negative infinity is inactive. Positive infinity rejects the design.
        Solver-only finite placeholders do not change final raw qualification.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    use_variant_score : bool | None
        Whether to use the standard variant-score transform; ``None`` selects the default.
    common_design_finder : CommonDesignFinder | None
        Optional function or object that can be called that finds a design shared by selected
        regions.
    common_design_options : CommonDesignOptions | None
        Built-in Python common-design search settings used to validate assignments.
    commonality_optimizer : Callable[..., OptimizationResult] | None
        Optional continuous optimizer used only for common-design searches.
    commonality_optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to ``commonality_optimizer``.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    subproblem_optimization_cache : MutableMapping[tuple[int, ...], OptimizationResult] | None
        Changeable cache of verified continuous optimization results, keyed by the subproblem
        assignment.
    partial_commonality_pattern_cache : MutableMapping[tuple[int, ...], CommonDesignResult] | None
        Reusable common-design results keyed by sorted region-index tuples.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.
    maximum_schemes : int | None, default=100000
        Maximum assignment subproblems optimized; ``None`` explicitly
        disables the guard.
    evaluation_budget, result_budget : int | None
        Cooperative assignment-work and retained-result caps. Setting either
        enables streaming partial completion, reported in ``complete``.
    cancellation_function : callable | None
        Checked between assignments. Partial results are not durable resume state.

    Returns
    -------
    ExhaustiveFamilyResult
        Retained candidates and diagnostics. ``complete`` describes discrete traversal only.
        ``best`` selects the lowest-cost eligible finite candidate.
        If none exists, it raises ValueError.

    Raises
    ------
    TypeError
        A region lacks the required capability.
    ValueError
        Region, cache, search, assignment, or prepared-input contracts are invalid.
    OverflowError
        Complete assignment enumeration exceeds maximum_schemes.

    Notes
    -----
    For assignment ``(0, 1, 0)`` with two region variables ``(x, y)``, use
    ``design = [x_group_0, y_group_0, x_group_1, y_group_1]``.
    Variants 0 and 2 share the first block. Variant 1 uses the second block.
    Prepared bounds and initial designs use this same four-entry layout.
    Explicit schemes preserve the alignment between each scheme and its prepared arrays.
    """

    if not regions:
        raise ValueError("at least one component candidate region is required")
    _validate_regions(regions)
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    evaluation_budget = _validate_work_limit(evaluation_budget, "evaluation_budget")
    result_budget = _validate_work_limit(result_budget, "result_budget")
    partial_mode = (
        evaluation_budget is not None
        or result_budget is not None
        or cancellation_function is not None
    )
    if assignment_schemes is not None and not partial_mode:
        _enforce_work_limit(
            len(assignment_schemes),
            maximum_schemes,
            "component-family exhaustive optimization",
        )
    schemes = (
        tuple(assignment_schemes)
        if assignment_schemes is not None
        else (
            iter_assignment_schemes(len(regions), maximum_schemes=None)
            if partial_mode
            else all_assignment_schemes(len(regions), maximum_schemes=maximum_schemes)
        )
    )
    if assignment_bounds is not None and assignment_schemes is None:
        raise ValueError("assignment_bounds requires explicit assignment_schemes")
    if initial_designs is not None and assignment_schemes is None:
        raise ValueError("initial_designs requires explicit assignment_schemes")
    if assignment_bounds is not None and len(assignment_bounds) != len(assignment_schemes or ()):
        raise ValueError("assignment_bounds must contain one pair per assignment scheme")
    if initial_designs is not None and len(initial_designs) != len(assignment_schemes or ()):
        raise ValueError("initial_designs must contain one design per assignment scheme")
    generator = np.random.default_rng() if rng is None else rng
    working_cache = _resolve_search_cache(
        cache,
        subproblem_optimization_cache,
        partial_commonality_pattern_cache,
    )
    active_constraint = (
        constraint_function
        if constraint_function is not None
        else (
            common_design_options.constraint_function if common_design_options is not None else None
        )
    )
    active_constraint_options = (
        constraint_options
        if constraint_options is not None
        else (
            common_design_options.constraint_options if common_design_options is not None else None
        )
    )
    active_variant_score = (
        use_variant_score
        if use_variant_score is not None
        else (
            common_design_options.use_variant_score if common_design_options is not None else True
        )
    )
    configured_finder = _configured_subproblem_finder(
        common_design_finder,
        common_design_options,
        commonality_optimizer,
        commonality_optimizer_options,
        active_constraint,
        active_constraint_options,
        active_variant_score,
        generator,
    )
    candidates: list[FamilyOptimizationCandidate] = []
    stop_reason = None
    for index, assignment in enumerate(schemes):
        if cancellation_function is not None and cancellation_function():
            stop_reason = "cancelled"
            break
        limits = (evaluation_budget, result_budget, maximum_schemes if partial_mode else None)
        if any(limit is not None and len(candidates) >= limit for limit in limits):
            stop_reason = "budget-exhausted"
            break
        candidates.append(
            FamilyOptimizationCandidate(
                assignment,
                _optimize_component_assignment(
                    cost_function,
                    regions,
                    assignment,
                    optimizer,
                    optimizer_options,
                    active_constraint,
                    active_constraint_options,
                    active_variant_score,
                    configured_finder,
                    working_cache,
                    generator,
                    precomputed_bounds=(
                        None if assignment_bounds is None else assignment_bounds[index]
                    ),
                    precomputed_initial=(
                        None if initial_designs is None else initial_designs[index]
                    ),
                ),
            )
        )
    return ExhaustiveFamilyResult(
        tuple(candidates), working_cache.diagnostics.snapshot(), stop_reason is None, stop_reason
    )


def optimize_component_product_family_metaheuristic(
    cost_function: FamilyCostFunction,
    regions: Sequence[CandidateRegion],
    *,
    metaheuristic: AssignmentMetaheuristic
    | Callable[..., AssignmentMetaheuristicResult]
    | None = None,
    metaheuristic_options: AssignmentGeneticOptions | Mapping[str, object] | None = None,
    optimizer: BoundedOptimizer | Callable[..., OptimizationResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    use_variant_score: bool | None = None,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    commonality_optimizer: Callable[..., OptimizationResult] | None = None,
    commonality_optimizer_options: Mapping[str, object] | None = None,
    cache: SearchCache | None = None,
    subproblem_optimization_cache: MutableMapping[tuple[int, ...], OptimizationResult]
    | None = None,
    partial_commonality_pattern_cache: MutableMapping[tuple[int, ...], CommonDesignResult]
    | None = None,
    rng: np.random.Generator | None = None,
) -> MetaheuristicFamilyResult:
    """Run an integer metaheuristic over cached component subproblems.

    Search integer group labels while solving the corresponding continuous shared-design
    subproblems. Canonical labels make equivalent groupings reuse the same cache entry, which
    reduces repeated optimization.
    Native membership independently qualifies every final group block. User constraint arrays are
    inequalities; two-item tuples contain inequality and equality arrays. Final inequality residuals
    and absolute equality residuals each have a 1e-8 allowance, applied once.

    With no outer solver supplied, an elitist integer genetic algorithm (GA) is used with the
    defaults of ten candidates and one hundred generations.
    Caller-supplied three-argument metaheuristics remain fully supported; a mapping
    in ``metaheuristic_options`` is expanded as keyword arguments for them.
    A metaheuristic searches assignments through repeated candidate variation and selection.
    It can find useful assignments within finite work, but it does not certify the globally best
    assignment.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        Called as ``cost_function(design, assignment)`` and returns a scalar family cost.
        ``design`` is a one-dimensional vector with
        ``n_region_variables * assignment.number_of_groups`` entries.
        Concatenate one region-variable block per canonical group, in group-label order.
        Each block follows the region-variable order. See the layout example below.
    regions : Sequence[CandidateRegion]
        One candidate region per product variant, in variant order.
        All regions use the same region-variable order and width.
    metaheuristic : AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None
        Called as ``metaheuristic(objective, lower_bounds, upper_bounds, **options)``.
        ``None`` selects the built-in integer genetic algorithm.
        For ``n_variants`` regions, integer bounds contain ``n_variants - 1`` entries.
        Lower bounds are all zero. Upper bounds are ``[1, 2, ..., n_variants - 1]``.
        These reduced group labels omit the first variant's label, fixed to zero.
        The objective accepts reduced labels or a full ``n_variants`` label vector.
        Return ``AssignmentMetaheuristicResult`` with either layout in ``assignment_values``.
        Reduced labels must satisfy the supplied bounds; zero is prepended before canonicalization.
        Full labels must be nonnegative integers; the reduced upper bounds do not apply to them.
        Both layouts are relabeled by first appearance, preserving group membership.
        For example, reduced ``[0, 2]`` becomes full ``[0, 0, 2]``, then canonical ``(0, 0, 1)``.
    metaheuristic_options : AssignmentGeneticOptions | Mapping[str, object] | None
        Built-in Python genetic options or keywords for a caller-supplied assignment solver.
    optimizer : BoundedOptimizer | Callable[..., OptimizationResult]
        Bounded continuous optimization strategy.
    optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to the continuous family optimizer.
    constraint_function : VariantConstraint | None
        Optional constraint function. Values at or below zero are feasible.
        Negative infinity is inactive. Positive infinity rejects the design.
        Solver-only finite placeholders do not change final raw qualification.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    use_variant_score : bool | None
        Whether to use the standard variant-score transform; ``None`` selects the default.
    common_design_finder : CommonDesignFinder | None
        Optional function or object that can be called that finds a design shared by selected
        regions.
    common_design_options : CommonDesignOptions | None
        Built-in Python common-design search settings used to validate assignments.
    commonality_optimizer : Callable[..., OptimizationResult] | None
        Optional continuous optimizer used only for common-design searches.
    commonality_optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to ``commonality_optimizer``.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    subproblem_optimization_cache : MutableMapping[tuple[int, ...], OptimizationResult] | None
        Changeable cache of verified continuous optimization results, keyed by the subproblem
        assignment.
    partial_commonality_pattern_cache : MutableMapping[tuple[int, ...], CommonDesignResult] | None
        Reusable common-design results keyed by sorted region-index tuples.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.

    Returns
    -------
    MetaheuristicFamilyResult
        Optimization result including the best design and retained diagnostics.

    Raises
    ------
    TypeError
        A region or injected solver has the wrong capability, result type, or options type.
    ValueError
        Region, cache, search, or assignment contracts are invalid.

    Notes
    -----
    For assignment ``(0, 1, 0)`` with two region variables ``(x, y)``, the cost receives
    ``[x_group_0, y_group_0, x_group_1, y_group_1]``.
    Variants 0 and 2 share the first block. Variant 1 uses the second block.
    Canonical labels start at zero and introduce new groups in first-appearance order.
    This removes label-name differences so equivalent groupings reuse one cached subproblem.
    """

    if not regions:
        raise ValueError("at least one component candidate region is required")
    _validate_regions(regions)
    generator = np.random.default_rng() if rng is None else rng
    working_cache = _resolve_search_cache(
        cache,
        subproblem_optimization_cache,
        partial_commonality_pattern_cache,
    )
    active_constraint = (
        constraint_function
        if constraint_function is not None
        else (
            common_design_options.constraint_function if common_design_options is not None else None
        )
    )
    active_constraint_options = (
        constraint_options
        if constraint_options is not None
        else (
            common_design_options.constraint_options if common_design_options is not None else None
        )
    )
    active_variant_score = (
        use_variant_score
        if use_variant_score is not None
        else (
            common_design_options.use_variant_score if common_design_options is not None else True
        )
    )
    configured_finder = _configured_subproblem_finder(
        common_design_finder,
        common_design_options,
        commonality_optimizer,
        commonality_optimizer_options,
        active_constraint,
        active_constraint_options,
        active_variant_score,
        generator,
    )
    lower = np.zeros(len(regions) - 1, dtype=np.int64)
    upper = np.arange(1, len(regions), dtype=np.int64)

    def objective(values: NDArray[np.int64]) -> float:
        """Return the scalar optimization objective for one candidate.

        Parameters
        ----------
        values : NDArray[np.int64]
            Candidate group labels in reduced or full product-variant order.
            Labels identify shared groups, not region indices.

        Returns
        -------
        float
            Finite scalar objective or penalized cost for the candidate.
        """
        assignment = _assignment_from_metaheuristic(values, len(regions), lower, upper)
        result = _optimize_component_assignment(
            cost_function,
            regions,
            assignment,
            optimizer,
            optimizer_options,
            active_constraint,
            active_constraint_options,
            active_variant_score,
            configured_finder,
            working_cache,
            generator,
        )
        return result.cost

    if metaheuristic is None:
        if metaheuristic_options is None:
            genetic_options = AssignmentGeneticOptions()
        elif isinstance(metaheuristic_options, AssignmentGeneticOptions):
            genetic_options = metaheuristic_options
        else:
            genetic_options = AssignmentGeneticOptions(**cast(Any, dict(metaheuristic_options)))
        outer_result = genetic_assignment_metaheuristic(
            objective,
            lower.copy(),
            upper.copy(),
            options=genetic_options,
            rng=generator,
        )
    else:
        if isinstance(metaheuristic_options, AssignmentGeneticOptions):
            raise TypeError(
                "typed AssignmentGeneticOptions apply only to the default metaheuristic"
            )
        configurable_metaheuristic = cast(Callable[..., object], metaheuristic)
        raw_outer_result = configurable_metaheuristic(
            objective,
            lower.copy(),
            upper.copy(),
            **dict(metaheuristic_options or {}),
        )
        if not isinstance(raw_outer_result, AssignmentMetaheuristicResult):
            raise TypeError("metaheuristic must return AssignmentMetaheuristicResult")
        outer_result = raw_outer_result
    assignment = _assignment_from_metaheuristic(
        outer_result.assignment_values,
        len(regions),
        lower,
        upper,
    )
    optimization = _optimize_component_assignment(
        cost_function,
        regions,
        assignment,
        optimizer,
        optimizer_options,
        active_constraint,
        active_constraint_options,
        active_variant_score,
        configured_finder,
        working_cache,
        generator,
    )
    return MetaheuristicFamilyResult(
        FamilyOptimizationCandidate(assignment, optimization),
        outer_result.output,
        working_cache,
        working_cache.diagnostics.snapshot(),
    )


def _optimize_component_assignment(
    cost_function: FamilyCostFunction,
    regions: Sequence[CandidateRegion],
    assignment: AssignmentScheme,
    optimizer: BoundedOptimizer | Callable[..., OptimizationResult],
    optimizer_options: Mapping[str, object] | None,
    constraint_function: VariantConstraint | None,
    constraint_options: Mapping[str, object] | None,
    use_variant_score: bool,
    common_design_finder: CommonDesignFinder | None,
    cache: SearchCache,
    rng: np.random.Generator,
    *,
    precomputed_bounds: tuple[object, object] | None = None,
    precomputed_initial: object | None = None,
) -> OptimizationResult:
    """Optimize one assignment's continuous shared-component design.

    Reuse a cached result for the same problem and prepared inputs. Without supplied bounds,
    obtain a feasible witness and bounds for each group. Otherwise skip witness preparation and use
    the supplied bounds. Run the bounded optimizer, independently validate its result, and retain a
    better feasible initial design when available.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        Called with the flattened continuous design and its assignment; returns a scalar cost.
        The vector contains one region-width block per canonical group, in group-label order.
    regions : Sequence[CandidateRegion]
        One region per product variant. All regions have the same variable order and width.
    assignment : AssignmentScheme
        Canonical group labels in product-variant order.
    optimizer : BoundedOptimizer | Callable[..., OptimizationResult]
        Continuous solver receiving objective, initial design, bounds, and constraints.
    optimizer_options : Mapping[str, object] | None
        Keyword options passed only to the continuous solver.
    constraint_function : VariantConstraint | None
        Optional user constraints evaluated independently on every group block.
    constraint_options : Mapping[str, object] | None
        Keyword options passed only to the user constraints.
    use_variant_score : bool
        Whether to transform region scores before aggregation. Native membership remains required.
    common_design_finder : CommonDesignFinder | None
        Shared-design search used to prepare witnesses and bounds when bounds are absent.
    cache : SearchCache
        Reusable verified results. This operation binds and updates the cache and its diagnostics.
    rng : np.random.Generator
        Generator forwarded to common-design preparation. Sampling advances its state.
    precomputed_bounds : tuple[object, object] | None
        Lower and upper vectors, each with
        ``n_region_variables * assignment.number_of_groups`` entries in group-block order.
        Supplied bounds replace witness preparation. Final membership checks remain active.
    precomputed_initial : object | None
        Starting vector with the same width and block order, inside the effective bounds.
        If omitted, concatenate witnesses or use supplied bounds' midpoint.

    Returns
    -------
    OptimizationResult
        Verified feasible candidate and raw cost, or unavailable design with infinite cost.
        Preserve the continuous solver's diagnostics.

    Raises
    ------
    TypeError
        A region or solver lacks the required capability or returns an invalid result type.
    ValueError
        Assignment, cache configuration, prepared vectors, bounds, or solver candidates are invalid.

    Notes
    -----
    Canonical group ``g`` owns entries ``g * n_region_variables`` through
    ``(g + 1) * n_region_variables - 1``. Sharing uses the same block for all group members.
    The cost and constraints therefore evaluate a design for each shared component, not each
    variant.
    """
    if len(assignment.groups) != len(regions):
        raise ValueError("assignment width must match the number of product variants")
    cache.bind_problem(
        (
            _common_problem_key(regions, common_design_finder),
            id(cost_function),
            id(optimizer),
            id(constraint_function),
            use_variant_score,
            _configuration_key(optimizer_options),
            _configuration_key(constraint_options),
        )
    )
    cache._problem_owners = (
        tuple(regions),
        cost_function,
        optimizer,
        constraint_function,
        common_design_finder,
    )
    prepared_configuration = (
        _configuration_key(precomputed_bounds),
        _configuration_key(precomputed_initial),
    )
    cache.bind_subproblem_configuration(assignment, prepared_configuration)
    cached = cache.get_subproblem(assignment)
    if cached is not None:
        return cached
    cache.diagnostics.assignment_evaluations += 1
    if precomputed_bounds is None:
        lower_parts: list[FloatArray] = []
        upper_parts: list[FloatArray] = []
        initial_parts: list[FloatArray] = []
        for members in assignment.memberships:
            common = _evaluate_common_pattern(
                regions,
                members,
                cache,
                common_design_finder,
                None,
                rng,
            )
            if not common.feasible or common.design is None:
                result = OptimizationResult(None, np.inf)
                if common.certified_infeasible:
                    cache.store_subproblem(assignment, result)
                return result
            lower, upper = _result_bounds(common, [regions[index] for index in members])
            lower_parts.append(lower)
            upper_parts.append(upper)
            initial_parts.append(common.design)
        lower_bounds = np.concatenate(lower_parts)
        upper_bounds = np.concatenate(upper_parts)
        initial_design = (
            np.concatenate(initial_parts)
            if precomputed_initial is None
            else _candidate_vector(precomputed_initial, lower_bounds.size, "initial design")
        )
    else:
        lower_bounds = _candidate_vector(
            precomputed_bounds[0],
            _region_bounds(regions[0])[0].size * assignment.number_of_groups,
            "assignment lower bounds",
        )
        upper_bounds = _candidate_vector(
            precomputed_bounds[1],
            lower_bounds.size,
            "assignment upper bounds",
        )
        if np.any(lower_bounds > upper_bounds):
            raise ValueError("assignment bounds must be ordered")
        initial_design = (
            (lower_bounds + upper_bounds) / 2.0
            if precomputed_initial is None
            else _candidate_vector(precomputed_initial, lower_bounds.size, "initial design")
        )
    if np.any(initial_design < lower_bounds) or np.any(initial_design > upper_bounds):
        raise ValueError("initial design must lie within the assignment bounds")

    def objective(design: FloatArray) -> float:
        """Return the scalar optimization objective for one candidate.

        Parameters
        ----------
        design : FloatArray
            One candidate design vector.

        Returns
        -------
        float
            Raw family cost. Positive infinity rejects the candidate. Solver-only placeholders
            do not replace this value during final qualification.
        """
        return float(cost_function(np.asarray(design, dtype=np.float64), assignment))

    constraint = _component_constraint(
        regions,
        assignment,
        constraint_function,
        constraint_options,
        use_variant_score,
    )
    result = _run_bounded_optimizer(
        optimizer,
        objective,
        initial_design,
        lower_bounds,
        upper_bounds,
        constraint,
        optimizer_options,
    )
    result = _validated_optimization_result(result, lower_bounds, upper_bounds, constraint)
    if result.design is not None:
        value = objective(result.design)
        result = OptimizationResult(
            result.design if np.isfinite(value) else None,
            value if np.isfinite(value) else np.inf,
            result.output,
        )
    if np.all(constraint(initial_design) <= 0):
        initial_cost = objective(initial_design)
        if np.isfinite(initial_cost) and (result.design is None or initial_cost < result.cost):
            result = OptimizationResult(initial_design, initial_cost, result.output)

    if result.design is not None:
        cache.store_subproblem(assignment, result)
    return result


def _component_constraint(
    regions: Sequence[CandidateRegion],
    assignment: AssignmentScheme,
    constraint_function: VariantConstraint | None,
    constraint_options: Mapping[str, object] | None,
    use_variant_score: bool,
) -> Callable[[FloatArray], FloatArray]:
    """Build a constraint configured function for each assignment-group design block.

    For every group, append its tolerated cumulative score, a hard membership
    channel, and normalized user residuals. Membership is feasible only when all
    selected regions accept the block. This channel does not depend on score scale.
    Score and inequality allowances are 1e-8. Equality allowance is also 1e-8.
    Compare these adjusted residuals with zero to apply each allowance once.
    """
    dimension = _region_bounds(regions[0])[0].size
    constraint_kwargs = dict(constraint_options or {})

    def evaluate(design: FloatArray) -> FloatArray:
        """Evaluate region scores and user constraints for each assignment-group design block.

        Parameters
        ----------
        design : FloatArray
            One candidate design vector.

        Returns
        -------
        FloatArray
            Region and user-constraint violations for every assignment group.
        """
        values = np.asarray(design, dtype=np.float64).reshape(-1)
        if values.size != dimension * assignment.number_of_groups:
            raise ValueError("design width does not match assignment component variants")
        violations: list[float] = []
        for group, members in enumerate(assignment.memberships):
            block = values[group * dimension : (group + 1) * dimension]
            selected_regions = [regions[member] for member in members]
            score = component_cumulative_score(
                block[None, :],
                selected_regions,
                use_variant_score=use_variant_score,
            )
            violations.append(float(score[0]) - 1e-8)
            inside = all(
                _region_classification(region, block[None, :])[0][0] for region in selected_regions
            )
            violations.append(-1.0 if inside else 1.0)
            if constraint_function is not None:
                extra = _constraint_values(
                    constraint_function(block, **constraint_kwargs), inequality_tolerance=1e-8
                )
                violations.extend(float(value) for value in extra)
        return np.asarray(violations, dtype=np.float64)

    return evaluate


def _validated_optimization_result(
    result: OptimizationResult,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray],
) -> OptimizationResult:
    """Return an independently checked optimization proposal.

    If the design is unavailable, preserve solver output and set its cost to infinity. Otherwise
    validate design width, bounds, finite cost, and constraint residuals before reuse.
    """
    if result.design is None:
        return OptimizationResult(None, np.inf, result.output)
    return _validate_optimizer_candidate(
        result, lower_bounds, upper_bounds, constraint, constraint_tolerance=0.0
    )


def _assignment_from_metaheuristic(
    values: object,
    n_variants: int,
    lower_bounds: NDArray[np.int64],
    upper_bounds: NDArray[np.int64],
) -> AssignmentScheme:
    """Convert bounded integer search values to a canonical assignment.

    Accept full variant labels or reduced labels with the first variant omitted. For reduced labels,
    enforce the supplied bounds and prepend zero. Relabel both layouts by first appearance.
    This preserves memberships and gives equivalent groupings the same cache key.

    Parameters
    ----------
    values : object
        Finite, real integer vector with ``n_variants`` or ``n_variants - 1`` entries.
        Entries are group labels, not region indices. Full labels must be nonnegative.
    n_variants : int
        Number of product variants, including the first variant omitted from reduced input.
    lower_bounds, upper_bounds : NDArray[np.int64]
        Reduced integer bounds. The family workflow supplies zero lower bounds and
        upper bounds ``[1, 2, ..., n_variants - 1]``.
        Full labels bypass these reduced-coordinate bounds.

    Returns
    -------
    AssignmentScheme
        Canonical labels in product-variant order. First appearances receive labels 0, 1, and so on.

    Raises
    ------
    ValueError
        Labels are not a finite real integer vector of an accepted width, violate reduced bounds,
        or contain negative full labels.
    """
    raw = np.asarray(values)
    if raw.ndim != 1 or np.iscomplexobj(raw) or not np.all(np.isfinite(raw)):
        raise ValueError("metaheuristic assignments must be a finite real vector")
    rounded = np.rint(raw)
    if not np.array_equal(raw, rounded):
        raise ValueError("metaheuristic assignments must contain integers")
    integer = np.asarray(rounded, dtype=np.int64)
    if integer.size == n_variants - 1:
        if np.any(integer < lower_bounds) or np.any(integer > upper_bounds):
            raise ValueError("metaheuristic assignment is outside its integer bounds")
        integer = np.concatenate((np.zeros(1, dtype=np.int64), integer))
    elif integer.size != n_variants:
        raise ValueError("metaheuristic assignment has the wrong number of entries")
    return canonicalize_assignment(integer)
