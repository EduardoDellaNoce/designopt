"""Optimize component-family assignments and their shared continuous designs.

A component family assigns each product variant to a group; each group shares one component
design. The family problem is nested:

- the outer, discrete problem chooses the assignment;
- the inner, continuous problem chooses one design block per group that lies in every member's
  region and satisfies the user constraints, at minimum family cost.

:func:`optimize_component_product_family_exhaustive` solves the inner problem for every requested
assignment. :func:`optimize_component_product_family_metaheuristic` lets an integer metaheuristic,
by default the genetic algorithm of :mod:`.assignment_genetic`, choose assignments and solves the
inner problem for each proposal. Both prepare each group with a verified common-design witness,
which supplies the start design and the bounds, and both qualify every solver proposal against
region membership, the region score, and the raw constraints. Canonical assignment labels make
equivalent labelings share one cached inner solution.

Neither route proves a global optimum: a bounded common-design search can miss a feasible group,
and the default inner solver (SLSQP) is local.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designopt.core.arrays import FloatArray, as_float_array
from designopt.sso.family.assignment_genetic import (
    AssignmentGeneticOptions,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
    genetic_assignment_metaheuristic,
)
from designopt.sso.family.assignments import (
    DEFAULT_MAXIMUM_SCHEMES,
    AssignmentScheme,
    _enforce_work_limit,
    _validate_work_limit,
    all_assignment_schemes,
    canonicalize_assignment,
    iter_assignment_schemes,
)
from designopt.sso.family.common_design import (
    CommonDesignFinder,
    CommonDesignOptions,
    _region_classification,
    _SubsetSearch,
    _witness_bounds,
    component_cumulative_score,
)
from designopt.sso.family.search_adapters import (
    BoundedOptimizer,
    _constraint_values,
    _solve_bounded_subproblem,
    scipy_bounded_optimizer,
)
from designopt.sso.family.search_state import (
    ExhaustiveFamilyResult,
    FamilyCostFunction,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    SearchCache,
    SubproblemResult,
    VariantConstraint,
    _configuration_key,
)
from designopt.sso.regions import RegionQuery


def component_product_family_constraints(
    designs: ArrayLike,
    regions: Sequence[RegionQuery],
    assignment: AssignmentScheme,
    *,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    use_variant_score: bool = True,
) -> FloatArray:
    """Return the region-score and user-constraint columns of component-family designs.

    Split each design row into one block per assignment group. Report the cumulative region score of
    each block for its members, then each block's user residuals. A rejected region membership with
    a satisfying score gives positive infinity, so a negative score cannot hide the rejection.

    Parameters
    ----------
    designs : array_like
        Design rows; one row holds one block per group, in group-label order.
    regions : Sequence[RegionQuery]
        One region per product variant.
    assignment : AssignmentScheme
        Canonical group label of each variant.
    constraint_function : VariantConstraint | None
        Inequality array, or ``(inequality, equality)`` tuple, for one group block. Inequalities
        stay strict here; equalities become ``abs(residual) - 1e-8``.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    use_variant_score : bool
        Whether to apply the variant-score transform to the region scores.

    Returns
    -------
    FloatArray
        One row per design: one score column per group, then the residual columns of every group.
        Values at or below zero are satisfied.

    Raises
    ------
    TypeError
        A region lacks the required capabilities.
    ValueError
        Designs, the assignment, region data, or residual shapes are invalid.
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
    regions: Sequence[RegionQuery],
    *,
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    assignment_bounds: Sequence[tuple[ArrayLike, ArrayLike]] | None = None,
    initial_designs: Sequence[ArrayLike] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    use_variant_score: bool = True,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | int | None = None,
    maximum_schemes: int | None = DEFAULT_MAXIMUM_SCHEMES,
    evaluation_budget: int | None = None,
    cancellation_function: Callable[[], bool] | None = None,
) -> ExhaustiveFamilyResult:
    """Solve the shared-design subproblem of every requested component-family assignment.

    For each assignment, in order:

    1. Reuse a cached result for the same problem and prepared inputs.
    2. Without supplied bounds, search a common-design witness for each group. The witnesses form
       the start design, and the membership-box intersections of the groups form the bounds.
       These boxes contain every shared design of a group, so the bounds exclude none. A group
       without a witness makes the assignment unavailable.
    3. Run the continuous optimizer and qualify its proposal: every group block must lie in all of
       its members' regions, have a cumulative score of at most ``1e-8``, and satisfy the user
       constraints with the ``1e-8`` inequality and equality allowances. A better feasible start
       design replaces the proposal.

    Exhaustive means traversal of the requested discrete assignments. It certifies neither a global
    optimum nor the infeasibility of rejected groups.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        ``cost_function(design, assignment)`` returns the scalar family cost. ``design`` holds one
        region-width block per canonical group, in group-label order; see the layout below.
    regions : Sequence[RegionQuery]
        One region per product variant, with one shared variable order and width.
    optimizer : BoundedOptimizer | Callable[..., SubproblemResult]
        Continuous optimizer of the family cost; default SciPy SLSQP.
    optimizer_options : Mapping[str, object] | None
        Keyword arguments of ``optimizer``.
    assignment_schemes : Sequence[AssignmentScheme] | None
        Schemes in caller order; ``None`` enumerates every partition.
    assignment_bounds : Sequence[tuple[array_like, array_like]] | None
        One ``(lower, upper)`` pair per explicit scheme, in the cost-function block layout.
        Supplied bounds replace the witness preparation of step 2; without ``initial_designs`` the
        start design is their midpoint. Final qualification still applies.
    initial_designs : Sequence[array_like] | None
        One start vector per explicit scheme, in the block layout, inside its bounds.
    constraint_function : VariantConstraint | None
        Inequality array, or ``(inequality, equality)`` tuple, for one group block. Negative
        infinity is inactive; positive infinity rejects the design.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    use_variant_score : bool, default=True
        Whether region scores use the variant-score transform. Membership is checked regardless.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Witness search of step 2: ``None`` for the default :func:`find_common_design`, its
        options, or a caller-supplied finder. The built-in search inherits ``constraint_function``,
        ``constraint_options``, ``use_variant_score``, and, when the options set no ``rng``, the
        generator; options that set those constraint or score fields raise ValueError.
    cache : SearchCache | None
        Cache of common-design and subproblem answers; a new cache when ``None``. To keep the
        answers in your own mappings, build ``SearchCache(common_designs=...,
        subproblem_optimizations=...)``.
    rng : numpy.random.Generator | int | None
        Generator of the common-design search. ``None`` creates an unseeded generator.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    maximum_schemes : int | None, default=100000
        For complete traversal, the scheme count is checked before work and an excess raises
        OverflowError. With ``evaluation_budget`` or ``cancellation_function``, schemes are
        generated as needed and this limit stops the traversal instead. ``None`` removes it.
    evaluation_budget : int | None
        Maximum number of processed assignments; every processed assignment is retained. Setting it
        enables partial traversal, reported by ``complete`` and ``stop_reason``.
    cancellation_function : callable | None
        Predicate checked between assignments; setting it also enables partial traversal.
        A partial result cannot be resumed.

    Returns
    -------
    ExhaustiveFamilyResult
        Candidates and diagnostics. ``complete`` describes the discrete traversal only.
        ``best`` returns the lowest-cost candidate with a design.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability, or maximum_schemes or
        evaluation_budget is neither an integer nor None.
    ValueError
        Regions, schemes, prepared inputs, options, or solver proposals are invalid.
    OverflowError
        Complete enumeration exceeds maximum_schemes.

    Notes
    -----
    For assignment ``(0, 1, 0)`` with region variables ``(x, y)``, the design is
    ``[x_group_0, y_group_0, x_group_1, y_group_1]``. Variants 0 and 2 share the first block;
    variant 1 uses the second. Prepared bounds and start designs use the same layout.
    """
    if not regions:
        raise ValueError("at least one component candidate region is required")
    problem = _ComponentFamilyProblem.start(
        regions,
        cost_function,
        optimizer,
        optimizer_options,
        constraint_function,
        constraint_options,
        use_variant_score,
        common_design,
        cache,
        np.random.default_rng(rng),
    )
    maximum_schemes = _validate_work_limit(maximum_schemes, "maximum_schemes")
    evaluation_budget = _validate_work_limit(evaluation_budget, "evaluation_budget")
    partial_mode = evaluation_budget is not None or cancellation_function is not None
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
    limits = (evaluation_budget, maximum_schemes if partial_mode else None)
    candidates: list[FamilyOptimizationCandidate] = []
    stop_reason = None
    for index, assignment in enumerate(schemes):
        if cancellation_function is not None and cancellation_function():
            stop_reason = "cancelled"
            break
        if any(limit is not None and len(candidates) >= limit for limit in limits):
            stop_reason = "budget-exhausted"
            break
        optimization = problem.optimize(
            assignment,
            None if assignment_bounds is None else assignment_bounds[index],
            None if initial_designs is None else initial_designs[index],
        )
        candidates.append(FamilyOptimizationCandidate(assignment, optimization))
    return ExhaustiveFamilyResult(
        tuple(candidates),
        problem.search.cache.diagnostics.snapshot(),
        stop_reason is None,
        stop_reason,
    )


def optimize_component_product_family_metaheuristic(
    cost_function: FamilyCostFunction,
    regions: Sequence[RegionQuery],
    *,
    metaheuristic: AssignmentMetaheuristic
    | Callable[..., AssignmentMetaheuristicResult]
    | None = None,
    metaheuristic_options: AssignmentGeneticOptions | Mapping[str, object] | None = None,
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult] = scipy_bounded_optimizer,
    optimizer_options: Mapping[str, object] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    use_variant_score: bool = True,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | int | None = None,
) -> MetaheuristicFamilyResult:
    """Search assignments with an integer metaheuristic over cached shared-design subproblems.

    The metaheuristic proposes group labels for variants 1 to ``n - 1``; variant 0 always has label
    zero. Each proposal is relabeled canonically, so equivalent labelings reuse one cached
    subproblem. The objective of a proposal is the qualified cost of its continuous subproblem, as
    in :func:`optimize_component_product_family_exhaustive`; an infeasible subproblem costs positive
    infinity. Finally, the selected assignment is solved (or read from the cache) and returned.

    Without ``metaheuristic``, the built-in genetic algorithm runs with the workflow defaults
    of ten candidates and one hundred generations. A metaheuristic finds useful assignments within
    finite work; it does not certify the best assignment.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        ``cost_function(design, assignment)`` returns the scalar family cost. ``design`` holds one
        region-width block per canonical group, in group-label order.
    regions : Sequence[RegionQuery]
        One region per product variant, with one shared variable order and width.
    metaheuristic : AssignmentMetaheuristic | Callable[..., AssignmentMetaheuristicResult] | None
        ``metaheuristic(objective, lower_bounds, upper_bounds, **options)``. For ``n`` variants the
        integer bounds have ``n - 1`` entries: zeros and ``[1, 2, ..., n - 1]``. The objective and
        the returned ``assignment_values`` accept these reduced labels, which must respect the
        bounds, or a full vector of ``n`` nonnegative labels. Both are relabeled by first
        appearance: reduced ``[0, 2]`` becomes full ``[0, 0, 2]``, then canonical ``(0, 0, 1)``.
        ``None`` selects :func:`genetic_assignment_metaheuristic`.
    metaheuristic_options : AssignmentGeneticOptions | Mapping[str, object] | None
        Options of the built-in genetic algorithm, or keyword arguments of a supplied metaheuristic.
    optimizer : BoundedOptimizer | Callable[..., SubproblemResult]
        Continuous optimizer of the family cost; default SciPy SLSQP.
    optimizer_options : Mapping[str, object] | None
        Keyword arguments of ``optimizer``.
    constraint_function : VariantConstraint | None
        Inequality array, or ``(inequality, equality)`` tuple, for one group block.
    constraint_options : Mapping[str, object] | None
        Keyword arguments of ``constraint_function``.
    use_variant_score : bool, default=True
        Whether region scores use the variant-score transform. Membership is checked regardless.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Witness search, as in :func:`optimize_component_product_family_exhaustive`.
    cache : SearchCache | None
        Cache of common-design and subproblem answers; a new cache when ``None``.
    rng : numpy.random.Generator | int | None
        Generator of the genetic algorithm and the common-design search. ``None`` creates an
        unseeded generator.
        An integer seed creates a new generator through ``numpy.random.default_rng``.

    Returns
    -------
    MetaheuristicFamilyResult
        Selected assignment and its qualified design, metaheuristic output, cache, and diagnostics.

    Raises
    ------
    TypeError
        A region, ``common_design``, or the metaheuristic has the wrong capability, result type, or
        options type.
    ValueError
        Regions, options, labels, or solver proposals are invalid.
    """
    if not regions:
        raise ValueError("at least one component candidate region is required")
    generator = np.random.default_rng(rng)
    problem = _ComponentFamilyProblem.start(
        regions,
        cost_function,
        optimizer,
        optimizer_options,
        constraint_function,
        constraint_options,
        use_variant_score,
        common_design,
        cache,
        generator,
    )
    lower = np.zeros(len(regions) - 1, dtype=np.int64)
    upper = np.arange(1, len(regions), dtype=np.int64)

    def objective(values: NDArray[np.int64]) -> float:
        """Return the qualified subproblem cost of one reduced or full label vector."""
        return problem.optimize(_assignment_from_labels(values, len(regions), lower, upper)).cost

    if metaheuristic is None:
        if metaheuristic_options is None:
            genetic_options = AssignmentGeneticOptions()
        elif isinstance(metaheuristic_options, AssignmentGeneticOptions):
            genetic_options = metaheuristic_options
        else:
            genetic_options = AssignmentGeneticOptions(**cast(Any, dict(metaheuristic_options)))
        outer_result = genetic_assignment_metaheuristic(
            objective, lower.copy(), upper.copy(), options=genetic_options, rng=generator
        )
    else:
        if isinstance(metaheuristic_options, AssignmentGeneticOptions):
            raise TypeError(
                "typed AssignmentGeneticOptions apply only to the default metaheuristic"
            )
        configurable_metaheuristic = cast(Callable[..., object], metaheuristic)
        raw_outer_result = configurable_metaheuristic(
            objective, lower.copy(), upper.copy(), **dict(metaheuristic_options or {})
        )
        if not isinstance(raw_outer_result, AssignmentMetaheuristicResult):
            raise TypeError("metaheuristic must return AssignmentMetaheuristicResult")
        outer_result = raw_outer_result
    assignment = _assignment_from_labels(outer_result.assignment_values, len(regions), lower, upper)
    return MetaheuristicFamilyResult(
        FamilyOptimizationCandidate(assignment, problem.optimize(assignment)),
        outer_result.output,
        problem.search.cache,
        problem.search.cache.diagnostics.snapshot(),
    )


@dataclass(slots=True)
class _ComponentFamilyProblem:
    """One component-family problem: regions, cost, solvers, constraints, and the shared cache.

    ``optimize`` solves the shared-design subproblem of one assignment. The cache key covers the
    region geometry, the common-design policy, and the identities or values of every input that
    changes a subproblem answer.
    """

    search: _SubsetSearch
    cache_key: tuple[object, ...]
    cost_function: FamilyCostFunction
    optimizer: BoundedOptimizer | Callable[..., SubproblemResult]
    optimizer_options: Mapping[str, object] | None
    constraint_function: VariantConstraint | None
    constraint_options: Mapping[str, object] | None
    use_variant_score: bool
    dimension: int

    @classmethod
    def start(
        cls,
        regions: Sequence[RegionQuery],
        cost_function: FamilyCostFunction,
        optimizer: BoundedOptimizer | Callable[..., SubproblemResult],
        optimizer_options: Mapping[str, object] | None,
        constraint_function: VariantConstraint | None,
        constraint_options: Mapping[str, object] | None,
        use_variant_score: bool,
        common_design: CommonDesignOptions | CommonDesignFinder | None,
        cache: SearchCache | None,
        generator: np.random.Generator,
    ) -> _ComponentFamilyProblem:
        """Give the built-in witness search the family constraints, score, and generator.

        A caller-supplied finder is used as given. Options that set their own constraint function,
        constraint options, or ``use_variant_score=False`` raise ValueError, because the family
        operation defines these for the witness search and for final qualification alike.

        Parameters
        ----------
        regions : Sequence[RegionQuery]
            Candidate regions, one per product variant, with one shared dimension.
        cost_function : FamilyCostFunction
            Family cost of a concatenated group design and its assignment.
        optimizer : BoundedOptimizer | callable
            Bounded optimizer of one assignment subproblem.
        optimizer_options : Mapping[str, object] | None
            Keywords passed to ``optimizer``.
        constraint_function : VariantConstraint | None
            Constraint of one group design, or ``None``.
        constraint_options : Mapping[str, object] | None
            Keywords passed to ``constraint_function``.
        use_variant_score : bool
            Aggregation rule of the region scores; see :func:`component_cumulative_score`.
        common_design : CommonDesignOptions | CommonDesignFinder | None
            Witness-search settings, a caller finder, or ``None`` for the defaults.
        cache : SearchCache | None
            Cache to reuse, or ``None`` for a new cache.
        generator : numpy.random.Generator
            Generator of the default witness search when its options set no ``rng``.

        Returns
        -------
        _ComponentFamilyProblem
            Problem with its search state and cache key.

        Raises
        ------
        ValueError
            If the witness-search options set their own constraints or variant-score rule, or
            the region dimensions differ.
        TypeError
            If ``common_design`` has an unsupported form or a region is invalid.
        """
        if common_design is None or isinstance(common_design, CommonDesignOptions):
            settings = CommonDesignOptions() if common_design is None else common_design
            if (
                settings.constraint_function is not None
                or settings.constraint_options is not None
                or not settings.use_variant_score
            ):
                raise ValueError(
                    "set constraint_function, constraint_options, and use_variant_score on the "
                    "family optimization; its common-design search inherits them"
                )
            common_design = replace(
                settings,
                use_variant_score=use_variant_score,
                constraint_function=constraint_function,
                constraint_options=constraint_options,
                rng=generator if settings.rng is None else settings.rng,
            )
        search = _SubsetSearch.start(regions, common_design, cache, generator)
        cache_key = search.problem_key(
            id(cost_function),
            id(optimizer),
            id(constraint_function),
            use_variant_score,
            _configuration_key(optimizer_options),
            _configuration_key(constraint_options),
        )
        return cls(
            search,
            cache_key,
            cost_function,
            optimizer,
            optimizer_options,
            constraint_function,
            constraint_options,
            use_variant_score,
            regions[0].bounds.dimension,
        )

    def optimize(
        self,
        assignment: AssignmentScheme,
        prepared_bounds: tuple[ArrayLike, ArrayLike] | None = None,
        prepared_initial: ArrayLike | None = None,
    ) -> SubproblemResult:
        """Return the qualified shared-design optimum of one assignment.

        Group ``g`` owns entries ``g * dimension`` through ``(g + 1) * dimension - 1`` of the
        design. A cached result is reused while the problem and the prepared inputs are unchanged.
        Only results with a design, and certified-infeasible groups, are cached; a search miss can
        be retried.

        Parameters
        ----------
        assignment : AssignmentScheme
            Grouping of the product variants; its width equals the number of regions.
        prepared_bounds : tuple[ArrayLike, ArrayLike] | None, optional
            Caller lower and upper bounds of the concatenated design. ``None`` uses the
            membership-box intersection of each group.
        prepared_initial : ArrayLike | None, optional
            Start design inside the bounds. ``None`` uses the group witnesses, or the bound
            midpoint with prepared bounds.

        Returns
        -------
        SubproblemResult
            Qualified design and its finite cost, or ``design=None`` and ``cost=inf`` when a
            group has no common design or no candidate qualifies.

        Raises
        ------
        ValueError
            The assignment width, prepared vectors, start design, or solver proposal is invalid.
        """
        search = self.search
        regions = search.regions
        if len(assignment.groups) != len(regions):
            raise ValueError("assignment width must match the number of product variants")
        cache = search.cache
        search.bind_cache(
            self.cache_key, (self.cost_function, self.optimizer, self.constraint_function)
        )
        cache.bind_subproblem_configuration(
            assignment,
            (_configuration_key(prepared_bounds), _configuration_key(prepared_initial)),
        )
        cached = cache.get_subproblem(assignment)
        if cached is not None:
            return cached
        cache.diagnostics.assignment_evaluations += 1
        if prepared_bounds is None:
            lower_parts: list[FloatArray] = []
            upper_parts: list[FloatArray] = []
            initial_parts: list[FloatArray] = []
            for members in assignment.memberships:
                common = search.evaluate(members)
                if not common.feasible or common.design is None:
                    result = SubproblemResult(None, np.inf)
                    if common.certified_infeasible:
                        cache.store_subproblem(assignment, result)
                    return result
                lower, upper = _witness_bounds(common)
                lower_parts.append(lower)
                upper_parts.append(upper)
                initial_parts.append(common.design)
            lower_bounds = np.concatenate(lower_parts)
            upper_bounds = np.concatenate(upper_parts)
            initial_design = (
                np.concatenate(initial_parts)
                if prepared_initial is None
                else _candidate_vector(prepared_initial, lower_bounds.size, "initial design")
            )
        else:
            lower_bounds = _candidate_vector(
                prepared_bounds[0],
                self.dimension * assignment.number_of_groups,
                "assignment lower bounds",
            )
            upper_bounds = _candidate_vector(
                prepared_bounds[1], lower_bounds.size, "assignment upper bounds"
            )
            if np.any(lower_bounds > upper_bounds):
                raise ValueError("assignment bounds must be ordered")
            initial_design = (
                (lower_bounds + upper_bounds) / 2.0
                if prepared_initial is None
                else _candidate_vector(prepared_initial, lower_bounds.size, "initial design")
            )
        if np.any(initial_design < lower_bounds) or np.any(initial_design > upper_bounds):
            raise ValueError("initial design must lie within the assignment bounds")

        def objective(design: FloatArray) -> float:
            """Return the raw family cost; positive infinity rejects the design.

            Parameters
            ----------
            design : FloatArray
                Concatenated group design.

            Returns
            -------
            float
                Raw cost of ``design`` for ``assignment``.
            """
            return float(self.cost_function(np.asarray(design, dtype=np.float64), assignment))

        result = _solve_bounded_subproblem(
            self.optimizer,
            self.optimizer_options,
            objective,
            initial_design,
            lower_bounds,
            upper_bounds,
            self._qualification_constraint(assignment),
        )
        if result.design is not None:
            cache.store_subproblem(assignment, result)
        return result

    def _qualification_constraint(
        self, assignment: AssignmentScheme
    ) -> Callable[[FloatArray], FloatArray]:
        """Return the residuals that qualify a design of ``assignment``, feasible at or below zero.

        For every group block: the cumulative score of its members minus ``1e-8``; a membership
        channel, ``-1`` when every member region accepts the block and ``+1`` otherwise; and the
        user residuals with the ``1e-8`` inequality and equality allowances. The membership channel
        does not depend on the score scale, so a tiny positive score cannot pass as membership.

        Parameters
        ----------
        assignment : AssignmentScheme
            Grouping whose designs are qualified.

        Returns
        -------
        Callable[[FloatArray], FloatArray]
            Function that maps a concatenated group design to its residual vector.
        """
        regions = self.search.regions
        dimension = self.dimension
        constraint_function = self.constraint_function
        constraint_kwargs = dict(self.constraint_options or {})

        def evaluate(design: FloatArray) -> FloatArray:
            """Return the region and user residuals of every group block.

            Parameters
            ----------
            design : FloatArray, shape (number_of_groups * dimension,)
                Concatenated group designs, one block of ``dimension`` values per group.

            Returns
            -------
            FloatArray
                Per group, in group order: the cumulative score minus ``1e-8``, the membership
                channel (``-1`` inside every member region, ``+1`` otherwise), and the user
                residuals with their ``1e-8`` allowances. A value at or below zero is
                satisfied. A rejected block gives a ``+inf`` score residual.

            Raises
            ------
            ValueError
                If the design width does not match the assignment, or a user residual is NaN.
            """
            values = np.asarray(design, dtype=np.float64).reshape(-1)
            if values.size != dimension * assignment.number_of_groups:
                raise ValueError("design width does not match assignment component variants")
            violations: list[float] = []
            for group, members in enumerate(assignment.memberships):
                block = values[group * dimension : (group + 1) * dimension]
                selected_regions = [regions[member] for member in members]
                score = component_cumulative_score(
                    block[None, :], selected_regions, use_variant_score=self.use_variant_score
                )
                violations.append(float(score[0]) - 1e-8)
                inside = all(
                    _region_classification(region, block[None, :])[0][0]
                    for region in selected_regions
                )
                violations.append(-1.0 if inside else 1.0)
                if constraint_function is not None:
                    extra = _constraint_values(
                        constraint_function(block, **constraint_kwargs), inequality_tolerance=1e-8
                    )
                    violations.extend(float(value) for value in extra)
            return np.asarray(violations, dtype=np.float64)

        return evaluate


def _candidate_vector(value: ArrayLike, size: int, name: str) -> FloatArray:
    """Return a finite one-dimensional vector of length ``size``; reject other shapes.

    Parameters
    ----------
    value : ArrayLike
        Candidate vector.
    size : int
        Required length.
    name : str
        Argument name used in the error message.

    Returns
    -------
    FloatArray, shape (size,)
        The finite vector.

    Raises
    ------
    ValueError
        If the shape differs or a value is not finite.
    """
    vector = as_float_array(value, name=name)
    if vector.ndim != 1 or vector.size != size or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return vector


def _assignment_from_labels(
    values: object,
    n_variants: int,
    lower_bounds: NDArray[np.int64],
    upper_bounds: NDArray[np.int64],
) -> AssignmentScheme:
    """Convert reduced or full metaheuristic labels to a canonical assignment.

    Reduced labels omit variant 0, must lie inside the integer bounds, and receive a leading zero.
    Full labels need only be nonnegative. Both are relabeled by first appearance, which keeps the
    memberships and gives equivalent labelings one cache key.

    Parameters
    ----------
    values : object
        Labels proposed by the metaheuristic, of length ``n_variants - 1`` (reduced) or
        ``n_variants`` (full).
    n_variants : int
        Number of product variants.
    lower_bounds, upper_bounds : NDArray[np.int64], shape (n_variants - 1,)
        Inclusive integer bounds of the reduced labels.

    Returns
    -------
    AssignmentScheme
        Canonical assignment.

    Raises
    ------
    ValueError
        Labels are not a finite real integer vector of an accepted width, violate the reduced
        bounds, or contain negative full labels.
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
