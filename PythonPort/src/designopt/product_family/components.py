"""Shared-design search for component candidate regions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from designopt.product_family.common import (
    AssignmentScheme,
    all_assignment_schemes,
    canonicalize_assignment,
)
from designopt.product_family.search import (
    AssignmentMetaheuristic,
    BoundedOptimizer,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyCostFunction,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    OptimizationResult,
    SearchCache,
    SearchDiagnostics,
    VariantConstraint,
    scipy_bounded_optimizer,
)

FloatArray = NDArray[np.float64]
ScoreFunction = Callable[[FloatArray], FloatArray]


@runtime_checkable
class CandidateRegion(Protocol):
    """Minimal geometry contract required by product-family algorithms."""

    @property
    def lower_bounds(self) -> FloatArray: ...

    @property
    def upper_bounds(self) -> FloatArray: ...

    def contains(self, designs: FloatArray) -> NDArray[np.bool_]: ...


class CommonDesignFinder(Protocol):
    """Injected shared-design evaluator used by cached family searches."""

    def __call__(self, regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Find one design shared by all supplied regions."""


@dataclass(frozen=True, slots=True)
class CliqueGroupingResult:
    """Deterministic feasible-clique cover and its search evidence."""

    assignment: AssignmentScheme
    designs: tuple[FloatArray, ...]
    bounds: tuple[tuple[FloatArray, FloatArray], ...]
    cache: SearchCache
    diagnostics: SearchDiagnostics


def common_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray] | None:
    """Return the axis-aligned intersection of region bounds."""
    if not regions:
        raise ValueError("at least one candidate region is required")
    lower = np.max(np.vstack([region.lower_bounds for region in regions]), axis=0)
    upper = np.min(np.vstack([region.upper_bounds for region in regions]), axis=0)
    if np.any(lower > upper):
        return None
    return lower, upper


def all_inclusive_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray]:
    """Return the smallest axis-aligned box containing every region bound."""
    if not regions:
        raise ValueError("at least one candidate region is required")
    return (
        np.min(np.vstack([region.lower_bounds for region in regions]), axis=0),
        np.max(np.vstack([region.upper_bounds for region in regions]), axis=0),
    )


def find_common_design(
    regions: Sequence[CandidateRegion],
    *,
    known_designs: FloatArray | None = None,
    score_function: ScoreFunction | None = None,
    rng: np.random.Generator | None = None,
    maximum_iterations: int = 100,
) -> CommonDesignResult:
    """Find a point contained in all regions, testing known points first."""
    bounds = common_bounds(regions)
    if bounds is None:
        return CommonDesignResult(False, None, np.inf, 0)
    lower, upper = bounds
    evaluations = 0

    def feasibility(designs: FloatArray) -> NDArray[np.bool_]:
        matrix = np.atleast_2d(np.asarray(designs, dtype=np.float64))
        return np.all(np.column_stack([region.contains(matrix) for region in regions]), axis=1)

    if known_designs is not None:
        candidates = np.atleast_2d(np.asarray(known_designs, dtype=np.float64))
        inside_bounds = np.all((candidates >= lower) & (candidates <= upper), axis=1)
        candidates = candidates[inside_bounds]
        if candidates.size:
            accepted = feasibility(candidates)
            evaluations += candidates.shape[0]
            if np.any(accepted):
                first_accepted = candidates[np.flatnonzero(accepted)[0]].copy()
                return CommonDesignResult(
                    True, first_accepted, -1.0, evaluations, lower, upper
                )
    midpoint = (lower + upper) / 2
    evaluations += 1
    if feasibility(midpoint)[0]:
        return CommonDesignResult(True, midpoint, -1.0, evaluations, lower, upper)

    if score_function is None:

        def objective(design: FloatArray) -> float:
            nonlocal evaluations
            evaluations += 1
            return 0.0 if feasibility(design)[0] else 1.0
    else:

        def objective(design: FloatArray) -> float:
            nonlocal evaluations
            evaluations += 1
            values = np.asarray(score_function(np.atleast_2d(design)), dtype=np.float64)
            return float(np.max(values))

    seed = int((rng if rng is not None else np.random.default_rng()).integers(0, 2**32 - 1))
    solution = differential_evolution(
        objective,
        list(zip(lower, upper, strict=True)),
        maxiter=maximum_iterations,
        polish=True,
        seed=seed,
    )
    feasible = bool(feasibility(solution.x)[0])
    design = solution.x.copy() if feasible else None
    return CommonDesignResult(
        feasible,
        design,
        float(solution.fun),
        evaluations,
        lower,
        upper,
    )


def greedy_compatible_groups(
    regions: Sequence[CandidateRegion],
    *,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[AssignmentScheme, tuple[FloatArray, ...]]:
    """Build feasible groups by repeated maximum compatible-set search.

    Pairwise compatibility alone is insufficient for nonconvex regions, so
    every proposed group is verified with :func:`find_common_design`.
    """
    result = clique_compatible_groups(
        regions,
        score_function_factory=score_function_factory,
        rng=rng,
    )
    return result.assignment, result.designs


def clique_compatible_groups(
    regions: Sequence[CandidateRegion],
    *,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    common_design_finder: CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
) -> CliqueGroupingResult:
    """Cover variants with deterministic feasible cliques and backtracking.

    Pairwise compatibility builds the graph. A maximum-degree seed and stable
    candidate ordering produce a greedy clique; if its complete intersection
    is infeasible, subsets are tried in descending size and lexical order.
    """

    if not regions:
        working_cache = cache if cache is not None else SearchCache()
        return CliqueGroupingResult(
            AssignmentScheme(()),
            (),
            (),
            working_cache,
            working_cache.diagnostics.snapshot(),
        )
    _validate_regions(regions)
    working_cache = cache if cache is not None else SearchCache()
    generator = rng if rng is not None else np.random.default_rng(0)
    compatibility = np.eye(len(regions), dtype=np.bool_)
    for first in range(len(regions)):
        for second in range(first + 1, len(regions)):
            result = _evaluate_common_pattern(
                regions,
                (first, second),
                working_cache,
                common_design_finder,
                score_function_factory,
                generator,
            )
            compatibility[first, second] = result.feasible
            compatibility[second, first] = result.feasible

    remaining = set(range(len(regions)))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    while remaining:
        members, common = _backtracking_clique(
            regions,
            tuple(sorted(remaining)),
            compatibility,
            working_cache,
            common_design_finder,
            score_function_factory,
            generator,
        )
        if common.feasible and common.design is not None:
            design = common.design
            common_lower, common_upper = _result_bounds(
                common,
                [regions[index] for index in members],
            )
        else:
            member = members[0]
            common_lower, common_upper = _region_bounds(regions[member])
            design = np.asarray((common_lower + common_upper) / 2.0, dtype=np.float64)
            working_cache.diagnostics.singleton_fallbacks += 1
        group_index = len(designs)
        groups[list(members)] = group_index
        designs.append(design)
        bounds.append((common_lower, common_upper))
        remaining.difference_update(members)
    return CliqueGroupingResult(
        canonicalize_assignment(groups),
        tuple(designs),
        tuple(bounds),
        working_cache,
        working_cache.diagnostics.snapshot(),
    )


def optimize_component_product_family_exhaustive(
    cost_function: FamilyCostFunction,
    regions: Sequence[CandidateRegion],
    *,
    optimizer: BoundedOptimizer = scipy_bounded_optimizer,
    assignment_schemes: Sequence[AssignmentScheme] | None = None,
    constraint_function: VariantConstraint | None = None,
    common_design_finder: CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
) -> ExhaustiveFamilyResult:
    """Optimize every feasible component-family assignment scheme."""

    if not regions:
        raise ValueError("at least one component candidate region is required")
    _validate_regions(regions)
    schemes = (
        tuple(assignment_schemes)
        if assignment_schemes is not None
        else all_assignment_schemes(len(regions))
    )
    working_cache = cache if cache is not None else SearchCache()
    generator = rng if rng is not None else np.random.default_rng(0)
    candidates = tuple(
        FamilyOptimizationCandidate(
            assignment,
            _optimize_component_assignment(
                cost_function,
                regions,
                assignment,
                optimizer,
                constraint_function,
                common_design_finder,
                working_cache,
                generator,
            ),
        )
        for assignment in schemes
    )
    return ExhaustiveFamilyResult(candidates, working_cache.diagnostics.snapshot())


def optimize_component_product_family_metaheuristic(
    cost_function: FamilyCostFunction,
    regions: Sequence[CandidateRegion],
    *,
    metaheuristic: AssignmentMetaheuristic,
    optimizer: BoundedOptimizer = scipy_bounded_optimizer,
    constraint_function: VariantConstraint | None = None,
    common_design_finder: CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
) -> MetaheuristicFamilyResult:
    """Run an injected integer metaheuristic over cached component subproblems."""

    if not regions:
        raise ValueError("at least one component candidate region is required")
    _validate_regions(regions)
    working_cache = cache if cache is not None else SearchCache()
    generator = rng if rng is not None else np.random.default_rng(0)
    lower = np.zeros(len(regions) - 1, dtype=np.int64)
    upper = np.arange(1, len(regions), dtype=np.int64)

    def objective(values: NDArray[np.int64]) -> float:
        assignment = _assignment_from_metaheuristic(values, len(regions), lower, upper)
        result = _optimize_component_assignment(
            cost_function,
            regions,
            assignment,
            optimizer,
            constraint_function,
            common_design_finder,
            working_cache,
            generator,
        )
        return result.cost

    outer_result = metaheuristic(objective, lower.copy(), upper.copy())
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
        constraint_function,
        common_design_finder,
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
    optimizer: BoundedOptimizer,
    constraint_function: VariantConstraint | None,
    common_design_finder: CommonDesignFinder | None,
    cache: SearchCache,
    rng: np.random.Generator,
) -> OptimizationResult:
    if len(assignment.groups) != len(regions):
        raise ValueError("assignment width must match the number of product variants")
    cached = cache.get_subproblem(assignment)
    if cached is not None:
        return cached
    cache.diagnostics.assignment_evaluations += 1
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
            cache.store_subproblem(assignment, result)
            return result
        lower, upper = _result_bounds(common, [regions[index] for index in members])
        lower_parts.append(lower)
        upper_parts.append(upper)
        initial_parts.append(common.design)
    lower_bounds = np.concatenate(lower_parts)
    upper_bounds = np.concatenate(upper_parts)
    initial_design = np.concatenate(initial_parts)

    def objective(design: FloatArray) -> float:
        return float(cost_function(np.asarray(design, dtype=np.float64), assignment))

    constraint = _component_constraint(regions, assignment, constraint_function)
    result = optimizer(objective, initial_design, lower_bounds, upper_bounds, constraint)
    result = _validated_optimization_result(result, lower_bounds, upper_bounds, constraint)
    cache.store_subproblem(assignment, result)
    return result


def _evaluate_common_pattern(
    regions: Sequence[CandidateRegion],
    members: tuple[int, ...],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
) -> CommonDesignResult:
    cached = cache.get_common_design(members)
    if cached is not None:
        return cached
    if cache.is_failed_superset(members):
        result = CommonDesignResult(False, None, np.inf, 0)
        cache.store_common_design(members, result)
        return result
    selected = [regions[index] for index in members]
    if common_design_finder is None:
        score = score_function_factory(members) if score_function_factory is not None else None
        result = find_common_design(selected, score_function=score, rng=rng)
    else:
        result = common_design_finder(selected)
    cache.diagnostics.common_design_evaluations += 1
    cache.diagnostics.design_point_evaluations += result.evaluations
    if result.feasible and (result.lower_bounds is None or result.upper_bounds is None):
        bounds = common_bounds(selected)
        if bounds is None:
            raise ValueError("a feasible common-design finder returned disjoint bounds")
        result = CommonDesignResult(
            True,
            result.design,
            result.score,
            result.evaluations,
            bounds[0],
            bounds[1],
        )
    cache.store_common_design(members, result)
    return result


def _backtracking_clique(
    regions: Sequence[CandidateRegion],
    remaining: tuple[int, ...],
    compatibility: NDArray[np.bool_],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], CommonDesignResult]:
    degrees = {
        index: int(np.sum(compatibility[index, list(remaining)])) for index in remaining
    }
    seed = min(remaining, key=lambda index: (-degrees[index], index))
    clique = [seed]
    candidates = sorted(
        (index for index in remaining if index != seed),
        key=lambda index: (-degrees[index], index),
    )
    for candidate in candidates:
        if all(compatibility[candidate, member] for member in clique):
            clique.append(candidate)
    alternatives = tuple(clique[1:])
    for size in range(len(clique), 0, -1):
        for subset in combinations(alternatives, size - 1):
            members = tuple(sorted((seed, *subset)))
            result = _evaluate_common_pattern(
                regions,
                members,
                cache,
                common_design_finder,
                score_function_factory,
                rng,
            )
            if result.feasible:
                return members, result
            cache.diagnostics.backtracking_steps += 1
    singleton = (seed,)
    cached = cache.get_common_design(singleton)
    if cached is None:
        cached = CommonDesignResult(False, None, np.inf, 0)
    return singleton, cached


def _component_constraint(
    regions: Sequence[CandidateRegion],
    assignment: AssignmentScheme,
    constraint_function: VariantConstraint | None,
) -> Callable[[FloatArray], FloatArray]:
    dimension = _region_bounds(regions[0])[0].size

    def evaluate(design: FloatArray) -> FloatArray:
        values = np.asarray(design, dtype=np.float64).reshape(-1)
        if values.size != dimension * assignment.number_of_groups:
            raise ValueError("design width does not match assignment component variants")
        violations: list[float] = []
        for group, members in enumerate(assignment.memberships):
            block = values[group * dimension : (group + 1) * dimension]
            for member in members:
                contains = np.asarray(regions[member].contains(block[None, :]), dtype=np.bool_)
                if contains.size != 1:
                    raise ValueError("candidate region must return one membership per design")
                violations.append(-1.0 if bool(contains.reshape(-1)[0]) else 1.0)
            if constraint_function is not None:
                extra = np.asarray(constraint_function(block), dtype=np.float64).reshape(-1)
                violations.extend(float(value) for value in extra)
        return np.asarray(violations, dtype=np.float64)

    return evaluate


def _validated_optimization_result(
    result: OptimizationResult,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray],
) -> OptimizationResult:
    if result.design is None:
        return result
    design = result.design
    if design.size != lower_bounds.size:
        raise ValueError("optimizer design width does not match the subproblem")
    feasible = bool(
        np.all(design >= lower_bounds - 1e-10)
        and np.all(design <= upper_bounds + 1e-10)
        and np.all(constraint(design) <= 1e-8)
    )
    return result if feasible else OptimizationResult(None, np.inf, result.output)


def _assignment_from_metaheuristic(
    values: object,
    n_variants: int,
    lower_bounds: NDArray[np.int64],
    upper_bounds: NDArray[np.int64],
) -> AssignmentScheme:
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


def _result_bounds(
    result: CommonDesignResult,
    regions: Sequence[CandidateRegion],
) -> tuple[FloatArray, FloatArray]:
    if result.lower_bounds is not None and result.upper_bounds is not None:
        return result.lower_bounds, result.upper_bounds
    bounds = common_bounds(regions)
    if bounds is None:
        raise ValueError("feasible common design has no common bounding box")
    return bounds


def _region_bounds(region: CandidateRegion) -> tuple[FloatArray, FloatArray]:
    lower = np.asarray(region.lower_bounds, dtype=np.float64)
    upper = np.asarray(region.upper_bounds, dtype=np.float64)
    if (
        lower.ndim != 1
        or upper.shape != lower.shape
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(lower > upper)
    ):
        raise ValueError("candidate-region bounds must be finite ordered vectors")
    return lower, upper


def _validate_regions(regions: Sequence[CandidateRegion]) -> None:
    dimension: int | None = None
    for region in regions:
        lower, _ = _region_bounds(region)
        if dimension is None:
            dimension = lower.size
        elif lower.size != dimension:
            raise ValueError("all candidate regions must have the same dimension")
