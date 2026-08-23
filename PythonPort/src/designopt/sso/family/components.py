"""Shared-design search and grouping for component candidate regions.

Product variants are compatible when their component candidate regions share
a feasible design.  This module supplies continuous common-design searches,
greedy/clique/random/score grouping policies, commonality validation, and
exhaustive or metaheuristic family optimization.  Region and score arrays are
variant major, component sequences retain caller order, and assignment/group
indices use the zero-based canonical encoding of the package.  Search caches
preserve both successful subproblems and failed supersets.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from time import perf_counter
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from designopt.core.arrays import FloatArray
from designopt.core.evaluation import deficit_to_label_score
from designopt.sso.family.common import (
    AssignmentScheme,
    all_assignment_schemes,
    canonicalize_assignment,
    increase_binary_cardinality,
)
from designopt.sso.family.search import (
    AssignmentGeneticOptions,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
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
    genetic_assignment_metaheuristic,
    scipy_bounded_optimizer,
)

ScoreFunction = Callable[[FloatArray], FloatArray]
GroupingSampler = Callable[..., FloatArray]


def uniform_grouping_sampler(
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    number_samples: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw uniform samples for random product-family grouping.

    Parameters
    ----------
    lower_bounds : FloatArray
        Lower limit, scalar or broadcast-compatible array.
    upper_bounds : FloatArray
        Upper limit, scalar or broadcast-compatible array.
    number_samples : int
        Number of independent designs to draw; determines the first dimension
        of the returned sample-major array.
    rng : np.random.Generator
        Random generator whose state is advanced by stochastic operations.

    Returns
    -------
    FloatArray
        Uniform designs with shape ``(number_samples, n_variables)``.
    """

    return rng.uniform(
        lower_bounds,
        upper_bounds,
        size=(number_samples, lower_bounds.size),
    )


@runtime_checkable
class CandidateRegion(Protocol):
    """Minimal geometry contract required by product-family algorithms."""

    @property
    def lower_bounds(self) -> FloatArray:
        """Return the candidate region's lower design bounds.

        Returns
        -------
        FloatArray
            Lower bound for every decision variable in optimizer order.
        """
        ...

    @property
    def upper_bounds(self) -> FloatArray:
        """Return the candidate region's upper design bounds.

        Returns
        -------
        FloatArray
            Upper bound for every decision variable in optimizer order.
        """
        ...

    def contains(self, designs: FloatArray) -> NDArray[np.bool_]:
        """Return a row-aligned mask of designs contained in the region.

        Parameters
        ----------
        designs : FloatArray
            Sample-major design values; rows index candidate designs.

        Returns
        -------
        NDArray[np.bool_]
            Boolean membership mask with one entry per design row.
        """
        ...


class CommonDesignFinder(Protocol):
    """Injected shared-design evaluator used by cached family searches."""

    def __call__(self, regions: Sequence[CandidateRegion]) -> CommonDesignResult:
        """Find one design shared by all supplied regions."""


@dataclass(frozen=True, slots=True)
class CommonDesignOptions:
    """Complete native-Python configuration for a shared-design search.

    Attributes
    ----------
    known_designs : FloatArray | None
        Optional previously evaluated full-design rows used before optimization.
    score_function : ScoreFunction | None
        Optional callable returning one finite score per design row.
    check_existing_samples : bool
        Whether ``known_designs`` are tested before continuous optimization.
    stop_when_existing_feasible : bool
        Whether an already feasible known design ends the search.
    check_score_optimization : bool
        Whether continuous score optimization is attempted after known designs.
    score_optimizer : Callable[..., OptimizationResult] | None
        Optional bounded optimizer used for continuous common-design search.
    score_optimizer_options : Mapping[str, object] | None
        Keyword arguments forwarded to the score optimizer.
    use_variant_score : bool
        Whether each region's variant score replaces its ordinary score.
    constraint_function : Callable[..., object] | None
        Optional nonpositive-feasible constraint callable.
    constraint_options : Mapping[str, object] | None
        Keyword arguments forwarded to the constraint callable.
    rng : np.random.Generator | None
        Random generator used by stochastic operations.
    maximum_iterations : int
        Maximum continuous common-design optimization iterations.
    """

    known_designs: FloatArray | None = None
    score_function: ScoreFunction | None = None
    check_existing_samples: bool = True
    stop_when_existing_feasible: bool = False
    check_score_optimization: bool = True
    score_optimizer: Callable[..., OptimizationResult] | None = None
    score_optimizer_options: Mapping[str, object] | None = None
    use_variant_score: bool = True
    constraint_function: Callable[..., object] | None = None
    constraint_options: Mapping[str, object] | None = None
    rng: np.random.Generator | None = None
    maximum_iterations: int = 100

    def bind(self) -> CommonDesignFinder:
        """Bind these options into a finder accepted by every grouping workflow.

        Returns
        -------
        CommonDesignFinder
            Callable with this assignment scheme fixed as its first argument.
        """

        def finder(regions: Sequence[CandidateRegion]) -> CommonDesignResult:
            """Invoke the configured common-design search for candidate regions.

            Parameters
            ----------
            regions : Sequence[CandidateRegion]
                Candidate regions in component order.

            Returns
            -------
            CommonDesignResult
                Callable that searches for a common design for supplied region indices.
            """
            return _find_common_design_with_options(regions, self)

        return finder


@dataclass(frozen=True, slots=True)
class CliqueGroupingResult:
    """Deterministic feasible-clique cover and its search evidence.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label for every product variant.
    designs : tuple[FloatArray, ...]
        Sample-major array; rows index designs and columns follow domain order.
    bounds : tuple[tuple[FloatArray, FloatArray], ...]
        Immutable outer design bounds.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    diagnostics : SearchDiagnostics
        Per-cut or per-search diagnostics retained in execution order.
    """

    assignment: AssignmentScheme
    designs: tuple[FloatArray, ...]
    bounds: tuple[tuple[FloatArray, FloatArray], ...]
    cache: SearchCache
    diagnostics: SearchDiagnostics


class CliqueSelectionMethod(StrEnum):
    """Search depth used when constructing feasible compatibility cliques."""

    AUTO = "auto"
    PURE_BACKTRACKING = "pure-backtracking"
    DEPTH_LEVEL = "depth-level"
    REPEAT_SEARCH = "repeat-search"


@dataclass(frozen=True, slots=True)
class CliqueSearchOptions:
    """Selection method and automatic problem-size thresholds.

    Attributes
    ----------
    method : CliqueSelectionMethod
        Requested grouping or search strategy name.
    auto_repeat_search_maximum_variants : int
        Nonnegative count controlling auto repeat search maximum variants.
    auto_depth_level_maximum_variants : int
        Nonnegative count controlling auto depth level maximum variants.
    """

    method: CliqueSelectionMethod = CliqueSelectionMethod.AUTO
    auto_repeat_search_maximum_variants: int = 8
    auto_depth_level_maximum_variants: int = 30

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        for name, value in (
            (
                "auto_repeat_search_maximum_variants",
                self.auto_repeat_search_maximum_variants,
            ),
            ("auto_depth_level_maximum_variants", self.auto_depth_level_maximum_variants),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.auto_repeat_search_maximum_variants > self.auto_depth_level_maximum_variants:
            raise ValueError("repeat-search threshold must not exceed depth-level threshold")

    def resolve(self, number_variants: int) -> CliqueSelectionMethod:
        """Resolve ``AUTO`` to one of the explicit search methods.

        Parameters
        ----------
        number_variants : int
            Count or limit controlling number variants.

        Returns
        -------
        CliqueSelectionMethod
            Explicit clique-search method selected from the variant-count thresholds.
        """

        if self.method is not CliqueSelectionMethod.AUTO:
            return self.method
        if number_variants <= self.auto_repeat_search_maximum_variants:
            return CliqueSelectionMethod.REPEAT_SEARCH
        if number_variants <= self.auto_depth_level_maximum_variants:
            return CliqueSelectionMethod.DEPTH_LEVEL
        return CliqueSelectionMethod.PURE_BACKTRACKING


@dataclass(frozen=True, slots=True)
class RandomGroupingOptions:
    """Options for random maximum-coverage component grouping.

    Attributes
    ----------
    number_samples : int
        Number of random designs sampled per grouping attempt.
    maximum_sampling_attempts : int
        Maximum resampling attempts before grouping terminates.
    """

    number_samples: int = 10_000
    maximum_sampling_attempts: int = 5

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        for name, value in (
            ("number_samples", self.number_samples),
            ("maximum_sampling_attempts", self.maximum_sampling_attempts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


class ScoreGroupingMethod(StrEnum):
    """Algorithms available for score-guided component grouping."""

    EXHAUSTIVE = "exhaustive"
    WORST_INCOMPATIBLE_REMOVAL = "worst-incompatible-removal"


@dataclass(frozen=True, slots=True)
class CommonalityValidationResult:
    """Feasible and explicitly failed partial commonality patterns.

    Attributes
    ----------
    patterns : NDArray[np.bool_]
        Canonical commonality/group-membership data.
    designs : FloatArray
        Sample-major array; rows index designs and columns follow domain order.
    lower_bounds : FloatArray
        Lower limit, scalar or aligned by variable/requirement.
    upper_bounds : FloatArray
        Upper limit, scalar or aligned by variable/requirement.
    failed_patterns : NDArray[np.bool_]
        Canonical commonality/group-membership data.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    """

    patterns: NDArray[np.bool_]
    designs: FloatArray
    lower_bounds: FloatArray
    upper_bounds: FloatArray
    failed_patterns: NDArray[np.bool_]
    cache: SearchCache


def common_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray] | None:
    """Return the axis-aligned intersection of region bounds.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Intersection box shared by all selected candidate regions.
    """
    if not regions:
        raise ValueError("at least one candidate region is required")
    bounds = [_region_bounds(region) for region in regions]
    lower = np.max(np.vstack([entry[0] for entry in bounds]), axis=0)
    upper = np.min(np.vstack([entry[1] for entry in bounds]), axis=0)
    if np.any(lower > upper):
        return None
    return lower, upper


def all_inclusive_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray]:
    """Return the smallest axis-aligned box containing every region bound.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Smallest box enclosing all selected candidate regions.
    """
    if not regions:
        raise ValueError("at least one candidate region is required")
    return (
        np.min(np.vstack([_region_bounds(region)[0] for region in regions]), axis=0),
        np.max(np.vstack([_region_bounds(region)[1] for region in regions]), axis=0),
    )


def find_common_design(
    regions: Sequence[CandidateRegion],
    *,
    known_designs: FloatArray | None = None,
    score_function: ScoreFunction | None = None,
    check_existing_samples: bool = True,
    stop_when_existing_feasible: bool = False,
    check_score_optimization: bool = True,
    score_optimizer: Callable[..., OptimizationResult] | None = None,
    score_optimizer_options: Mapping[str, object] | None = None,
    use_variant_score: bool = True,
    constraint_function: Callable[..., object] | None = None,
    constraint_options: Mapping[str, object] | None = None,
    rng: np.random.Generator | None = None,
    maximum_iterations: int = 100,
) -> CommonDesignResult:
    """Find a point contained in all regions.

    Existing active/definition samples are pooled and ranked by their worst
    region score before the optional continuous score search.  Callback option
    mappings are expanded as keyword arguments.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    known_designs : FloatArray | None
        Optional previously evaluated full-design rows used before optimization.
    score_function : ScoreFunction | None
        Scalar or row-aligned score values used for ranking.
    check_existing_samples : bool
        Sample data or sampling control in sample-major convention.
    stop_when_existing_feasible : bool
        Whether an already feasible known design ends the search.
    check_score_optimization : bool
        Scalar or row-aligned score values used for ranking.
    score_optimizer : Callable[..., OptimizationResult] | None
        Scalar or row-aligned score values used for ranking.
    score_optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to ``score_optimizer``.
    use_variant_score : bool
        Whether to convert per-region deficits to the standard variant score.
    constraint_function : Callable[..., object] | None
        Optional nonpositive-feasible constraint callable.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.
    maximum_iterations : int
        Count or limit controlling maximum iterations.

    Returns
    -------
    CommonDesignResult
        Common-design search result for the selected region indices.
    """

    if not regions:
        return CommonDesignResult(False, None, np.inf, 0)
    _validate_regions(regions)
    if (
        isinstance(maximum_iterations, bool)
        or not isinstance(maximum_iterations, int)
        or maximum_iterations <= 0
    ):
        raise ValueError("maximum_iterations must be a positive integer")
    bounds = common_bounds(regions)
    if bounds is None:
        return CommonDesignResult(False, None, np.inf, 0)
    lower, upper = bounds
    evaluations = 0
    best_design: FloatArray | None = None
    best_score = np.inf

    def feasibility(designs: FloatArray) -> NDArray[np.bool_]:
        """Return the Boolean feasibility mask for candidate designs.

        Parameters
        ----------
        designs : FloatArray
            Sample-major design values; rows index candidate designs.

        Returns
        -------
        NDArray[np.bool_]
            Whether the candidate design satisfies every selected region.
        """
        matrix = np.atleast_2d(np.asarray(designs, dtype=np.float64))
        return np.all(
            np.column_stack([_region_classification(region, matrix)[0] for region in regions]),
            axis=1,
        )

    candidate_parts: list[FloatArray] = []
    if known_designs is not None:
        candidate_parts.append(_candidate_matrix(known_designs, lower.size, "known_designs"))
    if check_existing_samples:
        candidate_parts.extend(
            samples
            for region in regions
            if (samples := _region_existing_samples(region, lower.size)).shape[0]
        )
    if candidate_parts:
        candidates = np.vstack(candidate_parts)
        if candidates.size:
            scores = np.max(
                np.column_stack(
                    [_region_classification(region, candidates)[1] for region in regions]
                ),
                axis=1,
            )
            evaluations += candidates.shape[0]
            best_index = int(np.argmin(scores))
            best_design = candidates[best_index].copy()
            best_score = float(scores[best_index])
            existing_feasible = bool(feasibility(best_design)[0])
            if existing_feasible and stop_when_existing_feasible:
                return CommonDesignResult(
                    True,
                    best_design,
                    best_score,
                    evaluations,
                    lower,
                    upper,
                )

    if not check_score_optimization:
        feasible = best_design is not None and bool(feasibility(best_design)[0])
        return CommonDesignResult(
            feasible,
            best_design,
            best_score,
            evaluations,
            lower,
            upper,
        )

    initial_design = (
        (lower + upper) / 2 if best_design is None else np.clip(best_design, lower, upper)
    )

    if score_function is None:

        def objective(design: FloatArray) -> float:
            """Return built-in cumulative region score for one design.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            float
                Scalar cumulative component score for ``design``.
            """
            nonlocal evaluations
            evaluations += 1
            return float(
                component_cumulative_score(
                    np.atleast_2d(design),
                    regions,
                    use_variant_score=use_variant_score,
                )[0]
            )
    else:

        def objective(design: FloatArray) -> float:
            """Return the validated custom score for one design.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            float
                Finite scalar produced by the user-supplied score function.
            """
            nonlocal evaluations
            evaluations += 1
            values = np.asarray(score_function(np.atleast_2d(design)), dtype=np.float64)
            flattened = values.reshape(-1)
            if flattened.size != 1 or not np.all(np.isfinite(flattened)):
                raise ValueError("score_function must return one finite score per design")
            return float(flattened[0])

    constraint_kwargs = dict(constraint_options or {})

    def constraint(design: FloatArray) -> FloatArray:
        """Return optimizer constraint values for one candidate design.

        Parameters
        ----------
        design : FloatArray
            One candidate design vector.

        Returns
        -------
        FloatArray
            Constraint values using the package's nonpositive-feasibility convention.
        """
        if constraint_function is None:
            return np.empty(0, dtype=np.float64)
        return _constraint_values(constraint_function(design, **constraint_kwargs))

    if score_optimizer is None:
        generator = np.random.default_rng() if rng is None else rng
        optimizer_kwargs = dict(score_optimizer_options or {})
        optimizer_kwargs.setdefault("maxiter", maximum_iterations)
        optimizer_kwargs.setdefault("polish", True)
        optimizer_kwargs.setdefault("seed", int(generator.integers(0, np.iinfo(np.uint32).max)))

        def penalized_objective(design: FloatArray) -> float:
            """Add a quadratic exterior penalty to violated constraints.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            float
                Objective plus a quadratic penalty for positive constraint violations.
            """
            value = objective(design)
            violations = constraint(design)
            if violations.size:
                value += 1e6 * float(np.sum(np.maximum(violations, 0.0) ** 2))
            return value

        solution = differential_evolution(
            penalized_objective,
            list(zip(lower, upper, strict=True)),
            **optimizer_kwargs,
        )
        optimized_design = np.asarray(solution.x, dtype=np.float64)
        optimized_score = objective(optimized_design)
    else:
        optimization = score_optimizer(
            objective,
            initial_design,
            lower,
            upper,
            constraint if constraint_function is not None else None,
            **dict(score_optimizer_options or {}),
        )
        if optimization.design is None:
            optimized_design = initial_design.copy()
            optimized_score = float(optimization.cost)
        else:
            optimized_design = optimization.design.copy()
            optimized_score = float(optimization.cost)

    feasible = bool(
        feasibility(optimized_design)[0]
        and optimized_score <= 0.0
        and np.all(constraint(optimized_design) <= 0.0)
    )
    return CommonDesignResult(
        feasible,
        optimized_design,
        optimized_score,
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

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Scalar or row-aligned score values used for ranking.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations.

    Returns
    -------
    tuple[AssignmentScheme, tuple[FloatArray, ...]]
        Canonical variant assignment and one feasible common design per group.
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
    common_design_options: CommonDesignOptions | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
    options: CliqueSearchOptions | None = None,
) -> CliqueGroupingResult:
    """Cover variants with deterministic feasible cliques and backtracking.

    Pairwise compatibility builds the graph. A maximum-degree seed and stable
    candidate ordering produce a greedy clique; if its complete intersection
    is infeasible, subsets are tried in descending size and lexical order.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Scalar or row-aligned score values used for ranking.
    common_design_finder : CommonDesignFinder | None
        Callable used by ``clique_compatible_groups`` for common design finder operations.
    common_design_options : CommonDesignOptions | None
        Native common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.
    options : CliqueSearchOptions | None
        Clique selection method and variant-count thresholds used to resolve
        automatic repeat, depth-level, or pure-backtracking search.

    Returns
    -------
    CliqueGroupingResult
        Clique-cover assignment, common designs and bounds, cache, and diagnostics.
    """

    if common_design_finder is not None and common_design_options is not None:
        raise ValueError("provide common_design_finder or common_design_options, not both")
    if score_function_factory is not None and common_design_options is not None:
        raise ValueError("score_function_factory cannot be combined with common_design_options")
    configured_finder = (
        common_design_options.bind() if common_design_options is not None else common_design_finder
    )
    started = perf_counter()
    settings = options or CliqueSearchOptions()
    if not regions:
        working_cache = cache if cache is not None else SearchCache()
        working_cache.diagnostics.requested_method = settings.method.value
        working_cache.diagnostics.selected_method = "none"
        working_cache.diagnostics.number_product_variants = 0
        working_cache.diagnostics.number_component_variants = 0
        working_cache.diagnostics.elapsed_seconds = perf_counter() - started
        return CliqueGroupingResult(
            AssignmentScheme(()),
            (),
            (),
            working_cache,
            working_cache.diagnostics.snapshot(),
        )
    _validate_regions(regions)
    working_cache = cache if cache is not None else SearchCache()
    generator = np.random.default_rng() if rng is None else rng
    method = settings.resolve(len(regions))
    compatibility = np.eye(len(regions), dtype=np.bool_)
    for first in range(len(regions)):
        for second in range(first + 1, len(regions)):
            result = _evaluate_common_pattern(
                regions,
                (first, second),
                working_cache,
                configured_finder,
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
        members, common = _select_feasible_clique(
            regions,
            tuple(sorted(remaining)),
            compatibility,
            working_cache,
            configured_finder,
            score_function_factory,
            generator,
            method,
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
    assignment = canonicalize_assignment(groups)
    working_cache.diagnostics.requested_method = settings.method.value
    working_cache.diagnostics.selected_method = method.value
    working_cache.diagnostics.number_product_variants = len(regions)
    working_cache.diagnostics.number_component_variants = assignment.number_of_groups
    working_cache.diagnostics.elapsed_seconds = perf_counter() - started
    return CliqueGroupingResult(
        assignment,
        tuple(designs),
        tuple(bounds),
        working_cache,
        working_cache.diagnostics.snapshot(),
    )


def random_compatible_groups(
    regions: Sequence[CandidateRegion],
    *,
    options: RandomGroupingOptions | None = None,
    rng: np.random.Generator | None = None,
    sampler: GroupingSampler = uniform_grouping_sampler,
    sampler_options: Mapping[str, object] | None = None,
) -> CliqueGroupingResult:
    """Group variants by repeated random maximum-coverage sampling.

    Ties in coverage are resolved by the most frequently observed membership
    pattern and then by the smallest worst candidate-region score.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    options : RandomGroupingOptions | None
        Samples per coverage attempt and maximum number of resampling attempts
        allowed for each remaining variant set.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.
    sampler : GroupingSampler
        Sample data or sampling control in sample-major convention.
    sampler_options : Mapping[str, object] | None
        Keyword options forwarded only to ``sampler``.

    Returns
    -------
    CliqueGroupingResult
        Sample-derived grouping, selected common designs and bounds, and diagnostics.
    """

    if not regions:
        cache = SearchCache()
        return CliqueGroupingResult(
            AssignmentScheme(()), (), (), cache, cache.diagnostics.snapshot()
        )
    _validate_regions(regions)
    settings = options or RandomGroupingOptions()
    generator = np.random.default_rng() if rng is None else rng
    remaining = list(range(len(regions)))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    cache = SearchCache()
    while remaining:
        selected_members: tuple[int, ...] | None = None
        selected_design: FloatArray | None = None
        subset = [regions[index] for index in remaining]
        lower, upper = all_inclusive_bounds(subset)
        for _ in range(settings.maximum_sampling_attempts):
            samples = np.asarray(
                sampler(
                    lower,
                    upper,
                    settings.number_samples,
                    generator,
                    **dict(sampler_options or {}),
                ),
                dtype=np.float64,
            )
            if (
                samples.ndim != 2
                or samples.shape[1] != lower.size
                or samples.shape[0] == 0
                or np.any(~np.isfinite(samples))
                or np.any(samples < lower)
                or np.any(samples > upper)
            ):
                raise ValueError("sampler returned invalid or out-of-bounds designs")
            classifications = [_region_classification(region, samples) for region in subset]
            inside = np.column_stack([entry[0] for entry in classifications])
            scores = np.column_stack([entry[1] for entry in classifications])
            coverage = np.sum(inside, axis=1)
            maximum = int(np.max(coverage))
            cache.diagnostics.design_point_evaluations += samples.shape[0] * len(subset)
            if maximum == 0:
                continue
            candidate_rows = np.flatnonzero(coverage == maximum)
            pattern_counts: dict[tuple[bool, ...], int] = {}
            for candidate_row in candidate_rows:
                key = tuple(bool(value) for value in inside[candidate_row])
                pattern_counts[key] = pattern_counts.get(key, 0) + 1
            pattern = min(
                pattern_counts,
                key=lambda key: (-pattern_counts[key], tuple(not value for value in key)),
            )
            matching = np.asarray(
                [
                    candidate_row
                    for candidate_row in candidate_rows
                    if tuple(inside[candidate_row]) == pattern
                ],
                dtype=np.int64,
            )
            active = np.asarray(pattern, dtype=np.bool_)
            worst_score = np.max(scores[matching][:, active], axis=1)
            selected_row = int(matching[int(np.argmin(worst_score))])
            selected_members = tuple(remaining[index] for index in np.flatnonzero(active).tolist())
            selected_design = samples[selected_row].copy()
            break
        if selected_members is None or selected_design is None:
            raise RuntimeError("random grouping did not find a sample in any remaining region")
        selected_bounds = common_bounds([regions[index] for index in selected_members])
        if selected_bounds is None:
            raise RuntimeError("selected random group has no common bounding region")
        group = len(designs)
        groups[list(selected_members)] = group
        designs.append(selected_design)
        bounds.append(selected_bounds)
        remaining = [index for index in remaining if index not in selected_members]
    return CliqueGroupingResult(
        canonicalize_assignment(groups),
        tuple(designs),
        tuple(bounds),
        cache,
        cache.diagnostics.snapshot(),
    )


def score_compatible_groups(
    regions: Sequence[CandidateRegion],
    *,
    method: ScoreGroupingMethod = ScoreGroupingMethod.EXHAUSTIVE,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
) -> CliqueGroupingResult:
    """Group compatible variants using a selected score-guided algorithm.

    The native exhaustive subset search remains the reliable default.  Select
    :attr:`ScoreGroupingMethod.WORST_INCOMPATIBLE_REMOVAL` for the heuristic that
    removes the worst incompatible variant after each failed search.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    method : ScoreGroupingMethod
        Requested grouping or search strategy name.
    common_design_finder : CommonDesignFinder | None
        Callable used by ``score_compatible_groups`` for common design finder operations.
    common_design_options : CommonDesignOptions | None
        Native common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Scalar or row-aligned score values used for ranking.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations.

    Returns
    -------
    CliqueGroupingResult
        Grouping returned by the selected score-guided method.
    """

    try:
        selected_method = ScoreGroupingMethod(method)
    except ValueError as error:
        raise ValueError(f"unsupported score grouping method: {method!r}") from error
    grouping_function = (
        exhaustive_score_compatible_groups
        if selected_method is ScoreGroupingMethod.EXHAUSTIVE
        else worst_incompatible_score_groups
    )
    return grouping_function(
        regions,
        common_design_finder=common_design_finder,
        common_design_options=common_design_options,
        score_function_factory=score_function_factory,
        cache=cache,
        rng=rng,
    )


def exhaustive_score_compatible_groups(
    regions: Sequence[CandidateRegion],
    *,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
) -> CliqueGroupingResult:
    """Choose the largest feasible remaining shared subset exhaustively.

    Equal-size feasible subsets are ordered lexicographically for
    reproducibility.  This is the improved native algorithm and avoids the
    documented unreliable worst-member deletion rule of the score heuristic.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    common_design_finder : CommonDesignFinder | None
        Callable used by ``exhaustive_score_compatible_groups`` for common design finder operations.
    common_design_options : CommonDesignOptions | None
        Native common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Scalar or row-aligned score values used for ranking.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.

    Returns
    -------
    CliqueGroupingResult
        Exhaustive maximum-feasible-subset grouping with cached search evidence.
    """

    if common_design_finder is not None and common_design_options is not None:
        raise ValueError("provide common_design_finder or common_design_options, not both")
    if score_function_factory is not None and common_design_options is not None:
        raise ValueError(
            "score_function_factory cannot be combined with common_design_options; "
            "put a fixed score_function in the option mapping instead"
        )
    configured_finder = common_design_finder
    if common_design_options is not None:
        configured_finder = common_design_options.bind()

    if not regions:
        working_cache = cache if cache is not None else SearchCache()
        return CliqueGroupingResult(
            AssignmentScheme(()), (), (), working_cache, working_cache.diagnostics.snapshot()
        )
    _validate_regions(regions)
    working_cache = cache if cache is not None else SearchCache()
    generator = np.random.default_rng() if rng is None else rng
    remaining = set(range(len(regions)))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    while remaining:
        ordered = tuple(sorted(remaining))
        selected: tuple[int, ...] | None = None
        common: CommonDesignResult | None = None
        for size in range(len(ordered), 0, -1):
            for members in combinations(ordered, size):
                candidate = _evaluate_common_pattern(
                    regions,
                    members,
                    working_cache,
                    configured_finder,
                    score_function_factory,
                    generator,
                )
                if candidate.feasible and candidate.design is not None:
                    selected, common = members, candidate
                    break
            if selected is not None:
                break
        assert selected is not None and common is not None and common.design is not None
        group = len(designs)
        groups[list(selected)] = group
        designs.append(common.design)
        bounds.append(_result_bounds(common, [regions[index] for index in selected]))
        remaining.difference_update(selected)
    return CliqueGroupingResult(
        canonicalize_assignment(groups),
        tuple(designs),
        tuple(bounds),
        working_cache,
        working_cache.diagnostics.snapshot(),
    )


def worst_incompatible_score_groups(
    regions: Sequence[CandidateRegion],
    *,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
) -> CliqueGroupingResult:
    """Run the worst-member score heuristic with explicit native options.

    Every pass first attempts to share a component among all remaining
    product variants.  When that search is infeasible, the candidate-region
    score at the optimizer's best point is computed separately and the worst
    incompatible product variant is removed before retrying.  Optimizer,
    cumulative-score, constraint, and RNG settings are forwarded through
    ``common_design_options`` without being collapsed.

    This removal heuristic is unreliable.  It uses local search results, proves
    no optimality, and can give incorrect or suboptimal groupings.  Prefer
    :func:`exhaustive_score_compatible_groups`.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    common_design_finder : CommonDesignFinder | None
        Callable used by ``worst_incompatible_score_groups`` for common design finder operations.
    common_design_options : CommonDesignOptions | None
        Native common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Scalar or row-aligned score values used for ranking.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.

    Returns
    -------
    CliqueGroupingResult
        Heuristic grouping, selected common designs and bounds, and diagnostics.
    """

    if common_design_finder is not None and common_design_options is not None:
        raise ValueError("provide common_design_finder or common_design_options, not both")
    if score_function_factory is not None and common_design_options is not None:
        raise ValueError(
            "score_function_factory cannot be combined with common_design_options; "
            "put a fixed score_function in the option mapping instead"
        )
    configured_finder = (
        common_design_options.bind() if common_design_options is not None else common_design_finder
    )
    if not regions:
        working_cache = cache if cache is not None else SearchCache()
        return CliqueGroupingResult(
            AssignmentScheme(()), (), (), working_cache, working_cache.diagnostics.snapshot()
        )
    _validate_regions(regions)
    working_cache = cache if cache is not None else SearchCache()
    generator = np.random.default_rng() if rng is None else rng
    remaining = set(range(len(regions)))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    while remaining:
        selected = tuple(sorted(remaining))
        common: CommonDesignResult | None = None
        while selected:
            common = _evaluate_common_pattern(
                regions,
                selected,
                working_cache,
                configured_finder,
                score_function_factory,
                generator,
            )
            if common.feasible and common.design is not None:
                break
            if len(selected) == 1:
                lower, upper = _region_bounds(regions[selected[0]])
                design = (
                    common.design.copy() if common.design is not None else (lower + upper) / 2.0
                )
                common = CommonDesignResult(True, design, 0.0, common.evaluations, lower, upper)
                working_cache.diagnostics.singleton_fallbacks += 1
                break
            if common.design is None:
                lower, upper = all_inclusive_bounds([regions[index] for index in selected])
                best_design = (lower + upper) / 2.0
            else:
                best_design = common.design
            individual_scores = np.asarray(
                [
                    _region_classification(region=regions[index], designs=best_design[None, :])[1][
                        0
                    ]
                    for index in selected
                ],
                dtype=np.float64,
            )
            worst_position = int(np.argmax(individual_scores))
            selected = selected[:worst_position] + selected[worst_position + 1 :]
        assert selected and common is not None and common.design is not None
        group = len(designs)
        groups[list(selected)] = group
        designs.append(common.design)
        bounds.append(_result_bounds(common, [regions[index] for index in selected]))
        remaining.difference_update(selected)
    return CliqueGroupingResult(
        canonicalize_assignment(groups),
        tuple(designs),
        tuple(bounds),
        working_cache,
        working_cache.diagnostics.snapshot(),
    )


def component_cumulative_score(
    designs: object,
    regions: Sequence[CandidateRegion],
    *,
    use_variant_score: bool = True,
) -> FloatArray:
    """Aggregate candidate-region scores for each supplied design.

    With ``use_variant_score=True``, individual region scores are interpreted
    as deficits and converted using the toolbox's standard good/bad scoring
    rule.  Otherwise the worst region score is returned directly.

    Parameters
    ----------
    designs : object
        Sample-major design values; rows index candidate designs.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    use_variant_score : bool
        Whether to use the standard variant-score transform; ``None`` selects the default.

    Returns
    -------
    FloatArray
        One cumulative score per design row.
    """

    matrix = np.asarray(designs, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or np.any(~np.isfinite(matrix)):
        raise ValueError("designs must be a finite sample-major matrix")
    if not regions:
        raise ValueError("at least one candidate region is required")
    _validate_regions(regions)
    scores = np.column_stack([_region_classification(region, matrix)[1] for region in regions])
    if use_variant_score:
        return deficit_to_label_score(scores)[1]
    return np.max(scores, axis=1)


def validate_component_commonality(
    regions: Sequence[CandidateRegion],
    *,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
) -> CommonalityValidationResult:
    """Evaluate partial commonality patterns level by level with pruning.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    common_design_finder : CommonDesignFinder | None
        Callable used by ``validate_component_commonality`` for common design finder operations.
    common_design_options : CommonDesignOptions | None
        Native common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Scalar or row-aligned score values used for ranking.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.

    Returns
    -------
    CommonalityValidationResult
        Valid and failed sharing patterns, feasible designs and bounds, and cache.
    """

    if common_design_finder is not None and common_design_options is not None:
        raise ValueError("provide common_design_finder or common_design_options, not both")
    if score_function_factory is not None and common_design_options is not None:
        raise ValueError("score_function_factory cannot be combined with common_design_options")
    configured_finder = (
        common_design_options.bind() if common_design_options is not None else common_design_finder
    )
    if not regions:
        working_cache = cache if cache is not None else SearchCache()
        empty_patterns = np.empty((0, 0), dtype=np.bool_)
        empty_values = np.empty((0, 0), dtype=np.float64)
        return CommonalityValidationResult(
            empty_patterns,
            empty_values,
            empty_values,
            empty_values,
            empty_patterns,
            working_cache,
        )
    _validate_regions(regions)
    working_cache = cache if cache is not None else SearchCache()
    generator = np.random.default_rng() if rng is None else rng
    dimension = _region_bounds(regions[0])[0].size
    valid_patterns: list[NDArray[np.bool_]] = []
    failed_patterns: list[NDArray[np.bool_]] = []
    designs: list[FloatArray] = []
    lowers: list[FloatArray] = []
    uppers: list[FloatArray] = []
    current = np.eye(len(regions), dtype=np.bool_)
    for _ in range(1, len(regions) + 1):
        level_valid: list[NDArray[np.bool_]] = []
        for pattern in current:
            members = tuple(np.flatnonzero(pattern).tolist())
            if working_cache.is_failed_superset(members):
                continue
            result = _evaluate_common_pattern(
                regions,
                members,
                working_cache,
                configured_finder,
                score_function_factory,
                generator,
            )
            if not result.feasible or result.design is None:
                failed_patterns.append(pattern.copy())
                continue
            lower, upper = _result_bounds(result, [regions[index] for index in members])
            valid_patterns.append(pattern.copy())
            level_valid.append(pattern.copy())
            designs.append(result.design.copy())
            lowers.append(lower.copy())
            uppers.append(upper.copy())
        if not level_valid:
            break
        current = increase_binary_cardinality(np.vstack(level_valid))
    return CommonalityValidationResult(
        np.vstack(valid_patterns)
        if valid_patterns
        else np.empty((0, len(regions)), dtype=np.bool_),
        np.vstack(designs) if designs else np.empty((0, dimension), dtype=np.float64),
        np.vstack(lowers) if lowers else np.empty((0, dimension), dtype=np.float64),
        np.vstack(uppers) if uppers else np.empty((0, dimension), dtype=np.float64),
        np.vstack(failed_patterns)
        if failed_patterns
        else np.empty((0, len(regions)), dtype=np.bool_),
        working_cache,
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
    """Build component-region and optional user inequality constraints.

    Parameters
    ----------
    designs : object
        Sample-major design values; rows index candidate designs.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    assignment : AssignmentScheme
        Restricted-growth assignment selecting a region group for each variant.
    constraint_function : VariantConstraint | None
        Optional nonpositive-feasible constraint callable.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    use_variant_score : bool
        Whether region membership uses the standard variant-score transform.

    Returns
    -------
    FloatArray
        Nonpositive-feasible constraint matrix aligned with ``designs``.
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
                np.asarray(
                    constraint_function(row, **constraint_kwargs),
                    dtype=np.float64,
                ).reshape(-1)
                for row in block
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
) -> ExhaustiveFamilyResult:
    """Optimize every feasible component-family assignment scheme.

    The continuous cost solver and commonality-search solver have independent
    callbacks and option mappings.  The two cache mappings can likewise be
    supplied independently for reuse across related searches.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        Callable that scores each continuous design and discrete assignment.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    optimizer : BoundedOptimizer | Callable[..., OptimizationResult]
        Bounded B-space optimization strategy.
    optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to the continuous family optimizer.
    assignment_schemes : Sequence[AssignmentScheme] | None
        Schemes to optimize in caller order; ``None`` enumerates every scheme.
    assignment_bounds : Sequence[tuple[object, object]] | None
        Optional lower/upper continuous bounds aligned with ``assignment_schemes``.
    initial_designs : Sequence[object] | None
        Design-variable values in the package's sample-major convention for initial designs.
    constraint_function : VariantConstraint | None
        Optional nonpositive-feasible constraint callable.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    use_variant_score : bool | None
        Whether to use the standard variant-score transform; ``None`` selects the default.
    common_design_finder : CommonDesignFinder | None
        Optional callable that finds a design shared by selected regions.
    common_design_options : CommonDesignOptions | None
        Native common-design search settings used to validate assignments.
    commonality_optimizer : Callable[..., OptimizationResult] | None
        Optional continuous optimizer used only for common-design searches.
    commonality_optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to ``commonality_optimizer``.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    subproblem_optimization_cache : MutableMapping[tuple[int, ...], OptimizationResult] | None
        Mutable cache of subproblem optimization cache reused across subproblems.
    partial_commonality_pattern_cache : MutableMapping[tuple[int, ...], CommonDesignResult] | None
        Reusable common-design results keyed by sorted region-index tuples.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.

    Returns
    -------
    ExhaustiveFamilyResult
        Optimization result including the best design and retained diagnostics.
    """

    if not regions:
        raise ValueError("at least one component candidate region is required")
    _validate_regions(regions)
    schemes = (
        tuple(assignment_schemes)
        if assignment_schemes is not None
        else all_assignment_schemes(len(regions))
    )
    if assignment_bounds is not None and len(assignment_bounds) != len(schemes):
        raise ValueError("assignment_bounds must contain one pair per assignment scheme")
    if initial_designs is not None and len(initial_designs) != len(schemes):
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
    candidates = tuple(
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
                precomputed_initial=(None if initial_designs is None else initial_designs[index]),
            ),
        )
        for index, assignment in enumerate(schemes)
    )
    return ExhaustiveFamilyResult(candidates, working_cache.diagnostics.snapshot())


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

    With no outer solver supplied, an elitist integer GA is used with the
    defaults of ten candidates and one hundred generations.
    Injected three-argument metaheuristics remain fully supported; a mapping
    in ``metaheuristic_options`` is expanded as keyword arguments for them.

    Parameters
    ----------
    cost_function : FamilyCostFunction
        Callable that scores each continuous design and discrete assignment.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    metaheuristic : object
        Assignment-search object or callable used to explore discrete schemes.
    metaheuristic_options : AssignmentGeneticOptions | Mapping[str, object] | None
        Native genetic options or keywords for an injected assignment solver.
    optimizer : BoundedOptimizer | Callable[..., OptimizationResult]
        Bounded B-space optimization strategy.
    optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to the continuous family optimizer.
    constraint_function : VariantConstraint | None
        Optional nonpositive-feasible constraint callable.
    constraint_options : Mapping[str, object] | None
        Keyword options forwarded only to ``constraint_function``.
    use_variant_score : bool | None
        Whether to use the standard variant-score transform; ``None`` selects the default.
    common_design_finder : CommonDesignFinder | None
        Optional callable that finds a design shared by selected regions.
    common_design_options : CommonDesignOptions | None
        Native common-design search settings used to validate assignments.
    commonality_optimizer : Callable[..., OptimizationResult] | None
        Optional continuous optimizer used only for common-design searches.
    commonality_optimizer_options : Mapping[str, object] | None
        Keyword options forwarded only to ``commonality_optimizer``.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    subproblem_optimization_cache : MutableMapping[tuple[int, ...], OptimizationResult] | None
        Mutable cache of subproblem optimization cache reused across subproblems.
    partial_commonality_pattern_cache : MutableMapping[tuple[int, ...], CommonDesignResult] | None
        Reusable common-design results keyed by sorted region-index tuples.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.

    Returns
    -------
    MetaheuristicFamilyResult
        Optimization result including the best design and retained diagnostics.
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
            Candidate assignment chromosome using zero-based region indices.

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
    """Optimize the internal component assignment subproblem."""
    if len(assignment.groups) != len(regions):
        raise ValueError("assignment width must match the number of product variants")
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
            Finite scalar objective or penalized cost for the candidate.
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
    cache.store_subproblem(assignment, result)
    return result


def _run_bounded_optimizer(
    optimizer: BoundedOptimizer | Callable[..., OptimizationResult],
    objective: Callable[[FloatArray], float],
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray] | None,
    options: Mapping[str, object] | None,
) -> OptimizationResult:
    """Run the internal bounded optimizer step."""
    configurable_optimizer = cast(Callable[..., OptimizationResult], optimizer)
    return configurable_optimizer(
        objective,
        initial_design,
        lower_bounds,
        upper_bounds,
        constraint,
        **dict(options or {}),
    )


def _resolve_search_cache(
    cache: SearchCache | None,
    subproblems: MutableMapping[tuple[int, ...], OptimizationResult] | None,
    commonality: MutableMapping[tuple[int, ...], CommonDesignResult] | None,
) -> SearchCache:
    """Resolve search cache from explicit and default inputs."""
    if cache is None:
        return SearchCache(
            common_designs={} if commonality is None else commonality,
            subproblem_optimizations={} if subproblems is None else subproblems,
        )
    if subproblems is not None and subproblems is not cache.subproblem_optimizations:
        raise ValueError("subproblem_optimization_cache must be the mapping owned by cache")
    if commonality is not None and commonality is not cache.common_designs:
        raise ValueError("partial_commonality_pattern_cache must be the mapping owned by cache")
    return cache


def _configured_subproblem_finder(
    finder: CommonDesignFinder | None,
    options: CommonDesignOptions | None,
    optimizer: Callable[..., OptimizationResult] | None,
    optimizer_options: Mapping[str, object] | None,
    constraint_function: VariantConstraint | None,
    constraint_options: Mapping[str, object] | None,
    use_variant_score: bool,
    rng: np.random.Generator,
) -> CommonDesignFinder | None:
    """Configure subproblem finder for the current workflow."""
    if finder is not None:
        if options is not None or optimizer is not None or optimizer_options is not None:
            raise ValueError(
                "an injected common_design_finder cannot be combined with commonality options"
            )
        return finder
    settings = options or CommonDesignOptions()
    configured = CommonDesignOptions(
        known_designs=settings.known_designs,
        score_function=settings.score_function,
        check_existing_samples=settings.check_existing_samples,
        stop_when_existing_feasible=settings.stop_when_existing_feasible,
        check_score_optimization=settings.check_score_optimization,
        score_optimizer=optimizer if optimizer is not None else settings.score_optimizer,
        score_optimizer_options=(
            optimizer_options if optimizer_options is not None else settings.score_optimizer_options
        ),
        use_variant_score=use_variant_score,
        constraint_function=constraint_function,
        constraint_options=constraint_options,
        rng=rng if settings.rng is None else settings.rng,
        maximum_iterations=settings.maximum_iterations,
    )
    return configured.bind()


def _evaluate_common_pattern(
    regions: Sequence[CandidateRegion],
    members: tuple[int, ...],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
) -> CommonDesignResult:
    """Evaluate one internal candidate while preserving sample-major shape."""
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


def _select_feasible_clique(
    regions: Sequence[CandidateRegion],
    remaining: tuple[int, ...],
    compatibility: NDArray[np.bool_],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
    method: CliqueSelectionMethod,
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Select feasible clique using validated indices or policy options."""
    if method is CliqueSelectionMethod.REPEAT_SEARCH:
        for size in range(len(remaining), 0, -1):
            for members in combinations(remaining, size):
                if size > 1 and not all(
                    compatibility[first, second] for first, second in combinations(members, 2)
                ):
                    continue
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
    elif method is CliqueSelectionMethod.PURE_BACKTRACKING:
        return _pure_backtracking_clique(
            regions,
            remaining,
            compatibility,
            cache,
            common_design_finder,
            score_function_factory,
            rng,
        )
    else:
        return _depth_level_clique(
            regions,
            remaining,
            compatibility,
            cache,
            common_design_finder,
            score_function_factory,
            rng,
        )
    singleton = (remaining[0],)
    fallback = cache.get_common_design(singleton)
    if fallback is None:
        fallback = CommonDesignResult(False, None, np.inf, 0)
    return singleton, fallback


def _greedy_clique(
    remaining: tuple[int, ...],
    compatibility: NDArray[np.bool_],
) -> tuple[int, ...]:
    """Run the greedy clique clique-search strategy."""
    degrees = {index: int(np.sum(compatibility[index, list(remaining)])) for index in remaining}
    seed = min(remaining, key=lambda index: (-degrees[index], index))
    clique = [seed]
    candidates = sorted(
        (index for index in remaining if index != seed),
        key=lambda index: (-degrees[index], index),
    )
    for candidate in candidates:
        if all(compatibility[candidate, member] for member in clique):
            clique.append(candidate)
    return tuple(clique)


def _pure_backtracking_clique(
    regions: Sequence[CandidateRegion],
    remaining: tuple[int, ...],
    compatibility: NDArray[np.bool_],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Run the pure backtracking clique clique-search strategy."""
    clique = _greedy_clique(remaining, compatibility)
    while clique:
        result = _evaluate_common_pattern(
            regions,
            tuple(sorted(clique)),
            cache,
            common_design_finder,
            score_function_factory,
            rng,
        )
        if result.feasible:
            return tuple(sorted(clique)), result
        cache.diagnostics.backtracking_steps += 1
        clique = clique[:-1]
    singleton = (remaining[0],)
    fallback = cache.get_common_design(singleton)
    if fallback is None:
        fallback = CommonDesignResult(False, None, np.inf, 0)
    return singleton, fallback


def _depth_level_clique(
    regions: Sequence[CandidateRegion],
    remaining: tuple[int, ...],
    compatibility: NDArray[np.bool_],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Run the depth level clique clique-search strategy."""
    clique = _greedy_clique(remaining, compatibility)
    seed = clique[0]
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
    constraint_options: Mapping[str, object] | None,
    use_variant_score: bool,
) -> Callable[[FloatArray], FloatArray]:
    """Compute internal component constraint data."""
    dimension = _region_bounds(regions[0])[0].size
    constraint_kwargs = dict(constraint_options or {})

    def evaluate(design: FloatArray) -> FloatArray:
        """Evaluate candidate data using the enclosing workflow contract.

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
            score = component_cumulative_score(
                block[None, :],
                [regions[member] for member in members],
                use_variant_score=use_variant_score,
            )
            violations.append(float(score[0]))
            if constraint_function is not None:
                extra = np.asarray(
                    constraint_function(block, **constraint_kwargs),
                    dtype=np.float64,
                ).reshape(-1)
                violations.extend(float(value) for value in extra)
        return np.asarray(violations, dtype=np.float64)

    return evaluate


def _validated_optimization_result(
    result: OptimizationResult,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: Callable[[FloatArray], FloatArray],
) -> OptimizationResult:
    """Validate an injected optimizer result before using its design and cost."""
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
    """Construct internal assignment from metaheuristic data."""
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
    """Extract bounds from an optimization result."""
    if result.lower_bounds is not None and result.upper_bounds is not None:
        return result.lower_bounds, result.upper_bounds
    bounds = common_bounds(regions)
    if bounds is None:
        raise ValueError("feasible common design has no common bounding box")
    return bounds


def _find_common_design_with_options(
    regions: Sequence[CandidateRegion],
    options: CommonDesignOptions,
) -> CommonDesignResult:
    """Find common design with options for the current candidate data."""
    return find_common_design(
        regions,
        known_designs=options.known_designs,
        score_function=options.score_function,
        check_existing_samples=options.check_existing_samples,
        stop_when_existing_feasible=options.stop_when_existing_feasible,
        check_score_optimization=options.check_score_optimization,
        score_optimizer=options.score_optimizer,
        score_optimizer_options=options.score_optimizer_options,
        use_variant_score=options.use_variant_score,
        constraint_function=options.constraint_function,
        constraint_options=options.constraint_options,
        rng=options.rng,
        maximum_iterations=options.maximum_iterations,
    )


def _region_classification(
    region: CandidateRegion,
    designs: FloatArray,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Return normalized classification data for a candidate region."""
    candidate: Any = region
    if hasattr(candidate, "classify"):
        result = candidate.classify(designs)
        if hasattr(result, "is_inside") and hasattr(result, "score"):
            inside = np.asarray(result.is_inside, dtype=np.bool_).reshape(-1)
            score = np.asarray(result.score, dtype=np.float64).reshape(-1)
        elif isinstance(result, tuple) and len(result) >= 2:
            inside = np.asarray(result[0], dtype=np.bool_).reshape(-1)
            score = np.asarray(result[1], dtype=np.float64).reshape(-1)
        else:
            raise TypeError("region classify() must return membership and score")
    elif hasattr(candidate, "contains"):
        inside = np.asarray(candidate.contains(designs), dtype=np.bool_).reshape(-1)
        lower, upper = _region_bounds(region)
        scale = np.maximum(upper - lower, np.finfo(np.float64).eps)
        envelope_score = np.max(
            np.maximum((lower - designs) / scale, (designs - upper) / scale),
            axis=1,
        )
        score = np.where(inside, np.minimum(envelope_score, 0.0), np.maximum(envelope_score, 1.0))
    else:
        raise TypeError("candidate regions must expose contains() or classify()")
    if inside.shape != (designs.shape[0],) or score.shape != inside.shape:
        raise ValueError("candidate region returned invalid classification arrays")
    return inside, score


def _candidate_matrix(value: object, dimension: int, name: str) -> FloatArray:
    """Construct or evaluate internal matrix data."""
    candidates = np.asarray(value, dtype=np.float64)
    if candidates.size == 0:
        return np.empty((0, dimension), dtype=np.float64)
    if candidates.ndim == 1:
        candidates = candidates[None, :]
    if candidates.ndim != 2 or candidates.shape[1] != dimension or np.any(~np.isfinite(candidates)):
        raise ValueError(f"{name} must be a finite sample-major matrix")
    return candidates


def _candidate_vector(value: object, size: int, name: str) -> FloatArray:
    """Construct or evaluate internal vector data."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or vector.size != size or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return vector


def _region_existing_samples(region: CandidateRegion, dimension: int) -> FloatArray:
    """Return active rows, falling back to an exposed definition."""

    candidate: Any = region
    active = getattr(candidate, "active_design", None)
    if callable(active):
        active = active()
    if active is not None:
        samples = _candidate_matrix(active, dimension, "region active_design")
        if samples.shape[0]:
            return samples

    definition = getattr(candidate, "definition", None)
    if (
        definition is not None
        and hasattr(definition, "samples")
        and hasattr(definition, "is_inside")
    ):
        samples = _candidate_matrix(definition.samples, dimension, "region definition samples")
        inside = np.asarray(definition.is_inside, dtype=np.bool_).reshape(-1)
        if inside.shape != (samples.shape[0],):
            raise ValueError("region definition labels must match its samples")
        return samples[inside]
    return np.empty((0, dimension), dtype=np.float64)


def _constraint_values(value: object) -> FloatArray:
    """Build or evaluate internal optimizer constraints."""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("constraint tuple must contain inequality and equality values")
        inequality = np.asarray(value[0], dtype=np.float64).reshape(-1)
        equality = np.asarray(value[1], dtype=np.float64).reshape(-1)
        result = np.concatenate((inequality, np.abs(equality) - 1e-8))
    else:
        result = np.asarray(value, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(result)):
        raise ValueError("constraint_function must return finite values")
    return result


def _region_bounds(region: CandidateRegion) -> tuple[FloatArray, FloatArray]:
    """Return normalized bounds data for a candidate region."""
    candidate: Any = region
    if hasattr(candidate, "lower_bounds") and hasattr(candidate, "upper_bounds"):
        lower = np.asarray(candidate.lower_bounds, dtype=np.float64)
        upper = np.asarray(candidate.upper_bounds, dtype=np.float64)
    elif hasattr(candidate, "bounds"):
        lower = np.asarray(candidate.bounds.lower, dtype=np.float64)
        upper = np.asarray(candidate.bounds.upper, dtype=np.float64)
    else:
        raise TypeError("candidate regions must expose bounds or lower/upper_bounds")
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
    """Validate regions and raise on contract violations."""
    dimension: int | None = None
    for region in regions:
        lower, _ = _region_bounds(region)
        if dimension is None:
            dimension = lower.size
        elif lower.size != dimension:
            raise ValueError("all candidate regions must have the same dimension")
