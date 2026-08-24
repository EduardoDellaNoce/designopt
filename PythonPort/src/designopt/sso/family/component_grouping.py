"""Sampling and clique grouping strategies for component product families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray
from designopt.sso.family.assignment_enumeration import canonicalize_assignment
from designopt.sso.family.assignment_models import AssignmentScheme
from designopt.sso.family.component_feasibility import (
    CommonDesignFinder,
    CommonDesignOptions,
    ScoreFunction,
)
from designopt.sso.family.component_regions import (
    CandidateRegion,
    _region_bounds,
    _region_classification,
    _validate_regions,
    all_inclusive_bounds,
    common_bounds,
)
from designopt.sso.family.component_results import CliqueGroupingResult
from designopt.sso.family.component_search import _evaluate_common_pattern, _result_bounds
from designopt.sso.family.search_state import CommonDesignResult, SearchCache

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
            potentially_compatible = not result.certified_infeasible
            compatibility[first, second] = potentially_compatible
            compatibility[second, first] = potentially_compatible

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
