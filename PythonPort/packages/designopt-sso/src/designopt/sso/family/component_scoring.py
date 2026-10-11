"""Group component-family variants using region scores and intersection searches.

The functions validate sharing patterns and return groups with common-design witnesses.
A failed subset can reject its supersets only when infeasibility is proven. A search miss remains
unresolved.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray
from designopt.sso.family.assignment_enumeration import (
    DEFAULT_MAXIMUM_PATTERNS,
    _commonality_pattern_count_with_limit,
    _validate_work_limit,
    increase_binary_cardinality,
)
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
)
from designopt.sso.family.component_results import (
    CliqueGroupingResult,
    CommonalityValidationResult,
    _canonical_group_evidence,
)
from designopt.sso.family.component_search import (
    _bind_common_cache,
    _evaluate_common_pattern,
    _result_bounds,
)
from designopt.sso.family.search_state import CommonDesignResult, SearchCache


class ScoreGroupingMethod(StrEnum):
    """Algorithms available for score-guided component grouping.

    Choose exhaustive subset search or score-based member removal. Both approaches seek verified
    common designs, but their candidate subset choices differ.
    """

    EXHAUSTIVE = "exhaustive"
    WORST_INCOMPATIBLE_REMOVAL = "worst-incompatible-removal"


def score_compatible_groups(
    regions: Sequence[CandidateRegion],
    *,
    method: ScoreGroupingMethod = ScoreGroupingMethod.EXHAUSTIVE,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> CliqueGroupingResult:
    """Group compatible variants using a selected score-guided algorithm.

    Dispatch to the selected grouping algorithm. Each accepted group has a common-design witness;
    the method controls subset selection rather than the feasibility input and result rules.

    The default checks subsets exhaustively. Select
    :attr:`ScoreGroupingMethod.WORST_INCOMPATIBLE_REMOVAL` for the heuristic that
    removes the worst incompatible variant after each failed search.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    method : ScoreGroupingMethod
        Requested grouping or search strategy name.
    common_design_finder : CommonDesignFinder | None
        Optional function that searches for a design inside every selected region and returns its
        feasibility status.
    common_design_options : CommonDesignOptions | None
        Built-in Python common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Optional function that receives group member indices and returns that group's design-scoring
        function.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state.
    maximum_patterns : int | None, default=100000
        Conservative subset-query cap for exhaustive grouping; ``None`` disables the guard.
        The member-removal method validates this option but does not use it to cap its search.

    Returns
    -------
    CliqueGroupingResult
        Grouping returned by the selected score-guided method.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Region data, conflicting search inputs, or a claimed witness is invalid.
    OverflowError
        The exhaustive subset-work estimate exceeds maximum_patterns.
    """

    try:
        selected_method = ScoreGroupingMethod(method)
    except ValueError as error:
        raise ValueError(f"unsupported score grouping method: {method!r}") from error
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    if selected_method is ScoreGroupingMethod.EXHAUSTIVE:
        return exhaustive_score_compatible_groups(
            regions,
            common_design_finder=common_design_finder,
            common_design_options=common_design_options,
            score_function_factory=score_function_factory,
            cache=cache,
            rng=rng,
            maximum_patterns=maximum_patterns,
        )
    return worst_incompatible_score_groups(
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
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> CliqueGroupingResult:
    """Choose the largest witnessed remaining shared subset by exhaustive subset search.

    Check remaining subsets from largest to smallest and accept the first verified feasible subset.
    Repeat after removing its members. Each pass selects the largest subset witnessed by its finder.
    If common-design searches miss feasible points, larger feasible subsets can be overlooked.
    This rule does not prove a globally minimum cover.

    Check equal-size subsets in lexicographic order for reproducible selection.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    common_design_finder : CommonDesignFinder | None
        Optional function that searches for a design inside every selected region and returns its
        feasibility status.
    common_design_options : CommonDesignOptions | None
        Built-in Python common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Optional function that receives group member indices and returns that group's design-scoring
        function.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.
    maximum_patterns : int | None, default=100000
        Cap on the conservative query bound ``2**(n_variants + 1) - n_variants - 2``.
        This covers all shrinking-remainder passes before search work starts.
        ``None`` disables this guard; it does not cap design-row work inside the finder.

    Returns
    -------
    CliqueGroupingResult
        Exhaustive largest-witnessed-subset grouping with cached search evidence.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Region data, conflicting search inputs, or a claimed witness is invalid.
        The search cannot establish a feasible cover.
    OverflowError
        The subset-work estimate exceeds maximum_patterns.
    """

    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    _commonality_pattern_count_with_limit(
        len(regions) + 1,
        exclude_singletons=True,
        maximum_patterns=maximum_patterns,
        operation="exhaustive compatible-subset grouping",
    )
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
    _bind_common_cache(working_cache, regions, configured_finder, score_function_factory)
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
        if selected is None or common is None or common.design is None:
            raise ValueError("common_design search could not establish a feasible cover")
        group = len(designs)
        groups[list(selected)] = group
        designs.append(common.design)
        bounds.append(_result_bounds(common, [regions[index] for index in selected]))
        remaining.difference_update(selected)
    return CliqueGroupingResult(
        *_canonical_group_evidence(groups, designs, bounds),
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
    """Run the score heuristic with explicit built-in Python options.

    Attempt a common design for the remaining variants. If the attempt fails, rank variants at the
    returned design. If no design is available, use the midpoint of their all-inclusive bounding
    envelope.
    This envelope uses the smallest lower bound and largest upper bound in each coordinate.
    Remove the variant with the largest individual region score and retry.
    Tied largest scores remove the first selected variant, in ascending original variant-index
    order.

    The envelope midpoint can lie outside every selected region. It supplies only a heuristic
    ranking.
    Direct cross-region score comparisons require comparable score scales.
    A larger scale can determine removal independently of the difficulty of sharing a component.
    This heuristic can discard a useful member because one unsuccessful search does not prove
    infeasibility.

    Every pass first attempts to share a component among all remaining product variants.
    Optimizer, cumulative-score, constraint, and random number generator (RNG) settings are
    forwarded
    through ``common_design_options`` without being collapsed.

    This removal heuristic is unreliable.  It uses local search results, proves
    no optimality, and can give incorrect or suboptimal groupings.  Prefer
    :func:`exhaustive_score_compatible_groups`.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    common_design_finder : CommonDesignFinder | None
        Optional function that searches for a design inside every selected region and returns its
        feasibility status.
    common_design_options : CommonDesignOptions | None
        Built-in Python common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Optional function that receives group member indices and returns that group's design-scoring
        function.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.

    Returns
    -------
    CliqueGroupingResult
        Heuristic grouping, selected common designs and bounds, and diagnostics.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Region data, conflicting search inputs, or a claimed witness is invalid.
        The search cannot establish a feasible singleton.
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
    _bind_common_cache(working_cache, regions, configured_finder, score_function_factory)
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
                raise ValueError("common_design search could not establish a feasible singleton")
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
        *_canonical_group_evidence(groups, designs, bounds),
        working_cache,
        working_cache.diagnostics.snapshot(),
    )


def validate_component_commonality(
    regions: Sequence[CandidateRegion],
    *,
    common_design_finder: CommonDesignFinder | None = None,
    common_design_options: CommonDesignOptions | None = None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | None = None,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> CommonalityValidationResult:
    """Evaluate partial commonality patterns level by level with pruning.

    Test sharing patterns in increasing size. A proven-infeasible subset permits skipping its
    supersets because adding regions cannot enlarge an intersection. A search miss provides no such
    proof.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    common_design_finder : CommonDesignFinder | None
        Optional function that searches for a design inside every selected region and returns its
        feasibility status.
    common_design_options : CommonDesignOptions | None
        Built-in Python common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Optional function that receives group member indices and returns that group's design-scoring
        function.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.
    maximum_patterns : int | None, default=100000
        Cap on the possible nonempty subsets, ``2**n_variants - 1``, checked before pruning.
        ``None`` disables the guard. Actual finder calls can be fewer through pruning and caching.

    Returns
    -------
    CommonalityValidationResult
        Witnessed feasible patterns and certified-infeasible patterns, with aligned designs,
        bounds, and cache. Search misses appear in neither pattern array.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Region data, conflicting search inputs, or a claimed witness is invalid.
    OverflowError
        The subset-work estimate exceeds maximum_patterns.
    """

    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    _commonality_pattern_count_with_limit(
        len(regions),
        exclude_singletons=False,
        maximum_patterns=maximum_patterns,
        operation="component commonality validation",
    )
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
    _bind_common_cache(working_cache, regions, configured_finder, score_function_factory)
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
                if result.certified_infeasible:
                    failed_patterns.append(pattern.copy())
                else:
                    level_valid.append(pattern.copy())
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
