"""Group product variants that have a verified common component design.

Random sampling counts observed compatible subsets. Clique search uses pairwise compatibility and
checks group intersections.
Pairwise compatibility alone cannot prove a common design for the complete group.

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
from designopt.sso.family.assignment_models import AssignmentScheme
from designopt.sso.family.component_feasibility import (
    CommonDesignFinder,
    CommonDesignOptions,
    ScoreFunction,
)
from designopt.sso.family.component_regions import (
    CandidateRegion,
    _region_classification,
    _validate_regions,
    all_inclusive_bounds,
    common_bounds,
)
from designopt.sso.family.component_results import CliqueGroupingResult, _canonical_group_evidence
from designopt.sso.family.component_search import (
    _bind_common_cache,
    _evaluate_common_pattern,
    _result_bounds,
)
from designopt.sso.family.search_state import CommonDesignResult, SearchCache
from designopt.sso.family.work import GroupingLimitReachedError, GroupingWorkPlan, GroupingWorkState
from designopt.sso.regions.base import RegionQuery

GroupingSampler = Callable[..., FloatArray]


def uniform_grouping_sampler(
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    number_samples: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw uniform samples for random product-family grouping.

    Sample each bounded coordinate independently with constant probability density.
    The resulting rows cover the envelope statistically; they do not certify a region intersection.

    Parameters
    ----------
    lower_bounds : FloatArray
        One lower limit or an array that broadcasts to the data shape.
    upper_bounds : FloatArray
        One upper limit or an array that broadcasts to the data shape.
    number_samples : int
        Number of independent designs to draw; determines the first dimension
        of the returned array with one sample per row.
    rng : np.random.Generator
        Random generator used for sampling. Sampling advances its state.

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
    """Select compatible subsets for common-design verification.

    A clique is a graph subset whose members are all pairwise connected. The modes choose which such
    subsets receive geometric searches. A feasible common-design witness is required before a group
    is accepted.
    """

    AUTO = "auto"
    PURE_BACKTRACKING = "pure-backtracking"
    DEPTH_LEVEL = "depth-level"
    REPEAT_SEARCH = "repeat-search"


@dataclass(frozen=True, slots=True)
class CliqueSearchOptions:
    """Selection method and automatic problem-size thresholds.

    Automatic mode uses the original input variant count. Defaults select repeat search through
    eight variants, depth-level search through thirty, and pure backtracking above thirty.
    Repeat search considers more subsets. The other modes restrict candidates to a greedy clique
    and can return more groups. None guarantees a globally minimum cover.
    Pattern and finder-call limits count separate operations. Cached queries consume only the
    pattern limit.

    Attributes
    ----------
    method : CliqueSelectionMethod
        Requested strategy. Repeat search tests pairwise-eligible subsets largest first.
        Depth-level search tests seed-preserving subsets of one greedy clique, largest first.
        Pure backtracking repeatedly removes its last-added member. AUTO selects by variant count.
    auto_repeat_search_maximum_variants : int
        Largest variant count assigned to repeat search in AUTO mode.
    auto_depth_level_maximum_variants : int
        Largest variant count assigned to depth-level search by AUTO.
    maximum_pattern_checks : int | None
        Hard cap including cached pattern queries; None is unrestricted.
    maximum_common_design_evaluations : int | None
        Hard cap on actual finder invocations, excluding cached results.
    cancellation : callable or None
        Cooperative zero-argument predicate checked before owned work.
    maximum_work_bytes : int | None
        Optional cap on the retained byte-valued compatibility matrix.

    Raises
    ------
    TypeError
        cancellation is not callable or None.
    ValueError
        The method, count thresholds, or operation caps are invalid.
    """

    method: CliqueSelectionMethod = CliqueSelectionMethod.AUTO
    auto_repeat_search_maximum_variants: int = 8
    auto_depth_level_maximum_variants: int = 30
    maximum_pattern_checks: int | None = None
    maximum_common_design_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None
    maximum_work_bytes: int | None = None

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        for name in (
            "maximum_pattern_checks",
            "maximum_common_design_evaluations",
            "maximum_work_bytes",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        object.__setattr__(self, "method", CliqueSelectionMethod(self.method))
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
            Number of product variants that need a common-component grouping.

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

    Sampling searches for designs inside many remaining regions at once. Row-region classification
    limits bound membership work, while byte estimates bound owned temporary arrays.

    Attributes
    ----------
    number_samples : int
        Number of random designs sampled per grouping attempt.
    maximum_sampling_attempts : int
        Maximum resampling attempts before grouping terminates.
    maximum_classification_cells : int | None
        Hard cap on sampled row-region membership evaluations.
    maximum_work_bytes : int | None
        Conservative peak estimate cap for owned samples and score arrays.
    cancellation : callable or None
        Cooperative zero-argument predicate; cancelled work returns a partial cover.

    Raises
    ------
    TypeError
        cancellation is not callable or None.
    ValueError
        Sample counts, attempts, or operation caps are invalid.
    """

    number_samples: int = 10_000
    maximum_sampling_attempts: int = 5
    maximum_classification_cells: int | None = None
    maximum_work_bytes: int | None = None
    cancellation: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        for name in ("maximum_classification_cells", "maximum_work_bytes"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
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
    """Build verified groups with the automatic clique-selection policy.

    Select a verified subset, remove its members, and repeat on the remaining variants.
    Use repeat search through eight variants, seed-preserving depth-level search through thirty,
    and greedy-clique shortening above thirty. These defaults use the original input count.
    Repeat search tests eligible subsets from largest to smallest.
    The other modes restrict their candidates to one greedy clique.
    A common-design witness establishes joint feasibility.
    Pairwise compatibility alone is insufficient.
    Finite common-design searches can miss feasible subsets.
    The result need not be a largest group or a minimum cover.

    Pairwise compatibility alone is insufficient for nonconvex regions, so
    every proposed group is verified with :func:`find_common_design`.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Optional function that receives group member indices and returns that group's design-scoring
        function.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state.

    Returns
    -------
    tuple[AssignmentScheme, tuple[FloatArray, ...]]
        Canonical variant assignment and one feasible common design per group.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Region data, conflicting search inputs, or a claimed witness is invalid.
        A common-design search cannot establish a feasible singleton.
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
    """Cover variants with repeatable feasible cliques and backtracking.

    Build a pairwise compatibility graph, then select subsets using the requested search mode.
    Independently verify their common designs. A feasible clique cover need not minimize the total
    number of groups.

    Repeat search tests pairwise-eligible remaining subsets, largest first and lexically within each
    size. Depth-level search tests largest-first subsets of one greedy clique while retaining its
    seed. Its same-size order follows the greedy member order. Pure backtracking tests that clique,
    then repeatedly removes the last-added member. Restricting candidates saves work but can produce
    more groups. Automatic defaults use repeat search through eight input variants, depth-level
    through thirty, and pure backtracking above thirty. The original input count selects the mode.

    Graph vertices represent variants. Edges connect pairs that have a witness or remain unresolved.
    Degree counts a vertex's edges. Witnessed pairs rank before unresolved pairs when selecting the
    seed and extending a greedy clique. The seed is the first variant selected for a proposed group.
    Pairwise intersections need not give a common intersection for the whole group. Each accepted
    group therefore needs a verified common design. A finite search can miss a feasible subset.
    Backtracking removes or replaces group members when no shared design is verified.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    score_function_factory : Callable[[tuple[int, ...]], ScoreFunction] | None
        Optional function that receives group member indices and returns that group's design-scoring
        function.
    common_design_finder : CommonDesignFinder | None
        Optional function that searches for a design inside every selected region and returns its
        feasibility status.
    common_design_options : CommonDesignOptions | None
        Built-in Python common-design search configuration; mutually exclusive with
        ``common_design_finder``.
    cache : SearchCache | None
        Search cache shared across compatible subproblems.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.
    options : CliqueSearchOptions | None
        Clique selection method and variant-count thresholds used to resolve
        automatic repeat, depth-level, or pure-backtracking search.

    Returns
    -------
    CliqueGroupingResult
        Clique-cover assignment, common designs and bounds, cache, and diagnostics.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Region data, conflicting search inputs, or a claimed witness is invalid.
        The search cannot establish a feasible singleton, or planned bytes exceed their cap.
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
    _bind_common_cache(working_cache, regions, configured_finder, score_function_factory)
    generator = np.random.default_rng() if rng is None else rng
    method = settings.resolve(len(regions))
    plan = GroupingWorkPlan.for_variants(len(regions))
    if (
        settings.maximum_work_bytes is not None
        and plan.retained_geometry_bytes > settings.maximum_work_bytes
    ):
        raise ValueError("grouping exceeds maximum_work_bytes")
    work = GroupingWorkState(
        settings.maximum_pattern_checks,
        settings.maximum_common_design_evaluations,
        settings.cancellation,
    )
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    termination = "complete"
    compatibility = np.zeros((len(regions), len(regions)), dtype=np.uint8)
    try:
        for first in range(len(regions)):
            for second in range(first + 1, len(regions)):
                result = _evaluate_common_pattern(
                    regions,
                    (first, second),
                    working_cache,
                    configured_finder,
                    score_function_factory,
                    generator,
                    work,
                )
                edge = 2 if result.feasible else int(not result.certified_infeasible)
                compatibility[first, second] = edge
                compatibility[second, first] = edge

        remaining = set(range(len(regions)))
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
                work,
            )
            if common.feasible and common.design is not None:
                design = common.design
                common_lower, common_upper = _result_bounds(
                    common,
                    [regions[index] for index in members],
                )
            else:
                raise ValueError("common_design search could not establish a feasible singleton")
            group_index = len(designs)
            groups[list(members)] = group_index
            designs.append(design)
            bounds.append((common_lower, common_upper))
            remaining.difference_update(members)
    except GroupingLimitReachedError as error:
        termination = str(error)
    covered = tuple(np.flatnonzero(groups >= 0).tolist())
    unresolved = tuple(np.flatnonzero(groups < 0).tolist())
    assignment, canonical_designs, canonical_bounds = _canonical_group_evidence(
        groups[list(covered)], designs, bounds
    )
    working_cache.diagnostics.requested_method = settings.method.value
    working_cache.diagnostics.selected_method = method.value
    working_cache.diagnostics.number_product_variants = len(regions)
    working_cache.diagnostics.number_component_variants = assignment.number_of_groups
    working_cache.diagnostics.elapsed_seconds = perf_counter() - started
    return CliqueGroupingResult(
        assignment,
        canonical_designs,
        canonical_bounds,
        working_cache,
        working_cache.diagnostics.snapshot(),
        variant_indices=covered,
        unresolved_variants=unresolved,
        termination_reason=termination,
        work_plan=plan,
        pattern_checks=work.pattern_checks,
        common_design_searches=work.common_design_evaluations,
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

    Sample from the envelope of remaining regions and rank the observed membership patterns. Choose
    a pattern with maximum coverage, then remove its variants and repeat. A finite sample miss does
    not prove an empty intersection.

    Ties in coverage are resolved by the most frequently observed membership
    pattern and then by the smallest worst candidate-region score.
    A remaining tie prefers membership in the earliest remaining variant.
    Within the selected pattern, choose the row with the smallest worst member score.
    The first sample row breaks an equal-score tie.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    options : RandomGroupingOptions | None
        Samples per coverage attempt and maximum number of resampling attempts
        allowed for each remaining variant set.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state. If omitted, create a new
        generator without a specified seed.
    sampler : GroupingSampler
        Function that returns exactly number_samples full design rows within
        the supplied bounds. Returned row count is checked before classification.
    sampler_options : Mapping[str, object] | None
        Keyword options forwarded only to ``sampler``.

    Returns
    -------
    CliqueGroupingResult
        Sample-derived grouping, selected common designs and bounds, and diagnostics.

    Raises
    ------
    TypeError
        A region lacks the required bounds or membership capabilities.
    ValueError
        Region data or the sampler batch is invalid, or planned bytes exceed maximum_work_bytes.
    RuntimeError
        Sampling finds no witness after all attempts, or the selected group has no common bounds.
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
    plan = GroupingWorkPlan.for_random(
        len(regions),
        regions[0].bounds.dimension
        if isinstance(regions[0], RegionQuery)
        else regions[0].lower_bounds.size,
        settings.number_samples,
        settings.maximum_sampling_attempts,
    )
    if (
        settings.maximum_work_bytes is not None
        and plan.peak_work_bytes > settings.maximum_work_bytes
    ):
        raise ValueError("random grouping exceeds maximum_work_bytes")
    termination = "complete"
    while remaining:
        selected_members: tuple[int, ...] | None = None
        selected_design: FloatArray | None = None
        subset = [regions[index] for index in remaining]
        lower, upper = all_inclusive_bounds(subset)
        for _ in range(settings.maximum_sampling_attempts):
            if settings.cancellation is not None and settings.cancellation():
                termination = "cancelled"
                break
            required = settings.number_samples * len(subset)
            if (
                settings.maximum_classification_cells is not None
                and cache.diagnostics.design_point_evaluations + required
                > settings.maximum_classification_cells
            ):
                termination = "classification-budget-exhausted"
                break
            raw_samples: object = sampler(
                lower,
                upper,
                settings.number_samples,
                generator,
                **dict(sampler_options or {}),
            )
            # Check batch dimensions before any library-owned float conversion.
            expected_shape = (settings.number_samples, lower.size)
            shape = getattr(raw_samples, "shape", None)
            if (
                shape is None
                and isinstance(raw_samples, Sequence)
                and len(raw_samples) == settings.number_samples
                and all(
                    isinstance(row, (Sequence, np.ndarray))
                    and len(row) == lower.size
                    and all(
                        np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0)
                        for value in row
                    )
                    for row in raw_samples
                )
            ):
                shape = expected_shape
            if shape != expected_shape:
                raise ValueError(
                    "sampler must return number_samples design rows of the requested width"
                )
            samples = np.asarray(raw_samples, dtype=np.float64)
            if (
                samples.ndim != 2
                or samples.shape[1] != lower.size
                or samples.shape[0] != settings.number_samples
                or np.any(~np.isfinite(samples))
                or np.any(samples < lower)
                or np.any(samples > upper)
            ):
                raise ValueError("sampler must return number_samples finite in-bounds design rows")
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
            pattern_best_scores: dict[tuple[bool, ...], float] = {}
            for candidate_row in candidate_rows:
                key = tuple(bool(value) for value in inside[candidate_row])
                pattern_counts[key] = pattern_counts.get(key, 0) + 1
                worst = float(np.max(scores[candidate_row, inside[candidate_row]]))
                pattern_best_scores[key] = min(pattern_best_scores.get(key, np.inf), worst)
            pattern = min(
                pattern_counts,
                key=lambda key: (
                    -pattern_counts[key],
                    pattern_best_scores[key],
                    tuple(not value for value in key),
                ),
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
            if termination != "complete":
                break
            raise RuntimeError("random grouping did not find a sample in any remaining region")
        selected_bounds = common_bounds([regions[index] for index in selected_members])
        if selected_bounds is None:
            raise RuntimeError("selected random group has no common bounding region")
        group = len(designs)
        groups[list(selected_members)] = group
        designs.append(selected_design)
        bounds.append(selected_bounds)
        remaining = [index for index in remaining if index not in selected_members]
    covered = tuple(np.flatnonzero(groups >= 0).tolist())
    return CliqueGroupingResult(
        *_canonical_group_evidence(groups[list(covered)], designs, bounds),
        cache,
        cache.diagnostics.snapshot(),
        variant_indices=covered,
        unresolved_variants=tuple(np.flatnonzero(groups < 0).tolist()),
        termination_reason=termination,
        work_plan=plan,
    )


def _select_feasible_clique(
    regions: Sequence[CandidateRegion],
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
    method: CliqueSelectionMethod,
    work: GroupingWorkState,
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Return a verified group using the selected clique-search method.

    Repeat search tests pairwise-compatible subsets from largest to smallest. Other modes search
    within a repeatable greedy clique. Every accepted group still requires a common-design
    witness.
    """
    if method is CliqueSelectionMethod.REPEAT_SEARCH:
        singleton_checked = False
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
                    work,
                )
                if size == 1 and len(remaining) > 1 and not singleton_checked:
                    cache.diagnostics.singleton_fallbacks += 1
                    singleton_checked = True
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
            work,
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
            work,
        )
    singleton = (remaining[0],)
    fallback = cache.get_common_design(singleton)
    if fallback is None:
        fallback = CommonDesignResult(False, None, np.inf, 0)
    return singleton, fallback


def _greedy_clique(
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> tuple[int, ...]:
    """Build a repeatable group whose members are pairwise compatible.

    Start with the highest witnessed degree, breaking ties by eligible degree and variant index.
    Add each candidate only if it connects to every current member. Prefer witnessed links to
    current members, then witnessed and eligible degree. Unresolved edges remain eligible.
    A graph clique alone does not prove a common geometric intersection.
    A witnessed edge has a verified pairwise design. An unresolved search cannot exclude an edge.
    """
    witnessed_degrees = {
        index: int(np.sum(compatibility[index, list(remaining)] == 2)) for index in remaining
    }
    eligible_degrees = {
        index: int(np.sum(compatibility[index, list(remaining)] > 0)) for index in remaining
    }
    seed = min(
        remaining, key=lambda index: (-witnessed_degrees[index], -eligible_degrees[index], index)
    )
    clique = [seed]
    candidates = set(remaining) - {seed}
    while candidates:
        eligible = [
            index for index in candidates if all(compatibility[index, member] for member in clique)
        ]
        if not eligible:
            break
        selected = min(
            eligible,
            key=lambda index: (
                -int(np.sum(compatibility[index, clique] == 2)),
                -witnessed_degrees[index],
                -eligible_degrees[index],
                index,
            ),
        )
        clique.append(selected)
        candidates.remove(selected)
    return tuple(clique)


def _pure_backtracking_clique(
    regions: Sequence[CandidateRegion],
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
    work: GroupingWorkState,
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Find a feasible group by repeatedly shortening a greedy clique.

    Test the whole clique first. If it has no verified common design, remove the last added member
    and retry. Return the first verified subset or the singleton fallback.
    """
    clique = _greedy_clique(remaining, compatibility)
    while clique:
        result = _evaluate_common_pattern(
            regions,
            tuple(sorted(clique)),
            cache,
            common_design_finder,
            score_function_factory,
            rng,
            work,
        )
        if len(clique) == 1 and len(remaining) > 1:
            cache.diagnostics.singleton_fallbacks += 1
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
    compatibility: NDArray[np.uint8],
    cache: SearchCache,
    common_design_finder: CommonDesignFinder | None,
    score_function_factory: Callable[[tuple[int, ...]], ScoreFunction] | None,
    rng: np.random.Generator,
    work: GroupingWorkState,
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Find a feasible subset that retains the greedy clique's seed.

    Test subsets from largest to smallest, preserving the seed in each candidate. Verify each
    candidate with the common-design search. This restricts subset work to one greedy clique.
    """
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
                work,
            )
            if size == 1 and len(remaining) > 1:
                cache.diagnostics.singleton_fallbacks += 1
            if result.feasible:
                return members, result
            cache.diagnostics.backtracking_steps += 1
    singleton = (seed,)
    cached = cache.get_common_design(singleton)
    if cached is None:
        cached = CommonDesignResult(False, None, np.inf, 0)
    return singleton, cached
