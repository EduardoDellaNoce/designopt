"""Cover product variants with groups that share one verified component design.

Each function below returns a cover: every variant belongs to one group, and each group has a
witness, a design inside all of its members' regions. The functions differ in which subsets they
test:

- :func:`clique_compatible_groups` builds a pairwise compatibility graph, then tests cliques.
  A clique is a set of variants that are pairwise connected.
- :func:`exhaustive_score_compatible_groups` tests every remaining subset, largest first.
- :func:`worst_incompatible_score_groups` removes the worst-scoring variant until a witness exists.
- :func:`random_compatible_groups` samples designs and keeps the most-covering membership pattern.
- :func:`validate_component_commonality` tests subsets level by level and reports every pattern.

Pairwise compatibility does not prove a common design for a whole group of nonconvex regions, so
every accepted group needs its own witness. A finite search can miss a feasible subset. No method
therefore guarantees a largest group or a minimum cover.

Every function except random grouping takes one ``common_design`` argument: ``None`` for the
default :func:`find_common_design` seeded by ``rng``, a :class:`CommonDesignOptions` record, or a
caller-supplied finder. A :class:`SearchCache` passed as ``cache`` reuses answers across calls.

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
from designopt.sso.family.assignments import (
    DEFAULT_MAXIMUM_PATTERNS,
    AssignmentScheme,
    _commonality_pattern_count_with_limit,
    _validate_work_limit,
    canonicalize_assignment,
    increase_binary_cardinality,
)
from designopt.sso.family.common_design import (
    CommonDesignFinder,
    CommonDesignOptions,
    GroupingLimitReachedError,
    _region_classification,
    _SubsetSearch,
    _validate_regions,
    _witness_bounds,
    all_inclusive_bounds,
    common_bounds,
)
from designopt.sso.family.search_state import (
    CliqueGroupingResult,
    CommonalityValidationResult,
    CommonDesignResult,
    SearchCache,
)
from designopt.sso.regions import RegionQuery

type GroupingSampler = Callable[..., FloatArray]


class CliqueSelectionMethod(StrEnum):
    """Select which compatible subsets receive common-design searches.

    REPEAT_SEARCH tests every pairwise-eligible remaining subset, largest first.
    DEPTH_LEVEL tests the subsets of one greedy clique that keep its seed, largest first.
    PURE_BACKTRACKING tests one greedy clique, then repeatedly removes its last-added member.
    AUTO selects one of them by the input variant count.
    """

    AUTO = "auto"
    PURE_BACKTRACKING = "pure-backtracking"
    DEPTH_LEVEL = "depth-level"
    REPEAT_SEARCH = "repeat-search"


@dataclass(frozen=True, slots=True)
class CliqueSearchOptions:
    """Selection method, automatic thresholds, and operation caps of clique grouping.

    AUTO uses repeat search through eight variants, depth-level search through thirty, and pure
    backtracking above thirty. Repeat search considers more subsets. The other modes restrict
    candidates to a greedy clique: they save searches but can return more groups.

    Attributes
    ----------
    method : CliqueSelectionMethod
        Requested strategy.
    auto_repeat_search_maximum_variants : int, default=8
        Largest input variant count that AUTO assigns to repeat search.
    auto_depth_level_maximum_variants : int, default=30
        Largest input variant count that AUTO assigns to depth-level search.
    maximum_pattern_checks : int | None
        Cap on subset queries, including cached ones. ``None`` removes it.
    maximum_common_design_evaluations : int | None
        Cap on actual common-design searches, excluding cached results. ``None`` removes it.
    cancellation : callable | None
        Predicate checked before each subset query and search.

    Raises
    ------
    TypeError
        cancellation is not callable or None.
    ValueError
        The method, thresholds, or caps are invalid.
    """

    method: CliqueSelectionMethod = CliqueSelectionMethod.AUTO
    auto_repeat_search_maximum_variants: int = 8
    auto_depth_level_maximum_variants: int = 30
    maximum_pattern_checks: int | None = None
    maximum_common_design_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Validate the caps, the method, and the ordered automatic thresholds."""
        for name in ("maximum_pattern_checks", "maximum_common_design_evaluations"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        object.__setattr__(self, "method", CliqueSelectionMethod(self.method))
        for name, value in (
            ("auto_repeat_search_maximum_variants", self.auto_repeat_search_maximum_variants),
            ("auto_depth_level_maximum_variants", self.auto_depth_level_maximum_variants),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.auto_repeat_search_maximum_variants > self.auto_depth_level_maximum_variants:
            raise ValueError("repeat-search threshold must not exceed depth-level threshold")

    def resolve(self, number_variants: int) -> CliqueSelectionMethod:
        """Return the explicit method that AUTO selects for ``number_variants`` variants.

        Small problems use the exhaustive repeat search, medium problems the depth-level
        search, and large problems pure backtracking, because the number of subsets tested
        grows fastest for the most thorough method.

        Parameters
        ----------
        number_variants : int
            Nonnegative number of product variants.

        Returns
        -------
        CliqueSelectionMethod
            ``method`` when it is not AUTO. Otherwise REPEAT_SEARCH up to
            ``auto_repeat_search_maximum_variants``, DEPTH_LEVEL up to
            ``auto_depth_level_maximum_variants``, and PURE_BACKTRACKING above.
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
    """Sample counts and caps of random maximum-coverage grouping.

    Attributes
    ----------
    number_samples : int, default=10000
        Designs sampled per attempt.
    maximum_sampling_attempts : int, default=5
        Attempts per remaining variant set before grouping fails.
    maximum_classification_cells : int | None
        Cap on sampled row-region membership evaluations. ``None`` removes it.
    cancellation : callable | None
        Predicate checked before each attempt; a stop returns a partial cover.

    Raises
    ------
    TypeError
        cancellation is not callable or None.
    ValueError
        Sample counts, attempts, or caps are invalid.
    """

    number_samples: int = 10_000
    maximum_sampling_attempts: int = 5
    maximum_classification_cells: int | None = None
    cancellation: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Validate the cap, the cancellation predicate, and the positive counts."""
        value = self.maximum_classification_cells
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError("maximum_classification_cells must be a nonnegative integer or None")
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        for name, value in (
            ("number_samples", self.number_samples),
            ("maximum_sampling_attempts", self.maximum_sampling_attempts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


class ScoreGroupingMethod(StrEnum):
    """Score-guided grouping algorithms of :func:`score_compatible_groups`."""

    EXHAUSTIVE = "exhaustive"
    WORST_INCOMPATIBLE_REMOVAL = "worst-incompatible-removal"


def uniform_grouping_sampler(
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    number_samples: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw independent uniform designs inside the bounds for random grouping.

    Parameters
    ----------
    lower_bounds, upper_bounds : FloatArray
        Bounds of the sampling box.
    number_samples : int
        Number of designs to draw.
    rng : np.random.Generator
        Generator; sampling advances its state.

    Returns
    -------
    FloatArray
        Designs with shape ``(number_samples, n_variables)``.
    """
    return rng.uniform(lower_bounds, upper_bounds, size=(number_samples, lower_bounds.size))


def clique_compatible_groups(
    regions: Sequence[RegionQuery],
    *,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | int | None = None,
    options: CliqueSearchOptions | None = None,
) -> CliqueGroupingResult:
    """Cover variants with verified cliques of a pairwise compatibility graph.

    Steps:

    1. Search every pair. Connect two variants by a witnessed edge (a verified pair witness) or an
       unresolved edge (a search miss). A certified-infeasible pair gets no edge.
    2. Select a verified group among the remaining variants with the chosen method.
    3. Remove its members and repeat until no variant remains.

    Repeat search tests pairwise-eligible remaining subsets, largest first and lexically within one
    size. Depth-level search tests largest-first subsets of one greedy clique that keep its seed.
    Pure backtracking tests the clique, then removes the last-added member until a witness exists.
    The greedy clique starts at the variant with most witnessed edges and prefers witnessed edges.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Common-design search: ``None`` for the default seeded by ``rng``, options, or a finder.
    cache : SearchCache | None
        Cache of conclusive answers; a new cache when ``None``.
    rng : numpy.random.Generator | int | None
        Generator of the default search; unused for options or a finder.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    options : CliqueSearchOptions | None
        Method, automatic thresholds, caps, and cancellation.

    Returns
    -------
    CliqueGroupingResult
        Cover with witnesses and bounds, cache, diagnostics, and termination reason. A cap or
        cancellation returns a partial cover that lists the unresolved variants.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability.
    ValueError
        Region data or a claimed witness is invalid, or no singleton witness exists.

    Notes
    -----
    Edges are pairwise evidence only. For three regions whose pairwise intersections are nonempty,
    the triple intersection can still be empty, so every accepted group is searched as a whole.
    """
    started = perf_counter()
    settings = options or CliqueSearchOptions()
    search = _SubsetSearch.start(regions, common_design, cache, rng)
    diagnostics = search.cache.diagnostics
    if not regions:
        diagnostics.requested_method = settings.method.value
        diagnostics.selected_method = "none"
        diagnostics.number_product_variants = 0
        diagnostics.number_component_variants = 0
        diagnostics.elapsed_seconds = perf_counter() - started
        return CliqueGroupingResult(
            AssignmentScheme(()), (), (), search.cache, diagnostics.snapshot()
        )
    search.bind_cache(search.problem_key())
    search.maximum_pattern_checks = settings.maximum_pattern_checks
    search.maximum_common_design_evaluations = settings.maximum_common_design_evaluations
    search.cancellation = settings.cancellation
    method = settings.resolve(len(regions))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    termination = "complete"
    compatibility = np.zeros((len(regions), len(regions)), dtype=np.uint8)
    try:
        for first in range(len(regions)):
            for second in range(first + 1, len(regions)):
                result = search.evaluate((first, second))
                edge = 2 if result.feasible else int(not result.certified_infeasible)
                compatibility[first, second] = edge
                compatibility[second, first] = edge

        remaining = set(range(len(regions)))
        while remaining:
            ordered = tuple(sorted(remaining))
            if method is CliqueSelectionMethod.REPEAT_SEARCH:
                members, common = _repeat_search_clique(search, ordered, compatibility)
            elif method is CliqueSelectionMethod.PURE_BACKTRACKING:
                members, common = _pure_backtracking_clique(search, ordered, compatibility)
            else:
                members, common = _depth_level_clique(search, ordered, compatibility)
            if not common.feasible or common.design is None:
                raise ValueError("common_design search could not establish a feasible singleton")
            groups[list(members)] = len(designs)
            designs.append(common.design)
            bounds.append(_witness_bounds(common))
            remaining.difference_update(members)
    except GroupingLimitReachedError as error:
        termination = str(error)
    covered = tuple(np.flatnonzero(groups >= 0).tolist())
    assignment, canonical_designs, canonical_bounds = _canonical_group_evidence(
        groups[list(covered)], designs, bounds
    )
    diagnostics.requested_method = settings.method.value
    diagnostics.selected_method = method.value
    diagnostics.number_product_variants = len(regions)
    diagnostics.number_component_variants = assignment.number_of_groups
    diagnostics.elapsed_seconds = perf_counter() - started
    return CliqueGroupingResult(
        assignment,
        canonical_designs,
        canonical_bounds,
        search.cache,
        diagnostics.snapshot(),
        variant_indices=covered,
        unresolved_variants=tuple(np.flatnonzero(groups < 0).tolist()),
        termination_reason=termination,
        pattern_checks=search.pattern_checks,
        common_design_searches=search.common_design_evaluations,
    )


def _repeat_search_clique(
    search: _SubsetSearch,
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Return the first verified subset among pairwise-eligible subsets, largest first.

    Parameters
    ----------
    search : _SubsetSearch
        Subset search state.
    remaining : tuple[int, ...]
        Nonempty sorted indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence: 2 for a witnessed pair, 1 for an unresolved pair (a search miss), and 0
        for a certified-infeasible pair.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        The first subset with a witnessed common design, in order of decreasing size and then
        combination order, and its result. A larger subset can still be feasible: a search
        miss (``SEARCH_MISS``) skips it but does not prove it infeasible. If no subset is
        witnessed, the first remaining variant alone with its unresolved result.
    """
    diagnostics = search.cache.diagnostics
    singleton_checked = False
    for size in range(len(remaining), 0, -1):
        for members in combinations(remaining, size):
            if size > 1 and not all(
                compatibility[first, second] for first, second in combinations(members, 2)
            ):
                continue
            result = search.evaluate(members)
            if size == 1 and len(remaining) > 1 and not singleton_checked:
                diagnostics.singleton_fallbacks += 1
                singleton_checked = True
            if result.feasible:
                return members, result
            diagnostics.backtracking_steps += 1
    return _unresolved_singleton(search, remaining[0])


def _greedy_clique(
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> tuple[int, ...]:
    """Build a repeatable clique of pairwise-compatible variants.

    Start with the highest witnessed degree; break ties by eligible degree, then by index.
    Add a candidate only if it connects to every member. Prefer more witnessed links to current
    members, then witnessed and eligible degree. Unresolved edges stay eligible, because a search
    miss cannot exclude a pair.

    Parameters
    ----------
    remaining : tuple[int, ...]
        Nonempty indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence: 2 witnessed, 1 unresolved, 0 certified infeasible.

    Returns
    -------
    tuple[int, ...]
        Clique members in the order they were added; the first member is the seed.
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
    search: _SubsetSearch,
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Test the greedy clique, then remove its last-added member until a witness exists.

    Parameters
    ----------
    search : _SubsetSearch
        Subset search state.
    remaining : tuple[int, ...]
        Nonempty sorted indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence: 2 witnessed, 1 unresolved, 0 certified infeasible.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        The first feasible prefix of the greedy clique and its result, or the first
        remaining variant alone with its unresolved result.
    """
    diagnostics = search.cache.diagnostics
    clique = _greedy_clique(remaining, compatibility)
    while clique:
        result = search.evaluate(tuple(sorted(clique)))
        if len(clique) == 1 and len(remaining) > 1:
            diagnostics.singleton_fallbacks += 1
        if result.feasible:
            return tuple(sorted(clique)), result
        diagnostics.backtracking_steps += 1
        clique = clique[:-1]
    return _unresolved_singleton(search, remaining[0])


def _depth_level_clique(
    search: _SubsetSearch,
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Test the subsets of the greedy clique that keep its seed, largest first.

    Parameters
    ----------
    search : _SubsetSearch
        Subset search state.
    remaining : tuple[int, ...]
        Nonempty sorted indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence: 2 witnessed, 1 unresolved, 0 certified infeasible.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        The first feasible seed subset and its result, or the seed alone with its unresolved
        result.
    """
    diagnostics = search.cache.diagnostics
    clique = _greedy_clique(remaining, compatibility)
    seed = clique[0]
    alternatives = tuple(clique[1:])
    for size in range(len(clique), 0, -1):
        for subset in combinations(alternatives, size - 1):
            members = tuple(sorted((seed, *subset)))
            result = search.evaluate(members)
            if size == 1 and len(remaining) > 1:
                diagnostics.singleton_fallbacks += 1
            if result.feasible:
                return members, result
            diagnostics.backtracking_steps += 1
    return _unresolved_singleton(search, seed)


def _unresolved_singleton(
    search: _SubsetSearch, variant: int
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Return a singleton without a witness: its cached conclusive answer, or a search miss.

    Parameters
    ----------
    search : _SubsetSearch
        Subset search state.
    variant : int
        Zero-based variant index.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        ``(variant,)`` and its cached result, or an infeasible search-miss result with
        infinite score when nothing is cached. The caller marks the variant unresolved.
    """
    singleton = (variant,)
    cached = search.cache.get_common_design(singleton)
    return singleton, CommonDesignResult(False, None, np.inf, 0) if cached is None else cached


def random_compatible_groups(
    regions: Sequence[RegionQuery],
    *,
    options: RandomGroupingOptions | None = None,
    rng: np.random.Generator | int | None = None,
    sampler: GroupingSampler = uniform_grouping_sampler,
    sampler_options: Mapping[str, object] | None = None,
) -> CliqueGroupingResult:
    """Cover variants by repeated random maximum-coverage sampling.

    Steps:

    1. Sample designs in the envelope of the remaining regions' proposal boxes (see
       :func:`all_inclusive_bounds`) and classify them.
    2. Among the rows inside the most regions, choose the most frequent membership pattern. Break
       ties by the smallest worst member score, then by membership of the earliest variant.
    3. Take that pattern's row with the smallest worst member score as the group witness. The first
       row breaks an equal-score tie. Remove the members and repeat.

    An attempt in which no sample lies in any region is repeated. A sample miss does not prove an
    empty intersection. The proposal boxes, usually ``sampling_box``, keep the envelope close to
    the regions: small regions in a large shared domain still receive samples. Region membership
    decides every witness, so a region that accepts designs outside its proposal box can only
    receive fewer samples.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    options : RandomGroupingOptions | None
        Samples per attempt, attempts, classification cap, and cancellation.
    rng : numpy.random.Generator | int | None
        Generator passed to the sampler. ``None`` creates an unseeded generator.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    sampler : GroupingSampler
        Function ``sampler(lower, upper, number_samples, rng, **sampler_options)`` that returns
        exactly ``number_samples`` finite design rows inside the bounds.
    sampler_options : Mapping[str, object] | None
        Keyword arguments of ``sampler``.

    Returns
    -------
    CliqueGroupingResult
        Cover with witnesses, membership-box bounds, and diagnostics.
        ``design_point_evaluations`` counts row-region classification cells. A cap or
        cancellation returns a partial cover.

    Raises
    ------
    TypeError
        A region lacks the required capabilities.
    ValueError
        Region data or the sampler batch is invalid, no member of a found group has a
        membership box, or a region accepts its witness outside its own membership box.
    RuntimeError
        No sample lies in a remaining region after all attempts.
    """
    if not regions:
        cache = SearchCache()
        return CliqueGroupingResult(
            AssignmentScheme(()), (), (), cache, cache.diagnostics.snapshot()
        )
    _validate_regions(regions)
    settings = options or RandomGroupingOptions()
    generator = np.random.default_rng(rng)
    remaining = list(range(len(regions)))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    cache = SearchCache()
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
        # Every member accepts the witness, so it lies in every member's membership box. An empty
        # intersection means that a region broke its own membership-box rule.
        selected_bounds = common_bounds([regions[index] for index in selected_members])
        if selected_bounds is None:
            raise ValueError("a region accepted the selected witness outside its membership_box")
        groups[list(selected_members)] = len(designs)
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
    )


def score_compatible_groups(
    regions: Sequence[RegionQuery],
    *,
    method: ScoreGroupingMethod = ScoreGroupingMethod.EXHAUSTIVE,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | int | None = None,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> CliqueGroupingResult:
    """Group variants with a score-guided method; exhaustive subset search is the default.

    ``WORST_INCOMPATIBLE_REMOVAL`` runs the score heuristic: it drops the worst-scoring
    variant until a witness exists.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    method : ScoreGroupingMethod
        Grouping algorithm.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Common-design search: ``None`` for the default seeded by ``rng``, options, or a finder.
    cache : SearchCache | None
        Cache of conclusive answers; a new cache when ``None``.
    rng : numpy.random.Generator | int | None
        Generator of the default search; unused for options or a finder.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    maximum_patterns : int | None, default=100000
        Subset-query bound of the exhaustive method. The removal method validates it only.

    Returns
    -------
    CliqueGroupingResult
        Grouping of the selected method.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability, or maximum_patterns is
        neither an integer nor None.
    ValueError
        The method, region data, or a claimed witness is invalid.
    OverflowError
        The exhaustive subset bound exceeds maximum_patterns.
    """
    try:
        selected_method = ScoreGroupingMethod(method)
    except ValueError as error:
        raise ValueError(f"unsupported score grouping method: {method!r}") from error
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    if selected_method is ScoreGroupingMethod.EXHAUSTIVE:
        return exhaustive_score_compatible_groups(
            regions,
            common_design=common_design,
            cache=cache,
            rng=rng,
            maximum_patterns=maximum_patterns,
        )
    return worst_incompatible_score_groups(
        regions, common_design=common_design, cache=cache, rng=rng
    )


def exhaustive_score_compatible_groups(
    regions: Sequence[RegionQuery],
    *,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | int | None = None,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> CliqueGroupingResult:
    """Repeatedly accept the largest remaining subset that has a verified witness.

    Test the remaining subsets from largest to smallest, lexically within one size, and accept the
    first witnessed subset. Remove its members and repeat. If a finite search misses a feasible
    subset, a larger group can be overlooked, so the cover need not be minimal.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Common-design search: ``None`` for the default seeded by ``rng``, options, or a finder.
    cache : SearchCache | None
        Cache of conclusive answers; a new cache when ``None``.
    rng : numpy.random.Generator | int | None
        Generator of the default search; unused for options or a finder.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    maximum_patterns : int | None, default=100000
        Cap on ``2**(n + 1) - n - 2``, an upper bound of the subset queries of all passes for
        ``n`` variants. It is checked before any search. ``None`` removes it.

    Returns
    -------
    CliqueGroupingResult
        Cover with witnesses, bounds, and cache.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability, or maximum_patterns is
        neither an integer nor None.
    ValueError
        Region data or a claimed witness is invalid, or a variant has no singleton witness.
    OverflowError
        The subset bound exceeds maximum_patterns.
    """
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    _commonality_pattern_count_with_limit(
        len(regions) + 1,
        exclude_singletons=True,
        maximum_patterns=maximum_patterns,
        operation="exhaustive compatible-subset grouping",
    )
    search = _SubsetSearch.start(regions, common_design, cache, rng)
    if not regions:
        return CliqueGroupingResult(
            AssignmentScheme(()), (), (), search.cache, search.cache.diagnostics.snapshot()
        )
    search.bind_cache(search.problem_key())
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
                candidate = search.evaluate(members)
                if candidate.feasible and candidate.design is not None:
                    selected, common = members, candidate
                    break
            if selected is not None:
                break
        if selected is None or common is None or common.design is None:
            raise ValueError("common_design search could not establish a feasible cover")
        groups[list(selected)] = len(designs)
        designs.append(common.design)
        bounds.append(_witness_bounds(common))
        remaining.difference_update(selected)
    return CliqueGroupingResult(
        *_canonical_group_evidence(groups, designs, bounds),
        search.cache,
        search.cache.diagnostics.snapshot(),
    )


def worst_incompatible_score_groups(
    regions: Sequence[RegionQuery],
    *,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | int | None = None,
) -> CliqueGroupingResult:
    """Run the score heuristic: drop the worst-scoring variant until a witness exists.

    Every pass first searches all remaining variants. After a miss, score each member at the
    returned design, or at the midpoint of the envelope of the members' proposal boxes (see
    :func:`all_inclusive_bounds`) when no design is available. Remove the member with the largest
    score (the first one on a tie) and search again.
    Accept the first witnessed group, remove its members, and repeat.

    The envelope midpoint can lie outside every region; it only ranks members. Direct comparison
    of region scores needs comparable score scales. One failed search proves nothing, so the
    heuristic can discard a useful member. Prefer :func:`exhaustive_score_compatible_groups`
    unless a workflow needs this heuristic.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Common-design search: ``None`` for the default seeded by ``rng``, options, or a finder.
    cache : SearchCache | None
        Cache of conclusive answers; a new cache when ``None``.
    rng : numpy.random.Generator | int | None
        Generator of the default search; unused for options or a finder.
        An integer seed creates a new generator through ``numpy.random.default_rng``.

    Returns
    -------
    CliqueGroupingResult
        Heuristic cover with witnesses, bounds, and cache.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability.
    ValueError
        Region data or a claimed witness is invalid, or a variant has no singleton witness.
    """
    search = _SubsetSearch.start(regions, common_design, cache, rng)
    if not regions:
        return CliqueGroupingResult(
            AssignmentScheme(()), (), (), search.cache, search.cache.diagnostics.snapshot()
        )
    search.bind_cache(search.problem_key())
    remaining = set(range(len(regions)))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    while remaining:
        selected = tuple(sorted(remaining))
        common = search.evaluate(selected)
        while not (common.feasible and common.design is not None):
            if len(selected) == 1:
                raise ValueError("common_design search could not establish a feasible singleton")
            if common.design is None:
                lower, upper = all_inclusive_bounds([regions[index] for index in selected])
                ranking_design = (lower + upper) / 2.0
            else:
                ranking_design = common.design
            individual_scores = np.asarray(
                [
                    _region_classification(regions[index], ranking_design[None, :])[1][0]
                    for index in selected
                ],
                dtype=np.float64,
            )
            worst_position = int(np.argmax(individual_scores))
            selected = selected[:worst_position] + selected[worst_position + 1 :]
            common = search.evaluate(selected)
        groups[list(selected)] = len(designs)
        designs.append(common.design)
        bounds.append(_witness_bounds(common))
        remaining.difference_update(selected)
    return CliqueGroupingResult(
        *_canonical_group_evidence(groups, designs, bounds),
        search.cache,
        search.cache.diagnostics.snapshot(),
    )


def validate_component_commonality(
    regions: Sequence[RegionQuery],
    *,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    cache: SearchCache | None = None,
    rng: np.random.Generator | int | None = None,
    maximum_patterns: int | None = DEFAULT_MAXIMUM_PATTERNS,
) -> CommonalityValidationResult:
    """Test commonality patterns level by level, from singletons upward, with subset pruning.

    Start with every singleton. Search each pattern of the current level, then grow the patterns
    that were not proven infeasible by one variant. A certified-infeasible pattern prunes all of its
    supersets, because adding regions cannot enlarge an intersection. A search miss proves nothing:
    it is not reported, but its pattern still grows.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Common-design search: ``None`` for the default seeded by ``rng``, options, or a finder.
    cache : SearchCache | None
        Cache of conclusive answers; a new cache when ``None``.
    rng : numpy.random.Generator | int | None
        Generator of the default search; unused for options or a finder.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    maximum_patterns : int | None, default=100000
        Cap on the ``2**n - 1`` possible patterns, checked before pruning. ``None`` removes it.

    Returns
    -------
    CommonalityValidationResult
        Witnessed patterns with designs and bounds, and certified-infeasible patterns.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability, or maximum_patterns is
        neither an integer nor None.
    ValueError
        Region data or a claimed witness is invalid.
    OverflowError
        The pattern count exceeds maximum_patterns.
    """
    maximum_patterns = _validate_work_limit(maximum_patterns, "maximum_patterns")
    _commonality_pattern_count_with_limit(
        len(regions),
        exclude_singletons=False,
        maximum_patterns=maximum_patterns,
        operation="component commonality validation",
    )
    search = _SubsetSearch.start(regions, common_design, cache, rng)
    if not regions:
        empty_patterns = np.empty((0, 0), dtype=np.bool_)
        empty_values = np.empty((0, 0), dtype=np.float64)
        return CommonalityValidationResult(
            empty_patterns, empty_values, empty_values, empty_values, empty_patterns, search.cache
        )
    search.bind_cache(search.problem_key())
    dimension = regions[0].bounds.dimension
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
            if search.cache.is_failed_superset(members):
                continue
            result = search.evaluate(members)
            if not result.feasible or result.design is None:
                if result.certified_infeasible:
                    failed_patterns.append(pattern.copy())
                else:
                    level_valid.append(pattern.copy())
                continue
            lower, upper = _witness_bounds(result)
            valid_patterns.append(pattern.copy())
            level_valid.append(pattern.copy())
            designs.append(result.design.copy())
            lowers.append(lower.copy())
            uppers.append(upper.copy())
        if not level_valid:
            break
        current = increase_binary_cardinality(np.vstack(level_valid))
    width = len(regions)
    return CommonalityValidationResult(
        np.vstack(valid_patterns) if valid_patterns else np.empty((0, width), dtype=np.bool_),
        np.vstack(designs) if designs else np.empty((0, dimension), dtype=np.float64),
        np.vstack(lowers) if lowers else np.empty((0, dimension), dtype=np.float64),
        np.vstack(uppers) if uppers else np.empty((0, dimension), dtype=np.float64),
        np.vstack(failed_patterns) if failed_patterns else np.empty((0, width), dtype=np.bool_),
        search.cache,
    )


def _canonical_group_evidence(
    groups: NDArray[np.int64],
    designs: list[FloatArray],
    bounds: list[tuple[FloatArray, FloatArray]],
) -> tuple[AssignmentScheme, tuple[FloatArray, ...], tuple[tuple[FloatArray, FloatArray], ...]]:
    """Relabel groups canonically and reorder their witnesses and bounds the same way.

    Group indices follow discovery order; canonical labels follow the first variant of each group.
    ``groups`` lists the labels of the covered variants in variant order.

    Parameters
    ----------
    groups : NDArray[np.int64], shape (n_covered,)
        Discovery-order group index of each covered variant.
    designs : list[FloatArray]
        Witness design of each discovered group.
    bounds : list[tuple[FloatArray, FloatArray]]
        Membership-box intersection of each discovered group.

    Returns
    -------
    tuple[AssignmentScheme, tuple[FloatArray, ...], tuple[tuple[FloatArray, FloatArray], ...]]
        Canonical assignment, and the witnesses and bounds in canonical group order.

    Raises
    ------
    ValueError
        If a group index has no witness or the witness and bound counts differ.
    """
    order = tuple(dict.fromkeys(groups.tolist()))
    if any(group < 0 or group >= len(designs) for group in order) or len(designs) != len(bounds):
        raise ValueError("group evidence must cover every assigned group")
    return (
        canonicalize_assignment(groups),
        tuple(designs[group] for group in order),
        tuple(bounds[group] for group in order),
    )
