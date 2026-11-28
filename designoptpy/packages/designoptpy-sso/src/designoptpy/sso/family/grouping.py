# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Cover product variants with groups that share one verified component design.

Each grouping function below returns a cover: every variant belongs to one group, and each group
has a witness, a design inside all of its members' regions. The functions differ in which subsets
they test:

- :func:`clique_compatible_groups` builds a pairwise compatibility graph, then tests cliques.
  A clique is a set of variants that are pairwise connected.
- :func:`random_compatible_groups` samples designs and keeps the most-covering membership pattern.
- :func:`validate_component_commonality` tests subsets level by level and reports every pattern.

Pairwise compatibility does not prove a common design for a whole group of nonconvex regions, so
every accepted group needs its own witness. A finite search can miss a feasible subset. No method
therefore guarantees a largest group or a minimum cover.

The clique and validation functions take one ``common_design`` argument: ``None`` for the default
:func:`find_common_design`, a :class:`CommonDesignOptions` record, or a caller-supplied finder.
Within one call, a memo stores conclusive answers, so a repeated subset query costs no new
search. Nothing is reused across calls, so a changed problem never meets an obsolete answer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.evaluation import deficit_to_label_score
from designoptpy.sso.family.assignments import (
    AssignmentScheme,
    _validate_evaluation_budget,
    canonicalize_assignment,
    increase_binary_cardinality,
)
from designoptpy.sso.family.common_design import (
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
from designoptpy.sso.family.polyhedral import (
    DEFAULT_FEASIBILITY_TOLERANCE,
    _validate_feasibility_tolerance,
)
from designoptpy.sso.family.search_adapters import (
    _inequality_values,
)
from designoptpy.sso.family.search_state import (
    CliqueGroupingResult,
    CommonalityValidationResult,
    CommonDesignResult,
    FamilyStopReason,
    SearchDiagnostics,
    VariantConstraint,
)
from designoptpy.sso.regions import RegionQuery

type GroupingSampler = Callable[..., FloatArray]
type SampleRanking = Literal["worst-case", "cumulative"]


class CliqueSelectionMethod(StrEnum):
    """Select which compatible subsets receive common-design searches.

    REPEAT_SEARCH tests every pairwise-eligible remaining subset, largest first.
    DEPTH_LEVEL builds one greedy clique, then replaces its last member by the next recorded
    alternative at that depth. When a depth has no alternative left, it drops the last member.
    PURE_BACKTRACKING tests one greedy clique, then repeatedly removes its last-added member.
    AUTO selects one of them by the input variant count.
    """

    AUTO = "auto"
    PURE_BACKTRACKING = "pure-backtracking"
    DEPTH_LEVEL = "depth-level"
    REPEAT_SEARCH = "repeat-search"


@dataclass(frozen=True, slots=True)
class CliqueSearchOptions:
    """Selection method, automatic thresholds, and work budget of clique grouping.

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
    evaluation_budget : int | None, default=None
        Maximum number of new common-design searches across the complete run. Pair, group,
        and singleton searches count together; answers reused within the run are free. The
        check runs before each new search. ``None`` means no limit.
    cancellation : callable | None
        Predicate checked before each subset query and search.
    reuse_search_misses : bool, default=False
        Whether a repeated query of a subset whose witness search missed returns the stored
        miss of this run without a new search. Repeat search and the clique fallbacks query
        missed pairs and subsets again in every pass. The default search is deterministic,
        so outcomes stay identical, and the repeated searches disappear. A stochastic
        ``score_optimizer`` or caller finder loses its retries and can find fewer witnesses
        (a solution-quality tradeoff). A reused miss counts in ``cache_hits`` and is free for
        ``evaluation_budget``. A miss never prunes a group.

    Raises
    ------
    TypeError
        cancellation is not callable or None, the budget is not an integer, or
        ``reuse_search_misses`` is not a Boolean.
    ValueError
        The method, thresholds, or budget are invalid.
    """

    method: CliqueSelectionMethod = CliqueSelectionMethod.AUTO
    auto_repeat_search_maximum_variants: int = 8
    auto_depth_level_maximum_variants: int = 30
    evaluation_budget: int | None = None
    cancellation: Callable[[], bool] | None = None
    reuse_search_misses: bool = False

    def __post_init__(self) -> None:
        """Validate the budget, the method, and the ordered automatic thresholds.

        No call-time inputs.

        The method reads ``evaluation_budget``, optional ``cancellation``, ``method``, and the
        two automatic search thresholds. Budget is a nonnegative integer or None; a
        cancellation predicate is callable when supplied. The method normalizes the method
        enum. Thresholds are positive integers, with repeat-search threshold no larger than
        the depth-level threshold. The limits bound search work without proving completeness.

        Returns
        -------
        None
            No return value.
        """
        object.__setattr__(
            self,
            "evaluation_budget",
            _validate_evaluation_budget(self.evaluation_budget, "evaluation_budget"),
        )
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        if not isinstance(self.reuse_search_misses, bool):
            raise TypeError("reuse_search_misses must be a boolean")
        object.__setattr__(
            self, "method", parse_choice(self.method, CliqueSelectionMethod, name="method")
        )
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
        search, and large problems pure backtracking. The number of subsets tested grows
        fastest for the most thorough method.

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
    """Sample counts and cancellation of random maximum-coverage grouping.

    The product of ``number_samples`` and ``maximum_sampling_attempts`` bounds the sampled rows
    of one pass, so no separate work cap is necessary.

    Attributes
    ----------
    number_samples : int, default=10000
        Designs sampled per attempt.
    maximum_sampling_attempts : int, default=5
        Attempts per remaining variant set before grouping fails.
    cancellation : callable | None
        Predicate checked before each attempt; a stop returns a partial cover.

    Raises
    ------
    TypeError
        cancellation is not callable or None.
    ValueError
        Sample counts or attempts are invalid.
    """

    number_samples: int = 10_000
    maximum_sampling_attempts: int = 5
    cancellation: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Validate the cancellation predicate and the positive counts.

        No call-time inputs.

        The method reads optional ``cancellation``, ``number_samples``, and
        ``maximum_sampling_attempts``. A supplied cancellation predicate is callable.
        Both counts are positive non-Boolean integers. Valid controls permit sampling;
        they do not prove a nonempty shared region or guarantee successful sampling.

        Returns
        -------
        None
            No return value.
        """
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        for name, value in (
            ("number_samples", self.number_samples),
            ("maximum_sampling_attempts", self.maximum_sampling_attempts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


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
    options: CliqueSearchOptions | None = None,
) -> CliqueGroupingResult:
    """Cover variants with verified cliques of a pairwise compatibility graph.

    Steps:

    1. The function searches every pair. It connects two variants by a witnessed edge (a
       verified pair witness) or an unresolved edge (a search miss). A certified-infeasible
       pair gets no edge.
    2. It selects a verified group among the remaining variants with the chosen method.
    3. It removes the group members and repeats until no variant remains.

    The methods differ in the subsets that they test:

    - Repeat search uses no seed. It tests the pairwise-eligible remaining subsets, largest
      first and lexically within one size, and accepts the first witnessed one.
    - Depth-level search builds one greedy clique and records the ordered candidates at each
      depth. After a failed search, it replaces the last member by the next recorded
      alternative at that depth. When a depth has no alternative left, it drops the last
      member.
    - Pure backtracking tests the greedy clique, then removes the last-added member until a
      witness exists.

    Every greedy clique ranks candidates by witnessed links to the clique, then by witnessed
    and eligible degree among all remaining variants, then by index.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Common-design search: ``None`` for the default, options, or a finder. The
        ``variant_score_policy`` of the options takes a scalar weight or one weight per product
        variant; each subset search uses the weights of its members.
    options : CliqueSearchOptions | None
        Method, automatic thresholds, evaluation budget, and cancellation.

    Returns
    -------
    CliqueGroupingResult
        Cover with witnesses and bounds, diagnostics, ``stop_reason``, and the conclusive subset
        answers of this call (``subset_results``). A complete cover reports ``"completed"``. A
        budget stop (``"evaluation-budget"``) or cancellation (``"cancelled"``) returns a partial
        cover that lists the unresolved variants. Cancellation also includes a cancelled search
        through ``CommonDesignOptions.cancellation``, or a finder result with the reason
        ``"cancelled"``.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability.
    ValueError
        Region data or a claimed witness is invalid, no singleton witness exists, or the
        weight width of the variant-score policy matches neither one nor the variant count.

    Notes
    -----
    Edges are pairwise evidence only. For three regions whose pairwise intersections are nonempty,
    the triple intersection can still be empty, so every accepted group is searched as a whole.

    Search work of one pass for ``n`` remaining variants: pure backtracking needs at most the
    clique size, depth-level search at most about ``n**2`` searches (every remaining variant at
    every depth), and repeat search up to ``2**n - 1``.

    In exchange, repeat search returns the largest subset that the common-design search can
    witness. A seeded policy keeps its seed even when a larger group without the seed exists.
    All policies commit each group before they group the rest, so none proves a minimum group
    count.
    """
    started = perf_counter()
    settings = options or CliqueSearchOptions()
    search = _SubsetSearch.start(
        regions, common_design, reuse_search_misses=settings.reuse_search_misses
    )
    diagnostics = search.memo.diagnostics
    if not regions:
        diagnostics.requested_method = settings.method.value
        diagnostics.selected_method = "none"
        diagnostics.number_product_variants = 0
        diagnostics.number_component_variants = 0
        diagnostics.elapsed_seconds = perf_counter() - started
        return CliqueGroupingResult(AssignmentScheme(()), (), (), diagnostics.snapshot())
    search.evaluation_budget = settings.evaluation_budget
    search.cancellation = settings.cancellation
    # An inner search that was cancelled is not evidence about its subset, so it ends the grouping.
    search.stop_on_inner_cancellation = True
    method = settings.resolve(len(regions))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    stop_reason: FamilyStopReason = "completed"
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
        stop_reason = "cancelled" if str(error) == "cancelled" else "evaluation-budget"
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
        diagnostics.snapshot(),
        variant_indices=covered,
        unresolved_variants=tuple(np.flatnonzero(groups < 0).tolist()),
        stop_reason=stop_reason,
        pattern_checks=search.pattern_checks,
        common_design_searches=search.common_design_evaluations,
        subset_results=search.memo.subset_results(),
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

    Notes
    -----
    A subset whose pairs all keep an edge is a clique of the compatibility graph. Unresolved
    pairs keep their edge, because a search miss proves no exclusion. The policy uses no seed,
    so it does not commit to a well-connected variant before a larger group is tested.
    """
    diagnostics = search.memo.diagnostics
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


def _ordered_candidates(
    clique: Sequence[int],
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> list[int]:
    """Rank the remaining variants that can extend a clique; with no clique, rank the seeds.

    The function keeps the remaining variants outside the clique that connect to every member.
    It ranks them by witnessed links to the clique, then by witnessed degree and eligible
    degree among all remaining variants, then by index. Every clique policy uses this one
    ranking, with the remaining variants as the degree basis. Unresolved edges stay eligible,
    because a search miss cannot exclude a pair.

    Parameters
    ----------
    clique : Sequence[int]
        Current clique members; empty to select a seed.
    remaining : tuple[int, ...]
        Indices of the variants not yet grouped, including the clique members.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence: 2 witnessed, 1 unresolved, 0 certified infeasible.

    Returns
    -------
    list[int]
        Eligible variants, best first; empty when no variant can extend the clique.
    """
    members = list(clique)
    basis = list(remaining)
    candidates = [
        index
        for index in remaining
        if index not in members and all(compatibility[index, member] for member in members)
    ]
    return sorted(
        candidates,
        key=lambda index: (
            -int(np.sum(compatibility[index, members] == 2)),
            -int(np.sum(compatibility[index, basis] == 2)),
            -int(np.sum(compatibility[index, basis] > 0)),
            index,
        ),
    )


def _greedy_clique(
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> tuple[list[int], list[list[int]]]:
    """Build a repeatable clique of pairwise-compatible variants and record each depth's choices.

    The function starts with the best-ranked seed. At each depth, it ranks the variants that
    connect to every current member with :func:`_ordered_candidates` and adds the first one.
    It stops when no variant can extend the clique.

    Parameters
    ----------
    remaining : tuple[int, ...]
        Nonempty indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence: 2 witnessed, 1 unresolved, 0 certified infeasible.

    Returns
    -------
    tuple[list[int], list[list[int]]]
        Clique members in the order they were added (the first member is the seed). For each
        added member, the ordered candidates of its depth, the member first.
    """
    clique = [_ordered_candidates((), remaining, compatibility)[0]]
    alternatives: list[list[int]] = []
    while ordered := _ordered_candidates(clique, remaining, compatibility):
        alternatives.append(ordered)
        clique.append(ordered[0])
    return clique, alternatives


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
    diagnostics = search.memo.diagnostics
    clique, _ = _greedy_clique(remaining, compatibility)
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
    """Search the greedy clique, replacing its last member by recorded alternatives at its depth.

    The function builds the greedy clique and keeps the ordered candidates of each depth. After
    a failed search, it replaces the last member by the next recorded alternative at that
    depth. When a depth has no alternative left, it drops the last member and continues at the
    previous depth. The seed alone is the last subset.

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
        The first feasible subset and its result, or the seed alone with its unresolved result.

    Notes
    -----
    Depth is the number of members already selected. Each failed search consumes one recorded
    alternative or one depth. One pass therefore needs at most about ``n**2`` searches for
    ``n`` remaining variants. Testing every seed-preserving subset of a clique of size ``k``
    would need ``2**(k - 1)``. The alternatives at a depth connect to every member before that
    depth, so each tested subset is a clique of the compatibility graph.
    """
    diagnostics = search.memo.diagnostics
    clique, alternatives = _greedy_clique(remaining, compatibility)
    while True:
        members = tuple(sorted(clique))
        result = search.evaluate(members)
        if len(clique) == 1 and len(remaining) > 1:
            diagnostics.singleton_fallbacks += 1
        if result.feasible:
            return members, result
        if len(clique) == 1:
            return _unresolved_singleton(search, clique[0])
        diagnostics.backtracking_steps += 1
        # The current last member is the first recorded candidate of its depth; discard it.
        alternatives[-1].pop(0)
        if alternatives[-1]:
            clique[-1] = alternatives[-1][0]
        else:
            alternatives.pop()
            clique.pop()


def _unresolved_singleton(
    search: _SubsetSearch, variant: int
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Return a singleton without a witness: its stored conclusive answer, or a search miss.

    Parameters
    ----------
    search : _SubsetSearch
        Subset search state.
    variant : int
        Zero-based variant index.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        ``(variant,)`` and its stored result, or an infeasible search-miss result with
        infinite score when nothing is stored. The caller marks the variant unresolved.
    """
    singleton = (variant,)
    stored = search.memo.get_common_design(singleton)
    return singleton, CommonDesignResult(False, None, np.inf, 0) if stored is None else stored


def random_compatible_groups(
    regions: Sequence[RegionQuery],
    *,
    options: RandomGroupingOptions | None = None,
    rng: np.random.Generator | int | None = None,
    sampler: GroupingSampler = uniform_grouping_sampler,
    sampler_options: Mapping[str, object] | None = None,
    constraint_function: VariantConstraint | None = None,
    constraint_options: Mapping[str, object] | None = None,
    sample_ranking: SampleRanking = "worst-case",
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
) -> CliqueGroupingResult:
    """Cover variants by repeated random maximum-coverage sampling.

    Steps:

    1. The function samples designs in the envelope of the remaining regions' proposal boxes
       (see :func:`all_inclusive_bounds`) and classifies them. A row outside a region's
       declared bounds is not a member of that region, because it is not admissible for that
       product.
    2. With ``constraint_function``, it rejects a sample whose physical inequality residual
       exceeds ``feasibility_tolerance`` or is positive infinity. Such a sample loses all
       memberships before coverage counting. The filter tests the rows level by level, from
       the highest coverage downward, and stops after the first level with a passing row.
       Rows of lower levels cannot reach the maximum coverage, so they are not tested.
    3. Among the rows inside the most regions, it chooses the most frequent membership
       pattern. It breaks ties by the smallest ranking score of the pattern's best row, then
       by membership of the earliest variant.
    4. It takes that pattern's row with the smallest ranking score as the group witness. The
       first row breaks an equal-score tie. It then removes the members and repeats.

    The ranking score of a row for a pattern depends on ``sample_ranking``. With
    ``"worst-case"``, it is the largest member-region score. With ``"cumulative"``, it is the
    membership-signed cumulative score over the member regions (see
    :func:`component_cumulative_score`).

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
        Samples per attempt, attempts, and cancellation.
    rng : numpy.random.Generator | int | None
        Generator passed to the sampler. ``None`` creates an unseeded generator.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    sampler : GroupingSampler
        Function ``sampler(lower, upper, number_samples, rng, **sampler_options)`` that returns
        exactly ``number_samples`` finite design rows inside the bounds.
    sampler_options : Mapping[str, object] | None
        Keyword arguments of ``sampler``.
    constraint_function : VariantConstraint | None, default=None
        Physical inequality residuals of one design row, called as
        ``constraint_function(design, **constraint_options)``. Negative infinity is inactive,
        positive infinity rejects the row, and NaN raises. A tuple raises ``TypeError``.
        The function runs only on the rows of the coverage levels that step 2 tests, so a
        NaN or tuple on a row of a lower level does not raise.
    constraint_options : Mapping[str, object] | None, default=None
        Keyword arguments of ``constraint_function``.
    sample_ranking : {"worst-case", "cumulative"}, default="worst-case"
        Score that ranks rows for the witness and for the pattern tie-break. ``"cumulative"``
        uses the fixed default cumulative score: with the variant-score transform and unit
        weights, the negative geometric mean of the member margins. The function takes no
        ranking weights or scoring options.
    feasibility_tolerance : float, default=1e-6
        Absolute allowance of the physical inequality residuals.

    Returns
    -------
    CliqueGroupingResult
        Cover with witnesses, common bounds, diagnostics, and ``stop_reason``.
        ``design_point_evaluations`` counts row-region classification cells. A complete cover
        reports ``stop_reason="completed"``. Cancellation returns a partial cover with
        ``stop_reason="cancelled"``.

    Raises
    ------
    TypeError
        A region lacks the required capabilities, or the constraint function returns a tuple.
    ValueError
        Region data, the sampler batch, a residual, ``sample_ranking``, or
        ``feasibility_tolerance`` is invalid, or a region accepts its witness outside its own
        membership box.
    RuntimeError
        No sample lies in a remaining region after all attempts.

    Notes
    -----
    The tie-break uses scores, not the sample order, so a repeated run with the same samples
    gives the same groups, and a deeper witness wins. The physical filter keeps every witness
    truthful when physical constraints exist: the rest of the family workflow enforces the same
    residuals.
    """
    sample_ranking = parse_choice(
        sample_ranking, ("worst-case", "cumulative"), name="sample_ranking"
    )
    tolerance = _validate_feasibility_tolerance(feasibility_tolerance)
    diagnostics = SearchDiagnostics()
    if not regions:
        return CliqueGroupingResult(AssignmentScheme(()), (), (), diagnostics.snapshot())
    _validate_regions(regions)
    settings = options or RandomGroupingOptions()
    generator = np.random.default_rng(rng)
    constraint_kwargs = dict(constraint_options or {})
    remaining = list(range(len(regions)))
    groups = np.full(len(regions), -1, dtype=np.int64)
    designs: list[FloatArray] = []
    bounds: list[tuple[FloatArray, FloatArray]] = []
    stop_reason: FamilyStopReason = "completed"
    while remaining:
        selected_members: tuple[int, ...] | None = None
        selected_design: FloatArray | None = None
        subset = [regions[index] for index in remaining]
        lower, upper = all_inclusive_bounds(subset)
        for _ in range(settings.maximum_sampling_attempts):
            if settings.cancellation is not None and settings.cancellation():
                stop_reason = "cancelled"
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
            classifications = [
                _region_classification(region, samples, region.membership_box) for region in subset
            ]
            inside = np.column_stack([entry[0] for entry in classifications])
            scores = np.column_stack([entry[1] for entry in classifications])
            diagnostics.design_point_evaluations += samples.shape[0] * len(subset)
            # A design outside a product's declared bounds is not admissible for that product.
            for column, region in enumerate(subset):
                inside[:, column] &= np.all(
                    (samples >= region.bounds.lower) & (samples <= region.bounds.upper), axis=1
                )
            coverage = np.sum(inside, axis=1)
            # Physical filter: a rejected sample loses every membership before coverage counting.
            # Only rows at the final maximum coverage can become the witness. The filter therefore
            # tests coverage levels from the highest downward and stops at the first level with a
            # passing row. A row of a lower level cannot reach that coverage, whatever its
            # residual, so its constraint_function call is skipped (a level-wise filter).
            if constraint_function is not None:
                for level in range(int(np.max(coverage)), 0, -1):
                    level_rows = np.flatnonzero(coverage == level)
                    for row in level_rows:
                        residual = _inequality_values(
                            constraint_function(samples[row], **constraint_kwargs),
                            "constraint_function",
                        )
                        if np.any(residual > tolerance):
                            inside[row] = False
                            coverage[row] = 0
                    if np.any(coverage[level_rows] == level):
                        break
            maximum = int(np.max(coverage))
            if maximum == 0:
                continue
            candidate_rows = np.flatnonzero(coverage == maximum)
            # The membership pattern of a row is its Boolean row of accepting regions. Rows with
            # one pattern share their member columns, so each pattern ranks its rows at once.
            patterns, inverse, counts = np.unique(
                inside[candidate_rows], axis=0, return_inverse=True, return_counts=True
            )
            inverse = inverse.reshape(-1)
            ranking = np.empty(candidate_rows.size, dtype=np.float64)
            for index, member_columns in enumerate(patterns):
                rows = inverse == index
                ranking[rows] = _sample_ranking_scores(
                    scores[candidate_rows[rows]][:, member_columns], sample_ranking
                )
            best_scores = np.full(patterns.shape[0], np.inf)
            np.minimum.at(best_scores, inverse, ranking)
            chosen = min(
                range(patterns.shape[0]),
                key=lambda index: (
                    -int(counts[index]),
                    float(best_scores[index]),
                    tuple(not value for value in patterns[index].tolist()),
                ),
            )
            matching = np.flatnonzero(inverse == chosen)
            selected_row = int(candidate_rows[matching[int(np.argmin(ranking[matching]))]])
            active = patterns[chosen]
            selected_members = tuple(remaining[index] for index in np.flatnonzero(active).tolist())
            selected_design = samples[selected_row].copy()
            break
        if selected_members is None or selected_design is None:
            if stop_reason != "completed":
                break
            raise RuntimeError("random grouping did not find a sample in any remaining region")
        # Every member accepts the witness inside its declared bounds, so the witness lies in
        # every member's declared bounds and membership box. A witness outside the common bounds
        # means that a region broke its own membership-box rule.
        selected_bounds = common_bounds([regions[index] for index in selected_members])
        if (
            selected_bounds is None
            or np.any(selected_design < selected_bounds[0])
            or np.any(selected_design > selected_bounds[1])
        ):
            raise ValueError("a region accepted the selected witness outside its membership_box")
        groups[list(selected_members)] = len(designs)
        designs.append(selected_design)
        bounds.append(selected_bounds)
        remaining = [index for index in remaining if index not in selected_members]
    covered = tuple(np.flatnonzero(groups >= 0).tolist())
    return CliqueGroupingResult(
        *_canonical_group_evidence(groups[list(covered)], designs, bounds),
        diagnostics.snapshot(),
        variant_indices=covered,
        unresolved_variants=tuple(np.flatnonzero(groups < 0).tolist()),
        stop_reason=stop_reason,
    )


def _sample_ranking_scores(member_scores: FloatArray, sample_ranking: SampleRanking) -> FloatArray:
    """Return the ranking score of sample rows for the regions that accept them.

    Parameters
    ----------
    member_scores : FloatArray, shape (n_rows, n_members)
        Region scores of the accepting regions, one row per sample, without NaN.
    sample_ranking : {"worst-case", "cumulative"}
        ``"worst-case"`` takes the largest score of each row. ``"cumulative"`` takes the
        variant-score aggregation of :func:`component_cumulative_score`, signed negative
        because every listed region accepts the row.

    Returns
    -------
    FloatArray, shape (n_rows,)
        Ranking scores; a smaller value is a deeper witness. Each row is scored on its own.
    """
    if sample_ranking == "worst-case":
        return np.max(member_scores, axis=1)
    return -np.abs(deficit_to_label_score(member_scores)[1])


def validate_component_commonality(
    regions: Sequence[RegionQuery],
    *,
    common_design: CommonDesignOptions | CommonDesignFinder | None = None,
    evaluation_budget: int | None = None,
) -> CommonalityValidationResult:
    """Test commonality patterns level by level, from singletons upward, with subset pruning.

    The function starts with every singleton. It searches each pattern of the current level,
    then grows the patterns that were not proven infeasible by one variant. Each explicit check
    is one common-design search with one of three outcomes: a witness, a certified
    infeasibility, or an unresolved search miss. A certified-infeasible pattern prunes all of
    its supersets, because adding regions cannot enlarge an intersection. Pruned patterns cost
    no check. An unresolved pattern proves nothing: it is reported separately and still grows.
    A finite ``evaluation_budget`` stops the validation before the next explicit check and
    reports that pattern.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None
        Common-design search: ``None`` for the default, options, or a finder. The
        ``variant_score_policy`` of the options takes a scalar weight or one weight per product
        variant; each subset search uses the weights of its members.
    evaluation_budget : int | None, default=None
        Maximum number of explicit pattern checks. Pruned patterns are free. ``None`` means
        no limit.

    Returns
    -------
    CommonalityValidationResult
        Witnessed patterns with designs and bounds, certified-infeasible patterns, and
        unresolved patterns. It also holds the completion status (``complete``,
        ``stop_reason`` ``"completed"`` or ``"evaluation-budget"``, ``number_evaluations``,
        ``number_pruned``, ``next_pattern``) and the conclusive subset answers of this call.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability, or the budget is not an
        integer.
    ValueError
        Region data, a claimed witness, or the budget is invalid, or the weight width of the
        variant-score policy matches neither one nor the variant count.

    Notes
    -----
    Pruning is exact: the work is ``2**n - 1`` checks only when nothing is certified infeasible.
    For example, 17 regions with pairwise disjoint bounds need 17 singleton checks and 136 pair
    checks; every larger pattern contains a failed pair and is pruned.
    """
    budget = _validate_evaluation_budget(evaluation_budget, "evaluation_budget")
    search = _SubsetSearch.start(regions, common_design)
    width = len(regions)
    dimension = regions[0].bounds.dimension if regions else 0
    valid_patterns: list[NDArray[np.bool_]] = []
    failed_patterns: list[NDArray[np.bool_]] = []
    unresolved_patterns: list[NDArray[np.bool_]] = []
    designs: list[FloatArray] = []
    lowers: list[FloatArray] = []
    uppers: list[FloatArray] = []
    number_evaluations = 0
    number_pruned = 0
    next_pattern = np.empty((0, width), dtype=np.bool_)
    current = np.eye(width, dtype=np.bool_)
    for _ in range(width):
        level_valid: list[NDArray[np.bool_]] = []
        for pattern in current:
            members = tuple(np.flatnonzero(pattern).tolist())
            if search.memo.is_failed_superset(members):
                number_pruned += 1
                continue
            if budget is not None and number_evaluations >= budget:
                next_pattern = pattern[None, :].copy()
                break
            result = search.evaluate(members)
            number_evaluations += 1
            if not result.feasible or result.design is None:
                if result.certified_infeasible:
                    failed_patterns.append(pattern.copy())
                else:
                    unresolved_patterns.append(pattern.copy())
                    level_valid.append(pattern.copy())
                continue
            lower, upper = _witness_bounds(result)
            valid_patterns.append(pattern.copy())
            level_valid.append(pattern.copy())
            designs.append(result.design.copy())
            lowers.append(lower.copy())
            uppers.append(upper.copy())
        if next_pattern.shape[0] or not level_valid:
            break
        current = increase_binary_cardinality(np.vstack(level_valid))
    complete = next_pattern.shape[0] == 0

    def rows(values: list[NDArray[np.bool_]]) -> NDArray[np.bool_]:
        """Stack pattern rows, or return an empty matrix with one column per variant.

        Parameters
        ----------
        values : list of Boolean ndarray
            Pattern row arrays with the enclosing variant width.

        Returns
        -------
        ndarray of bool, shape (n_patterns, n_variants)
            Vertically stacked rows. An empty list gives zero rows and the known
            variant width, preserving the pattern-matrix shape.
        """
        return np.vstack(values) if values else np.empty((0, width), dtype=np.bool_)

    def vectors(values: list[FloatArray]) -> FloatArray:
        """Stack design rows, or return an empty matrix with one column per variable.

        Parameters
        ----------
        values : list of ndarray
            Design row arrays with the enclosing design dimension.

        Returns
        -------
        ndarray, shape (n_rows, n_dimensions)
            Vertically stacked rows, or an empty float64 matrix with the known design
            width. Empty evidence remains an empty sample-major matrix.
        """
        return np.vstack(values) if values else np.empty((0, dimension), dtype=np.float64)

    return CommonalityValidationResult(
        rows(valid_patterns),
        vectors(designs),
        vectors(lowers),
        vectors(uppers),
        rows(failed_patterns),
        rows(unresolved_patterns),
        complete,
        "completed" if complete else "evaluation-budget",
        number_evaluations,
        number_pruned,
        next_pattern,
        search.memo.subset_results(),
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
