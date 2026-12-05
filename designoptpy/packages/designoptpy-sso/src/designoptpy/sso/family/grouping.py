# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Cover product variants with groups that share one verified component design.

A cover puts every variant in one group, and each group has a witness: a design inside the
regions of all its members. A pattern is a set of variants, given as a Boolean row with one
column per variant. Three functions build covers or test patterns:

- :func:`clique_compatible_groups` tests cliques of a pairwise compatibility graph.
- :func:`random_compatible_groups` samples designs and keeps the most-covering pattern.
- :func:`validate_component_commonality` tests patterns level by level and reports each one.

Pairwise compatibility does not prove a common design for a larger group: three regions can
intersect in pairs and still have no common point. Every accepted group therefore needs its own
witness. A finite search can miss a feasible pattern, so no method guarantees a largest group or
a minimum cover.

Common-design argument. The clique and validation functions take one ``common_design``
argument. ``None`` selects :func:`find_common_design` with default options, a
:class:`CommonDesignOptions` record selects :func:`find_common_design` with those options, and
a function is a caller-supplied :class:`CommonDesignFinder`. The ``variant_score_policy`` of the
options takes a scalar weight or one weight per product variant; each subset search uses the
weights of its members. Within one call, a memo stores conclusive answers: a repeated subset
query costs no new search, and a superset of a certified-infeasible subset needs no search.
Nothing is reused across calls, so a changed problem never meets an obsolete answer. An
infeasibility claim of a finder (``SearchOutcome.FINDER_INFEASIBLE``) counts as a search miss
for every other subset, unless ``trust_finder_infeasibility`` is set; it then prunes supersets
as a certified infeasibility does, and keeps its own outcome.

Clique grouping. The compatibility graph has one node per variant. The search tests every pair
once. A witnessed pair gets a witnessed edge. A search miss gets an unresolved edge, because a
miss proves no exclusion. A certified-infeasible pair gets no edge. A finder claim on a pair
gets an unresolved edge, or no edge when it is trusted. A clique is a set of variants that are
pairwise connected. The search then repeats two steps until no variant remains: it selects a
witnessed clique among the remaining variants with a :class:`CliqueSelectionMethod`, and it
removes the members. The greedy methods start from a greedy clique. It begins with the
best-ranked seed and adds the best-ranked variant that connects to every member, until no
variant can extend it. The rank orders variants by witnessed edges to the clique, then by
witnessed edges and by all edges to the remaining variants, then by index. Every method commits
a group before it groups the rest, so none proves a minimum group count.

Random grouping. Each pass samples designs in the envelope of the proposal boxes of the
remaining regions (see :func:`all_inclusive_bounds`) and classifies them. A sample outside the
declared bounds of a region is not a member of that region, because it is not admissible for
that product. The coverage of a sample is the number of regions that accept it. With a physical
constraint function, a sample whose inequality residual exceeds the tolerance loses all
memberships before coverage counting. This filter tests the samples level by level, from the
highest coverage down, and stops after the first level with a passing sample: samples of lower
levels cannot reach the maximum coverage. Among the samples of maximum coverage, the pass
selects the most frequent pattern of accepting regions. It breaks ties by the smallest ranking
score (see the ``sample_ranking`` argument) of the best sample of the pattern, then by
membership of the earliest variant. The sample of that pattern with the smallest ranking score
is the witness; the first sample breaks an equal-score tie. The pass then removes the members
and repeats.

Scores break ties before the sample order, so a deeper witness wins. When no sample lies in any
region, the pass draws a new batch; a sample miss does not prove an empty intersection. The
proposal boxes, usually the ``sampling_box`` of each region, keep the envelope close to the
regions, so small regions in a large shared domain still receive samples. Membership decides
every witness, so a region that accepts designs outside its proposal box can only receive fewer
samples. The physical filter keeps every witness truthful when physical constraints exist,
because the rest of the family workflow enforces the same residuals.

Level validation. The validation starts with every singleton pattern. It searches each pattern of
the current level, then grows by one variant each pattern that was not proven infeasible. A
certified-infeasible pattern prunes all its supersets, because adding regions cannot enlarge an
intersection. An unresolved pattern proves nothing: the validation reports it separately and still
grows it. An untrusted finder claim is an unresolved pattern. A certified pattern never prunes a
feasible pattern, and the work reaches ``2**n - 1`` checks for ``n`` variants only when nothing is
certified infeasible. For example, 17 regions with pairwise disjoint bounds need 17 singleton checks
and 136 pair checks. Every larger pattern contains a failed pair, so the validation stops after the
pairs.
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
    """Method that selects which cliques receive common-design searches.

    The methods trade search work for group size. Search counts are per pass, for ``n``
    remaining variants. The module docstring defines the greedy clique.

    - REPEAT_SEARCH tests every remaining subset whose pairs all keep an edge, largest first and
      in combination order within one size, and accepts the first witnessed one. It uses no
      seed, so it returns the largest subset that the common-design search can witness. It can
      need ``2**n - 1`` searches.
    - DEPTH_LEVEL tests the greedy clique and records the ranked candidates of each depth (the
      number of members already selected). After a failed search, it replaces the last member
      by the next candidate of its depth. When a depth has no candidate left, it drops the last
      member. It needs at most about ``n**2`` searches.
    - PURE_BACKTRACKING tests the greedy clique, then removes the last-added member until a
      witness exists. It needs at most the clique size of searches.
    - AUTO selects one of them by the variant count (see :class:`CliqueSearchOptions`).

    The greedy methods keep their seed, even when a larger group without the seed exists. They
    save searches but can return more groups.
    """

    AUTO = "auto"
    PURE_BACKTRACKING = "pure-backtracking"
    DEPTH_LEVEL = "depth-level"
    REPEAT_SEARCH = "repeat-search"


@dataclass(frozen=True, slots=True)
class CliqueSearchOptions:
    """Options of :func:`clique_compatible_groups`.

    Attributes
    ----------
    method : CliqueSelectionMethod or str, default=CliqueSelectionMethod.AUTO
        Clique selection method, as a member or its string value.
    auto_repeat_search_maximum_variants : int, default=8
        Largest input variant count that AUTO assigns to REPEAT_SEARCH, at least 1.
    auto_depth_level_maximum_variants : int, default=30
        Largest input variant count that AUTO assigns to DEPTH_LEVEL, at least
        ``auto_repeat_search_maximum_variants``. AUTO assigns larger counts to
        PURE_BACKTRACKING.
    evaluation_budget : int | None, default=None
        Largest number of new common-design searches in the run, at least 0. Pair, group,
        and singleton searches count together; answers reused within the run are free. The
        check runs before each new search. ``None`` means no limit.
    cancellation : Callable[[], bool] | None, default=None
        Predicate checked before each subset query and search; ``True`` stops the run.
        ``None`` disables cancellation.
    reuse_search_misses : bool, default=False
        Whether a repeated query of a subset whose witness search missed returns the stored
        miss of this run without a new search. Later passes can query missed pairs and
        subsets again. The default search is deterministic, so with reuse the outcomes stay
        identical and the repeated searches disappear. A stochastic
        ``score_optimizer`` or caller finder loses its retries and can find fewer witnesses
        (a solution-quality tradeoff). A reused miss counts in ``cache_hits`` and is free for
        ``evaluation_budget``. A miss never prunes a group.
    trust_finder_infeasibility : bool, default=False
        Whether an unchecked infeasibility claim of a caller finder
        (``SearchOutcome.FINDER_INFEASIBLE``) also decides other subsets. False: a claimed pair
        gets an unresolved edge, and a superset of a claimed subset is searched. True: a
        claimed pair gets no edge, and a superset gets ``FINDER_INFEASIBLE`` without a search.
        True saves searches, but a wrong claim then removes feasible groups. The claimed subset
        itself is never searched again in either case.

    Raises
    ------
    TypeError
        ``cancellation`` is not callable or None, the budget is not an integer, the method is
        not a string, or ``reuse_search_misses`` or ``trust_finder_infeasibility`` is not a
        Boolean.
    ValueError
        The method name, the thresholds, or the budget are outside their domains.
    """

    method: CliqueSelectionMethod = CliqueSelectionMethod.AUTO
    auto_repeat_search_maximum_variants: int = 8
    auto_depth_level_maximum_variants: int = 30
    evaluation_budget: int | None = None
    cancellation: Callable[[], bool] | None = None
    reuse_search_misses: bool = False
    trust_finder_infeasibility: bool = False

    def __post_init__(self) -> None:
        """Validate the fields and convert ``method`` to a member."""
        object.__setattr__(
            self,
            "evaluation_budget",
            _validate_evaluation_budget(self.evaluation_budget, "evaluation_budget"),
        )
        if self.cancellation is not None and not callable(self.cancellation):
            raise TypeError("cancellation must be callable or None")
        if not isinstance(self.reuse_search_misses, bool):
            raise TypeError("reuse_search_misses must be a boolean")
        if not isinstance(self.trust_finder_infeasibility, bool):
            raise TypeError("trust_finder_infeasibility must be a boolean")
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
    """Options of :func:`random_compatible_groups`.

    The product of ``number_samples`` and ``maximum_sampling_attempts`` bounds the samples of one
    pass, so no separate work cap is necessary.

    Attributes
    ----------
    number_samples : int, default=10000
        Designs sampled per attempt, at least 1.
    maximum_sampling_attempts : int, default=5
        Attempts per pass, at least 1. When no attempt gives an accepted sample inside a
        remaining region, the grouping returns the partial cover with the stop reason
        ``"sampling-exhausted"``.
    cancellation : Callable[[], bool] | None, default=None
        Predicate checked before each attempt; ``True`` returns a partial cover. ``None``
        disables cancellation.

    Raises
    ------
    TypeError
        ``cancellation`` is not callable or None.
    ValueError
        A count is not a positive integer.
    """

    number_samples: int = 10_000
    maximum_sampling_attempts: int = 5
    cancellation: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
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
    """Draw independent uniform designs inside the bounds: the default random-grouping sampler.

    Parameters
    ----------
    lower_bounds, upper_bounds : FloatArray
        Finite bounds of the sampling box, shape (n_variables,), with ``lower <= upper``.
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

    The module docstring describes the graph and the grouping steps.
    :class:`CliqueSelectionMethod` describes the methods and their search work.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None, default=None
        Common-design search (see the module docstring).
    options : CliqueSearchOptions | None, default=None
        Method, automatic thresholds, evaluation budget, and cancellation; ``None`` selects the
        defaults of :class:`CliqueSearchOptions`.

    Returns
    -------
    CliqueGroupingResult
        Cover with witnesses and bounds, diagnostics, ``stop_reason``, and the conclusive subset
        answers of this call (``subset_results``).

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability.
    ValueError
        Region data or a claimed witness is invalid, no singleton witness exists, or the
        weight width of the variant-score policy matches neither one nor the variant count.
    """
    started = perf_counter()
    settings = options or CliqueSearchOptions()
    search = _SubsetSearch.start(
        regions,
        common_design,
        reuse_search_misses=settings.reuse_search_misses,
        trust_finder_infeasibility=settings.trust_finder_infeasibility,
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
    # Pair evidence: 2 for a witnessed pair, 0 for a certified-infeasible pair or a trusted
    # finder-infeasible pair, and 1 for every other pair (unresolved).
    compatibility = np.zeros((len(regions), len(regions)), dtype=np.uint8)
    try:
        for first in range(len(regions)):
            for second in range(first + 1, len(regions)):
                result = search.evaluate((first, second))
                edge = 2 if result.feasible else int(not _failed(result, settings))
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


def _failed(result: CommonDesignResult, settings: CliqueSearchOptions) -> bool:
    """Return whether a pair result excludes the pair: a proof, or a trusted finder claim."""
    return result.certified_infeasible or (
        result.finder_infeasible and settings.trust_finder_infeasibility
    )


def _repeat_search_clique(
    search: _SubsetSearch,
    remaining: tuple[int, ...],
    compatibility: NDArray[np.uint8],
) -> tuple[tuple[int, ...], CommonDesignResult]:
    """Return the first witnessed clique of the remaining variants, largest first (REPEAT_SEARCH).

    Parameters
    ----------
    search : _SubsetSearch
        Subset search state.
    remaining : tuple[int, ...]
        Nonempty sorted indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence matrix of :func:`clique_compatible_groups`.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        The first witnessed clique, in order of decreasing size and then combination order, and
        its result. A larger clique that the search missed can still be feasible. If no clique
        is witnessed, the result of :func:`_unresolved_singleton` for the first remaining
        variant.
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

    The module docstring defines the rank.

    Parameters
    ----------
    clique : Sequence[int]
        Current clique members; empty to select a seed.
    remaining : tuple[int, ...]
        Indices of the variants not yet grouped, including the clique members.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence matrix of :func:`clique_compatible_groups`.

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
    """Build the greedy clique of the module docstring and record the candidates of each depth.

    Parameters
    ----------
    remaining : tuple[int, ...]
        Nonempty indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence matrix of :func:`clique_compatible_groups`.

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
        Pair evidence matrix of :func:`clique_compatible_groups`.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        The first witnessed prefix of the greedy clique and its result, or the result of
        :func:`_unresolved_singleton` for the first remaining variant.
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
    """Search the greedy clique with the DEPTH_LEVEL method of :class:`CliqueSelectionMethod`.

    Parameters
    ----------
    search : _SubsetSearch
        Subset search state.
    remaining : tuple[int, ...]
        Nonempty sorted indices of the variants not yet grouped.
    compatibility : NDArray[np.uint8], shape (n_variants, n_variants)
        Pair evidence matrix of :func:`clique_compatible_groups`.

    Returns
    -------
    tuple[tuple[int, ...], CommonDesignResult]
        The first witnessed subset and its result, or the result of
        :func:`_unresolved_singleton` for the seed. The seed alone is the last subset tested.

    Notes
    -----
    Each failed search consumes one recorded candidate or one depth, which bounds the work by
    about ``n**2`` searches. Testing every seed-preserving subset of a clique of size ``k``
    would need ``2**(k - 1)``. The candidates of a depth connect to every member before that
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
        infinite score when nothing is stored. :func:`clique_compatible_groups` then raises
        ``ValueError``.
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

    The module docstring describes each pass: sampling, the physical filter, and the choice of
    the pattern and its witness.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    options : RandomGroupingOptions | None, default=None
        Samples per attempt, attempts, and cancellation; ``None`` selects the defaults of
        :class:`RandomGroupingOptions`.
    rng : numpy.random.Generator | int | None, default=None
        Generator passed to the sampler. ``None`` creates an unseeded generator.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    sampler : GroupingSampler, default=uniform_grouping_sampler
        Function ``sampler(lower, upper, number_samples, rng, **sampler_options)`` that returns
        exactly ``number_samples`` finite design rows inside the bounds.
    sampler_options : Mapping[str, object] | None, default=None
        Keyword arguments of ``sampler``.
    constraint_function : VariantConstraint | None, default=None
        Physical inequality residuals of one design row, called as
        ``constraint_function(design, **constraint_options)``. A residual above
        ``feasibility_tolerance`` rejects the row. Negative infinity is inactive, positive
        infinity rejects the row, and NaN raises. A tuple raises ``TypeError``. The function
        runs only on the rows of the coverage levels that the filter tests, so a NaN or tuple
        on a row of a lower level does not raise.
    constraint_options : Mapping[str, object] | None, default=None
        Keyword arguments of ``constraint_function``.
    sample_ranking : {"worst-case", "cumulative"}, default="worst-case"
        Ranking score of a row for a pattern; smaller is a deeper witness. ``"worst-case"`` is
        the largest member-region score. ``"cumulative"`` is the membership-signed cumulative
        score over the member regions (see :func:`component_cumulative_score`) with its fixed
        default policy: with the variant-score transform and unit weights, the negative
        geometric mean of the member margins. The function takes no ranking weights or
        scoring options.
    feasibility_tolerance : float, default=1e-6
        Finite, nonnegative absolute allowance of the physical inequality residuals.

    Returns
    -------
    CliqueGroupingResult
        Cover with witnesses, common bounds, diagnostics, and ``stop_reason``, which is never
        ``"evaluation-budget"``. ``design_point_evaluations`` counts row-region classification
        cells. When a pass ends without an accepted sample, the result keeps the accepted
        groups, lists the other variants in ``unresolved_variants``, and reports
        ``"sampling-exhausted"``.

    Raises
    ------
    TypeError
        A region lacks the required capabilities, or the constraint function returns a tuple.
    ValueError
        Region data, the sampler batch, a residual, ``sample_ranking``, or
        ``feasibility_tolerance`` is invalid, or a region accepts its witness outside its own
        membership box.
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
            # No attempt found an accepted sample in a remaining region. Keep the accepted groups
            # and report the remaining variants as unresolved: a missed sample proves nothing.
            if stop_reason == "completed":
                stop_reason = "sampling-exhausted"
            break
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
        Score rule of :func:`random_compatible_groups`. The cumulative score is signed negative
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
    trust_finder_infeasibility: bool = False,
) -> CommonalityValidationResult:
    """Test commonality patterns level by level, from singletons upward, with subset pruning.

    The module docstring describes the levels and the pruning. Each explicit check is one
    common-design search.

    Parameters
    ----------
    regions : Sequence[RegionQuery]
        One region per product variant.
    common_design : CommonDesignOptions | CommonDesignFinder | None, default=None
        Common-design search (see the module docstring).
    evaluation_budget : int | None, default=None
        Largest number of explicit pattern checks, at least 0. Pruned patterns are free. The
        validation stops before the next check and reports that pattern in ``next_pattern``.
        ``None`` means no limit.
    trust_finder_infeasibility : bool, default=False
        Whether an unchecked infeasibility claim of a caller finder
        (``SearchOutcome.FINDER_INFEASIBLE``) counts as a failed pattern. False: the pattern is
        unresolved, and the validation still grows it. True: the pattern is failed, and its
        supersets are pruned. True saves checks, but a wrong claim then hides feasible
        patterns.

    Returns
    -------
    CommonalityValidationResult
        Witnessed patterns with designs and bounds, certified-infeasible patterns, and
        unresolved patterns. It also holds the completion status (``complete``, ``stop_reason``,
        ``number_evaluations``, ``number_pruned``, ``next_pattern``) and the conclusive subset
        answers of this call.

    Raises
    ------
    TypeError
        A region or ``common_design`` lacks the required capability, the budget is not an
        integer, or ``trust_finder_infeasibility`` is not a Boolean.
    ValueError
        Region data, a claimed witness, or the budget is invalid, or the weight width of the
        variant-score policy matches neither one nor the variant count.
    """
    budget = _validate_evaluation_budget(evaluation_budget, "evaluation_budget")
    search = _SubsetSearch.start(
        regions, common_design, trust_finder_infeasibility=trust_finder_infeasibility
    )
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
            if search.memo.failed_superset_outcome(members) is not None:
                number_pruned += 1
                continue
            if budget is not None and number_evaluations >= budget:
                next_pattern = pattern[None, :].copy()
                break
            result = search.evaluate(members)
            number_evaluations += 1
            if not result.feasible or result.design is None:
                if result.certified_infeasible or (
                    result.finder_infeasible and trust_finder_infeasibility
                ):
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
        """Stack pattern rows; an empty list gives shape ``(0, n_variants)``."""
        return np.vstack(values) if values else np.empty((0, width), dtype=np.bool_)

    def vectors(values: list[FloatArray]) -> FloatArray:
        """Stack design rows; an empty list gives shape ``(0, n_variables)``."""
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

    Parameters
    ----------
    groups : NDArray[np.int64], shape (n_covered,)
        Discovery-order group index of each covered variant, in variant order.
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
