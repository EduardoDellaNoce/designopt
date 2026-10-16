"""Trim component regions and record cut outcomes.

Removal masks describe which sample rows each proposed cut excludes. Ordered criteria select cuts
and complete passes.
Leanness removes unsupported geometry while preserving every kept sample.
The Cartesian product requires a row to lie inside every component region.
Leanness means removing geometry unsupported by kept evaluated samples.
A removal mask contains true for each row that a proposed cut would remove.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord

from ._component_regions import _numeric_region_measure, _require_trimming_capabilities
from ._geometry_policy import GeometryEvidence, GeometryUnavailableError, GeometryWorkPolicy
from ._sample_contracts import _trim_inputs
from .models import BoolArray, FloatArray, TrimmingPasses
from .regions import (
    CandidateRegion,
    ComponentLayout,
)
from .regions.base import TrimmableCandidateRegion, TrimmingGeometryUnavailableError
from .regions.geometry import geometry_key

type SelectionCriterion = str | Callable[..., object]


@dataclass(frozen=True, slots=True, eq=False)
class ComponentTrimResult(ImmutableArrayRecord):
    """Updated component regions, measures, selected cuts, and diagnostics.

    Tuple fields are ordered by component.  ``cuts`` contains ``None`` for a
    component that received no cut in the selected pass.  ``component_measure``
    has shape ``(n_components,)``.

    Attributes
    ----------
    regions : tuple[CandidateRegion, ...]
        Candidate regions in component order.
    component_measure : FloatArray
        Region measure for each component, in layout order.
    cuts : tuple[object | None, ...]
        Selected or accumulated planar/corner cuts in component order.
    diagnostics : tuple[CutDiagnostics, ...]
        Per-cut or per-search diagnostics retained in execution order.
    passes_completed : int | None
        Number of order/anchor passes actually evaluated, or unavailable.
    search_complete : bool | None
        Whether all requested passes were evaluated, or unavailable for a configured function.
    residual_exclusions : int | None
        Requested excluded rows still inside the selected product region.
    final_viable_inside, final_nonexcluded_inside : int | None
        Full-product population counts after the selected pass, including
        no-cut searches. Required by the built-in optimal result chooser.
    candidates_proposed, candidates_completed : int
        Candidate descriptions produced and candidate cuts actually considered,
        respectively. Their difference is unprocessed proposed work.
    diagnostics_generated : int
        Selected-cut diagnostics across examined passes, also when the history
        is not retained.
    geometry_tie_evidence : tuple[GeometryEvidence, ...]
        Unavailable canonical geometry comparisons during exact ranking ties.
        Such ties retain the first candidate with the same primary ranking.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...]
        Unavailable proposal or individual-trial geometry during the search. Each
        reason has change=None and complete=False. Available proposals remain
        eligible, but the incomplete search cannot certify convergence.
    """

    regions: tuple[CandidateRegion, ...]
    component_measure: FloatArray
    cuts: tuple[object | None, ...]
    diagnostics: tuple[CutDiagnostics, ...] = ()
    passes_completed: int | None = None
    search_complete: bool | None = None
    residual_exclusions: int | None = None
    final_viable_inside: int | None = None
    final_nonexcluded_inside: int | None = None
    candidates_proposed: int = 0
    candidates_completed: int = 0
    diagnostics_generated: int = 0
    geometry_tie_evidence: tuple[GeometryEvidence, ...] = ()
    trimming_geometry_evidence: tuple[GeometryEvidence, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class CutDiagnostics(ImmutableArrayRecord):
    """Observed consequences of applying one candidate cut.

    Counts refer to the evaluated sample.  ``component_measure`` is local to
    the proposed region; ``total_measure`` is the product across components.

    Attributes
    ----------
    component_index : int
        Zero-based index of the component region to which ``cut`` applies.
    cut : object
        Planar or corner cut being evaluated.
    viable_inside : int
        Number of viable samples retained by the full proposed product.
    excluded_inside : int
        Number of excluded samples remaining inside after the cut.
    excluded_removed : int
        Number of excluded samples removed by the cut.
    nonexcluded_inside : int
        Number of nonexcluded samples remaining inside.
    component_measure : float
        Geometric measure of the proposed component region after this cut.
    total_measure : float
        Product of the component-region measures after the cut.
    component_viable_inside, component_excluded_removed, component_nonexcluded_inside : int
        Corresponding local counts using only the proposed component's
        membership. Other components do not restrict these local counts.
    """

    component_index: int
    cut: object
    viable_inside: int
    excluded_inside: int
    excluded_removed: int
    nonexcluded_inside: int
    component_measure: float
    total_measure: float
    component_viable_inside: int = 0
    component_excluded_removed: int = 0
    component_nonexcluded_inside: int = 0


class CutCostStrategy(Protocol):
    """Rank cuts proposed within one component; larger values are preferred."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Rank one proposed cut by ordered criteria. At the first unequal criterion, prefer the
        larger value.
        """
        ...


class ComponentChoiceStrategy(Protocol):
    """Rank the best proposals from different components."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Rank one component cut proposal. Prefer larger values."""
        ...


class OptimalComponentChoiceStrategy(Protocol):
    """Return true when a candidate pass should replace the best pass selected so far."""

    def __call__(
        self,
        incumbent: ComponentTrimResult | None,
        candidate: ComponentTrimResult,
    ) -> bool:
        """Return whether a candidate trimming pass should replace the best result so far."""
        ...


@dataclass(frozen=True, slots=True)
class ComponentTrimmingControls:
    """Work and retention caps that component SSO passes to a component trimmer.

    Component solution space optimization (SSO) calls every component trimmer with the keyword
    ``controls``. The built-in and custom trimmers receive the same object, so wrapping a
    trimmer does not change its caps. A custom trimmer must honor every field. With a pass cap,
    it must also report ``passes_completed`` and ``search_complete`` in its result.
    :func:`trim_components` accepts these caps only through ``controls``.

    Attributes
    ----------
    maximum_passes : int or None, default=None
        Positive cap on evaluated order/anchor passes. A capped search keeps its best
        candidate and reports ``search_complete=False``. ``None`` sets no cap.
    geometry_work : GeometryWorkPolicy, default=GeometryWorkPolicy()
        Cell limit for canonical geometric tie comparisons.
    retain_diagnostics : bool, default=True
        Retain the selected cut history. Memory grows with the number of selected
        cuts. Final populations and work counters are available when history is omitted.

    Raises
    ------
    ValueError
        If ``maximum_passes`` is not a positive integer or ``None``.
    TypeError
        If ``geometry_work`` is not a ``GeometryWorkPolicy`` or ``retain_diagnostics`` is
        not a bool.
    """

    maximum_passes: int | None = None
    geometry_work: GeometryWorkPolicy = field(default_factory=GeometryWorkPolicy)
    retain_diagnostics: bool = True

    def __post_init__(self) -> None:
        """Require each control to have its documented type and range."""
        if self.maximum_passes is not None and (
            isinstance(self.maximum_passes, bool)
            or not isinstance(self.maximum_passes, int)
            or self.maximum_passes < 1
        ):
            raise ValueError("maximum_passes must be a positive integer or None")
        if not isinstance(self.geometry_work, GeometryWorkPolicy):
            raise TypeError("geometry_work must be GeometryWorkPolicy")
        if not isinstance(self.retain_diagnostics, bool):
            raise TypeError("retain_diagnostics must be bool")


# Shared default of the built-in trimmer. The record is frozen, so sharing it is safe.
_DEFAULT_TRIMMING_CONTROLS = ComponentTrimmingControls()


def _diagnostic_ranking(
    diagnostic: CutDiagnostics,
    selection_criteria: Sequence[SelectionCriterion],
    *,
    volume: float,
) -> tuple[float, ...]:
    """Convert minimum-cost criteria to ranks where larger values are preferred."""

    values = {
        "numberinsideviable": float(diagnostic.viable_inside),
        "numberviable": float(diagnostic.component_viable_inside),
        "numberinsideexclude": float(diagnostic.excluded_removed),
        "numberexclude": float(diagnostic.component_excluded_removed),
        "numberinsidenotexclude": float(diagnostic.component_nonexcluded_inside),
        "volumeinsideviable": volume,
    }
    ranking: list[float] = []
    for criterion in selection_criteria:
        if callable(criterion):
            result = criterion(diagnostic)
            array = np.asarray(result, dtype=float)
            if array.size != 1 or not np.isfinite(array).all():
                raise ValueError("custom selection criteria must return one finite value")
            ranking.append(-float(array.reshape(-1)[0]))
            continue
        normalized = criterion.casefold().replace("_", "").replace("-", "")
        try:
            ranking.append(values[normalized])
        except KeyError as error:
            raise ValueError(f"unknown selection criterion: {criterion}") from error
    if not ranking:
        raise ValueError("selection_criteria must not be empty")
    return tuple(ranking)


def preserve_viable_cut_cost(
    diagnostic: CutDiagnostics,
    *,
    selection_criteria: Sequence[SelectionCriterion] | None = None,
) -> tuple[float, ...]:
    """Rank cuts lexicographically while prioritizing viable samples.
    Lexicographic ranking compares criteria in order. The first unequal criterion determines which
    cut wins.

    Parameters
    ----------
    diagnostic : CutDiagnostics
        Consequences of one candidate cut.
    selection_criteria : sequence of str or callable, optional
        Named criteria or scalar custom costs.  Custom costs
        are negated because named criteria are costs while returned rankings
        prefer larger ranks.

    Returns
    -------
    tuple of float
        Lexicographic ranking, with larger tuples preferred.
    """

    if selection_criteria is None:
        return (
            float(diagnostic.viable_inside),
            float(diagnostic.excluded_removed),
            float(diagnostic.component_excluded_removed),
            float(diagnostic.component_viable_inside),
            float(diagnostic.component_nonexcluded_inside),
        )
    return _diagnostic_ranking(
        diagnostic,
        selection_criteria,
        volume=diagnostic.component_measure,
    )


def balanced_component_choice(
    diagnostic: CutDiagnostics,
    *,
    selection_criteria: Sequence[SelectionCriterion] | None = None,
) -> tuple[float, ...]:
    """Rank competing component cuts with a balanced lexicographic policy.

    The default prioritizes full-product viable retention, product exclusion
    removal, then component-local removal and retention counts.
    ``selection_criteria`` follows
    :func:`preserve_viable_cut_cost`.
    Lexicographic ranking compares criteria in order. The first unequal criterion determines which
    cut wins.

    Parameters
    ----------
    diagnostic : CutDiagnostics
        Consequences of the proposed cut, used to rank component choices.
    selection_criteria : Sequence[SelectionCriterion] | None
        Ordered named criteria or custom functions that return scalar costs.

    Returns
    -------
    tuple[float, ...]
        Finite rank values, compared in listed order with larger values preferred: global viable
        retention,
        global excluded removal, local excluded removal, local viable retention,
        then local nonexcluded retention under the default policy.
    """

    if selection_criteria is None:
        return (
            float(diagnostic.viable_inside),
            float(diagnostic.excluded_removed),
            float(diagnostic.component_excluded_removed),
            float(diagnostic.component_viable_inside),
            float(diagnostic.component_nonexcluded_inside),
        )
    return _diagnostic_ranking(
        diagnostic,
        selection_criteria,
        volume=diagnostic.total_measure,
    )


def choose_component_trim_result(
    incumbent: ComponentTrimResult | None,
    candidate: ComponentTrimResult,
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideNotExclude",
    ),
) -> bool:
    """Choose whether a complete trimming pass replaces the best result so far.

    ``incumbent=None`` always accepts the candidate. Otherwise final full-product
    counts are ranked lexicographically; cut-history length never adds weight.
    The incumbent is the selected result before this comparison.
    Lexicographic ranking compares entries in order and uses the first unequal entry.

    Returns
    -------
    bool
        True when ``candidate`` is preferred.

    Parameters
    ----------
    incumbent : ComponentTrimResult | None
        Currently selected trimming result, or ``None`` before the first candidate.
    candidate : ComponentTrimResult
        Candidate result being compared with the best result so far.
    selection_criteria : Sequence[SelectionCriterion]
        Ordered named criteria or custom functions that return scalar costs.
    """

    def ranking(result: ComponentTrimResult) -> tuple[float, ...]:
        """Aggregate a pass into its configured lexicographic ranking.

        Parameters
        ----------
        result : ComponentTrimResult
            Complete trimming pass whose retained-sample counts and component
            measures are aggregated for comparison.

        Returns
        -------
        tuple[float, ...]
            Stable rank positions used to balance selections across components.
        """
        if result.final_viable_inside is None or result.final_nonexcluded_inside is None:
            raise ValueError("component choice requires final population counts")
        viable = float(result.final_viable_inside)
        nonexcluded = float(result.final_nonexcluded_inside)
        volume = float(np.prod(result.component_measure))
        values = {
            "numberinsideviable": viable,
            "numberinsidenotexclude": nonexcluded,
            "volumeinsideviable": volume,
        }
        ranked: list[float] = []
        for criterion in selection_criteria:
            if callable(criterion):
                value = np.asarray(criterion(result), dtype=float)
                if value.size != 1 or not np.isfinite(value).all():
                    raise ValueError("custom selection criteria must return one finite value")
                ranked.append(-float(value.reshape(-1)[0]))
            else:
                normalized = criterion.casefold().replace("_", "").replace("-", "")
                try:
                    ranked.append(values[normalized])
                except KeyError as error:
                    raise ValueError(f"unknown selection criterion: {criterion}") from error
        if not ranked:
            raise ValueError("selection_criteria must not be empty")
        return tuple(ranked)

    return incumbent is None or ranking(candidate) > ranking(incumbent)


def _strategy_ranking(
    strategy: CutCostStrategy | ComponentChoiceStrategy,
    diagnostic: CutDiagnostics,
    name: str,
) -> tuple[float, ...]:
    """Validate a strategy's nonempty finite lexicographic ranking.
    Lexicographic comparison uses the first unequal entry, after comparing entries in their listed
    order.
    """
    ranking = strategy(diagnostic)
    if not ranking or any(not np.isfinite(value) for value in ranking):
        raise ValueError(f"{name} must return a nonempty finite tuple")
    return ranking


type _RegionKeys = dict[int, tuple[CandidateRegion, tuple[float, ...]]]


def _product_geometry_key(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    work: _TrimWork,
) -> tuple[tuple[float, ...], _RegionKeys]:
    """Return the canonical product tie key and the key of each component region.

    The product key has endpoints in declared-variable order. The second value maps
    ``id(region)`` to the region and its :func:`geometry_key` result. A region found in
    ``work.incumbent_keys`` reuses its stored key instead of rebuilding its geometry.
    """
    lower, upper = np.empty(layout.dimension), np.empty(layout.dimension)
    geometry: list[float] = []
    region_keys: _RegionKeys = {}
    for region, indices in zip(regions, layout.indices, strict=True):
        stored = work.incumbent_keys.get(id(region))
        key = (
            stored[1]
            if stored is not None and stored[0] is region
            else geometry_key(region, policy=work.geometry)
        )
        region_keys[id(region)] = (region, key)
        width = indices.size
        endpoints = np.asarray(key[: 2 * width]).reshape(width, 2)
        lower[indices], upper[indices] = endpoints[:, 0], endpoints[:, 1]
        geometry.extend(key[2 * width :])
        geometry.append(-1.0)
    return tuple(np.r_[np.column_stack((lower, upper)).ravel(), geometry]), region_keys


def _candidate_selection(
    candidate_count: int,
    ineligible: object | None,
    criteria: Sequence[SelectionCriterion],
    cost: Callable[[SelectionCriterion, np.ndarray], FloatArray],
) -> int | None:
    """Select the lowest lexicographic cost among eligible candidates.
    Lexicographic comparison uses the first unequal cost, after comparing costs in their listed
    order.
    """
    if candidate_count == 0:
        return None
    unavailable = (
        np.zeros(candidate_count, dtype=bool)
        if ineligible is None
        else np.asarray(ineligible, dtype=bool).reshape(-1)
    )
    if unavailable.shape != (candidate_count,):
        raise ValueError("ineligible_candidate must have one value per candidate")
    tied = np.ones(candidate_count, dtype=bool) if np.all(unavailable) else ~unavailable
    for criterion in criteria:
        active = np.flatnonzero(tied)
        if active.size <= 1:
            break
        values = np.asarray(cost(criterion, active), dtype=float).reshape(-1)
        if values.shape != (active.size,) or np.any(~np.isfinite(values)):
            raise ValueError("selection criteria must return one finite cost per candidate")
        keep = values == np.min(values)
        tied[active] = keep
    selected = np.flatnonzero(tied)
    return None if selected.size == 0 else int(selected[0])


def _sample_region_measure(points: FloatArray, selected: BoolArray) -> float:
    """Estimate selected-region bounding volume times selected row fraction."""
    if not np.any(selected):
        return 0.0
    lower = np.min(points[selected], axis=0)
    upper = np.max(points[selected], axis=0)
    in_box = np.all((points >= lower) & (points <= upper), axis=1)
    density = float(int(np.count_nonzero(selected)) / max(1, int(np.count_nonzero(in_box))))
    return density * float(np.prod(upper - lower))


def _named_removal_cost(
    criterion: str,
    points: FloatArray,
    viable: BoolArray,
    exclude: BoolArray,
    inside_component: BoolArray,
    inside_all: BoolArray,
    removal: BoolArray,
) -> np.ndarray:
    """Reduce a named trimming criterion over active removal candidates.

    A membership mask with one column applies to every candidate column. Its column axis has length
    one, a singleton dimension.
    NumPy expands that compatible axis during array operations; this is broadcasting.

    Parameters
    ----------
    criterion : str
        Criterion name, ignoring case and underscores.
    points : FloatArray
        Full sample matrix used by the optional retained-volume estimate.
    viable, exclude, inside_all : BoolArray
        Row masks for viability, exclusion, and membership in all components.
    inside_component : BoolArray
        Membership columns aligned with candidates, or one broadcast column
        when all candidates trim the same component.
    removal : BoolArray
        One removal-mask column per active candidate.

    Returns
    -------
    numpy.ndarray
        Negative integer counts or retained-volume estimates, minimized by the caller.
    """
    name = criterion.casefold().replace("_", "")
    if name == "numberinsideviable":
        return -np.sum((viable & inside_all)[:, None] & ~removal, axis=0)
    if name == "numberviable":
        return -np.sum(viable[:, None] & inside_component & ~removal, axis=0)
    if name == "numberinsideexclude":
        return -np.sum((exclude & inside_all)[:, None] & removal, axis=0)
    if name == "numberexclude":
        return -np.sum(exclude[:, None] & inside_component & removal, axis=0)
    if name == "numberinsidenotexclude":
        return -np.sum(inside_component & (~exclude)[:, None] & ~removal, axis=0)
    if name == "volumeinsideviable":
        return np.asarray(
            [
                -_sample_region_measure(points, viable & inside_all & ~removal[:, index])
                for index in range(removal.shape[1])
            ]
        )
    raise ValueError(f"unknown selection criterion: {criterion}")


def component_trimming_cost(
    samples: object,
    is_viable: object,
    is_exclude: object,
    is_inside_component: object,
    is_inside_all: object,
    removal_candidates: object,
    ineligible_candidate: object | None = None,
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideExclude",
        "NumberExclude",
        "NumberViable",
        "NumberInsideNotExclude",
    ),
) -> int | None:
    """Choose one component-local removal using prioritized named criteria.

    Apply criteria in order and retain only candidates tied at the lowest current cost.
    Later criteria receive that active subset. Stop when one candidate remains; final ties keep the
    first original index.
    This ordered comparison is lexicographic selection. It prevents a later criterion from
    outweighing an earlier decision.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    is_viable : object
        Boolean mask identifying viable sample rows.
    is_exclude : object
        Boolean mask selecting sample rows that may be excluded.
    is_inside_component : object
        One-dimensional Boolean membership mask with shape ``(n_samples,)``
        for the component being trimmed.
    is_inside_all : object
        Boolean mask identifying rows inside every component region.
    removal_candidates : object
        Boolean matrix with shape ``(n_samples, n_candidates)``. Each column marks rows removed by
        one candidate.
        A one-dimensional mask supplies one candidate.
    ineligible_candidate : object | None
        Boolean mask with one entry per removal candidate. ``None`` makes every candidate eligible.
        If any candidate is eligible, exclude marked candidates. If all are marked, rank every
        candidate as a fallback.
    selection_criteria : Sequence[SelectionCriterion]
        Ordered named criteria or callbacks returning finite costs with shape ``(n_active,)``.
        Smaller costs are preferred.
        A callback receives only candidates still tied under preceding criteria, as described below.

    Returns
    -------
    int | None
        Zero-based index of the selected removal candidate, or ``None`` when no candidates exist.
        An index does not certify eligibility when every candidate was marked ineligible.

    Notes
    -----
    A custom criterion receives ``(samples, is_viable, is_exclude, is_inside_component,
    is_inside_all, removal)``.
    The first argument retains every sample row. The four membership/label masks have shape
    ``(n_samples,)``.
    ``removal`` contains only active candidate columns and has shape ``(n_samples, n_active)``.
    Return one finite minimum cost per active column. A single scalar cannot rank multiple active
    candidates.
    Diagnostic ranking helpers accept scalar diagnostic costs; this selector accepts candidate-wise
    minimum costs directly.

    The default first maximizes jointly retained viable rows, then joint excluded removal and local
    excluded removal.
    Local viable retention and local nonexcluded retention break later ties.
    ``VolumeInsideViable`` estimates a retained bounding volume times the retained row fraction
    within that box.
    This sample-based proxy does not certify the region's geometric measure.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool).reshape(-1)
    exclude = np.asarray(is_exclude, dtype=bool).reshape(-1)
    inside_component = np.asarray(is_inside_component, dtype=bool).reshape(-1)
    inside_all = np.asarray(is_inside_all, dtype=bool).reshape(-1)
    removal = np.asarray(removal_candidates, dtype=bool)
    rows = points.shape[0] if points.ndim == 2 else -1
    if rows < 0 or any(
        value.shape != (rows,) for value in (viable, exclude, inside_component, inside_all)
    ):
        raise ValueError("sample masks must match the sample matrix")
    if removal.ndim == 1:
        removal = removal[:, None]
    if removal.ndim != 2 or removal.shape[0] != rows:
        raise ValueError("removal_candidates must contain one row per sample")

    def cost(criterion: SelectionCriterion, active: np.ndarray) -> FloatArray:
        """Return candidate costs for the active selection criterion.

        Parameters
        ----------
        criterion : SelectionCriterion
            Name or function or object that can be called that selects the criterion.
        active : np.ndarray
            One-dimensional zero-based indices of candidates still tied under
            preceding criteria.

        Returns
        -------
        FloatArray
            One cost per active candidate under the requested criterion.
        """
        current = removal[:, active]
        if callable(criterion):
            return np.asarray(
                criterion(
                    points,
                    viable,
                    exclude,
                    inside_component,
                    inside_all,
                    current,
                ),
                dtype=float,
            )
        return _named_removal_cost(
            criterion, points, viable, exclude, inside_component[:, None], inside_all, current
        )

    return _candidate_selection(
        removal.shape[1],
        ineligible_candidate,
        selection_criteria,
        cost,
    )


def component_trimming_component_choice(
    samples: object,
    component_indices: Sequence[object],
    is_viable: object,
    is_exclude: object,
    is_inside_component: object,
    component_removal: object,
    ineligible_candidate: object | None = None,
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideExclude",
        "NumberExclude",
        "NumberViable",
        "NumberInsideNotExclude",
    ),
) -> int | None:
    """Choose which component should perform a proposed removal.

    Compare costs in order, keeping only lowest-cost ties for each later criterion.
    Stop when one component remains; final ties keep the first original component index.
    This lexicographic selection gives earlier scientific priorities precedence over later
    priorities.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    component_indices : Sequence[object]
        Zero-based indices selecting entries from the corresponding array or component sequence.
    is_viable : object
        Boolean mask identifying viable sample rows.
    is_exclude : object
        Boolean mask selecting sample rows that may be excluded.
    is_inside_component : object
        Boolean matrix with shape ``(n_samples, n_components)``.
    component_removal : object
        Boolean removal matrix with shape ``(n_samples, n_components)``. Each column describes one
        component proposal.
    ineligible_candidate : object | None
        Boolean mask with one entry per component candidate. ``None`` makes every component
        eligible.
        If any candidate is eligible, exclude marked candidates. If all are marked, rank every
        candidate as a fallback.
    selection_criteria : Sequence[SelectionCriterion]
        Ordered named criteria or callbacks returning finite costs with shape ``(n_active,)``.
        Smaller costs are preferred.
        Each later criterion sees only component proposals tied under preceding criteria.

    Returns
    -------
    int | None
        Zero-based component index selected for the next action, or ``None`` when no candidates
        exist.
        An index does not certify eligibility when every candidate was marked ineligible.

    Notes
    -----
    A custom criterion receives ``(samples, component_indices, is_viable, is_exclude, membership,
    removal)``.
    ``samples`` keeps every row. The two label masks have shape ``(n_samples,)``.
    ``component_indices`` contains the variable-index groups for active components only, in
    active-column order.
    ``membership`` and ``removal`` both have shape ``(n_samples, n_active)``.
    Return one finite minimum cost per active component. A single scalar cannot rank multiple active
    components.
    This callback layout differs from the component-local and complete-pass selectors; each exposes
    its own candidate evidence.

    The default first preserves full-product viable rows, then favors full-product and
    component-local exclusion removal.
    Component-local viable and nonexcluded retention break later ties.
    The joint membership calculation requires each row to belong to every component before the
    proposed removal.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool).reshape(-1)
    exclude = np.asarray(is_exclude, dtype=bool).reshape(-1)
    inside_component = np.asarray(is_inside_component, dtype=bool)
    removal = np.asarray(component_removal, dtype=bool)
    rows = points.shape[0] if points.ndim == 2 else -1
    if (
        rows < 0
        or viable.shape != (rows,)
        or exclude.shape != (rows,)
        or inside_component.ndim != 2
        or inside_component.shape[0] != rows
        or removal.shape != inside_component.shape
        or len(component_indices) != inside_component.shape[1]
    ):
        raise ValueError("component arrays must have compatible sample and component shapes")
    inside_all = np.all(inside_component, axis=1)

    def cost(criterion: SelectionCriterion, active: np.ndarray) -> FloatArray:
        """Return candidate costs for the active selection criterion.

        Parameters
        ----------
        criterion : SelectionCriterion
            Name or function or object that can be called that selects the criterion.
        active : np.ndarray
            One-dimensional zero-based indices of candidates still tied under
            preceding criteria.

        Returns
        -------
        FloatArray
            One cost per active candidate under the requested criterion.
        """
        current_inside = inside_component[:, active]
        current_removal = removal[:, active]
        if callable(criterion):
            selected_indices = tuple(component_indices[index] for index in active)
            return np.asarray(
                criterion(
                    points,
                    selected_indices,
                    viable,
                    exclude,
                    current_inside,
                    current_removal,
                ),
                dtype=float,
            )
        return _named_removal_cost(
            criterion, points, viable, exclude, current_inside, inside_all, current_removal
        )

    return _candidate_selection(
        removal.shape[1],
        ineligible_candidate,
        selection_criteria,
        cost,
    )


def component_trimming_optimal_choice(
    samples: object,
    component_indices: Sequence[object],
    is_viable: object,
    is_exclude: object,
    is_inside_component: Sequence[object],
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideNotExclude",
    ),
) -> int | None:
    """Select the best supplied complete component-trimming pass by prioritized criteria.

    Prefer passes containing at least one jointly inside sample.
    If every pass lacks such a row, rank all passes as a fallback.
    Apply minimum-cost criteria in order to tied passes; final ties keep the first supplied index.
    This lexicographic comparison preserves the precedence of each scientific priority.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    component_indices : Sequence[object]
        Zero-based indices selecting entries from the corresponding array or component sequence.
    is_viable : object
        Boolean mask identifying viable sample rows.
    is_exclude : object
        Boolean mask selecting sample rows that may be excluded.
    is_inside_component : Sequence[object]
        One Boolean ``(n_samples, n_components)`` matrix per trimming-pass candidate.
    selection_criteria : Sequence[SelectionCriterion]
        Ordered named criteria or callbacks returning finite costs with shape ``(n_active,)``.
        Smaller costs are preferred.
        Each later criterion receives only passes tied under preceding criteria.

    Returns
    -------
    int | None
        Zero-based index of the selected supplied pass, or ``None`` when no candidates exist.
        If all passes lack jointly inside samples, the returned index identifies a fallback, not an
        eligible witness.

    Notes
    -----
    A custom criterion receives ``(samples, component_indices, is_viable, is_exclude,
    memberships)``.
    The sample matrix and component-index groups retain their complete input scope.
    The label masks have shape ``(n_samples,)``.
    ``memberships`` is a tuple for active passes only; each entry has shape ``(n_samples,
    n_components)``.
    Return one finite minimum cost per active pass. A single scalar cannot rank multiple active
    passes.
    The default preserves jointly inside viable rows, then jointly inside nonexcluded rows.
    These counts describe the supplied evaluated population, not all possible designs in the
    retained regions.
    """

    points = np.asarray(samples, dtype=float)
    viable = np.asarray(is_viable, dtype=bool).reshape(-1)
    exclude = np.asarray(is_exclude, dtype=bool).reshape(-1)
    rows = points.shape[0] if points.ndim == 2 else -1
    candidates = tuple(np.asarray(value, dtype=bool) for value in is_inside_component)
    if rows < 0 or viable.shape != (rows,) or exclude.shape != (rows,):
        raise ValueError("sample masks must match the sample matrix")
    if any(
        value.ndim != 2 or value.shape[0] != rows or value.shape[1] != len(component_indices)
        for value in candidates
    ):
        raise ValueError("each candidate must contain one membership column per component")
    inside_all = (
        np.column_stack([np.all(candidate, axis=1) for candidate in candidates])
        if candidates
        else np.empty((rows, 0), dtype=bool)
    )
    ineligible = ~np.any(inside_all, axis=0)

    def cost(criterion: SelectionCriterion, active: np.ndarray) -> FloatArray:
        """Return candidate costs for the active selection criterion.

        Parameters
        ----------
        criterion : SelectionCriterion
            Name or function or object that can be called that selects the criterion.
        active : np.ndarray
            One-dimensional zero-based indices of candidates still tied under
            preceding criteria.

        Returns
        -------
        FloatArray
            One cost per active candidate under the requested criterion.
        """
        current = inside_all[:, active]
        if callable(criterion):
            selected = tuple(candidates[index] for index in active)
            return np.asarray(
                criterion(points, component_indices, viable, exclude, selected),
                dtype=float,
            )
        name = criterion.casefold().replace("_", "")
        if name == "numberinsideviable":
            return -np.sum(viable[:, None] & current, axis=0)
        if name == "numberinsidenotexclude":
            return -np.sum((~exclude)[:, None] & current, axis=0)
        if name == "volumeinsideviable":
            return np.asarray(
                [
                    -_sample_region_measure(points, viable & current[:, index])
                    for index in range(current.shape[1])
                ]
            )
        raise ValueError(f"unknown selection criterion: {criterion}")

    return _candidate_selection(len(candidates), ineligible, selection_criteria, cost)


def _region_removal_proposals(
    region: CandidateRegion,
    points: FloatArray,
    inside_component: BoolArray,
    keep: BoolArray,
    remove_index: int,
) -> tuple[BoolArray, tuple[object, ...]]:
    """Return removals aligned with every row in the component's sample batch.

    Parameters
    ----------
    region : CandidateRegion
        Component region that owns its trimming proposal rule.
    points : FloatArray
        Component-local coordinates, with one design per row.
    inside_component, keep : BoolArray
        Current membership and protected-row masks, aligned with ``points``.
    remove_index : int
        Full-batch row index that the proposal must remove.

    Returns
    -------
    removal, payloads : tuple
        Boolean matrix with one column per payload, aligned with all input rows.
        Return no columns when the target is outside or no kept row is inside.

    Raises
    ------
    ValueError
        If the region returns a non-Boolean or misaligned removal matrix.

    Notes
    -----
    The region sees every currently inside row, including unprotected rows.
    These rows can define feasible cut directions and geometric support.
    Expand its local masks back to the shared batch before comparing components.
    Keep only proposals that actually remove the requested row.
    """
    local_rows = np.flatnonzero(inside_component)
    local_keep = keep[local_rows]
    if not np.any(local_keep):
        return np.empty((points.shape[0], 0), dtype=bool), ()
    position = np.flatnonzero(local_rows == remove_index)
    if position.size == 0:
        return np.empty((points.shape[0], 0), dtype=bool), ()
    candidate = cast(TrimmableCandidateRegion, region)
    masks, information = candidate.propose_trimming(
        points[local_rows], int(position[0]), local_keep
    )
    removal = np.asarray(masks)
    payloads = tuple(information)
    if removal.dtype.kind != "b" or removal.shape != (local_rows.size, len(payloads)):
        raise ValueError(
            "propose_trimming must return a Boolean removal mask with one column per payload"
        )
    active = np.flatnonzero(removal[int(position[0])])
    expanded = np.zeros((points.shape[0], active.size), dtype=bool)
    expanded[local_rows] = removal[:, active]
    return expanded, tuple(payloads[index] for index in active)


def _apply_region_trimming(
    region: CandidateRegion,
    points: FloatArray,
    labels: BoolArray,
    information: Sequence[object],
    *,
    work: _TrimWork | None = None,
    trial: bool = False,
) -> CandidateRegion | None:
    """Apply a proposal and optionally record unavailable individual-trial geometry.

    Parameters
    ----------
    region : CandidateRegion
        Component with object-owned trimming geometry.
    points, labels : numpy.ndarray
        Local sample rows and their desired membership labels.
    information : sequence of object
        Geometry descriptions from the region's proposal operation.
    work : _TrimWork or None
        Optional owner of unavailable individual-trial evidence.
    trial : bool, default=False
        Request a copy that only ranks the proposal (see ``apply_trimming``).

    Returns
    -------
    CandidateRegion or None
        Applied geometry, or None when that geometry cannot be represented.

    Evidence refresh and combined leanness trials omit work. Their safe fallback
    can preserve geometry without omitting an individual proposal from ranking.
    """
    try:
        return cast(TrimmableCandidateRegion, region).apply_trimming(
            points, labels, information, trial=trial
        )
    except (TrimmingGeometryUnavailableError, GeometryUnavailableError) as error:
        if work is not None:
            status = (
                error.status
                if isinstance(error, GeometryUnavailableError)
                else "arithmetic-unavailable"
            )
            if not any(item.status == status for item in work.trimming_unavailable):
                work.trimming_unavailable.append(GeometryEvidence(None, False, status))
        return None


def _refresh_region_evidence(
    regions: Sequence[CandidateRegion],
    local_points: Sequence[FloatArray],
    initial_inside: BoolArray,
) -> tuple[CandidateRegion, ...]:
    """Update region data before ranking. Preserve each supplied row's initial membership.

    An update with empty supporting data is accepted only when its geometry is representable,
    its outer domain is unchanged, and it preserves every supplied row's initial
    membership. Subsequent proposals and rankings use these refreshed objects.
    """
    refreshed_regions = list(regions)
    for component, (region, local) in enumerate(zip(regions, local_points, strict=True)):
        if not local.shape[0]:
            continue
        expected = initial_inside[:, component]
        refreshed = _apply_region_trimming(region, local, expected, ())
        if refreshed is None:
            continue
        if not np.array_equal(refreshed.bounds.as_array(), region.bounds.as_array()):
            raise ValueError("apply_trimming must preserve candidate-region bounds")
        if np.array_equal(refreshed.classify(local).is_inside, expected):
            refreshed_regions[component] = refreshed
    return tuple(refreshed_regions)


@dataclass(slots=True)
class _TrimWork:
    """Keep candidate-work counters independently from optional cut history.

    ``incumbent_keys`` holds the region keys of the last geometry-tie winner, by ``id``.
    Each entry keeps its region alive, so an ``id`` cannot refer to a different object.
    """

    geometry: GeometryWorkPolicy
    retain_diagnostics: bool
    proposed: int = 0
    completed: int = 0
    diagnostics_generated: int = 0
    geometry_ties: list[GeometryEvidence] = field(default_factory=list)
    trimming_unavailable: list[GeometryEvidence] = field(default_factory=list)
    incumbent_keys: _RegionKeys = field(default_factory=dict)


def _prefer_geometry(
    candidate: Sequence[CandidateRegion],
    incumbent: Sequence[CandidateRegion],
    layout: ComponentLayout,
    work: _TrimWork,
) -> bool:
    """Resolve an exact primary-ranking tie, retaining unavailable evidence.

    Complete canonical keys select the smaller key. If the geometry-cell budget
    or arithmetic prevents either key, retain the first equally ranked candidate.
    Record each unavailable reason once to keep diagnostics bounded.

    The winner usually meets the next tied candidate, and tied products often share
    unchanged component regions. Therefore the winner's region keys are stored in
    ``work.incumbent_keys`` and reused. Candidate regions are read-only, so a stored key
    stays valid for its object. Only the winner's regions are kept, which bounds the memory.
    """
    try:
        candidate_key, candidate_regions = _product_geometry_key(candidate, layout, work)
        incumbent_key, incumbent_regions = _product_geometry_key(incumbent, layout, work)
    except GeometryUnavailableError as error:
        if not any(item.status == error.status for item in work.geometry_ties):
            work.geometry_ties.append(GeometryEvidence(None, False, error.status))
        return False
    preferred = candidate_key < incumbent_key
    work.incumbent_keys = candidate_regions if preferred else incumbent_regions
    return preferred


def _cut_diagnostic(
    component: int,
    cut: object,
    region: CandidateRegion,
    component_inside: BoolArray,
    combined_inside: BoolArray,
    viable: BoolArray,
    exclude: BoolArray,
    current: Sequence[CandidateRegion],
) -> CutDiagnostics:
    """Count the rows that a component cut keeps and removes, and measure the result.

    ``component_inside`` is the component membership with the cut, and ``combined_inside``
    the joint membership of all components before it. ``region`` replaces component
    ``component`` of ``current`` in the product measure. ``viable`` and ``exclude`` mark the
    protected rows and the rejected rows of the pass.
    """
    inside = combined_inside & component_inside
    excluded_inside = int(np.count_nonzero(inside & exclude))
    region_measure = _numeric_region_measure(region)
    total_measure = float(
        np.prod(
            [
                region_measure if index == component else _numeric_region_measure(item)
                for index, item in enumerate(current)
            ]
        )
    )
    return CutDiagnostics(
        component,
        cut,
        int(np.count_nonzero(inside & viable)),
        excluded_inside,
        int(np.count_nonzero(~inside & exclude)),
        int(np.count_nonzero(inside)) - excluded_inside,
        region_measure,
        total_measure,
        int(np.count_nonzero(component_inside & viable)),
        int(np.count_nonzero(~component_inside & exclude)),
        int(np.count_nonzero(component_inside & ~exclude)),
    )


def _component_trim_pass(
    points: FloatArray,
    viable: BoolArray,
    column: np.ndarray,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    anchor: int | None,
    initial_component_inside: BoolArray,
    *,
    cut_cost: CutCostStrategy,
    component_choice: ComponentChoiceStrategy,
    work: _TrimWork,
) -> tuple[ComponentTrimResult, tuple[int, int, float], BoolArray]:
    """Trim one ordered set of rejected rows while protecting viable evidence.

    Parameters
    ----------
    points : FloatArray
        Full-design samples, with one design per row.
    viable : BoolArray
        Rows whose joint component membership must be protected.
    column : numpy.ndarray
        Ordered zero-based indices of rejected rows to process.
    regions : sequence of CandidateRegion
        Current component geometries in layout order.
    layout : ComponentLayout
        Mapping from components to full-design coordinate columns.
    anchor : int or None
        Extra protected row for this pass, or no extra anchor.
    initial_component_inside : BoolArray
        Membership matrix with shape ``(n_samples, n_components)``.
    cut_cost, component_choice : callable
        Rankings within each component and across competing component proposals.
    work : _TrimWork
        Shared completed-work counters and unavailable evidence.

    Returns
    -------
    result, ranking, inside : tuple
        Retained regions and diagnostics, aggregate pass ranking, and joint
        membership mask after the available safe work.

    Notes
    -----
    At each rejected row, choose the best available safe cut before continuing.
    This is greedy selection; it does not search every combination of cuts.
    Region-owned proposals retain each component's mathematical membership rule.
    Each proposal is ranked on a trial copy, ``apply_trimming(..., trial=True)``. The selected cut
    is then applied again in full; the kept membership and diagnostics describe that region.
    Planar trial copies skip the detailed redundancy check, which removes most linear programs
    from the search. They can keep cuts that are redundant within 1e-10, so a ranking can differ
    from a fully checked copy only in near-degenerate cases.
    Unavailable proposals retain safe work and prevent a completion certificate.
    Candidate counters remain available when detailed cut history is disabled.
    """
    current = list(regions)
    exclude = np.zeros(points.shape[0], dtype=bool)
    exclude[column] = True
    inside_component = initial_component_inside.copy()
    combined_inside = np.all(inside_component, axis=1)
    selected_cuts: list[object | None] = [None] * len(regions)
    selected_diagnostics: list[CutDiagnostics] = []
    for remove_index in column:
        if not combined_inside[remove_index]:
            continue
        # Each entry holds a trial region, its component, cut, diagnostics, and trial labels.
        component_proposals: list[
            tuple[CandidateRegion, int, object, CutDiagnostics, BoolArray]
        ] = []
        for component, (region, indices) in enumerate(zip(current, layout.indices, strict=True)):
            local = points[:, indices]
            try:
                removal_masks, payloads = _region_removal_proposals(
                    region,
                    local,
                    inside_component[:, component],
                    combined_inside & viable,
                    int(remove_index),
                )
            except (TrimmingGeometryUnavailableError, GeometryUnavailableError) as error:
                # Preserve this component. Other components can still offer
                # valid cuts, but omitted geometry cannot complete the search.
                status = (
                    error.status
                    if isinstance(error, GeometryUnavailableError)
                    else "arithmetic-unavailable"
                )
                if not any(item.status == status for item in work.trimming_unavailable):
                    work.trimming_unavailable.append(GeometryEvidence(None, False, status))
                continue
            work.proposed += len(payloads)
            proposal_best: tuple[float, ...] | None = None
            proposal_region: CandidateRegion | None = None
            proposal_cut: object | None = None
            proposal_diagnostic: CutDiagnostics | None = None
            proposal_labels: BoolArray | None = None
            for candidate_index, cut in enumerate(payloads):
                work.completed += 1
                labels = inside_component[:, component] & ~removal_masks[:, candidate_index]
                # A trial copy only ranks this cut; the selected cut is applied again below.
                proposal = _apply_region_trimming(
                    region, local, labels, (cut,), work=work, trial=True
                )
                if proposal is None:
                    continue
                component_inside = (
                    inside_component[:, component] & proposal.classify(local).is_inside
                )
                if component_inside[remove_index]:
                    continue
                if anchor is not None and not component_inside[anchor]:
                    continue
                diagnostic = _cut_diagnostic(
                    component,
                    cut,
                    proposal,
                    component_inside,
                    combined_inside,
                    viable,
                    exclude,
                    current,
                )
                ranking = _strategy_ranking(cut_cost, diagnostic, "cut_cost")
                if (
                    proposal_best is None
                    or ranking > proposal_best
                    or (
                        ranking == proposal_best
                        and proposal_region is not None
                        and _prefer_geometry(
                            tuple(
                                proposal if i == component else region
                                for i, region in enumerate(current)
                            ),
                            tuple(
                                proposal_region if i == component else region
                                for i, region in enumerate(current)
                            ),
                            layout,
                            work,
                        )
                    )
                ):
                    proposal_best = ranking
                    proposal_region = proposal
                    proposal_cut = cut
                    proposal_diagnostic = diagnostic
                    proposal_labels = labels
            if (
                proposal_region is not None
                and proposal_diagnostic is not None
                and proposal_labels is not None
            ):
                component_proposals.append(
                    (
                        proposal_region,
                        component,
                        proposal_cut,
                        proposal_diagnostic,
                        proposal_labels,
                    )
                )
        if component_proposals:
            chosen = component_proposals[0]
            chosen_ranking = _strategy_ranking(component_choice, chosen[3], "component_choice")
            for item in component_proposals[1:]:
                ranking = _strategy_ranking(component_choice, item[3], "component_choice")
                if ranking > chosen_ranking or (
                    ranking == chosen_ranking
                    and _prefer_geometry(
                        tuple(
                            item[0] if i == item[1] else region for i, region in enumerate(current)
                        ),
                        tuple(
                            chosen[0] if i == chosen[1] else region
                            for i, region in enumerate(current)
                        ),
                        layout,
                        work,
                    )
                ):
                    chosen, chosen_ranking = item, ranking
            _, proposal_component, proposal_cut, _, proposal_labels = chosen
            # Apply the selected cut without the trial shortcuts. The membership and the
            # diagnostics then describe the region that the pass keeps.
            local = points[:, layout.indices[proposal_component]]
            applied = _apply_region_trimming(
                current[proposal_component], local, proposal_labels, (proposal_cut,), work=work
            )
            if applied is None:
                continue
            proposal_inside = (
                inside_component[:, proposal_component] & applied.classify(local).is_inside
            )
            diagnostic = _cut_diagnostic(
                proposal_component,
                proposal_cut,
                applied,
                proposal_inside,
                combined_inside,
                viable,
                exclude,
                current,
            )
            current[proposal_component] = applied
            inside_component[:, proposal_component] = proposal_inside
            combined_inside &= proposal_inside
            selected_cuts[proposal_component] = proposal_cut
            work.diagnostics_generated += 1
            if work.retain_diagnostics:
                selected_diagnostics.append(diagnostic)
    ranking = (
        int(np.count_nonzero(combined_inside & viable)),
        int(np.count_nonzero(~combined_inside & exclude)),
        int(np.count_nonzero(combined_inside & ~exclude)),
    )
    candidate = ComponentTrimResult(
        tuple(current),
        np.asarray([_numeric_region_measure(region) for region in current], dtype=float),
        tuple(selected_cuts),
        tuple(selected_diagnostics),
        final_viable_inside=int(np.count_nonzero(combined_inside & viable)),
        final_nonexcluded_inside=int(np.count_nonzero(combined_inside & ~exclude)),
        geometry_tie_evidence=tuple(work.geometry_ties),
        trimming_geometry_evidence=tuple(work.trimming_unavailable),
    )
    return candidate, ranking, combined_inside


def trim_components(
    samples: object,
    is_viable: object,
    order: object,
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    *,
    cut_cost: CutCostStrategy = preserve_viable_cut_cost,
    component_choice: ComponentChoiceStrategy = balanced_component_choice,
    optimal_choice: OptimalComponentChoiceStrategy | None = None,
    passes: TrimmingPasses = TrimmingPasses.REDUCED,
    controls: ComponentTrimmingControls = _DEFAULT_TRIMMING_CONTROLS,
) -> ComponentTrimResult:
    """Greedily trim a Cartesian product of component regions.
    A Cartesian product contains all combinations of local component designs.
    An anchor is an initially viable row inside the product that an extra pass must retain.
    Each pass processes one rejected-row order, making a greedy cut choice at each row.
    Lexicographic policies compare criteria in order and select by the first unequal value.

    Parameters
    ----------
    samples : array-like, shape (n_samples, layout.dimension)
        Evaluated full designs.
    is_viable : array-like of bool, shape (n_samples,)
        Designs to preserve when selecting cuts.
    order : array-like of int, shape (n_remove,) or (n_remove, n_orders)
        Zero-based rejected-sample orders.
    regions : sequence of CandidateRegion
        Current regions ordered like ``layout.indices``.
    layout : ComponentLayout
        Disjoint full-design variable mapping.
    cut_cost, component_choice : callable
        Each receives one ``CutDiagnostics`` and returns a nonempty finite ranking tuple, with
        larger values preferred.
        Use ``cut_cost`` within a component and ``component_choice`` between its best proposal and
        other components' proposals.
        Each region proposes and applies its own geometry using its stored configuration.
    optimal_choice : callable or None
        ``optimal_choice(incumbent, candidate)`` returns whether a pass should replace the current
        selection.
        ``incumbent`` is ``None`` before the first selection. The return must be Boolean.
        ``None`` uses full-product viable retention, excluded removal, then nonexcluded retention in
        that order.
    passes : TrimmingPasses, default=TrimmingPasses.REDUCED
        SINGLE tries all supplied orders without an anchor. FULL then repeats those orders for every
        viable anchor.
        REDUCED skips anchors retained by the best-ranking order result for the current anchor,
        including the unanchored group.
        This result need not be the globally selected best pass.
    controls : ComponentTrimmingControls, default=ComponentTrimmingControls()
        Pass cap, geometric tie-comparison work limit, and cut-history retention.
        A pass cap keeps the best candidate of a partial search and reports
        ``search_complete=False``.

    Returns
    -------
    ComponentTrimResult
        Best read-only region tuple, measures, cuts, and cut diagnostics.

    Notes
    -----
    Protecting an anchor changes which cuts are admissible and can change the greedy pass's selected
    geometry.
    REDUCED can evaluate fewer anchors than FULL and can return different geometry.
    FULL searches all requested anchors and orders unless a limit stops it; it does not search every
    cut combination.
    The box algorithm's REDUCED policy instead unions retained anchor masks across orders for the
    current anchor choice.
    It stops when that union covers every initially viable anchor, which can already occur in the
    unanchored group.
    Component trimming skips covered anchors using one best order result; the two policies have
    distinct search scopes.

    Unavailable proposal or individual-trial arithmetic retains the affected component and records
    trimming_geometry_evidence. Other proposals and requested passes still run.
    The final search_complete value is False when any individual geometry is unavailable.
    This differs from a completed proposal search that finds no useful cut.
    """

    if not isinstance(controls, ComponentTrimmingControls):
        raise TypeError("controls must be ComponentTrimmingControls")
    maximum_passes = controls.maximum_passes
    points, viable, removal = _trim_inputs(samples, is_viable, order, layout.dimension, "is_viable")
    work = _TrimWork(controls.geometry_work, controls.retain_diagnostics)
    if removal.ndim == 1:
        removal = removal[:, None]
    if isinstance(passes, str):
        passes = TrimmingPasses(passes.casefold().replace("-", "_"))
    if len(regions) != len(layout.indices):
        raise ValueError("regions and layout must have equal component counts")
    for region in regions:
        _require_trimming_capabilities(region)
    best_regions = tuple(regions)
    best_score = (-1, -1, -np.inf)
    best_cuts: tuple[object | None, ...] = tuple(None for _ in regions)
    best_diagnostics: tuple[CutDiagnostics, ...] = ()
    best_result: ComponentTrimResult | None = None
    pass_count = 0
    search_complete = True
    local_points = [points[:, indices] for indices in layout.indices]
    initial_component_inside = (
        np.column_stack(
            [
                region.classify(local).is_inside
                for region, local in zip(regions, local_points, strict=True)
            ]
        )
        if regions
        else np.empty((points.shape[0], 0), dtype=np.bool_)
    )
    regions = _refresh_region_evidence(regions, local_points, initial_component_inside)
    best_regions = tuple(regions)
    if removal.size == 0:
        measures = np.asarray(
            [_numeric_region_measure(region) for region in best_regions], dtype=float
        )
        return ComponentTrimResult(
            best_regions,
            measures,
            best_cuts,
            best_diagnostics,
            0,
            True,
            0,
            int(np.count_nonzero(np.all(initial_component_inside, axis=1) & viable)),
            int(np.count_nonzero(np.all(initial_component_inside, axis=1))),
        )
    initial_inside = np.all(initial_component_inside, axis=1)
    anchors = np.flatnonzero(viable & initial_inside)
    processed_anchors = np.zeros(anchors.size, dtype=bool)
    anchor: int | None = None
    while True:
        anchor_best_inside: BoolArray | None = None
        anchor_best_score = (-1, -1, -np.inf)
        for column in removal.T:
            if maximum_passes is not None and pass_count >= maximum_passes:
                search_complete = False
                break
            candidate_result, ranking, combined_inside = _component_trim_pass(
                points,
                viable,
                column,
                regions,
                layout,
                anchor,
                initial_component_inside,
                cut_cost=cut_cost,
                component_choice=component_choice,
                work=work,
            )
            pass_count += 1
            if ranking > anchor_best_score:
                anchor_best_score = ranking
                anchor_best_inside = combined_inside
            replace_best = (
                (
                    ranking > best_score
                    or (
                        ranking == best_score
                        and _prefer_geometry(candidate_result.regions, best_regions, layout, work)
                    )
                )
                if optimal_choice is None
                else optimal_choice(best_result, candidate_result)
            )
            if not isinstance(replace_best, (bool, np.bool_)):
                raise TypeError("optimal_choice must return bool")
            if replace_best:
                best_regions = candidate_result.regions
                best_score = ranking
                best_cuts = candidate_result.cuts
                best_diagnostics = candidate_result.diagnostics
                best_result = candidate_result
        if not search_complete:
            break
        if passes is TrimmingPasses.SINGLE or anchors.size == 0:
            break
        if passes is TrimmingPasses.REDUCED and anchor_best_inside is not None:
            processed_anchors |= anchor_best_inside[anchors]
        if anchor is not None:
            processed_anchors[np.flatnonzero(anchors == anchor)] = True
        next_anchor = np.flatnonzero(~processed_anchors)
        if next_anchor.size == 0:
            break
        anchor = int(anchors[next_anchor[0]])
    measures = np.asarray([_numeric_region_measure(region) for region in best_regions], dtype=float)
    excluded = np.zeros(points.shape[0], dtype=bool)
    excluded[removal.reshape(-1)] = True
    inside = np.all(
        np.column_stack(
            [
                region.classify(local).is_inside
                for region, local in zip(best_regions, local_points, strict=True)
            ]
        ),
        axis=1,
    )
    return ComponentTrimResult(
        best_regions,
        measures,
        best_cuts,
        best_diagnostics,
        pass_count,
        search_complete and not work.trimming_unavailable,
        int(np.count_nonzero(inside & excluded)),
        int(np.count_nonzero(inside & viable)),
        int(np.count_nonzero(inside & ~excluded)),
        work.proposed,
        work.completed,
        work.diagnostics_generated,
        tuple(work.geometry_ties),
        tuple(work.trimming_unavailable),
    )


def _select_leanness_removal(
    removal_candidate: BoolArray,
    inside_all_keep: BoolArray,
) -> tuple[BoolArray, BoolArray]:
    """Select the candidate removals that are useful and preserve kept samples.

    A candidate removal is
    performed only when it removes at least one sample outside
    ``inside_all_keep`` and removes no sample inside it.

    Parameters
    ----------
    removal_candidate : numpy.ndarray of bool, shape (n_samples, n_candidates)
        Column ``j`` marks the samples that candidate ``j`` would remove.
    inside_all_keep : numpy.ndarray of bool, shape (n_samples,)
        Samples currently inside every component that must be kept.

    Returns
    -------
    tuple of numpy.ndarray of bool
        ``(perform_removal, trim_removal)``: the candidates that may be applied
        (shape ``(n_candidates,)``) and the union of the samples they remove
        (shape ``(n_samples,)``).
    """

    wanted = np.any(removal_candidate & ~inside_all_keep[:, None], axis=0)
    can_be_removed = ~np.any(removal_candidate & inside_all_keep[:, None], axis=0)
    perform_removal = can_be_removed & wanted
    trim_removal = np.any(removal_candidate[:, perform_removal], axis=1)
    return perform_removal, trim_removal


def component_trimming_leanness(
    samples: object,
    is_keep: object,
    order: object,
    component_indices: ComponentLayout | Sequence[object],
    regions: Sequence[CandidateRegion],
) -> tuple[CandidateRegion, ...]:
    """Remove unsupported component geometry while preserving kept samples.

    Returns a region tuple in component order.  ``component_indices`` may be a
    validated layout or a sequence of zero-based index arrays.

    Protect kept samples that initially belong to every component.
    Offer each rejected sample still inside the product to every component in turn.
    Consider individual cuts that remove non-kept rows and preserve all protected kept rows.
    Attempt to combine the safe cuts. If their combined geometry is unavailable, loses a protected
    row,
    or retains the rejected target, apply the first individually safe trial instead.
    The accepted geometry can therefore remove fewer rows than the union of proposed removal masks.
    If no safe cut exists, leave that component unchanged for the rejected sample.

    Individual safe cuts need not remain safe when their descriptions are combined or their
    sample-backed geometry is refitted.
    Validate the combined region's actual membership before accepting it.
    This preserves the kept-sample guarantee of component leanness trimming while removing
    unsupported geometry.
    The guarantee concerns evaluated protected samples; it does not certify performance of every
    unsampled design.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    is_keep : object
        One Boolean entry per sample. Retain rows whose entries are true.
    order : object
        Zero-based sample-priority order used when computing leanness.  A
        two-dimensional order uses its first column only; leanness takes a
        single removal order.
    component_indices : ComponentLayout | Sequence[object]
        Zero-based indices selecting entries from the corresponding array or component sequence.
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.

    Returns
    -------
    tuple[CandidateRegion, ...]
        Leaner candidate region for each component, in component order.

    Raises
    ------
    ValueError
        If the samples, mask, order, or region count are inconsistent.
    TrimmingGeometryUnavailableError
        A proposal cannot preserve finite geometry. This tuple-only interface
        cannot report incomplete geometry evidence in its returned value.
    """

    work = _TrimWork(GeometryWorkPolicy(), False)
    result, _ = _component_leanness_pass(
        samples,
        is_keep,
        order,
        component_indices,
        regions,
        collect_diagnostics=False,
        work=work,
    )
    if work.trimming_unavailable:
        raise TrimmingGeometryUnavailableError("leanness proposal geometry is unavailable")
    return result


def _component_leanness_pass(
    samples: object,
    is_keep: object,
    order: object,
    component_indices: ComponentLayout | Sequence[object],
    regions: Sequence[CandidateRegion],
    *,
    collect_diagnostics: bool = True,
    work: _TrimWork | None = None,
) -> tuple[tuple[CandidateRegion, ...], tuple[CutDiagnostics, ...]]:
    """Run leanness trimming and report the regions plus per-cut diagnostics.

    Implements :func:`component_trimming_leanness`; the public wrapper drops the
    diagnostics and
    skips the region-measure work needed to build them.
    The supplied work counter may include preceding trimming work; its counts
    then cover both stages.
    Unavailable proposal arithmetic preserves the affected component and records
    work.trimming_unavailable. Other available component proposals still run.
    """

    points = np.asarray(samples)
    if points.ndim != 2:
        raise ValueError("samples must be a matrix")
    layout = (
        component_indices
        if isinstance(component_indices, ComponentLayout)
        else ComponentLayout(
            tuple(np.asarray(index, dtype=int) for index in component_indices),
            points.shape[1],
        )
    )
    points, keep, removal = _trim_inputs(samples, is_keep, order, layout.dimension, "is_keep")
    work = work or _TrimWork(GeometryWorkPolicy(), collect_diagnostics)
    if removal.ndim == 2:
        removal = removal[:, 0] if removal.shape[1] else removal.reshape(0)
    if removal.ndim != 1:
        raise ValueError("order must be one- or two-dimensional")
    current = list(regions)
    if len(current) != len(layout.indices):
        raise ValueError("regions and layout must have equal component counts")
    for region in current:
        _require_trimming_capabilities(region)
    locals_ = [points[:, indices] for indices in layout.indices]
    inside_component = np.column_stack(
        [region.classify(local).is_inside for region, local in zip(current, locals_, strict=True)]
    )
    current = list(_refresh_region_evidence(current, locals_, inside_component))
    if removal.size == 0:
        return tuple(current), ()
    diagnostics: list[CutDiagnostics] = []
    inside_all = np.all(inside_component, axis=1)
    inside_all_keep = inside_all & keep
    for remove_index in removal:
        if not inside_all[remove_index]:
            continue
        for component, local in enumerate(locals_):
            if not inside_component[remove_index, component]:
                continue
            region = current[component]
            try:
                removal_masks, payloads = _region_removal_proposals(
                    region,
                    local,
                    inside_component[:, component],
                    inside_all_keep,
                    int(remove_index),
                )
            except (TrimmingGeometryUnavailableError, GeometryUnavailableError) as error:
                # Keep the affected geometry. A completed lack of useful cuts
                # and an unavailable proposal are distinct outcomes.
                status = (
                    error.status
                    if isinstance(error, GeometryUnavailableError)
                    else "arithmetic-unavailable"
                )
                if not any(item.status == status for item in work.trimming_unavailable):
                    work.trimming_unavailable.append(GeometryEvidence(None, False, status))
                continue
            work.proposed += len(payloads)
            proposals: list[tuple[object, CandidateRegion, BoolArray]] = []
            for candidate_index, cut in enumerate(payloads):
                work.completed += 1
                labels = inside_component[:, component] & ~removal_masks[:, candidate_index]
                proposal = _apply_region_trimming(region, local, labels, (cut,), work=work)
                if proposal is None:
                    continue
                actual_inside = proposal.classify(local).is_inside
                if actual_inside[remove_index]:
                    continue
                removed = inside_component[:, component] & ~actual_inside
                proposals.append((cut, proposal, removed))
            if not proposals:
                continue
            candidate_matrix = np.column_stack([removed for _, _, removed in proposals])
            perform_removal, trim_removal = _select_leanness_removal(
                candidate_matrix, inside_all_keep
            )
            if not np.any(trim_removal):
                continue
            performed = [
                proposal for proposal, flag in zip(proposals, perform_removal, strict=True) if flag
            ]
            labels = inside_component[:, component] & ~trim_removal
            updated = _apply_region_trimming(
                region, local, labels, tuple(cut for cut, _, _ in performed)
            )
            combined_membership = None if updated is None else updated.classify(local).is_inside
            if (
                updated is None
                or combined_membership is None
                or np.any(inside_all_keep & ~combined_membership)
                or combined_membership[remove_index]
            ):
                # Individually safe proposal descriptions need not be safe when combined.
                # A repeatable safe trial still makes progress without losing kept evidence.
                performed = performed[:1]
                updated = performed[0][1]
            assert updated is not None
            actual_inside = updated.classify(local).is_inside
            component_inside = inside_component[:, component]
            work.diagnostics_generated += len(performed)
            if collect_diagnostics:
                for performed_cut, performed_region, performed_removed in performed:
                    diagnostics.append(
                        _leanness_diagnostics(
                            component,
                            performed_cut,
                            performed_region,
                            inside_all & ~performed_removed,
                            keep,
                            component_inside & ~performed_removed,
                            current,
                        )
                    )
            current[component] = updated
            inside_component[:, component] &= actual_inside
            inside_all = np.all(inside_component, axis=1)
    return tuple(current), tuple(diagnostics)


def _leanness_diagnostics(
    component: int,
    cut: object,
    proposal: CandidateRegion,
    inside: BoolArray,
    keep: BoolArray,
    component_inside: BoolArray,
    regions: Sequence[CandidateRegion],
) -> CutDiagnostics:
    """Describe one applied leanness cut with the shared cut-diagnostics fields."""
    proposal_measure = _numeric_region_measure(proposal)
    total_measure = float(
        np.prod(
            [
                proposal_measure if index == component else _numeric_region_measure(item)
                for index, item in enumerate(regions)
            ]
        )
    )
    excluded_inside = int(np.count_nonzero(inside & ~keep))
    return CutDiagnostics(
        component,
        cut,
        int(np.count_nonzero(component_inside & keep)),
        excluded_inside,
        int(np.count_nonzero(~inside & ~keep)),
        int(np.count_nonzero(inside)) - excluded_inside,
        proposal_measure,
        total_measure,
    )
