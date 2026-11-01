# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Trim component regions and record cut outcomes.

Removal masks describe which sample rows each proposed cut excludes. Ordered criteria select cuts
and complete passes.
Leanness removes unsupported geometry while preserving every kept sample.
The Cartesian product requires a row to lie inside every component region.
Leanness means removing geometry unsupported by kept evaluated samples.
A removal mask contains true for each row that a proposed cut would remove.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray

from ._component_regions import _numeric_region_measure, _require_trimming_capabilities
from ._sample_contracts import _binary_labels, _trim_inputs
from .geometry_policy import GeometryEvidence, GeometryUnavailableError
from .models import TrimmingPasses, TrimmingTimings
from .regions import (
    CandidateRegion,
    ComponentLayout,
)
from .regions.base import TrimmableCandidateRegion, TrimmingGeometryUnavailableError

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
        no-cut searches. The built-in pass chooser requires them and
        ``residual_exclusions``.
    candidates_proposed, candidates_completed : int
        Candidate descriptions produced and candidate cuts actually considered,
        respectively. Their difference is unprocessed proposed work.
    diagnostics_generated : int
        Selected-cut diagnostics across examined passes, also when the history
        is not retained.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...]
        Unavailable proposal or individual-trial geometry during the search. Each
        reason has change=None and complete=False. Available proposals remain
        eligible, but the incomplete search cannot certify convergence.
    viable_volume : float | None
        Sample estimate of the viable volume that the full product keeps, in full-design
        units (see :func:`_viable_box_volume`). It is the ``VolumeInsideViable`` value of
        the pass chooser. ``None`` when the producer did not compute it, for example a custom
        trimmer.
    timings : TrimmingTimings | None
        Seconds of the propose, rank, and apply steps over all passes. The value is ``None``
        when the producer did not measure them, for example a custom trimmer.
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
    trimming_geometry_evidence: tuple[GeometryEvidence, ...] = ()
    viable_volume: float | None = None
    timings: TrimmingTimings | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CutDiagnostics(ImmutableArrayRecord):
    """Observed consequences of applying one candidate cut.

    Counts refer to the evaluated sample.  ``component_measure`` is local to
    the proposed region; ``total_measure`` is the product across components.
    Component trimming ranks a proposal with exact masks without building its region.
    Its measures then come from a function that builds and measures the region on first
    use. This is lazy evaluation: the default rankings read only counts, so they never pay
    for the region. Retained cut histories hold measured values.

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
    measures : tuple of float or callable
        ``(component_measure, total_measure)``, or a function without arguments that
        returns them. The first read of either measure calls the function once and keeps
        its values. The function can raise ``TrimmingGeometryUnavailableError``.
    component_viable_inside, component_excluded_removed, component_nonexcluded_inside : int
        Corresponding local counts using only the proposed component's
        membership. Other components do not restrict these local counts.
        ``component_excluded_removed`` counts the excluded rows that this cut removes from the
        component, so a row already outside the component gives no credit.
    viable_volume_source : float, callable, or None, default=None
        Sample estimate of the viable volume that the full proposed product keeps (see
        :func:`_viable_box_volume`). It can also be a function without arguments that
        returns the estimate. The first read of ``viable_volume`` calls the function once
        and keeps its value.
        ``None`` marks an unavailable estimate.
    component_measure : float
        Read-only geometric measure of the proposed component region after this cut.
    total_measure : float
        Read-only product of the component-region measures after the cut.
    viable_volume : float or None
        Read-only viable-volume estimate of the full proposed product, the
        ``VolumeInsideViable`` value; ``None`` when unavailable.
    """

    component_index: int
    cut: object
    viable_inside: int
    excluded_inside: int
    excluded_removed: int
    nonexcluded_inside: int
    measures: tuple[float, float] | Callable[[], tuple[float, float]]
    component_viable_inside: int = 0
    component_excluded_removed: int = 0
    component_nonexcluded_inside: int = 0
    viable_volume_source: float | Callable[[], float] | None = None

    @property
    def component_measure(self) -> float:
        """Return the geometric measure of the proposed component region.

        No call-time inputs.

        Returns
        -------
        float
            Finite nonnegative component measure from the lazy measuring callback.
            The first access can construct geometry and can raise when it is unavailable.
        """
        return self._measured()[0]

    @property
    def total_measure(self) -> float:
        """Return the product of the component-region measures after the cut.

        No call-time inputs.

        Returns
        -------
        float
            Product of component measures after this proposal. The unchecked product
            can overflow to positive infinity or NaN.
        """
        return self._measured()[1]

    @property
    def viable_volume(self) -> float | None:
        """Return the viable-volume estimate; replace an estimating function by its value.

        No call-time inputs.

        Returns
        -------
        float or None
            Estimated full-design viable volume, or None when unavailable. A supplied
            zero-argument estimator runs once; later accesses reuse its scalar result.
        """
        if callable(self.viable_volume_source):
            object.__setattr__(self, "viable_volume_source", float(self.viable_volume_source()))
        return cast(float | None, self.viable_volume_source)

    def _measured(self) -> tuple[float, float]:
        """Return the two measures; replace a measuring function by its values.

        No call-time inputs.

        Returns
        -------
        tuple[float, float]
            ``(component_measure, total_measure)``. Component trimming gives a finite
            nonnegative component measure and an unchecked product that can overflow to
            ``+inf`` or NaN.

        Raises
        ------
        TrimmingGeometryUnavailableError
            If the measuring function cannot build the trial region.
        """
        if callable(self.measures):
            object.__setattr__(self, "measures", tuple(self.measures()))
        return cast(tuple[float, float], self.measures)


class CutCostStrategy(Protocol):
    """Rank cuts proposed within one component; larger values are preferred."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Rank one proposed cut by ordered criteria.

        At the first unequal criterion, the cut with the larger value wins.

        Parameters
        ----------
        diagnostic : CutDiagnostics
            Observed consequences of one cut proposed within one component.

        Returns
        -------
        tuple[float, ...]
            Nonempty tuple of finite criteria. Component trimming raises ``ValueError`` for an
            empty tuple or a value that is not finite.
        """
        ...


class ComponentChoiceStrategy(Protocol):
    """Rank the best proposals from different components."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Rank one component cut proposal. Larger values are preferred.

        Parameters
        ----------
        diagnostic : CutDiagnostics
            Observed consequences of the best cut proposed for one component.

        Returns
        -------
        tuple[float, ...]
            Nonempty tuple of finite criteria; at the first unequal criterion, the larger value
            wins. Component trimming raises ``ValueError`` for an empty tuple or a value that
            is not finite.
        """
        ...


class OptimalComponentChoiceStrategy(Protocol):
    """Return true when a candidate pass should replace the best pass selected so far."""

    def __call__(
        self,
        incumbent: ComponentTrimResult | None,
        candidate: ComponentTrimResult,
    ) -> bool:
        """Return whether a candidate trimming pass should replace the best result so far.

        Parameters
        ----------
        incumbent : ComponentTrimResult or None
            Best pass selected so far, or ``None`` before the first selection.
        candidate : ComponentTrimResult
            Result of the pass just completed.

        Returns
        -------
        bool
            True to replace ``incumbent`` with ``candidate``. Component trimming raises
            ``TypeError`` for a result that is not a Python or NumPy Boolean.
        """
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
    retain_diagnostics : bool, default=True
        Whether the trimmer retains the selected cut history. Memory grows with the number
        of selected cuts. Final populations and work counters are available when history is
        omitted.

    Raises
    ------
    ValueError
        If ``maximum_passes`` is not a positive integer or ``None``.
    TypeError
        If ``retain_diagnostics`` is not a bool.
    """

    maximum_passes: int | None = None
    retain_diagnostics: bool = True

    def __post_init__(self) -> None:
        """Require each control to have its documented type and range.

        No call-time inputs.

        The method reads ``maximum_passes`` and ``retain_diagnostics`` from this record.
        The pass cap is a positive non-Boolean integer or None. The retention flag is Boolean.
        None leaves the pass count uncapped; it does not change the pass chooser.

        Returns
        -------
        None
            No return value.
        """
        if self.maximum_passes is not None and (
            isinstance(self.maximum_passes, bool)
            or not isinstance(self.maximum_passes, int)
            or self.maximum_passes < 1
        ):
            raise ValueError("maximum_passes must be a positive integer or None")
        if not isinstance(self.retain_diagnostics, bool):
            raise TypeError("retain_diagnostics must be bool")


# Shared default of the built-in trimmer. The record is frozen, so sharing it is safe.
_DEFAULT_TRIMMING_CONTROLS = ComponentTrimmingControls()


def _viable_box_volume(samples: FloatArray, retained_viable: BoolArray) -> float:
    """Return the sample estimate of the viable volume that a candidate keeps.

    The function builds the bounding box of the retained viable rows: the coordinate-wise
    minimum and maximum of those rows. It multiplies the box volume by the fraction of all
    sampled rows inside that box that are retained viable rows. It returns zero when no
    viable row is retained.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Full-design trimming rows, with one design per row.
    retained_viable : BoolArray, shape (n_samples,)
        True for the viable rows that the candidate keeps inside its full product.

    Returns
    -------
    float
        Nonnegative estimate in full-design units. One retained viable row gives a box of zero
        width, so the estimate is zero.

    Notes
    -----
    The rankings maximize this estimate. For uniform samples,
    the fraction of rows inside the box that are viable estimates the viable fraction of the
    box, so the product estimates the retained viable volume. The estimate penalizes a region
    that keeps few viable rows, which the region measure alone cannot do. Inclusive bounds
    count every retained viable row inside its own box, so the fraction lies in ``(0, 1]``.
    The volume is a plain product of side lengths.
    """
    count = int(np.count_nonzero(retained_viable))
    if count == 0:
        return 0.0
    retained_rows = samples[retained_viable]
    lower = np.min(retained_rows, axis=0)
    upper = np.max(retained_rows, axis=0)
    in_box = np.all((samples >= lower) & (samples <= upper), axis=1)
    return float(count / np.count_nonzero(in_box) * np.prod(upper - lower))


def _diagnostic_ranking(
    diagnostic: CutDiagnostics,
    selection_criteria: Sequence[SelectionCriterion],
) -> tuple[float, ...]:
    """Convert named and custom criteria to ranks where larger values are preferred.

    Each named criterion maps to a count or estimate whose larger value is better. A name
    describes a cost to minimize, and its rank orders cuts as that cost does. For example,
    ``"NumberInsideExclude"`` ranks by excluded rows removed, which orders cuts as the cost
    "excluded rows still inside" does. A custom criterion returns a cost to minimize, and the
    function negates it. Names ignore case, underscores, and hyphens. Only the requested
    criteria are read, so a lazily estimated value costs nothing when no criterion reads it.

    Parameters
    ----------
    diagnostic : CutDiagnostics
        Consequences of one candidate cut.
    selection_criteria : Sequence[SelectionCriterion]
        Nonempty ordered criteria. Each criterion is a name or a function. The names are
        ``"NumberInsideViable"``, ``"NumberViable"``, ``"NumberInsideExclude"``,
        ``"NumberExclude"``, ``"NumberInsideNotExclude"``, and ``"VolumeInsideViable"``. The
        last name ranks by the viable-volume estimate of the full proposed product,
        :attr:`CutDiagnostics.viable_volume`. A function returns one finite cost.

    Returns
    -------
    tuple[float, ...]
        One finite rank per criterion, compared in order with larger values preferred.

    Raises
    ------
    ValueError
        If the criteria are empty or a name is unknown. If a custom cost is not one finite
        value. If ``"VolumeInsideViable"`` is requested for a diagnostic without the
        estimate.
    """

    def viable_volume() -> float:
        """Return the viable-volume estimate, or raise when it is unavailable.

        No call-time inputs.

        Returns
        -------
        float
            The enclosing diagnostic's viable-volume estimate. If it is None, the function
            raises ValueError, because this ranking rule requires a volume estimate.
        """
        value = diagnostic.viable_volume
        if value is None:
            raise ValueError("VolumeInsideViable requires the viable-volume estimate")
        return value

    values: dict[str, Callable[[], float]] = {
        "numberinsideviable": lambda: float(diagnostic.viable_inside),
        "numberviable": lambda: float(diagnostic.component_viable_inside),
        "numberinsideexclude": lambda: float(diagnostic.excluded_removed),
        "numberexclude": lambda: float(diagnostic.component_excluded_removed),
        "numberinsidenotexclude": lambda: float(diagnostic.component_nonexcluded_inside),
        "volumeinsideviable": viable_volume,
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
            value_of = values[normalized]
        except KeyError as error:
            raise ValueError(f"unknown selection criterion: {criterion}") from error
        ranking.append(value_of())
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
        Named criteria, such as ``"NumberInsideExclude"``, or scalar custom costs. A custom
        cost is smaller-is-better, while returned rankings prefer larger ranks. The function
        therefore negates custom costs.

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
    return _diagnostic_ranking(diagnostic, selection_criteria)


def balanced_component_choice(
    diagnostic: CutDiagnostics,
    *,
    selection_criteria: Sequence[SelectionCriterion] | None = None,
) -> tuple[float, ...]:
    """Rank competing component cuts with a balanced lexicographic policy.

    The default prioritizes full-product viable retention, product exclusion
    removal, then component-local removal and retention counts.
    ``selection_criteria`` follows :func:`preserve_viable_cut_cost`.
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
        Finite rank values, compared in listed order with larger values preferred. The default
        order is global viable retention, global excluded removal, local excluded removal, local
        viable retention, and then local nonexcluded retention.
    """

    if selection_criteria is None:
        return (
            float(diagnostic.viable_inside),
            float(diagnostic.excluded_removed),
            float(diagnostic.component_excluded_removed),
            float(diagnostic.component_viable_inside),
            float(diagnostic.component_nonexcluded_inside),
        )
    return _diagnostic_ranking(diagnostic, selection_criteria)


def choose_component_trim_result(
    incumbent: ComponentTrimResult | None,
    candidate: ComponentTrimResult,
    *,
    selection_criteria: Sequence[SelectionCriterion] = (
        "NumberInsideViable",
        "NumberInsideExclude",
        "NumberInsideNotExclude",
    ),
) -> bool:
    """Choose whether a complete trimming pass replaces the best result so far.

    ``incumbent=None`` always accepts the candidate. Otherwise the final full-product
    counts of each pass are ranked lexicographically; cut-history length never adds weight.
    The incumbent is the selected result before this comparison.
    Lexicographic ranking compares entries in order and uses the first unequal entry.
    An exact tie keeps the incumbent.

    The default criteria first keep the most viable rows inside the product. They then leave
    the fewest excluded rows inside and keep the most nonexcluded rows inside.
    :func:`trim_components` uses this rule when ``optimal_choice`` is ``None``.

    Every supplied pass takes part, also a pass whose product contains no sampled row. The
    ranking criteria already state the trimming goal, so between two passes that keep no
    viable row, the pass that leaves fewer excluded rows inside wins. A returned region without
    evidence is reported by the retained-evidence check of the optimizers
    (``no-valid-sample``), so this rule keeps the outcome truthful.

    Parameters
    ----------
    incumbent : ComponentTrimResult | None
        Currently selected trimming result, or ``None`` before the first candidate.
    candidate : ComponentTrimResult
        Candidate result being compared with the best result so far.
    selection_criteria : Sequence[SelectionCriterion]
        Ordered criterion names or custom functions. Names compare without letter case,
        underscores, or hyphens. ``NumberInsideViable`` counts viable rows inside; more is
        better. ``NumberInsideExclude`` counts excluded rows inside; fewer is better.
        ``NumberInsideNotExclude`` counts nonexcluded rows inside; more is better.
        ``VolumeInsideViable`` is the sample estimate of the viable volume that the product
        keeps, ``ComponentTrimResult.viable_volume``; larger is better.
        A custom function receives one ``ComponentTrimResult`` and returns one finite cost;
        a smaller cost is better.

    Returns
    -------
    bool
        True when ``candidate`` is preferred.

    Raises
    ------
    ValueError
        If the criteria are empty or unknown. If a custom cost is not one finite value. If a
        compared result lacks ``final_viable_inside``, ``residual_exclusions``, or
        ``final_nonexcluded_inside``. If a compared result lacks ``viable_volume`` for
        ``VolumeInsideViable``.

    Notes
    -----
    ``VolumeInsideViable`` multiplies two factors. The first is the volume of the bounding
    box of the retained viable rows. The second is the fraction of sampled rows inside that
    box that are retained viable rows. The criterion therefore ranks viable evidence, not
    the region measure: a large region with a single viable row has a zero estimate.
    """

    def ranking(result: ComponentTrimResult) -> tuple[float, ...]:
        """Convert the configured criteria to ranks of one pass, larger values preferred.

        Parameters
        ----------
        result : ComponentTrimResult
            Complete trimming pass with its final population counts and component
            measures.

        Returns
        -------
        tuple[float, ...]
            One rank per criterion, in criterion order. The excluded-row count and custom
            costs are negated, so a larger rank is always better.
        """
        if (
            result.final_viable_inside is None
            or result.final_nonexcluded_inside is None
            or result.residual_exclusions is None
        ):
            raise ValueError("component choice requires final population counts")
        values: dict[str, float | None] = {
            "numberinsideviable": float(result.final_viable_inside),
            "numberinsideexclude": -float(result.residual_exclusions),
            "numberinsidenotexclude": float(result.final_nonexcluded_inside),
            "volumeinsideviable": result.viable_volume,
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
                    named = values[normalized]
                except KeyError as error:
                    raise ValueError(f"unknown selection criterion: {criterion}") from error
                if named is None:
                    raise ValueError(
                        "VolumeInsideViable requires ComponentTrimResult.viable_volume"
                    )
                ranked.append(named)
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

    Parameters
    ----------
    strategy : callable
        Ranking strategy called with ``diagnostic``.
    diagnostic : CutDiagnostics
        Consequences of one candidate cut.
    name : str
        Strategy name used in the error message.

    Returns
    -------
    tuple[float, ...]
        The nonempty finite ranking.

    Raises
    ------
    ValueError
        If the ranking is empty or contains a value that is not finite.
    TrimmingGeometryUnavailableError
        If the strategy reads a measure whose trial geometry is unavailable.
    """
    ranking = strategy(diagnostic)
    if not ranking or any(not np.isfinite(value) for value in ranking):
        raise ValueError(f"{name} must return a nonempty finite tuple")
    return ranking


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
        The matrix has no columns when the target is outside or no kept row is inside.

    Raises
    ------
    ValueError
        If the region returns a non-Boolean or misaligned removal matrix.

    Notes
    -----
    The region sees every currently inside row, including unprotected rows.
    These rows can define feasible cut directions and geometric support.
    The function expands the local masks back to the shared batch before components are
    compared. It keeps only proposals that actually remove the requested row.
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
    """Update region data before ranking while preserving each supplied row's membership.

    An update with empty supporting data is accepted only when its geometry is representable,
    its outer domain is unchanged, and it preserves every supplied row's initial
    membership. Subsequent proposals and rankings use these refreshed objects.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Component regions in layout order.
    local_points : Sequence[FloatArray]
        Component-coordinate rows of each component, with the same row count.
    initial_inside : BoolArray, shape (n_samples, n_components)
        Initial membership of each row in each component.

    Returns
    -------
    tuple[CandidateRegion, ...]
        Refreshed regions; a region whose update fails or changes a membership is kept as
        given.

    Raises
    ------
    ValueError
        If an update changes the region bounds.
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
class _TrialRegion:
    """Build the trial copy of one proposal once, when it is first needed.

    Calling the object returns the trial region, or None when its geometry is unavailable.
    The first call applies the proposal with ``trial=True`` and records an unavailable
    reason in ``work``; later calls reuse that result.
    """

    region: CandidateRegion
    local: FloatArray
    labels: BoolArray
    cut: object
    work: _TrimWork
    built: bool = False
    result: CandidateRegion | None = None

    def __call__(self) -> CandidateRegion | None:
        """Return the trial region of the proposal, building it on the first call.

        No call-time inputs.

        Returns
        -------
        CandidateRegion or None
            Cached proposed region, or None when trial reconstruction is unavailable.
            The first call applies the cut; later calls reuse that result.
        """
        if not self.built:
            self.result = _apply_region_trimming(
                self.region, self.local, self.labels, (self.cut,), work=self.work, trial=True
            )
            self.built = True
        return self.result


@dataclass(slots=True)
class _TrimWork:
    """Keep candidate-work counters and step times independently from optional cut history."""

    retain_diagnostics: bool
    proposed: int = 0
    completed: int = 0
    diagnostics_generated: int = 0
    trimming_unavailable: list[GeometryEvidence] = field(default_factory=list)
    propose_seconds: float = 0.0
    rank_seconds: float = 0.0
    apply_seconds: float = 0.0

    def timings(self) -> TrimmingTimings:
        """Return the accumulated propose, rank, and apply seconds.

        No call-time inputs.

        Returns
        -------
        TrimmingTimings
            Accumulated elapsed seconds for proposal construction, ranking, and application.
        """
        return TrimmingTimings(self.propose_seconds, self.rank_seconds, self.apply_seconds)


@dataclass(slots=True)
class _PassReplay:
    """Keep the unanchored pass states needed to resume a later anchored pass.

    ``exit_step`` has one entry per sample and component. Its value is the first removal
    step that excludes the row, or the number of steps when the row stays. ``states``
    stores immutable region references, selected cuts, and retained diagnostics before
    each step. These records let an anchored pass reuse the prefix that keeps its anchor.
    """

    exit_step: IntArray
    states: list[
        tuple[
            tuple[CandidateRegion, ...],
            tuple[object | None, ...],
            tuple[CutDiagnostics, ...],
        ]
    ] = field(default_factory=list)


@dataclass(slots=True)
class _ProposalCache:
    """Reuse exact-mask proposals only for the same region and identical numerical inputs.

    ``entries`` maps region identity, component, target, membership, and protected rows to
    removal masks and payloads. ``regions`` retains the objects so their identities cannot
    be recycled during the search. Nonexact proposals are never stored.
    """

    entries: dict[tuple[int, int, int, bytes, bytes], tuple[BoolArray, tuple[object, ...]]] = field(
        default_factory=dict
    )
    regions: dict[int, CandidateRegion] = field(default_factory=dict)


def _product_measures(
    component: int, region: CandidateRegion, current: Sequence[CandidateRegion]
) -> tuple[float, float]:
    """Return the measure of ``region`` and the product measure with it replacing ``component``.

    Parameters
    ----------
    component : int
        Zero-based index of the replaced component.
    region : CandidateRegion
        Proposed region of that component.
    current : Sequence[CandidateRegion]
        Current component regions.

    Returns
    -------
    tuple[float, float]
        Finite nonnegative component measure, and nonnegative product measure. The product
        is not checked: it can overflow to ``+inf``, or become NaN when an overflowed partial
        product meets a zero measure.

    Raises
    ------
    ValueError
        If a region measure is not a finite nonnegative real scalar.
    """
    region_measure = _numeric_region_measure(region)
    total_measure = float(
        np.prod(
            [
                region_measure if index == component else _numeric_region_measure(item)
                for index, item in enumerate(current)
            ]
        )
    )
    return region_measure, total_measure


def _cut_diagnostic(
    component: int,
    cut: object,
    measures: tuple[float, float] | Callable[[], tuple[float, float]],
    component_inside: BoolArray,
    combined_inside: BoolArray,
    viable: BoolArray,
    exclude: BoolArray,
    points: FloatArray,
    component_inside_before: BoolArray,
) -> CutDiagnostics:
    """Count the rows that a component cut keeps and removes.

    ``component_inside`` is the component membership with the cut, and ``combined_inside``
    the joint membership of all components before it. ``measures`` holds the region measures
    or a function that computes them (see :class:`CutDiagnostics`). ``viable`` and ``exclude``
    mark the protected rows and the rows listed in any removal order of the call.

    Parameters
    ----------
    component : int
        Zero-based index of the cut component.
    cut : object
        Proposed cut.
    measures : tuple[float, float] | Callable[[], tuple[float, float]]
        Measures, or a function that computes them on first use.
    component_inside : BoolArray, shape (n_samples,)
        Membership in the cut component after the cut.
    combined_inside : BoolArray, shape (n_samples,)
        Joint membership of all components before the cut.
    viable : BoolArray, shape (n_samples,)
        Protected rows.
    exclude : BoolArray, shape (n_samples,)
        Rows listed in any removal order.
    points : FloatArray, shape (n_samples, n_variables)
        Full-design trimming rows. They supply the viable-volume estimate.
    component_inside_before : BoolArray, shape (n_samples,)
        Membership in the cut component before the cut. A row already outside the component
        gives this cut no credit in the local exclusion count.

    Returns
    -------
    CutDiagnostics
        Product counts from ``combined_inside & component_inside`` and local counts from
        ``component_inside`` alone. The viable-volume estimate of the proposed product is
        computed on first read, because the default rankings never read it.
    """
    inside = combined_inside & component_inside
    excluded_inside = int(np.count_nonzero(inside & exclude))
    retained_viable = inside & viable
    return CutDiagnostics(
        component,
        cut,
        int(np.count_nonzero(retained_viable)),
        excluded_inside,
        int(np.count_nonzero(~inside & exclude)),
        int(np.count_nonzero(inside)) - excluded_inside,
        measures,
        int(np.count_nonzero(component_inside & viable)),
        int(np.count_nonzero(component_inside_before & ~component_inside & exclude)),
        int(np.count_nonzero(component_inside & ~exclude)),
        lambda: _viable_box_volume(points, retained_viable),
    )


def _measure_on_demand(
    trial: _TrialRegion, component: int, regions: Sequence[CandidateRegion]
) -> Callable[[], tuple[float, float]]:
    """Return a function that builds the trial region of a proposal and measures it.

    The function raises ``TrimmingGeometryUnavailableError`` when the trial geometry is
    unavailable. ``regions`` holds the component regions before the proposal.

    Parameters
    ----------
    trial : _TrialRegion
        Trial builder of the proposal.
    component : int
        Zero-based index of the proposal component.
    regions : Sequence[CandidateRegion]
        Component regions before the proposal.

    Returns
    -------
    Callable[[], tuple[float, float]]
        Function that returns the component and product measures.
    """

    def measures() -> tuple[float, float]:
        """Build the trial region on first use and return its product measures.

        No call-time inputs.

        Returns
        -------
        tuple[float, float]
            Finite nonnegative component measure and unchecked full-region product.
            The function builds the trial geometry lazily.

        Raises
        ------
        TrimmingGeometryUnavailableError
            If reconstruction returns None.
        """
        region = trial()
        if region is None:
            raise TrimmingGeometryUnavailableError("trial geometry of a proposal is unavailable")
        return _product_measures(component, region, regions)

    return measures


def _proposal_ranking(
    strategy: CutCostStrategy | ComponentChoiceStrategy, diagnostic: CutDiagnostics, name: str
) -> tuple[float, ...] | None:
    """Rank a proposal, or return None if a measure it reads has unavailable trial geometry.

    The trial application records the unavailable reason in the shared work (see
    ``_apply_region_trimming``), so the proposal leaves the search as an unavailable trial does.

    Parameters
    ----------
    strategy : CutCostStrategy | ComponentChoiceStrategy
        Ranking strategy.
    diagnostic : CutDiagnostics
        Consequences of the proposal.
    name : str
        Strategy name used in error messages.

    Returns
    -------
    tuple[float, ...] | None
        Nonempty finite ranking, or ``None`` for unavailable trial geometry.

    Raises
    ------
    ValueError
        If the ranking is empty or not finite.
    """
    try:
        return _strategy_ranking(strategy, diagnostic, name)
    except TrimmingGeometryUnavailableError:
        return None


def _component_trim_pass(
    points: FloatArray,
    viable: BoolArray,
    exclude: BoolArray,
    column: np.ndarray,
    regions: Sequence[CandidateRegion],
    anchor: int | None,
    initial_component_inside: BoolArray,
    *,
    cut_cost: CutCostStrategy,
    component_choice: ComponentChoiceStrategy,
    work: _TrimWork,
    local_points: Sequence[FloatArray],
    replay: _PassReplay | None = None,
    record_replay: bool = False,
    proposal_cache: _ProposalCache | None = None,
) -> tuple[ComponentTrimResult, BoolArray]:
    """Trim one ordered set of rejected rows while protecting viable evidence.

    Parameters
    ----------
    points : FloatArray
        Full-design samples, with one design per row.
    viable : BoolArray
        Rows whose joint component membership must be protected.
    exclude : BoolArray
        Rows listed in any removal order of the call, with one entry per sample. Every pass
        counts exclusions against this one mask, so passes with different orders are
        compared on the same rows.
    column : numpy.ndarray
        Ordered zero-based indices of rejected rows to process.
    regions : sequence of CandidateRegion
        Current component geometries in layout order.
    anchor : int or None
        Extra protected row for this pass, or no extra anchor. The protection is relaxed only
        when no cut can keep it (see Notes).
    initial_component_inside : BoolArray
        Membership matrix with shape ``(n_samples, n_components)``.
    cut_cost, component_choice : callable
        Rankings within each component and across competing component proposals.
    work : _TrimWork
        Shared completed-work counters and unavailable evidence.
    local_points : Sequence[FloatArray]
        Component-coordinate blocks, extracted once for the complete search.
    replay : _PassReplay or None
        Unanchored states for this order. An anchored pass resumes where it first lost
        its anchor. ``None`` runs every step.
    record_replay : bool, default=False
        Record this unanchored pass in ``replay`` for later anchored passes.
    proposal_cache : _ProposalCache or None
        Optional cache of exact-mask proposals for identical inputs and region objects.

    Returns
    -------
    result, inside : tuple
        Retained regions, diagnostics, final population counts, and viable-volume estimate;
        and the joint membership mask after the available safe work.

    Notes
    -----
    At each rejected row, the pass chooses the best available safe cut before it continues.
    This is greedy selection; it does not search every combination of cuts.

    **Anchor.** The anchor is a search heuristic that diversifies passes. The primary job of
    a pass is to exclude the observed unacceptable rows. A proposal violates the anchor when
    it removes the anchor from the membership of its component. Each component keeps its
    best proposal that keeps the anchor and, separately, its best violating proposal. It
    offers the violating one only when it has no anchor-keeping proposal. Across components,
    the anchor-keeping offers compete first. The violating offers compete only when no
    anchor-keeping offer can be applied. Under this anchor relaxation, ineligible proposals
    take part only when every proposal is ineligible. Without it, a strict pass could keep a
    known unacceptable row inside the product and still win the complete-pass selection. The
    anchor's coverage is then left to other passes.

    **Ties.** An exact ranking tie keeps the first tied proposal of a component, in the
    region's proposal order, and the first tied component in layout order. Equal rankings
    mean equal observed sample consequences, so this first-tie rule needs no geometric
    reconstruction. The proposal order is deterministic for given inputs, so the choice is
    repeatable.

    **Ranking a proposal.** Region-owned proposals retain each component's mathematical
    membership rule. A region with exact proposal masks removes from the current members
    exactly the rows of a proposal's mask. Its attribute ``exact_proposal_masks`` is true for
    planar regions and for corner regions without anchor detachment. The pass ranks such
    proposals on their masks, without a trial region. Other regions can refit their
    geometry, so the pass ranks each proposal on a trial copy, ``apply_trimming(...,
    trial=True)``. Some regions, such as the built-in box region, give the exact trial
    membership through ``trial_membership``. The pass ranks those proposals on that
    membership and builds the trial copy only when a ranking reads a measure. In all cases
    the pass then applies the selected cut in full. The kept membership and diagnostics
    describe that applied region. A mask and the applied membership can differ only for a
    row within rounding of the new boundary.

    A shortcut mask contains one Boolean per sample. The selected shortcut equals the
    full update on current members. A mismatch raises ValueError. Verification reuses
    the existing classification. Exact proposal masks retain their boundary-rounding rule.

    **Measures.** A cut's region measures are computed only when a ranking reads them (see
    :class:`CutDiagnostics`). The default rankings use only counts, so mask ranking builds no
    region. A ranking that reads a measure builds the trial copy of that proposal.

    **Trial copies.** Planar trial copies skip the detailed redundancy check, which removes
    most linear programs from the search. They can keep cuts that the detailed check would
    remove as redundant by at least its margin (default 1e-6). Such cuts exclude no point, so
    the trial copy has the same membership and ranks a proposal like a fully checked copy.
    Built-in box trial copies keep the box of the full refit but skip its evidence record, so
    they rank a proposal exactly.

    **Unavailable geometry.** Unavailable proposals retain safe work and prevent a completion
    certificate. Candidate counters remain available when detailed cut history is disabled.
    """
    current = list(regions)
    inside_component = initial_component_inside.copy()
    combined_inside = np.all(inside_component, axis=1)
    selected_cuts: list[object | None] = [None] * len(regions)
    selected_diagnostics: list[CutDiagnostics] = []
    first_step = 0
    if replay is not None and anchor is not None:
        first_step = int(np.min(replay.exit_step[anchor]))
        replay_regions, replay_cuts, replay_diagnostics = replay.states[first_step]
        current = list(replay_regions)
        selected_cuts = list(replay_cuts)
        selected_diagnostics = list(replay_diagnostics)
        inside_component &= replay.exit_step >= first_step
        combined_inside = np.all(inside_component, axis=1)
    for step in range(first_step, column.size):
        if record_replay and replay is not None:
            replay.states.append(
                (tuple(current), tuple(selected_cuts), tuple(selected_diagnostics))
            )
        remove_index = column[step]
        if not combined_inside[remove_index]:
            continue
        # Each offer holds a component, cut, diagnostics, labels, anchor status, and the
        # expected membership when an exact trial shortcut was used.
        component_proposals: list[
            tuple[int, object, CutDiagnostics, BoolArray, bool, BoolArray | None]
        ] = []
        regions_before = tuple(current)
        for component, (region, local) in enumerate(zip(current, local_points, strict=True)):
            exact_masks = bool(getattr(region, "exact_proposal_masks", False))
            trial_membership = getattr(region, "trial_membership", None)
            start = perf_counter()
            try:
                key = None
                stored = None
                if exact_masks and proposal_cache is not None:
                    key = (
                        id(region),
                        component,
                        int(remove_index),
                        inside_component[:, component].tobytes(),
                        (combined_inside & viable).tobytes(),
                    )
                    stored = proposal_cache.entries.get(key)
                if stored is None:
                    removal_masks, payloads = _region_removal_proposals(
                        region,
                        local,
                        inside_component[:, component],
                        combined_inside & viable,
                        int(remove_index),
                    )
                    if key is not None and proposal_cache is not None:
                        proposal_cache.entries[key] = removal_masks, payloads
                        proposal_cache.regions[id(region)] = region
                else:
                    removal_masks, payloads = stored
            except (TrimmingGeometryUnavailableError, GeometryUnavailableError) as error:
                work.propose_seconds += perf_counter() - start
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
            ranking_start = perf_counter()
            work.propose_seconds += ranking_start - start
            # Best anchor-keeping (key True) and best anchor-violating (key False) proposal.
            best_by_anchor: dict[
                bool, tuple[tuple[float, ...], object, CutDiagnostics, BoolArray, BoolArray | None]
            ]
            best_by_anchor = {}
            for candidate_index, cut in enumerate(payloads):
                work.completed += 1
                labels = inside_component[:, component] & ~removal_masks[:, candidate_index]
                trial = _TrialRegion(region, local, labels, cut, work)
                expected_membership: BoolArray | None = None
                if exact_masks:
                    # The mask gives the trial membership; the region is built only on demand.
                    component_inside = labels
                else:
                    # A region that gives the exact trial membership defers its trial region.
                    membership = (
                        None if trial_membership is None else trial_membership(local, labels)
                    )
                    uses_trial_shortcut = membership is not None
                    if membership is None:
                        proposal = trial()
                        if proposal is None:
                            continue
                        membership = proposal.classify(local).is_inside
                    else:
                        raw_membership = np.asarray(membership)
                        if raw_membership.dtype.kind != "b":
                            raise ValueError(
                                "trial_membership must return a Boolean mask with one entry "
                                "per sample"
                            )
                        membership = _binary_labels(
                            raw_membership, local.shape[0], "trial_membership"
                        )
                    component_inside = inside_component[:, component] & membership
                    if uses_trial_shortcut:
                        expected_membership = component_inside
                    if component_inside[remove_index]:
                        continue
                # A proposal violates the anchor when it removes the anchor from this
                # component's membership (see Notes).
                keeps_anchor = (
                    anchor is None
                    or not inside_component[anchor, component]
                    or bool(component_inside[anchor])
                )
                diagnostic = _cut_diagnostic(
                    component,
                    cut,
                    _measure_on_demand(trial, component, regions_before),
                    component_inside,
                    combined_inside,
                    viable,
                    exclude,
                    points,
                    inside_component[:, component],
                )
                ranking = _proposal_ranking(cut_cost, diagnostic, "cut_cost")
                if ranking is None:
                    continue
                # An exact tie keeps the earlier proposal (first-tie rule, see Notes).
                incumbent = best_by_anchor.get(keeps_anchor)
                if incumbent is None or ranking > incumbent[0]:
                    best_by_anchor[keeps_anchor] = (
                        ranking,
                        cut,
                        diagnostic,
                        labels,
                        expected_membership,
                    )
            # Anchor relaxation: offer a violating proposal only without an anchor-keeping one.
            offer = best_by_anchor.get(True, best_by_anchor.get(False))
            if offer is not None:
                _, offer_cut, offer_diagnostic, offer_labels, offer_membership = offer
                component_proposals.append(
                    (
                        component,
                        offer_cut,
                        offer_diagnostic,
                        offer_labels,
                        True in best_by_anchor,
                        offer_membership,
                    )
                )
            work.rank_seconds += perf_counter() - ranking_start
        start = perf_counter()
        ranked = [
            (ranking, item)
            for item in component_proposals
            if (ranking := _proposal_ranking(component_choice, item[2], "component_choice"))
            is not None
        ]
        work.rank_seconds += perf_counter() - start
        while ranked:
            # Anchor-keeping offers compete first; violating offers compete only when no
            # anchor-keeping offer remains. An exact tie keeps the earlier component
            # (first-tie rule, see Notes).
            pool = [index for index, entry in enumerate(ranked) if entry[1][4]] or list(
                range(len(ranked))
            )
            best = pool[0]
            for index in pool[1:]:
                if ranked[index][0] > ranked[best][0]:
                    best = index
            (
                proposal_component,
                proposal_cut,
                _,
                proposal_labels,
                _,
                expected_membership,
            ) = ranked.pop(best)[1]
            # Apply the selected cut without the trial shortcuts. The membership and the
            # diagnostics then describe the region that the pass keeps. If its geometry is
            # unavailable, the reason is recorded and the next-ranked component competes,
            # as it does when an unavailable trial leaves the ranking.
            local = local_points[proposal_component]
            start = perf_counter()
            applied = _apply_region_trimming(
                current[proposal_component], local, proposal_labels, (proposal_cut,), work=work
            )
            if applied is None:
                work.apply_seconds += perf_counter() - start
                continue
            proposal_inside = (
                inside_component[:, proposal_component] & applied.classify(local).is_inside
            )
            # Only the optional shortcut promises equality with this full-apply membership.
            if expected_membership is not None and not np.array_equal(
                proposal_inside, expected_membership
            ):
                work.apply_seconds += perf_counter() - start
                raise ValueError(
                    "trial_membership must match the applied region membership on current members"
                )
            work.apply_seconds += perf_counter() - start
            work.diagnostics_generated += 1
            if work.retain_diagnostics:
                # A retained history holds measured values, not functions.
                retained = _cut_diagnostic(
                    proposal_component,
                    proposal_cut,
                    _product_measures(proposal_component, applied, current),
                    proposal_inside,
                    combined_inside,
                    viable,
                    exclude,
                    points,
                    inside_component[:, proposal_component],
                )
                _ = retained.viable_volume
                selected_diagnostics.append(retained)
            current[proposal_component] = applied
            if record_replay and replay is not None:
                leaving = inside_component[:, proposal_component] & ~proposal_inside
                replay.exit_step[leaving, proposal_component] = step
            inside_component[:, proposal_component] = proposal_inside
            combined_inside &= proposal_inside
            selected_cuts[proposal_component] = proposal_cut
            break
    if record_replay and replay is not None:
        replay.states.append((tuple(current), tuple(selected_cuts), tuple(selected_diagnostics)))
    candidate = ComponentTrimResult(
        tuple(current),
        np.asarray([_numeric_region_measure(region) for region in current], dtype=float),
        tuple(selected_cuts),
        tuple(selected_diagnostics),
        residual_exclusions=int(np.count_nonzero(combined_inside & exclude)),
        final_viable_inside=int(np.count_nonzero(combined_inside & viable)),
        final_nonexcluded_inside=int(np.count_nonzero(combined_inside & ~exclude)),
        trimming_geometry_evidence=tuple(work.trimming_unavailable),
        viable_volume=_viable_box_volume(points, combined_inside & viable),
    )
    return candidate, combined_inside


def trim_components(
    samples: ArrayLike,
    is_viable: ArrayLike,
    order: ArrayLike,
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
    An anchor is an initially viable row inside the product that an extra pass tries to retain.
    Each pass processes one rejected-row order, making a greedy cut choice at each row.
    Lexicographic policies compare criteria in order and select by the first unequal value.

    Parameters
    ----------
    samples : array-like, shape (n_samples, layout.dimension)
        Evaluated full designs.
    is_viable : array-like of bool, shape (n_samples,)
        Designs to preserve when selecting cuts.
    order : array-like of int, shape (n_remove,) or (n_remove, n_orders)
        Zero-based rejected-sample orders. A row listed in any order is an excluded row.
        Cut diagnostics and every pass count exclusions against this one set of rows.
    regions : sequence of CandidateRegion
        Current regions ordered like ``layout.indices``.
    layout : ComponentLayout
        Disjoint full-design variable mapping.
    cut_cost, component_choice : callable
        Each receives one ``CutDiagnostics`` and returns a nonempty finite ranking tuple, with
        larger values preferred.
        The function uses ``cut_cost`` within a component and ``component_choice`` between its
        best proposal and other components' proposals.
        Each region proposes and applies its own geometry using its stored configuration.
    optimal_choice : callable or None
        ``optimal_choice(incumbent, candidate)`` returns whether a pass should replace the current
        selection.
        ``incumbent`` is ``None`` before the first selection. The return must be Boolean.
        ``None`` uses :func:`choose_component_trim_result` with its default criteria:
        full-product viable retention, fewest excluded rows inside, then nonexcluded retention.
        An exact tie keeps the incumbent, the pass found first.
    passes : TrimmingPasses, default=TrimmingPasses.REDUCED
        SINGLE tries all supplied orders without an anchor. FULL then repeats those orders for every
        viable anchor.
        REDUCED marks as covered the anchors that the best pass of each anchor group retains.
        It accumulates the marks over the groups and continues with the first uncovered anchor
        (see :class:`TrimmingPasses`). The group's best pass is chosen with the configured
        ``optimal_choice``, the rule that selects the returned result.
    controls : ComponentTrimmingControls, default=ComponentTrimmingControls()
        Pass cap and cut-history retention.
        A pass cap keeps the best candidate of a partial search and reports
        ``search_complete=False``.

    Returns
    -------
    ComponentTrimResult
        Best read-only region tuple, measures, cuts, and cut diagnostics.

    Raises
    ------
    TypeError
        If ``controls`` is not ``ComponentTrimmingControls``, or ``optimal_choice`` returns a
        value that is not Boolean.
    ValueError
        If samples, labels, or orders are invalid. If ``passes`` is a string that names no
        ``TrimmingPasses`` value. If the region and component counts differ. If a region lacks
        the trimming methods. If a ranking strategy returns an empty tuple or a value that is
        not finite.

    Notes
    -----
    Protecting an anchor changes which cuts are admissible and can change the greedy pass's selected
    geometry. When no component offers a cut that keeps the anchor, the pass relaxes the anchor
    and removes the rejected row anyway (see ``_component_trim_pass``). The
    primary job of trimming is to exclude observed unacceptable rows; the anchor only
    diversifies passes, and its coverage is then left to other passes.
    REDUCED can evaluate fewer anchors than FULL and can return different geometry.
    FULL searches all requested anchors and orders unless a limit stops it; it does not search every
    cut combination.
    Box trimming uses the same REDUCED rule. It meets the contract that every viable anchor
    occurs in at least one examined pass.

    With the built-in cut and component rankings, an anchored pass reuses the unanchored
    prefix up to the first step that removes its anchor. Earlier choices keep the anchor
    and therefore stay admissible and preferred. An anchor that stays reuses the complete
    pass. Custom rankings run every step, since they can depend on call order. Exact-mask
    proposals with identical inputs and the same region object can also be reused. Selected
    regions and cut histories stay the same. Work counters describe the work actually run.

    ``VolumeInsideViable`` criteria rank the sample estimate of the viable volume that the
    full product keeps. The criteria can appear in ``cut_cost``, ``component_choice``, or the
    pass chooser. The estimate is the bounding box of the retained viable rows times the
    fraction of rows inside that box that are retained viable rows.

    Unavailable proposal or individual-trial arithmetic retains the affected component and records
    trimming_geometry_evidence. Other proposals and requested passes still run.
    The final search_complete value is False when any individual geometry is unavailable.
    This differs from a completed proposal search that finds no useful cut.
    """

    if not isinstance(controls, ComponentTrimmingControls):
        raise TypeError("controls must be ComponentTrimmingControls")
    maximum_passes = controls.maximum_passes
    points, viable, removal = _trim_inputs(samples, is_viable, order, layout.dimension, "is_viable")
    work = _TrimWork(controls.retain_diagnostics)
    if removal.ndim == 1:
        removal = removal[:, None]
    if isinstance(passes, str):
        passes = TrimmingPasses(passes.casefold().replace("-", "_"))
    if len(regions) != len(layout.indices):
        raise ValueError("regions and layout must have equal component counts")
    for region in regions:
        _require_trimming_capabilities(region)
    best_regions = tuple(regions)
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
            viable_volume=_viable_box_volume(
                points, np.all(initial_component_inside, axis=1) & viable
            ),
            timings=work.timings(),
        )
    initial_inside = np.all(initial_component_inside, axis=1)
    # One exclusion mask for the whole call: a row listed in any order is excluded. Every pass
    # is ranked on these rows, so orders that list different rows remain comparable.
    excluded = np.zeros(points.shape[0], dtype=bool)
    excluded[removal.reshape(-1)] = True
    anchors = np.flatnonzero(viable & initial_inside)
    # Anchors covered by the best pass of an earlier group, or already processed.
    covered = np.zeros(anchors.size, dtype=bool)
    chooser = optimal_choice or choose_component_trim_result
    keep_replay = (
        cut_cost is preserve_viable_cut_cost
        and component_choice is balanced_component_choice
        and passes is not TrimmingPasses.SINGLE
        and anchors.size > 0
        and (maximum_passes is None or maximum_passes > removal.shape[1])
    )
    replays = (
        [
            _PassReplay(np.full(initial_component_inside.shape, removal.shape[0], dtype=np.int64))
            for _ in range(removal.shape[1])
        ]
        if keep_replay
        else []
    )
    proposal_cache = (
        _ProposalCache() if removal.shape[1] > 1 or passes is not TrimmingPasses.SINGLE else None
    )

    def prefers(incumbent: ComponentTrimResult | None, candidate: ComponentTrimResult) -> bool:
        """Apply the pass chooser and require a Boolean answer.

        Parameters
        ----------
        incumbent : ComponentTrimResult or None
            Current pass choice, or None before the first choice.
        candidate : ComponentTrimResult
            Proposed alternative from the current pass.

        Returns
        -------
        bool
            True when the configured chooser prefers candidate. The function accepts Python
            or NumPy Boolean answers and raises TypeError for other types.
        """
        answer = chooser(incumbent, candidate)
        if not isinstance(answer, (bool, np.bool_)):
            raise TypeError("optimal_choice must return bool")
        return bool(answer)

    anchor: int | None = None
    # One iteration of this loop is one anchor group: one pass per removal order.
    while True:
        group_best: ComponentTrimResult | None = None
        group_best_inside: BoolArray | None = None
        for order_index, column in enumerate(removal.T):
            if maximum_passes is not None and pass_count >= maximum_passes:
                search_complete = False
                break
            candidate_result, combined_inside = _component_trim_pass(
                points,
                viable,
                excluded,
                column,
                regions,
                anchor,
                initial_component_inside,
                cut_cost=cut_cost,
                component_choice=component_choice,
                work=work,
                local_points=local_points,
                replay=replays[order_index] if keep_replay else None,
                record_replay=keep_replay and anchor is None,
                proposal_cache=proposal_cache,
            )
            pass_count += 1
            # The group's best pass uses the rule that selects the returned result.
            if prefers(group_best, candidate_result):
                group_best = candidate_result
                group_best_inside = combined_inside
            # One rule selects the best pass. An exact tie keeps the incumbent pass.
            if prefers(best_result, candidate_result):
                best_regions = candidate_result.regions
                best_cuts = candidate_result.cuts
                best_diagnostics = candidate_result.diagnostics
                best_result = candidate_result
        if not search_complete:
            break
        if passes is TrimmingPasses.SINGLE or anchors.size == 0:
            break
        # REDUCED: the anchors that the group's best pass retains are covered. FULL marks only
        # the processed anchors, so it visits every anchor in sample order.
        if passes is TrimmingPasses.REDUCED and group_best_inside is not None:
            covered |= group_best_inside[anchors]
        if anchor is not None:
            # Mark the anchor processed, also when no pass could retain it.
            covered[anchors == anchor] = True
        uncovered = np.flatnonzero(~covered)
        if uncovered.size == 0:
            break
        anchor = int(anchors[uncovered[0]])
    measures = np.asarray([_numeric_region_measure(region) for region in best_regions], dtype=float)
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
        tuple(work.trimming_unavailable),
        _viable_box_volume(points, inside & viable),
        work.timings(),
    )


def _select_leanness_removal(
    removal_candidate: BoolArray,
    inside_all_keep: BoolArray,
) -> tuple[BoolArray, BoolArray]:
    """Select the candidate removals that are useful and preserve kept samples.

    A candidate is performed only when it removes at least one sample outside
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
    samples: ArrayLike,
    is_keep: ArrayLike,
    order: ArrayLike,
    component_indices: ComponentLayout | Sequence[object],
    regions: Sequence[CandidateRegion],
) -> tuple[CandidateRegion, ...]:
    """Remove unsupported component geometry while preserving kept samples.

    Returns a region tuple in component order.  ``component_indices`` may be a
    validated layout or a sequence of zero-based index arrays.

    The function protects kept samples that initially belong to every component.
    It offers each rejected sample still inside the product to every component in turn.
    It considers individual cuts that remove non-kept rows and preserve all protected kept
    rows. It then attempts to combine the safe cuts. If their combined geometry is
    unavailable, loses a protected row, or retains the rejected target, the function applies
    the first individually safe trial instead.
    The accepted geometry can therefore remove fewer rows than the union of proposed removal
    masks. If no safe cut exists, the function leaves that component unchanged for the
    rejected sample.

    Individual safe cuts need not remain safe when their descriptions are combined or their
    sample-backed geometry is refitted.
    The function validates the combined region's actual membership before it accepts it.
    This preserves the kept-sample guarantee of component leanness trimming while removing
    unsupported geometry.
    The guarantee concerns evaluated protected samples; it does not certify performance of every
    unsampled design.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    is_keep : object
        One Boolean entry per sample. The function retains rows whose entries are true.
    order : object
        Zero-based sample-priority order used when computing leanness.  A
        two-dimensional order uses its first column only.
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

    work = _TrimWork(False)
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
    samples: ArrayLike,
    is_keep: ArrayLike,
    order: ArrayLike,
    component_indices: ComponentLayout | Sequence[object],
    regions: Sequence[CandidateRegion],
    *,
    collect_diagnostics: bool = True,
    work: _TrimWork | None = None,
) -> tuple[tuple[CandidateRegion, ...], tuple[CutDiagnostics, ...]]:
    """Run leanness trimming and report the regions plus per-cut diagnostics.

    This function implements :func:`component_trimming_leanness`. The public wrapper drops
    the diagnostics and skips the region-measure work needed to build them.
    The supplied work counter may include preceding trimming work; its counts
    then cover both stages.
    Unavailable proposal arithmetic preserves the affected component and records
    work.trimming_unavailable. Other available component proposals still run.

    Parameters
    ----------
    samples, is_keep, order, component_indices, regions
        As in :func:`component_trimming_leanness`.
    collect_diagnostics : bool, default=True
        If True, return one :class:`CutDiagnostics` per applied cut.
    work : _TrimWork | None, optional
        Work counters to update. ``None`` creates new counters.

    Returns
    -------
    tuple[tuple[CandidateRegion, ...], tuple[CutDiagnostics, ...]]
        Leaner regions in component order, and the applied-cut diagnostics (empty when not
        collected).

    Raises
    ------
    ValueError
        If the samples, mask, order, or region count are inconsistent.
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
    work = work or _TrimWork(collect_diagnostics)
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
    """Describe one applied leanness cut with the shared cut-diagnostics fields.

    In a leanness cut, the kept rows play the role of viable rows and every other row the
    role of excluded rows. ``viable_inside`` counts kept rows inside the cut component; the
    other counts use ``inside``. The component-local count fields keep their default zero.

    Parameters
    ----------
    component : int
        Zero-based index of the cut component.
    cut : object
        Applied cut.
    proposal : CandidateRegion
        Region of the component after the cut.
    inside : BoolArray, shape (n_samples,)
        Joint membership after the cut.
    keep : BoolArray, shape (n_samples,)
        Kept rows.
    component_inside : BoolArray, shape (n_samples,)
        Membership in the cut component after the cut.
    regions : Sequence[CandidateRegion]
        Component regions before the cut.

    Returns
    -------
    CutDiagnostics
        Counts and measured values of the cut.
    """
    excluded_inside = int(np.count_nonzero(inside & ~keep))
    return CutDiagnostics(
        component,
        cut,
        int(np.count_nonzero(component_inside & keep)),
        excluded_inside,
        int(np.count_nonzero(~inside & ~keep)),
        int(np.count_nonzero(inside)) - excluded_inside,
        _product_measures(component, proposal, regions),
    )
