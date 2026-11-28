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
from dataclasses import dataclass, field, fields
from functools import partial
from time import perf_counter
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice

from ._component_regions import (
    _component_measures,
    _numeric_region_measure,
    _require_trimming_capabilities,
)
from ._sample_contracts import _binary_labels, _trim_inputs
from .geometry_policy import GeometryEvidence, GeometryUnavailableError
from .models import TrimmingPasses, TrimmingTimings
from .regions import (
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    ConvexHullRegion,
    MeasureOptions,
    PlanarRegion,
)
from .regions.base import (
    RankDeficientEvidenceError,
    TrimmableCandidateRegion,
    TrimmingGeometryUnavailableError,
)

type SelectionCriterion = str | Callable[..., object]


@dataclass(frozen=True, slots=True, eq=False)
class ComponentTrimResult(ImmutableArrayRecord):
    """Updated component regions, measures, selected cuts, and diagnostics.

    Tuple fields are ordered by component.  ``cuts`` contains ``None`` for a
    component that received no cut in the selected pass.  ``component_measure``
    has shape ``(n_components,)``.

    A custom pass chooser receives one such record per pass. For a region with exact proposal
    masks, its ``regions`` and ``component_measure`` then describe a temporary copy with the
    cuts of that pass. The search does not keep the copy, and it does not count toward the
    redundancy cadence. The ``diagnostics`` of such a record measure their cuts on first read,
    so they can hold measuring functions until the chooser reads them. The returned record of
    :func:`trim_components` holds measured values.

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
        Requested excluded rows still inside the selected product region. A row is inside the
        product when every component region contains its coordinates.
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
        eligible, but the incomplete search cannot certify convergence. A rejected
        rank-deficient trial adds no reason (see ``rank_deficient_trials``).
    viable_volume : float | None
        Sample estimate of the viable volume that the full product keeps, in full-design
        units (see :func:`_viable_box_volume`). It is the ``VolumeInsideViable`` value of
        the pass chooser. ``None`` when the producer did not compute it, for example a custom
        trimmer.
    timings : TrimmingTimings | None
        Seconds of the propose, rank, and apply steps over all passes. The value is ``None``
        when the producer did not measure them, for example a custom trimmer.
    shortcut_trials : int
        Ranked trials whose membership came from a region shortcut,
        ``shortcut_trial_membership``, without the full trial update. A repeated trial that
        reuses such a membership counts again. The count is zero when no region offers a
        shortcut, as with the default ``fast_trial_membership=False`` of
        :class:`~designoptpy.sso.regions.ConvexHullRegion`. A complete search with a positive
        count relied on the shortcuts: a fit that they skipped records no failure.
    rank_deficient_trials : int
        Ranked proposal trials that the search rejected because their inside evidence cannot
        span a full-dimensional hull
        (:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`). Such a trial region
        is lower-dimensional, with zero measure, so a hull region cannot represent it. The
        search skips the proposal and records no unavailable geometry, so the count does not
        make the search incomplete. A repeated trial counts again, as in ``shortcut_trials``.
        Zero when no hull trial is rank-deficient.
    residual_exclusion_indices : IntArray | None, default=None
        Zero-based rows of the trimming input that ``residual_exclusions`` counts, ascending,
        as ``int64``. Its length equals ``residual_exclusions`` when both are available.
        ``None`` when the producer did not report the rows; component SSO fills them for a
        custom trimmer from the returned regions.
    stopped_at_pass_cap : bool | None, default=None
        True when ``controls.maximum_passes`` refused a further requested pass, so the search
        ended at the pass cap. False when the cap refused no pass, also when the search used
        exactly the allowed passes or stopped only because geometry was unavailable. ``None``
        when the producer did not report the fact, for example a custom trimmer. Component SSO
        reads it for ``SsoOperationSummary.trimming_search_incomplete``, because
        ``search_complete=False`` alone does not tell a pass-cap stop from unavailable geometry.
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
    shortcut_trials: int = 0
    rank_deficient_trials: int = 0
    residual_exclusion_indices: IntArray | None = None
    stopped_at_pass_cap: bool | None = None

    @property
    def all_requested_exclusions_removed(self) -> bool | None:
        """Return whether no requested exclusion remains inside the selected product region.

        No call-time inputs.

        Returns
        -------
        bool or None
            ``residual_exclusions == 0``, or ``None`` when the count is unavailable.
        """
        return None if self.residual_exclusions is None else self.residual_exclusions == 0


@dataclass(frozen=True, slots=True, eq=False)
class CutDiagnostics(ImmutableArrayRecord):
    """Observed consequences of applying one candidate cut.

    Counts refer to the evaluated sample.  ``component_measure`` is local to
    the proposed region; ``total_measure`` is the product across components.
    Component trimming ranks a proposal with exact masks without building its region.
    Its measures then come from a function that builds and measures the region on first
    use. This is lazy evaluation: the default rankings read only counts, so they never pay
    for the region. A retained cut history is lazy in the same way during the search.
    :func:`trim_components` reads the history of the selected pass before it returns, so a
    returned history holds measured values, and discarded passes are never measured. For a
    selected cut with an exact mask, these values come from a temporary copy with the
    accepted cuts of the pass. NaN marks a measure whose temporary copy is unavailable.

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

    @classmethod
    def _from_counts(
        cls,
        component_index: int,
        cut: object,
        counts: IntArray,
        measures: tuple[float, float] | Callable[[], tuple[float, float]],
        viable_volume_source: Callable[[], float],
    ) -> CutDiagnostics:
        """Return diagnostics from integer counts without the generic record snapshot.

        Component trimming builds one record per proposal. Every field here is an integer, a
        function, an immutable tuple of floats, or the proposal itself. When the proposal is an
        immutable record (the planar and corner cuts of the library), the snapshot of
        :class:`~designoptpy.core.arrays.ImmutableArrayRecord` would return every field
        unchanged, so this path stores them directly. It skips the type checks of that
        snapshot, which took about a fifth of a drone component search. Any other proposal
        payload, for example an array from a custom region, goes through the normal
        constructor, so the record keeps a read-only copy as usual.

        Parameters
        ----------
        component_index : int
            Zero-based index of the cut component.
        cut : object
            Proposed cut.
        counts : IntArray, shape (7,)
            The seven counts in field order (see :func:`_cut_counts`).
        measures : tuple of float or callable
            Measures, or a function that computes them on first use.
        viable_volume_source : callable
            Function that estimates the viable volume on first read.

        Returns
        -------
        CutDiagnostics
            Record with the same field values as the constructor gives.
        """
        values = (
            int(component_index),
            cut,
            int(counts[0]),
            int(counts[1]),
            int(counts[2]),
            int(counts[3]),
            measures,
            int(counts[4]),
            int(counts[5]),
            int(counts[6]),
            viable_volume_source,
        )
        if not isinstance(cut, ImmutableArrayRecord):
            return cls(*values)
        diagnostic = object.__new__(cls)
        for record_field, value in zip(fields(cls), values, strict=True):
            object.__setattr__(diagnostic, record_field.name, value)
        return diagnostic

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
        omitted. The built-in trimmer measures only the history of the selected pass, once,
        before it returns.
    measure_regions : bool, default=True
        Whether the trimmer measures the regions that it returns. False returns NaN in
        ``component_measure``, so the result states no measure. Component SSO sets False for
        the built-in trimmer when iteration leanness always follows and no trimming history is
        retained: leanness then measures its own regions, and the iteration measures the
        trimmed regions only when the leaner regions have no measure. A custom trimmer always
        receives True.
    measure_options : MeasureOptions, default=MeasureOptions()
        Monte Carlo measure policy of the region measures of the trim, from
        ``ComponentSsoOptions.measure_options``. Component ``i`` (zero-based, in layout order)
        measures with the seed ``measure_options.seed + i``, so the components draw
        independent samples. A custom trimmer applies the same rule to measure like the run.

    Raises
    ------
    ValueError
        If ``maximum_passes`` is not a positive integer or ``None``.
    TypeError
        If ``retain_diagnostics`` or ``measure_regions`` is not a bool, or ``measure_options``
        is not a ``MeasureOptions``.
    """

    maximum_passes: int | None = None
    retain_diagnostics: bool = True
    measure_regions: bool = True
    measure_options: MeasureOptions = field(default_factory=MeasureOptions)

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
        if not isinstance(self.measure_regions, bool):
            raise TypeError("measure_regions must be bool")
        if not isinstance(self.measure_options, MeasureOptions):
            raise TypeError("measure_options must be MeasureOptions")


# Shared defaults of the built-in trimmer and leanness. The records are frozen, so sharing
# them is safe.
_DEFAULT_TRIMMING_CONTROLS = ComponentTrimmingControls()
_DEFAULT_MEASURE_OPTIONS = MeasureOptions()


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
    The rankings maximize this estimate. For uniform samples, the fraction of rows inside the box
    that are viable estimates the viable fraction of the box, so the product estimates the retained
    viable volume. The estimate penalizes a region that keeps few viable rows, which the region
    measure alone cannot do. Inclusive bounds count every retained viable row inside its own box, so
    the fraction lies in ``(0, 1]``. The volume is a plain product of side lengths.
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
            raise ValueError(
                "selection criterion must be one of 'NumberInsideViable', 'NumberViable', "
                "'NumberInsideExclude', 'NumberExclude', 'NumberInsideNotExclude', "
                f"'VolumeInsideViable', or a function; got {criterion!r}"
            ) from error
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


# Columns of the count matrix of `_cut_counts` that form the default ranking of
# `preserve_viable_cut_cost`, in its order: viable_inside, excluded_removed,
# component_excluded_removed, component_viable_inside, and component_nonexcluded_inside.
_DEFAULT_CUT_RANKING_COLUMNS = (0, 2, 5, 4, 6)


def _first_lexicographic_maximum(values: IntArray, rows: IntArray) -> int:
    """Return the first row whose values are the lexicographic maximum among some rows.

    The function compares the rows on the first column. It keeps the rows with the largest
    value, then compares those rows on the next column, and so on. Of the rows that stay after
    the last column, it returns the first one. This is the first-tie rule of a ranking loop that
    replaces its best entry only when a later entry ranks strictly higher.

    Parameters
    ----------
    values : IntArray, shape (n_rows, n_columns)
        Integer ranking values, one row per candidate. Larger values are preferred.
    rows : IntArray, shape (n_selected,)
        Nonempty candidate rows to compare, in ascending order.

    Returns
    -------
    int
        Index of the first row of ``rows`` with the lexicographic maximum.
    """
    for column in values.T:
        selected = column[rows]
        rows = rows[selected == selected.max()]
    return int(rows[0])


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
                    raise ValueError(
                        "selection criterion must be one of 'NumberInsideViable', "
                        "'NumberInsideExclude', 'NumberInsideNotExclude', "
                        f"'VolumeInsideViable', or a function; got {criterion!r}"
                    ) from error
                if named is None:
                    raise ValueError(
                        "VolumeInsideViable requires ComponentTrimResult.viable_volume"
                    )
                ranked.append(named)
        if not ranked:
            raise ValueError("selection_criteria must not be empty")
        return tuple(ranked)

    return incumbent is None or ranking(candidate) > ranking(incumbent)


def _chooser_reads_regions(chooser: OptimalComponentChoiceStrategy | None) -> bool:
    """Return whether a pass chooser can read the regions and measures of a pass.

    The built-in chooser reads only final counts and the viable-volume estimate, so the search
    builds no temporary region for it. Custom selection criteria and custom choosers receive
    the whole :class:`ComponentTrimResult`.

    Parameters
    ----------
    chooser : OptimalComponentChoiceStrategy or None
        Configured chooser. ``None`` selects the built-in chooser.

    Returns
    -------
    bool
        False for ``None``, for :func:`choose_component_trim_result`, and for a
        :func:`functools.partial` of it without custom criteria. True otherwise.
    """
    if chooser is None or chooser is choose_component_trim_result:
        return False
    if isinstance(chooser, partial) and chooser.func is choose_component_trim_result:
        return any(callable(item) for item in chooser.keywords.get("selection_criteria", ()))
    return True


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
    individual_trial: bool = False,
) -> CandidateRegion | None:
    """Apply a proposal, and record unavailable geometry or count a rejected trial.

    Parameters
    ----------
    region : CandidateRegion
        Component with object-owned trimming geometry.
    points, labels : numpy.ndarray
        Local sample rows and their desired membership labels.
    information : sequence of object
        Geometry descriptions from the region's proposal operation.
    work : _TrimWork or None
        Optional owner of the unavailable-geometry evidence and of the rejected-trial count.
    trial : bool, default=False
        Request a copy that only ranks the proposal (see ``apply_trimming``).
    individual_trial : bool, default=False
        The call fits one proposal alone, so that the search can rank it (a trimming trial)
        or test it (an individual leanness proposal). A rank-deficient result then rejects
        the proposal (see Notes).

    Returns
    -------
    CandidateRegion or None
        Applied geometry, or None when that geometry cannot be represented.

    Notes
    -----
    Evidence refresh and combined leanness trials omit work. Their safe fallback
    can preserve geometry without omitting an individual proposal from ranking.

    **Rejected trials.** An individual trial with ``work`` that raises
    :class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError` adds one to
    ``work.rank_deficient_trials`` and records no unavailable geometry. The inside evidence of
    such a trial spans a lower-dimensional set with zero measure. That set is well defined,
    but a hull region cannot represent it, so the search can never apply the proposal as its
    best one. Its rejection therefore loses no representable proposal, and the search can
    stay complete.
    Every other error, and the same error outside an individual trial, records the
    unavailable status: such a failure means that the search could not decide a proposal.
    The update of a selected proposal is not an individual trial, so its failure stays an
    unavailable update.
    """
    try:
        return cast(TrimmableCandidateRegion, region).apply_trimming(
            points, labels, information, trial=trial
        )
    except (TrimmingGeometryUnavailableError, GeometryUnavailableError) as error:
        if work is None:
            return None
        if individual_trial and isinstance(error, RankDeficientEvidenceError):
            work.rank_deficient_trials += 1
            return None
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
    """Build a temporary copy of a region with some cuts once, when it is first needed.

    Calling the object returns the copy, or None when its geometry is unavailable or
    rank-deficient. The first call applies ``cuts`` with ``trial=True`` as an individual trial
    (see :func:`_apply_region_trimming`); later calls reuse that result. A ``work`` record
    receives the unavailable reason or counts the rejected rank-deficient trial. A copy that
    only supplies a retained diagnostic has no ``work``, so history retention cannot change a
    search status or a count.
    """

    region: CandidateRegion
    local: FloatArray
    labels: BoolArray
    cuts: tuple[object, ...]
    work: _TrimWork | None
    built: bool = False
    result: CandidateRegion | None = None

    def __call__(self) -> CandidateRegion | None:
        """Return the temporary region, building it on the first call.

        No call-time inputs.

        Returns
        -------
        CandidateRegion or None
            Cached proposed region, or None when trial reconstruction is unavailable.
            The first call applies the cuts; later calls reuse that result.
        """
        if not self.built:
            self.result = _apply_region_trimming(
                self.region,
                self.local,
                self.labels,
                self.cuts,
                work=self.work,
                trial=True,
                individual_trial=True,
            )
            self.built = True
        return self.result


@dataclass(slots=True)
class _TrimWork:
    """Keep candidate-work counters and step times independently from optional cut history.

    ``shortcut_trials`` counts the ranked trials whose membership came from a region shortcut.
    ``rank_deficient_trials`` counts the individual trials that the search rejected because
    their inside evidence cannot span a full-dimensional hull (see
    :func:`_apply_region_trimming`).

    Leanness has its own counts (see :func:`_component_leanness_pass`):
    ``leanness_shortcut_trials`` counts the leanness trials that a region shortcut decided;
    ``combined_updates`` counts the combined updates that ran after the last exclusion of a
    deferred pass, including one that failed its check; ``per_removal_updates`` counts the
    per-removal updates that ran at an exclusion, whatever their outcome; and
    ``combined_update_fallbacks`` counts the passes that repeated their exclusions after a
    failed combined update.
    """

    retain_diagnostics: bool
    proposed: int = 0
    completed: int = 0
    diagnostics_generated: int = 0
    shortcut_trials: int = 0
    rank_deficient_trials: int = 0
    leanness_shortcut_trials: int = 0
    combined_updates: int = 0
    per_removal_updates: int = 0
    combined_update_fallbacks: int = 0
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
    stores the pass state before each step. These records let an anchored pass reuse the
    prefix that keeps its anchor.
    """

    exit_step: IntArray
    states: list[_PassState] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _PassState:
    """Keep the immutable state of one trimming pass between its steps.

    Attributes
    ----------
    regions : tuple[CandidateRegion, ...]
        Applied regions. A region with exact proposal masks stays unchanged during a pass.
    measured : tuple[CandidateRegion | _TrialRegion, ...]
        Regions that give the measures of the pass: the applied region, or a temporary copy
        with the accepted cuts of a region with exact proposal masks.
    accepted : tuple[tuple[object, ...], ...]
        Accepted cuts of each region with exact proposal masks. They wait for the one update
        of the selected pass.
    cuts : tuple[object | None, ...]
        Last selected cut of each component.
    diagnostics : tuple[CutDiagnostics, ...]
        Retained cut history.
    """

    regions: tuple[CandidateRegion, ...]
    measured: tuple[CandidateRegion | _TrialRegion, ...]
    accepted: tuple[tuple[object, ...], ...]
    cuts: tuple[object | None, ...]
    diagnostics: tuple[CutDiagnostics, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _PassOutcome:
    """Keep what the search needs from one completed trimming pass.

    Attributes
    ----------
    result : ComponentTrimResult
        Pass result for the pass chooser. Its regions and measures can be temporary, or NaN
        for measures (see ``_component_trim_pass``).
    inside : BoolArray, shape (n_samples,)
        Joint membership after the pass.
    component_inside : BoolArray, shape (n_samples, n_components)
        Membership of each row in each component after the pass.
    regions : tuple[CandidateRegion, ...]
        Applied regions, without the accepted exact-mask cuts.
    accepted : tuple[tuple[object, ...], ...]
        Accepted exact-mask cuts of each component.
    """

    result: ComponentTrimResult
    inside: BoolArray
    component_inside: BoolArray
    regions: tuple[CandidateRegion, ...]
    accepted: tuple[tuple[object, ...], ...]


_INEXACT_MASK_MESSAGE = "applied cuts must remove exactly the rows of their proposal masks"


@dataclass(slots=True)
class _ProposalCache:
    """Reuse proposals and trial memberships only for the same region and identical inputs.

    ``entries`` maps region identity, component, target, membership, and protected rows to
    the removal masks and payloads of exact-mask proposals. Nonexact proposals are never
    stored. ``memberships`` maps region identity, component, and trial labels to the result
    of :func:`_trial_membership`: the membership, ``None`` included, and whether a shortcut
    gave it. ``regions`` retains the objects so their identities cannot be recycled during
    the search.

    Every Boolean row set in a key or a value is stored with one bit per row
    (:func:`numpy.packbits`), not one byte. The row count is fixed for one search, so the
    packed bytes identify the row set exactly. This bit packing divides the stored bytes by
    eight. A hit unpacks the stored masks again.

    A stored ``None`` makes the caller build the trial again. A repeated rank-deficient hull
    trial is therefore rejected and counted again, as a repeated shortcut trial counts again.
    Each ranked trial thus adds one to its count, whether it is new or a repeat. The repeat is
    cheap: the hull rank test fails before any hull fit.

    ``store_proposals`` is false for single passes: then ``entries`` stays empty. Single passes
    in several removal orders rarely meet the same state, because each order removes other rows
    first. In a component search of the drone family example (two orders, 10+10 iterations, 300
    samples), 4,810 lookups found no stored proposal, while the stored masks took 853 MB in
    total. With more passes, only the unanchored passes store proposals. An anchored pass
    starts from a state of an unanchored pass: from its replay state at the step that
    removed the anchor, or from its first step without a replay. Its later states keep the
    anchor, so they rarely meet another pass. The entry count is then bounded by orders times
    steps times components, whatever the number of anchors. In a planar component search
    (300 samples, 4+3 iterations), anchored entries gave 24 of 138 hits and took two thirds of
    the stored entries. A stored entry only replaces the identical computation, so these
    rules change no result.
    """

    store_proposals: bool = True

    entries: dict[tuple[int, int, int, bytes, bytes], tuple[np.ndarray, tuple[object, ...]]] = (
        field(default_factory=dict)
    )
    memberships: dict[tuple[int, int, bytes], tuple[np.ndarray | None, bool]] = field(
        default_factory=dict
    )
    regions: dict[int, CandidateRegion] = field(default_factory=dict)


def _trial_membership(
    region: CandidateRegion,
    component: int,
    local: FloatArray,
    labels: BoolArray,
    cache: _ProposalCache | None,
    trial: _TrialRegion,
) -> tuple[BoolArray | None, bool]:
    """Return the trial membership that a region states, reusing an identical earlier trial.

    Parameters
    ----------
    region : CandidateRegion
        Component region. Its optional method ``trial_membership(samples, is_inside)`` gives
        the exact membership of the trial ``apply_trimming(samples, is_inside, ...)``, or
        ``None``. Its optional method ``shortcut_trial_membership(samples, is_inside)`` gives
        a membership from a shortcut that skips part of that trial, or ``None``.
    component : int
        Zero-based component index of ``region``.
    local : FloatArray, shape (n_samples, n_local)
        Component-coordinate rows of the search. They are fixed for one search.
    labels : BoolArray, shape (n_samples,)
        Trial labels: the current members without the rows of one proposal.
    cache : _ProposalCache or None
        Search cache, or ``None`` to call the region every time.
    trial : _TrialRegion
        Builder of the trial copy ``apply_trimming(local, labels, ..., trial=True)`` of the
        proposal. A built-in :class:`~designoptpy.sso.regions.ConvexHullRegion` (exact class)
        gives its exact membership through this copy (see Notes).

    Returns
    -------
    tuple[BoolArray or None, bool]
        The membership, one Boolean per row, and True when a shortcut gave it. The membership
        is ``None`` when the region has neither method or both return ``None``. The caller then
        builds the trial region. The array is a read-only copy that this function owns, so a
        region buffer cannot change it later.

    Raises
    ------
    ValueError
        If a method returns a mask that is not Boolean or has another length.

    Notes
    -----
    The function asks the shortcut first and the exact method only when the shortcut gives no
    membership. The shortcut flag lets the search count the trials that did not run the full
    update (``ComponentTrimResult.shortcut_trials``), so a complete search states whether it
    relied on them.

    The methods receive the rows and their labels only, not the cuts. Their results are
    therefore functions of the region object and the labels, because the rows are fixed for
    one search. Anchored passes resume from the states of earlier passes, so they rank the
    same proposals on the same regions again. This cache, a memoization, returns the stored
    result of such a repeated trial. The ranking then reads the same membership without new
    geometry work.

    The exact membership of a built-in hull is the label of each row in the full trial region,
    which :meth:`~designoptpy.sso.regions.ConvexHullRegion.trial_membership` computes and then
    discards. The function builds that region through ``trial`` instead and reads the same
    labels with ``contains``. The builder keeps the region, so the update of a selected
    proposal reuses it instead of a second fit (see :func:`_component_trim_pass`). An
    unavailable or rank-deficient trial is recorded once by the builder, as the caller's own
    build records it otherwise.
    """
    shortcut_membership = getattr(region, "shortcut_trial_membership", None)
    trial_membership = getattr(region, "trial_membership", None)
    if shortcut_membership is None and trial_membership is None:
        return None, False
    # The cache stores one bit per row (see _ProposalCache).
    key = (id(region), component, np.packbits(labels).tobytes())
    if cache is not None and key in cache.memberships:
        packed, from_shortcut = cache.memberships[key]
        if packed is None:
            return None, from_shortcut
        stored = np.unpackbits(packed, count=local.shape[0]).astype(bool)
        stored.flags.writeable = False
        return stored, from_shortcut
    name = "shortcut_trial_membership"
    raw_membership = None if shortcut_membership is None else shortcut_membership(local, labels)
    if raw_membership is None and type(region) is ConvexHullRegion:
        name = "trial_membership"
        built = trial()
        raw_membership = None if built is None else cast(ConvexHullRegion, built).contains(local)
    elif raw_membership is None and trial_membership is not None:
        name = "trial_membership"
        raw_membership = trial_membership(local, labels)
    membership = None
    if raw_membership is not None:
        raw_membership = np.asarray(raw_membership)
        if raw_membership.dtype.kind != "b":
            raise ValueError(f"{name} must return a Boolean mask with one entry per sample")
        # A region can return a view of its own reusable buffer. A private read-only copy keeps
        # the stored result of this trial when the region writes the next result into it.
        membership = _binary_labels(raw_membership, local.shape[0], name).copy()
        membership.flags.writeable = False
    from_shortcut = membership is not None and name == "shortcut_trial_membership"
    if cache is not None:
        cache.memberships[key] = (
            None if membership is None else np.packbits(membership),
            from_shortcut,
        )
        cache.regions[id(region)] = region
    return membership, from_shortcut


def _product_measures(
    component: int,
    region: CandidateRegion,
    current: Sequence[CandidateRegion],
    measure_options: MeasureOptions,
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
    measure_options : MeasureOptions
        Measure options of the search; component ``i`` uses the seed ``seed + i``.

    Returns
    -------
    tuple[float, float]
        Finite nonnegative component measure, and nonnegative product measure. The product
        is not checked: it can overflow to ``+inf``, or become NaN when an overflowed partial
        product meets a zero measure.

    Raises
    ------
    GeometryUnavailableError
        A fitted hull has no measure (see :func:`_numeric_region_measure`).
    ValueError
        If a region measure is not a finite nonnegative real scalar.
    """
    region_measure = _numeric_region_measure(region, measure_options, component)
    total_measure = float(
        np.prod(
            [
                region_measure
                if index == component
                else _numeric_region_measure(item, measure_options, index)
                for index, item in enumerate(current)
            ]
        )
    )
    return region_measure, total_measure


def _cut_counts(
    component_inside: BoolArray,
    combined_inside: BoolArray,
    viable: BoolArray,
    exclude: BoolArray,
    component_inside_before: BoolArray,
) -> IntArray:
    """Count the rows that each of several component cuts keeps and removes.

    Column ``j`` of ``component_inside`` is the component membership with cut ``j``.
    ``combined_inside`` is the joint membership of all components before the cuts, and
    ``viable`` and ``exclude`` mark the protected rows and the rows listed in any removal order
    of the call.

    Parameters
    ----------
    component_inside : BoolArray, shape (n_samples, n_cuts)
        Membership in the cut component after each cut.
    combined_inside : BoolArray, shape (n_samples,)
        Joint membership of all components before the cuts.
    viable : BoolArray, shape (n_samples,)
        Protected rows.
    exclude : BoolArray, shape (n_samples,)
        Rows listed in any removal order.
    component_inside_before : BoolArray, shape (n_samples,)
        Membership in the cut component before the cuts. A row already outside the component
        gives a cut no credit in the local exclusion count.

    Returns
    -------
    IntArray, shape (n_cuts, 7)
        One row per cut with the counts of :class:`CutDiagnostics`, in its field order:
        ``viable_inside``, ``excluded_inside``, ``excluded_removed``, ``nonexcluded_inside``,
        ``component_viable_inside``, ``component_excluded_removed``, and
        ``component_nonexcluded_inside``. The product counts use the rows inside jointly
        before the cut and inside the component after it.

    Notes
    -----
    Each count is the number of rows of one membership column inside one fixed row set, so
    one column reduction of the membership matrix gives it for every cut. The counts over the
    rows outside a set follow as the set total minus the inside count. One call for all cuts
    of a component replaces about ten passes over every row for each cut.
    """
    inside_before_excluded = component_inside_before & exclude

    def counted(rows: BoolArray) -> IntArray:
        """Return, for each cut, the number of its member rows inside ``rows``.

        Parameters
        ----------
        rows : BoolArray, shape (n_samples,)
            Fixed row set.

        Returns
        -------
        IntArray, shape (n_cuts,)
            Member counts of each column of ``component_inside`` within ``rows``.
        """
        counts: IntArray = np.count_nonzero(component_inside & rows[:, None], axis=0)
        return counts

    joint_viable = counted(combined_inside & viable)
    joint_excluded = counted(combined_inside & exclude)
    joint = counted(combined_inside)
    component_viable = counted(viable)
    component_excluded = counted(exclude)
    component_total: IntArray = np.count_nonzero(component_inside, axis=0)
    return np.column_stack(
        (
            joint_viable,
            joint_excluded,
            int(np.count_nonzero(exclude)) - joint_excluded,
            joint - joint_excluded,
            component_viable,
            int(np.count_nonzero(inside_before_excluded)) - counted(inside_before_excluded),
            component_total - component_excluded,
        )
    )


def _cut_diagnostic(
    component: int,
    cut: object,
    measures: tuple[float, float] | Callable[[], tuple[float, float]],
    counts: IntArray,
    component_inside: BoolArray,
    joint_viable: BoolArray,
    points: FloatArray,
) -> CutDiagnostics:
    """Return the diagnostics of one component cut from its row counts.

    Parameters
    ----------
    component : int
        Zero-based index of the cut component.
    cut : object
        Proposed cut.
    measures : tuple[float, float] | Callable[[], tuple[float, float]]
        Measures, or a function that computes them on first use.
    counts : IntArray, shape (7,)
        Row counts of the cut from :func:`_cut_counts`.
    component_inside : BoolArray, shape (n_samples,)
        Membership in the cut component after the cut.
    joint_viable : BoolArray, shape (n_samples,)
        Protected rows inside jointly before the cut. The caller does not change the array.
    points : FloatArray, shape (n_samples, n_variables)
        Full-design trimming rows. They supply the viable-volume estimate.

    Returns
    -------
    CutDiagnostics
        Counts and measures of the cut. The viable-volume estimate of the proposed product is
        computed on first read, because the default rankings never read it.
    """
    return CutDiagnostics._from_counts(
        component,
        cut,
        counts,
        measures,
        lambda: _viable_box_volume(points, component_inside & joint_viable),
    )


def _measure_on_demand(
    proposed: CandidateRegion | _TrialRegion,
    component: int,
    regions: Sequence[CandidateRegion | _TrialRegion],
    measure_options: MeasureOptions,
    *,
    nan_when_unavailable: bool = False,
) -> Callable[[], tuple[float, float]]:
    """Return a function that builds the region of a proposal and measures it.

    The function raises ``TrimmingGeometryUnavailableError`` when a trial geometry is
    unavailable. ``regions`` holds the component regions before the proposal.

    Parameters
    ----------
    proposed : CandidateRegion | _TrialRegion
        Region of the proposal, or the builder of its temporary copy.
    component : int
        Zero-based index of the proposal component.
    regions : Sequence[CandidateRegion | _TrialRegion]
        Component regions before the proposal, or the builders of their temporary copies.
        The caller must not change the sequence after the call, because the function reads
        it later.
    measure_options : MeasureOptions
        Measure options of the search; component ``i`` uses the seed ``seed + i``.
    nan_when_unavailable : bool, default=False
        Return ``(nan, nan)`` instead of an error when a trial geometry or a measure is
        unavailable. A retained cut history uses this: an unavailable temporary copy cannot
        change the search, so its record states the measures as unavailable.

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
            Finite nonnegative component measure and unchecked full-region product, or
            ``(nan, nan)`` for unavailable geometry when ``nan_when_unavailable`` is true.
            The function builds the trial geometry lazily.

        Raises
        ------
        TrimmingGeometryUnavailableError
            If reconstruction returns None and ``nan_when_unavailable`` is false.
        GeometryUnavailableError
            If a region has no measure and ``nan_when_unavailable`` is false.
        """
        built = [
            item() if isinstance(item, _TrialRegion) else item
            for item in (
                proposed if index == component else other for index, other in enumerate(regions)
            )
        ]
        try:
            if any(item is None for item in built):
                raise TrimmingGeometryUnavailableError(
                    "trial geometry of a proposal is unavailable"
                )
            product_regions = cast(list[CandidateRegion], built)
            return _product_measures(
                component, product_regions[component], product_regions, measure_options
            )
        except (TrimmingGeometryUnavailableError, GeometryUnavailableError):
            if nan_when_unavailable:
                return float("nan"), float("nan")
            raise

    return measures


def _proposal_ranking(
    strategy: CutCostStrategy | ComponentChoiceStrategy,
    diagnostic: CutDiagnostics,
    name: str,
    work: _TrimWork,
) -> tuple[float, ...] | None:
    """Rank a proposal, or return None if a measure it reads is unavailable.

    The proposal then leaves the search as an unavailable trial does. An unavailable trial
    geometry is already recorded by its application, and a rank-deficient trial is already
    counted there (see ``_apply_region_trimming``). A trial
    region whose measure alone is unavailable, such as a fitted hull whose volume underflows,
    is recorded here, so the search reports that it did not rank every proposal.

    Parameters
    ----------
    strategy : CutCostStrategy | ComponentChoiceStrategy
        Ranking strategy.
    diagnostic : CutDiagnostics
        Consequences of the proposal.
    name : str
        Strategy name used in error messages.
    work : _TrimWork
        Owner of the unavailable-geometry evidence of the search.

    Returns
    -------
    tuple[float, ...] | None
        Nonempty finite ranking, or ``None`` for an unavailable trial geometry or measure.

    Raises
    ------
    ValueError
        If the ranking is empty or not finite.
    """
    try:
        return _strategy_ranking(strategy, diagnostic, name)
    except TrimmingGeometryUnavailableError:
        return None
    except GeometryUnavailableError as error:
        if not any(item.status == error.status for item in work.trimming_unavailable):
            work.trimming_unavailable.append(GeometryEvidence(None, False, error.status))
        return None


def _proposal_membership(
    region: CandidateRegion,
    component: int,
    local: FloatArray,
    members: BoolArray,
    labels: BoolArray,
    remove_index: int,
    trial: _TrialRegion,
    work: _TrimWork,
    proposal_cache: _ProposalCache | None,
    *,
    exact_masks: bool = False,
) -> tuple[BoolArray, BoolArray | None] | None:
    """Return the component membership of one ranked proposal, or None when the pass drops it.

    Parameters
    ----------
    region : CandidateRegion
        Component region of the proposal.
    component : int
        Zero-based component index.
    local : FloatArray, shape (n_samples, n_local)
        Component-coordinate rows of the search.
    members : BoolArray, shape (n_samples,)
        Current membership of the component before the proposal.
    labels : BoolArray, shape (n_samples,)
        Current members without the rows of the proposal mask.
    remove_index : int
        Rejected row that the proposal must remove.
    trial : _TrialRegion
        Builder of the trial copy of the proposal. A region without a stated trial membership
        builds it here.
    work : _TrimWork
        Owner of the shortcut-trial count and of the reasons of unavailable trials.
    proposal_cache : _ProposalCache or None
        Cache of stated trial memberships.
    exact_masks : bool, default=False
        The region has exact proposal masks, so ``labels`` is the membership.

    Returns
    -------
    tuple[BoolArray, BoolArray | None] or None
        The membership in the component after the proposal, and the same array when the region
        stated it (the full update of a selected proposal must confirm it), else None. The
        function returns None when the trial is unavailable or rejected, or when the proposal
        keeps the rejected row.
    """
    if exact_masks:
        # The mask gives the trial membership; the region is built only on demand.
        return labels, None
    # A region that states the trial membership defers its trial region.
    membership, from_shortcut = _trial_membership(
        region, component, local, labels, proposal_cache, trial
    )
    if from_shortcut:
        work.shortcut_trials += 1
    membership_is_stated = membership is not None
    if membership is None:
        proposal = trial()
        if proposal is None:
            return None
        membership = proposal.classify(local).is_inside
    component_inside = members & membership
    if component_inside[remove_index]:
        return None
    return component_inside, component_inside if membership_is_stated else None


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
    measure_regions: bool = False,
    measure_options: MeasureOptions,
) -> _PassOutcome:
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
        Optional cache of exact-mask proposals and of trial memberships for identical inputs
        and region objects.
    measure_regions : bool, default=False
        Give the result the regions and measures of the pass, with temporary copies for
        accepted exact-mask cuts. A custom pass chooser can read them. The default chooser
        reads only counts, so the result then holds the unchanged regions and NaN measures.
    measure_options : MeasureOptions
        Measure policy of every region measure of the pass; component ``i`` uses the seed
        ``seed + i``.

    Returns
    -------
    _PassOutcome
        Pass result, joint membership mask after the available safe work, component membership,
        and the accepted exact-mask cuts that wait for the selected pass.

    Raises
    ------
    ValueError
        If a ranking is invalid, or a stated trial membership (``trial_membership`` or
        ``shortcut_trial_membership``) differs from the applied membership.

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
    trial=True)``. Some regions, such as the built-in box and hull regions, give the exact
    trial membership through ``trial_membership``. The pass ranks those proposals on that
    membership and builds the trial copy only when a ranking reads a measure. The built-in
    hull is the exception: its exact trial membership comes from the trial copy itself, so the
    pass builds that copy and keeps it with the offer. The update of a selected hull proposal
    whose copy was built then reuses the copy instead of a second fit, unless
    ``keep_only_defining_evidence`` makes the update keep other evidence rows. A region can
    also offer ``shortcut_trial_membership``, which skips part of the trial: the hull region
    with ``fast_trial_membership=True``. The pass asks it first and counts each trial that it
    decides in ``work.shortcut_trials``. With a ``proposal_cache``, a repeated trial of the
    same region and labels reuses the stored membership; anchored passes repeat many trials
    of earlier passes.

    **Count-matrix selection.** With the built-in ``preserve_viable_cut_cost``, the ranking of a
    proposal is five of its counts. The pass first decides the membership of every proposal:
    from its mask, or from its trial for a region without exact masks, in proposal order. One
    call of :func:`_cut_counts` then gives the counts of all kept proposals of a component as a
    matrix. The pass takes, among the anchor-keeping proposals and separately among the others,
    the first lexicographic maximum of those five columns (:func:`_first_lexicographic_maximum`).
    This is the proposal that a loop over the proposals keeps under the first-tie rule, so the
    offers are the same. Only these at most two offers get a :class:`CutDiagnostics` record.
    Only these offers read the region of their trial: the update of a selected offer reuses it,
    and a measure of its record builds on it. So a trial that built its region (a hull trial)
    keeps it only while no earlier built trial of its anchor class ranks at least as high and
    no later one ranks higher. The counts of such a trial are computed
    right after it for this test; they equal its row of the matrix. A selected offer with a
    built region is therefore the trial that kept it, and the other trials release their
    regions at once. At most two trial regions of a component stay in memory, whatever the
    number of proposals.
    Every proposal still adds one to ``work.completed``. The built-in ranking records no
    unavailable geometry, so the reasons keep the order of the trials. A custom ``cut_cost``
    can read measures, so it keeps the loop that ranks each proposal right after its trial.

    **One update per trim.** A selected cut with an exact mask only joins the accepted cuts of
    the pass, because the proposals of such a region do not read its cuts. The region stays
    unchanged during the pass. :func:`trim_components` applies the accepted cuts of the
    selected pass in one update. One trim therefore adds one to the redundancy count, and the
    detailed proof runs only for geometry that the search keeps. Other selected cuts are
    applied in full at once, and the kept membership and diagnostics describe that applied
    region.

    A stated trial membership contains one Boolean per sample. For the selected proposal it
    must equal the full update on current members. A mismatch raises ValueError. Verification
    reuses the existing classification.

    **Measures.** A cut's region measures are computed only when a ranking reads them (see
    :class:`CutDiagnostics`). The default rankings use only counts, so mask ranking builds no
    region. A ranking that reads a measure builds the trial copy of that proposal, with the
    accepted cuts of the pass. A retained diagnostic measures its cut in the same way, on its
    first read. :func:`trim_components` reads only the history of the selected pass, so a
    discarded pass builds no copy for its history. The copies are temporary, so they do not
    advance the redundancy count of the kept region. The measured values do not depend on the
    time of the read: a copy is built from regions that do not change during the search, and
    a Monte Carlo measure uses a fixed seed.

    **Trial copies.** Planar trial copies skip the detailed redundancy check, which removes
    most linear programs from the search. They can keep cuts that the detailed check would
    remove as redundant by at least its margin (default 1e-6). Such cuts exclude no point, so
    the trial copy has the same membership and ranks a proposal like a fully checked copy.
    Built-in box trial copies keep the box of the full refit but skip its evidence record, so
    they rank a proposal exactly.

    **Unavailable geometry.** Unavailable proposals retain safe work and prevent a completion
    certificate. Candidate counters remain available when detailed cut history is disabled.

    **Rank-deficient trials.** A hull trial whose inside evidence cannot span a
    full-dimensional hull is rejected, not unavailable. The pass skips the proposal and adds
    one to ``work.rank_deficient_trials`` (see :func:`_apply_region_trimming`). The trial
    region would have zero measure, and a hull region cannot represent it, so the rejection
    leaves the search complete when every other trial is available.
    """
    measured: list[CandidateRegion | _TrialRegion]
    if replay is not None and anchor is not None:
        # Resume from the unanchored pass at the first step that removes the anchor.
        first_step = int(np.min(replay.exit_step[anchor]))
        replayed = replay.states[first_step]
        current = list(replayed.regions)
        measured = list(replayed.measured)
        accepted = list(replayed.accepted)
        selected_cuts = list(replayed.cuts)
        selected_diagnostics = list(replayed.diagnostics)
        inside_component = initial_component_inside & (replay.exit_step >= first_step)
    else:
        first_step = 0
        current = list(regions)
        measured = list(regions)
        accepted = [()] * len(regions)
        selected_cuts = [None] * len(regions)
        selected_diagnostics = []
        inside_component = initial_component_inside.copy()
    combined_inside = np.all(inside_component, axis=1)

    def pass_state() -> _PassState:
        """Return the current state of this pass as immutable tuples.

        No call-time inputs.

        Returns
        -------
        _PassState
            State that a later anchored pass can resume from.
        """
        return _PassState(
            tuple(current),
            tuple(measured),
            tuple(accepted),
            tuple(selected_cuts),
            tuple(selected_diagnostics),
        )

    for step in range(first_step, column.size):
        if record_replay and replay is not None:
            replay.states.append(pass_state())
        remove_index = column[step]
        if not combined_inside[remove_index]:
            continue
        # Each offer holds a component, cut, diagnostics, labels, anchor status, the expected
        # membership when the region stated the trial membership, and its trial builder.
        component_proposals: list[
            tuple[int, object, CutDiagnostics, BoolArray, bool, BoolArray | None, _TrialRegion]
        ] = []
        regions_before = tuple(measured)
        # Protected rows inside the product before this step. The array stays unchanged, because
        # the cut records of this step read it later.
        joint_viable = combined_inside & viable
        for component, (region, local) in enumerate(zip(current, local_points, strict=True)):
            exact_masks = bool(getattr(region, "exact_proposal_masks", False))
            start = perf_counter()
            try:
                key = None
                stored = None
                if exact_masks and proposal_cache is not None and proposal_cache.store_proposals:
                    # The cache stores one bit per row (see _ProposalCache).
                    key = (
                        id(region),
                        component,
                        int(remove_index),
                        np.packbits(inside_component[:, component]).tobytes(),
                        np.packbits(joint_viable).tobytes(),
                    )
                    stored = proposal_cache.entries.get(key)
                if stored is None:
                    removal_masks, payloads = _region_removal_proposals(
                        region,
                        local,
                        inside_component[:, component],
                        joint_viable,
                        int(remove_index),
                    )
                    # Only unanchored passes store proposals. An anchored pass starts from
                    # their states, and its later states rarely meet another pass.
                    if key is not None and proposal_cache is not None and anchor is None:
                        proposal_cache.entries[key] = (
                            np.packbits(removal_masks, axis=0),
                            payloads,
                        )
                        proposal_cache.regions[id(region)] = region
                else:
                    packed_masks, payloads = stored
                    removal_masks = np.unpackbits(
                        packed_masks, axis=0, count=points.shape[0]
                    ).astype(bool)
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
                bool,
                tuple[
                    tuple[float, ...],
                    object,
                    CutDiagnostics,
                    BoolArray,
                    BoolArray | None,
                    _TrialRegion,
                ],
            ]
            best_by_anchor = {}
            all_labels = inside_component[:, component][:, None] & ~removal_masks
            if cut_cost is preserve_viable_cut_cost:
                # The built-in ranking reads only counts. The pass decides the membership of
                # every proposal, counts the rows of all of them in one call, and lets the count
                # matrix decide the best anchor-keeping and the best anchor-violating proposal
                # (see Notes). Only these offers get a record. Every proposal counts as completed.
                work.completed += len(payloads)
                kept: list[int] = []
                columns: list[BoolArray] = []
                stated: list[BoolArray | None] = []
                trials: list[_TrialRegion | None] = []
                if exact_masks:
                    # The masks give the memberships of every proposal.
                    kept = list(range(len(payloads)))
                    memberships = all_labels
                    stated = [None] * len(payloads)
                    trials = [None] * len(payloads)
                else:
                    # Position and ranking of the best kept trial with a built region, per anchor
                    # class. Only this trial keeps its region (see Notes).
                    best_built: dict[bool, tuple[int, tuple[int, ...]]] = {}
                    for candidate_index, cut in enumerate(payloads):
                        trial = _TrialRegion(
                            region,
                            local,
                            all_labels[:, candidate_index],
                            (*accepted[component], cut),
                            work,
                        )
                        decided = _proposal_membership(
                            region,
                            component,
                            local,
                            inside_component[:, component],
                            all_labels[:, candidate_index],
                            int(remove_index),
                            trial,
                            work,
                            proposal_cache,
                        )
                        if decided is None:
                            continue
                        kept.append(candidate_index)
                        columns.append(decided[0])
                        stated.append(decided[1])
                        trials.append(trial)
                        if trial.result is None:
                            continue
                        # Release the region of a built trial as soon as a built trial of the
                        # same anchor class ranks at least as high before it, or strictly
                        # higher after it (first-tie rule of the selection below).
                        keeps_anchor = (
                            anchor is None
                            or not inside_component[anchor, component]
                            or bool(decided[0][anchor])
                        )
                        rank = tuple(
                            _cut_counts(
                                decided[0][:, None],
                                combined_inside,
                                viable,
                                exclude,
                                inside_component[:, component],
                            )[0, _DEFAULT_CUT_RANKING_COLUMNS].tolist()
                        )
                        leader = best_built.get(keeps_anchor)
                        if leader is not None and rank <= leader[1]:
                            trials[-1] = None
                        else:
                            if leader is not None:
                                trials[leader[0]] = None
                            best_built[keeps_anchor] = (len(trials) - 1, rank)
                    memberships = (
                        np.column_stack(columns)
                        if columns
                        else np.empty((points.shape[0], 0), dtype=bool)
                    )
                mask_counts = _cut_counts(
                    memberships, combined_inside, viable, exclude, inside_component[:, component]
                )
                # A proposal violates the anchor when it removes the anchor from this
                # component's membership (see Notes).
                keeps_anchor_of = (
                    memberships[anchor]
                    if anchor is not None and inside_component[anchor, component]
                    else np.ones(len(kept), dtype=bool)
                )
                ranking_values = mask_counts[:, _DEFAULT_CUT_RANKING_COLUMNS]
                for keeps_anchor in (True, False):
                    rows = np.flatnonzero(keeps_anchor_of == keeps_anchor)
                    if not rows.size:
                        continue
                    position = _first_lexicographic_maximum(ranking_values, rows)
                    candidate_index = kept[position]
                    cut = payloads[candidate_index]
                    labels = all_labels[:, candidate_index]
                    offer_trial = trials[position] or _TrialRegion(
                        region, local, labels, (*accepted[component], cut), work
                    )
                    diagnostic = _cut_diagnostic(
                        component,
                        cut,
                        _measure_on_demand(offer_trial, component, regions_before, measure_options),
                        mask_counts[position],
                        memberships[:, position],
                        joint_viable,
                        points,
                    )
                    best_by_anchor[keeps_anchor] = (
                        preserve_viable_cut_cost(diagnostic),
                        cut,
                        diagnostic,
                        labels,
                        stated[position],
                        offer_trial,
                    )
            else:
                # A custom ranking can read measures and record unavailable geometry, so the
                # pass ranks each proposal right after its trial, in proposal order. The exact
                # masks give the memberships of every proposal, so one call counts all of them.
                exact_counts = (
                    _cut_counts(
                        all_labels, combined_inside, viable, exclude, inside_component[:, component]
                    )
                    if exact_masks
                    else None
                )
                for candidate_index, cut in enumerate(payloads):
                    work.completed += 1
                    labels = all_labels[:, candidate_index]
                    trial = _TrialRegion(region, local, labels, (*accepted[component], cut), work)
                    decided = _proposal_membership(
                        region,
                        component,
                        local,
                        inside_component[:, component],
                        labels,
                        int(remove_index),
                        trial,
                        work,
                        proposal_cache,
                        exact_masks=exact_masks,
                    )
                    if decided is None:
                        continue
                    component_inside, expected_membership = decided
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
                        _measure_on_demand(trial, component, regions_before, measure_options),
                        exact_counts[candidate_index]
                        if exact_counts is not None
                        else _cut_counts(
                            component_inside[:, None],
                            combined_inside,
                            viable,
                            exclude,
                            inside_component[:, component],
                        )[0],
                        component_inside,
                        joint_viable,
                        points,
                    )
                    ranking = _proposal_ranking(cut_cost, diagnostic, "cut_cost", work)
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
                            trial,
                        )
            # Anchor relaxation: offer a violating proposal only without an anchor-keeping one.
            offer = best_by_anchor.get(True, best_by_anchor.get(False))
            if offer is not None:
                _, offer_cut, offer_diagnostic, offer_labels, offer_membership, offer_trial = offer
                component_proposals.append(
                    (
                        component,
                        offer_cut,
                        offer_diagnostic,
                        offer_labels,
                        True in best_by_anchor,
                        offer_membership,
                        offer_trial,
                    )
                )
            work.rank_seconds += perf_counter() - ranking_start
        start = perf_counter()
        ranked = [
            (ranking, item)
            for item in component_proposals
            if (ranking := _proposal_ranking(component_choice, item[2], "component_choice", work))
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
                proposal_trial,
            ) = ranked.pop(best)[1]
            local = local_points[proposal_component]
            start = perf_counter()
            measuring: CandidateRegion | _TrialRegion
            if getattr(current[proposal_component], "exact_proposal_masks", False):
                # The mask gives the membership. The cut waits for the one update of the
                # selected pass, so this step builds no region. The labels are a column view of
                # the label matrix of all proposals. The copy lets the replay states, which
                # keep this temporary copy, hold one label vector instead of that matrix.
                proposal_inside = proposal_labels.copy()
                accepted[proposal_component] = (*accepted[proposal_component], proposal_cut)
                measuring = _TrialRegion(
                    current[proposal_component],
                    local,
                    proposal_inside,
                    accepted[proposal_component],
                    None,
                )
            else:
                # Apply the selected cut without the trial shortcuts. The membership and the
                # diagnostics then describe the region that the pass keeps. If its geometry is
                # unavailable, the reason is recorded and the next-ranked component competes,
                # as it does when an unavailable trial leaves the ranking.
                selected = current[proposal_component]
                if (
                    type(selected) is ConvexHullRegion
                    and not selected.keep_only_defining_evidence
                    and proposal_trial.built
                ):
                    # The full trial of this hull proposal already fit the same rows and labels.
                    # A hull fit ignores the cut, and without keep_only_defining_evidence the
                    # update keeps the evidence of the trial, so the trial region is the update.
                    applied = proposal_trial.result
                else:
                    applied = _apply_region_trimming(
                        selected, local, proposal_labels, (proposal_cut,), work=work
                    )
                if applied is None:
                    work.apply_seconds += perf_counter() - start
                    continue
                proposal_inside = (
                    inside_component[:, proposal_component] & applied.classify(local).is_inside
                )
                # Only a stated trial membership promises equality with this full update.
                if expected_membership is not None and not np.array_equal(
                    proposal_inside, expected_membership
                ):
                    work.apply_seconds += perf_counter() - start
                    raise ValueError(
                        "trial_membership or shortcut_trial_membership must match the applied "
                        "region membership on current members"
                    )
                current[proposal_component] = applied
                measuring = applied
            work.apply_seconds += perf_counter() - start
            work.diagnostics_generated += 1
            if work.retain_diagnostics:
                # The record measures its cut on first read. trim_components reads the history
                # of the selected pass before it returns, so only that pass pays for the
                # measures. The regions before this cut are copied, because `measured` changes
                # below. An unavailable temporary copy or measure cannot change the search, so
                # its measures are NaN.
                retained = _cut_diagnostic(
                    proposal_component,
                    proposal_cut,
                    _measure_on_demand(
                        measuring,
                        proposal_component,
                        tuple(measured),
                        measure_options,
                        nan_when_unavailable=True,
                    ),
                    _cut_counts(
                        proposal_inside[:, None],
                        combined_inside,
                        viable,
                        exclude,
                        inside_component[:, proposal_component],
                    )[0],
                    proposal_inside,
                    joint_viable,
                    points,
                )
                selected_diagnostics.append(retained)
            measured[proposal_component] = measuring
            if record_replay and replay is not None:
                leaving = inside_component[:, proposal_component] & ~proposal_inside
                replay.exit_step[leaving, proposal_component] = step
            inside_component[:, proposal_component] = proposal_inside
            combined_inside &= proposal_inside
            selected_cuts[proposal_component] = proposal_cut
            break
    if record_replay and replay is not None:
        replay.states.append(pass_state())
    result_regions = tuple(current)
    result_measures = np.full(len(current), np.nan)
    if measure_regions:
        # An unavailable temporary copy leaves the unchanged region. The update of the selected
        # pass records the reason.
        built = [item() if isinstance(item, _TrialRegion) else item for item in measured]
        result_regions = tuple(
            region if item is None else item for item, region in zip(built, current, strict=True)
        )
        result_measures = _component_measures(result_regions, measure_options)
    residual_rows = np.flatnonzero(combined_inside & exclude).astype(np.int64)
    candidate = ComponentTrimResult(
        result_regions,
        result_measures,
        tuple(selected_cuts),
        tuple(selected_diagnostics),
        residual_exclusions=int(residual_rows.size),
        final_viable_inside=int(np.count_nonzero(combined_inside & viable)),
        final_nonexcluded_inside=int(np.count_nonzero(combined_inside & ~exclude)),
        trimming_geometry_evidence=tuple(work.trimming_unavailable),
        viable_volume=_viable_box_volume(points, combined_inside & viable),
        residual_exclusion_indices=residual_rows,
    )
    return _PassOutcome(
        candidate, combined_inside, inside_component, tuple(current), tuple(accepted)
    )


def _apply_accepted_cuts(
    outcome: _PassOutcome,
    local_points: Sequence[FloatArray],
    initial_component_inside: BoolArray,
    work: _TrimWork,
) -> tuple[CandidateRegion, ...]:
    """Apply the accepted exact-mask cuts of the selected pass in one update per region.

    Parameters
    ----------
    outcome : _PassOutcome
        Selected pass.
    local_points : Sequence[FloatArray]
        Component-coordinate rows of each component.
    initial_component_inside : BoolArray, shape (n_samples, n_components)
        Membership of each row in each component before the search.
    work : _TrimWork
        Owner of the reason of an unavailable update.

    Returns
    -------
    tuple[CandidateRegion, ...]
        Regions of the selected pass in layout order. Each updated region counts one update,
        with ``trial=False``, so its detailed redundancy proof runs at its cadence. A region
        whose update is unavailable stays unchanged, and ``work`` records the reason.

    Raises
    ------
    ValueError
        If the applied membership differs from the proposal masks, which breaks the contract
        of ``exact_proposal_masks``.

    Notes
    -----
    An unavailable update states no membership, so it cannot disagree with a mask. The search is
    then incomplete, as for a dropped proposal: the earlier region stays valid, and the search
    cannot certify convergence. The ranking saw this cut as available, so no other component
    competes for its rows.
    """
    regions = list(outcome.regions)
    for component, cuts in enumerate(outcome.accepted):
        if not cuts:
            continue
        local = local_points[component]
        expected = outcome.component_inside[:, component]
        applied = _apply_region_trimming(regions[component], local, expected, cuts, work=work)
        if applied is None:
            continue
        if not np.array_equal(
            initial_component_inside[:, component] & applied.classify(local).is_inside, expected
        ):
            raise ValueError(_INEXACT_MASK_MESSAGE)
        regions[component] = applied
    return tuple(regions)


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
        ``search_complete=False`` and ``stopped_at_pass_cap=True``.

    Returns
    -------
    ComponentTrimResult
        Best read-only region tuple, measures, cuts, and cut diagnostics.

    Raises
    ------
    TypeError
        If ``controls`` is not ``ComponentTrimmingControls``, or ``optimal_choice`` returns a
        value that is not Boolean.
    GeometryUnavailableError
        Status ``arithmetic-unavailable``: with ``controls.measure_regions``, a returned region
        has no measure, such as a fitted hull whose physical volume underflows or overflows.
        Its membership is available, but ``component_measure`` cannot hold a value. Component
        SSO then keeps its last accepted regions. A trial whose measure alone is unavailable
        leaves the ranking of a strategy that reads measures, and
        ``trimming_geometry_evidence`` records it.
    ValueError
        If samples, labels, or orders are invalid. If ``passes`` is a string that names no
        ``TrimmingPasses`` value. If the region and component counts differ. If a region lacks
        the trimming methods. If a ranking strategy returns an empty tuple or a value that is
        not finite. If an update of accepted exact-mask cuts does not remove exactly the rows of
        their masks.

    Notes
    -----
    Planar regions and corner regions without anchor detachment rank from exact masks. Each
    pass only records its accepted cuts. The search applies the cuts of the selected pass once
    per region, with ``trial=False``. One trim therefore adds one to the redundancy count of a
    region, and the search solves no redundancy program for a pass that it discards.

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

    A rank-deficient hull trial is a different outcome. Its inside evidence has at most ``d``
    rows, or a numerical affine rank below ``d``, in ``d`` coordinates
    (:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`). The trial region is
    then lower-dimensional, with zero measure. That geometry is well defined, but a hull
    region cannot represent it, so it can never be the best proposal. The search rejects such
    a trial: it skips the proposal, counts it in ``rank_deficient_trials``, and records no
    unavailable geometry. The search therefore stays complete when every other trial is
    available. The rejection applies only to trials that rank a proposal. Evidence refresh and
    the update of the selected pass keep the unavailable path.
    """

    if not isinstance(controls, ComponentTrimmingControls):
        raise TypeError("controls must be ComponentTrimmingControls")
    maximum_passes = controls.maximum_passes
    points, viable, removal = _trim_inputs(samples, is_viable, order, layout.dimension, "is_viable")
    work = _TrimWork(controls.retain_diagnostics)
    if removal.ndim == 1:
        removal = removal[:, None]
    if isinstance(passes, str):
        passes = parse_choice(passes, TrimmingPasses, name="passes")
    if len(regions) != len(layout.indices):
        raise ValueError("regions and layout must have equal component counts")
    for region in regions:
        _require_trimming_capabilities(region)
    best_regions = tuple(regions)
    best_cuts: tuple[object | None, ...] = tuple(None for _ in regions)
    best_diagnostics: tuple[CutDiagnostics, ...] = ()
    best_result: ComponentTrimResult | None = None
    best_outcome: _PassOutcome | None = None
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
        measures = (
            _component_measures(best_regions, controls.measure_options)
            if controls.measure_regions
            else np.full(len(best_regions), np.nan)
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
            # An empty order requests no exclusion, so none can remain.
            residual_exclusion_indices=np.empty(0, dtype=np.int64),
            stopped_at_pass_cap=False,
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
    # Every search keeps its trial memberships, also single passes in one removal order: two
    # proposals with equal retained labels then share one trial.
    proposal_cache = _ProposalCache(store_proposals=passes is not TrimmingPasses.SINGLE)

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
            outcome = _component_trim_pass(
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
                measure_regions=_chooser_reads_regions(optimal_choice),
                measure_options=controls.measure_options,
            )
            candidate_result = outcome.result
            pass_count += 1
            # The group's best pass uses the rule that selects the returned result.
            if prefers(group_best, candidate_result):
                group_best = candidate_result
                group_best_inside = outcome.inside
            # One rule selects the best pass. An exact tie keeps the incumbent pass.
            if prefers(best_result, candidate_result):
                best_cuts = candidate_result.cuts
                best_diagnostics = candidate_result.diagnostics
                best_result = candidate_result
                best_outcome = outcome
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
    # A retained cut record measures its cut on first read (see _component_trim_pass). Only the
    # history of the selected pass is returned, so only its cuts are measured. The returned
    # records then hold values, not functions, so the result can be pickled.
    for diagnostic in best_diagnostics:
        _ = diagnostic.component_measure, diagnostic.viable_volume
    if best_outcome is not None:
        start = perf_counter()
        best_regions = _apply_accepted_cuts(
            best_outcome, local_points, initial_component_inside, work
        )
        work.apply_seconds += perf_counter() - start
    # Without measure_regions the caller measures other regions, so NaN states no measure.
    measures = (
        _component_measures(best_regions, controls.measure_options)
        if controls.measure_regions
        else np.full(len(best_regions), np.nan)
    )
    inside = np.all(
        np.column_stack(
            [
                region.classify(local).is_inside
                for region, local in zip(best_regions, local_points, strict=True)
            ]
        ),
        axis=1,
    )
    residual_rows = np.flatnonzero(inside & excluded).astype(np.int64)
    return ComponentTrimResult(
        best_regions,
        measures,
        best_cuts,
        best_diagnostics,
        pass_count,
        search_complete and not work.trimming_unavailable,
        int(residual_rows.size),
        int(np.count_nonzero(inside & viable)),
        int(np.count_nonzero(inside & ~excluded)),
        work.proposed,
        work.completed,
        work.diagnostics_generated,
        tuple(work.trimming_unavailable),
        _viable_box_volume(points, inside & viable),
        work.timings(),
        work.shortcut_trials,
        work.rank_deficient_trials,
        residual_rows,
        # Only the pass cap clears the local search_complete; unavailable geometry is kept apart
        # in work.trimming_unavailable.
        stopped_at_pass_cap=not search_complete,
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
    the first individually safe trial instead. A region with exact proposal masks is tested on
    its masks, without a trial region per cut; the regions are the same. A built-in box or hull
    region reuses the trial of an earlier cut with the same labels, because its refit reads
    only the labels.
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

    A hull proposal whose inside evidence cannot span a full-dimensional hull
    (:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`) is rejected like a cut
    that is not safe. Its region would be lower-dimensional, with zero measure, and a hull
    region cannot represent it. The rejection does not raise, because no representable
    proposal is lost. Component SSO reports the count of such trials in
    ``ComponentIterationRecord.leanness_rank_deficient_trials``; this tuple-only interface
    does not return it.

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
        cannot report incomplete geometry evidence in its returned value. A rejected
        rank-deficient trial does not raise it.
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
    defer_updates: bool = False,
    fast_diagnostics: bool = False,
    measure_options: MeasureOptions = _DEFAULT_MEASURE_OPTIONS,
) -> tuple[tuple[CandidateRegion, ...], tuple[CutDiagnostics, ...]]:
    """Run leanness trimming and report the regions plus per-cut diagnostics.

    This function implements :func:`component_trimming_leanness`. The public wrapper drops
    the diagnostics and skips the region-measure work needed to build them.
    The supplied work counter may include preceding trimming work; its counts
    then cover both stages.
    Unavailable proposal arithmetic preserves the affected component and records
    work.trimming_unavailable. Other available component proposals still run.
    For a region without exact proposal masks, the full update of each individual proposal is
    its trial. A rank-deficient hull trial
    (:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`) is rejected: it adds one
    to ``work.rank_deficient_trials`` and records no unavailable geometry. The combined update
    of the safe proposals of one rejected row has no work, so it keeps its fallback to the
    first safe trial.

    A region without exact proposal masks that offers ``shortcut_trial_membership`` is asked
    first, with the trial rows and labels, as the trimming search asks it. The built-in
    :class:`~designoptpy.sso.regions.ConvexHullRegion` answers only with
    ``fast_trial_membership=True``. An answer is the trial membership of the proposal and adds
    one to ``work.leanness_shortcut_trials``; the pass then builds no trial region for it.
    Without an answer, the pass builds the full update as its trial. The pass asks no other
    membership method, so a region that did not opt in keeps its trials and results.

    A built-in :class:`~designoptpy.sso.regions.BoundingBoxRegion` or
    :class:`~designoptpy.sso.regions.ConvexHullRegion` refits from the labels of its rows and
    ignores the proposal description. Two proposals with equal labels on the same region
    therefore have the same trial, and the pass reuses the first one. This is memoization of a
    deterministic update. A repeated rank-deficient trial adds one to
    ``work.rank_deficient_trials`` again, a repeated shortcut answer adds one to
    ``work.leanness_shortcut_trials`` again, and a repeated unavailable trial has its reason
    recorded already, so the counts and signals equal those of one trial per proposal. In a
    box-region component search (60 samples, 4+3 iterations), 60 percent of the leanness
    trials repeated an earlier one.

    For a region with exact proposal masks (``exact_proposal_masks``), each mask is the
    membership change of its applied cut, so the masks decide the individual proposals and no
    trial region is built. Only the combined update, and the update of the first safe proposal
    when the pass falls back to it, are built; a retained diagnostic builds the update of its
    own proposal. The regions are the same as with one full trial per proposal. Such a trial
    differs only for geometry that is unavailable in floating point: a proposal whose own
    update is unavailable is then found only when it is applied, and the component stays
    unchanged for that rejected row. Before, a trial dropped the proposal and the next safe one
    could apply. In a component search of the drone family example (10+10 iterations, 300
    samples), the trials took more than nine tenths of the search time.

    Parameters
    ----------
    samples, is_keep, order, component_indices, regions
        As in :func:`component_trimming_leanness`.
    collect_diagnostics : bool, default=True
        If True, return one :class:`CutDiagnostics` per applied cut.
    work : _TrimWork | None, optional
        Work counters to update, including ``rank_deficient_trials``, the leanness shortcut
        trials, and the leanness update counts. ``None`` creates new counters.
    defer_updates : bool, default=False
        Apply the cuts of a region with exact proposal masks once per pass instead of once per
        rejected row (see Notes). Regions without exact masks keep one update per row.
    fast_diagnostics : bool, default=False
        Build the region of each retained diagnostic of a planar region with exact masks as a
        trial copy, which skips the detailed redundancy proof, as trimming does for its trial
        copies. The membership is the same, so the search does not change when every proof
        completes. The copy can keep a redundant cut, so its evidence holds one more anchor
        and its Monte Carlo measure uses another sample count. The stored measures can then
        differ slightly. The copy updates record an unavailable update in ``work``, and the
        copy geometry differs, so such a record, and with it the completeness of the search,
        can differ in rare floating-point cases. Corner regions keep their detailed pruning for
        trial copies, so the option does not apply to them.
    measure_options : MeasureOptions, default=MeasureOptions()
        Measure policy of the measures of the retained diagnostics; component ``i`` uses the
        seed ``seed + i``. The pass itself reads no measure.

    Returns
    -------
    tuple[tuple[CandidateRegion, ...], tuple[CutDiagnostics, ...]]
        Leaner regions in component order, and the applied-cut diagnostics (empty when not
        collected).

    Raises
    ------
    ValueError
        If the samples, mask, order, or region count are inconsistent. Also if
        ``shortcut_trial_membership`` returns a mask that is not Boolean or has another
        length, or a membership that differs from the applied update of its proposal on the
        current members.

    Notes
    -----
    **Deferred updates.** By default, each rejected row that a component can remove gets one
    full region update of that component. With ``defer_updates``, a region with exact proposal
    masks stays unchanged during the pass, as in :func:`trim_components`. Its proposals do not
    read its cuts, so the masks decide every row exactly as they do with one update per row,
    and the pass only collects the cuts. After the last row, each such component, in
    component order, gets one combined update with all its cuts. The pass checks each update:
    it must be available, and the starting members inside the updated region must be exactly
    the rows that the masks keep. Region updates of a pass then fall from one per removed row
    and component to one per component. The membership of every row is the same, but the
    stored region can differ. The redundancy count advances once per pass, so the detailed
    redundancy proof runs less often, and a region can keep redundant cuts longer. The
    evidence comes from one merge, so the evidence rows, and with them the Monte Carlo sample
    count of the measure, can differ. Later iterations can therefore differ. A retained
    diagnostic measures its cut on a temporary copy with the earlier cuts of the pass, without
    a work record, as a retained trimming history does.

    **Fallback.** The first combined update that fails its check stops the combined updates.
    The pass then discards its result and repeats the exclusions from the same starting
    regions with one update per exclusion and component, which can fall back to the first safe
    proposal of a row. It returns the result of that repeated pass. ``work`` counts the
    fallback in ``combined_update_fallbacks``. The repeated pass gives the regions, the
    diagnostics, the shortcut and rank-deficient trial counts, the unavailable-geometry
    evidence, and the generated-diagnostic count: the pass restores these signals to their
    values before the discarded pass. The work counts of both passes stay, because both passes
    ran: ``proposed``, ``completed``, ``combined_updates``, and ``per_removal_updates``.

    **Update counts.** ``work.combined_updates`` adds one per combined update that ran,
    including the one whose check failed. ``work.per_removal_updates`` adds one per update of
    the combined safe proposals of a rejected row and component, whatever its outcome. The
    update of the first safe proposal after a failed combination adds nothing. Each count
    states the work of the whole call, so after a fallback it includes the discarded pass.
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
    starting = _refresh_region_evidence(current, locals_, inside_component)
    if removal.size == 0:
        return starting, ()
    # Signals that a discarded deferred pass must not leave behind (see Notes, "Fallback").
    signals = (
        work.rank_deficient_trials,
        work.leanness_shortcut_trials,
        work.diagnostics_generated,
        len(work.trimming_unavailable),
    )
    lean, diagnostics, deferred, final_inside = _leanness_exclusions(
        locals_,
        keep,
        removal,
        starting,
        inside_component,
        work,
        defer=defer_updates,
        collect_diagnostics=collect_diagnostics,
        fast_diagnostics=fast_diagnostics,
        measure_options=measure_options,
    )
    # Deferred updates: one combined update per component with all its cuts of the pass, in
    # component order. The first failed check stops them (see Notes).
    combined_failed = False
    for component, cuts in enumerate(deferred):
        if not cuts:
            continue
        local = locals_[component]
        work.combined_updates += 1
        applied = _apply_region_trimming(
            lean[component], local, final_inside[:, component], cuts, work=work
        )
        if applied is None or not np.array_equal(
            inside_component[:, component] & applied.classify(local).is_inside,
            final_inside[:, component],
        ):
            combined_failed = True
            break
        lean[component] = applied
    if combined_failed:
        # Fallback: repeat the exclusions from the starting regions with one update per
        # exclusion and component. The repeated pass gives the signals (see Notes).
        work.combined_update_fallbacks += 1
        (
            work.rank_deficient_trials,
            work.leanness_shortcut_trials,
            work.diagnostics_generated,
        ) = signals[:3]
        del work.trimming_unavailable[signals[3] :]
        lean, diagnostics, _, _ = _leanness_exclusions(
            locals_,
            keep,
            removal,
            starting,
            inside_component,
            work,
            defer=False,
            collect_diagnostics=collect_diagnostics,
            fast_diagnostics=fast_diagnostics,
            measure_options=measure_options,
        )
    return tuple(lean), tuple(diagnostics)


def _shortcut_leanness_membership(
    region: CandidateRegion, local: FloatArray, labels: BoolArray
) -> BoolArray | None:
    """Return the trial membership that a region shortcut gives for a leanness proposal.

    Parameters
    ----------
    region : CandidateRegion
        Component region without exact proposal masks.
    local : FloatArray, shape (n_samples, n_local)
        Component-coordinate rows of the pass.
    labels : BoolArray, shape (n_samples,)
        Trial labels: the current members without the rows of one proposal.

    Returns
    -------
    BoolArray or None
        A read-only copy of the membership of every row in the trial region, or ``None`` when
        the region has no ``shortcut_trial_membership`` method or the method gives no answer.

    Raises
    ------
    ValueError
        If the method returns a mask that is not Boolean or has another length.

    Notes
    -----
    The check repeats the rule of the trimming search (:func:`_trial_membership`). The copy
    keeps the answer when a region writes its next answer into a reusable buffer.
    """
    shortcut = getattr(region, "shortcut_trial_membership", None)
    if shortcut is None:
        return None
    raw = shortcut(local, labels)
    if raw is None:
        return None
    raw = np.asarray(raw)
    if raw.dtype.kind != "b":
        raise ValueError(
            "shortcut_trial_membership must return a Boolean mask with one entry per sample"
        )
    membership = _binary_labels(raw, local.shape[0], "shortcut_trial_membership").copy()
    membership.flags.writeable = False
    return membership


def _leanness_exclusions(
    locals_: Sequence[FloatArray],
    keep: BoolArray,
    removal: IntArray,
    starting: Sequence[CandidateRegion],
    starting_inside: BoolArray,
    work: _TrimWork,
    *,
    defer: bool,
    collect_diagnostics: bool,
    fast_diagnostics: bool,
    measure_options: MeasureOptions,
) -> tuple[list[CandidateRegion], list[CutDiagnostics], list[tuple[object, ...]], BoolArray]:
    """Offer each rejected row to every component and apply the safe cuts of one leanness pass.

    Parameters
    ----------
    locals_ : sequence of FloatArray
        Component-coordinate rows of each component, with the same row count.
    keep : BoolArray, shape (n_samples,)
        Rows that leanness keeps.
    removal : IntArray, shape (n_removals,)
        Zero-based rows to remove, in order.
    starting : sequence of CandidateRegion
        Refreshed component regions at the start of the pass, in layout order.
    starting_inside : BoolArray, shape (n_samples, n_components)
        Membership of each row in each starting region. The function does not change it.
    work : _TrimWork
        Work counters and unavailable-geometry evidence of the call.
    defer : bool
        Collect the cuts of a region with exact proposal masks instead of applying them at each
        row (see :func:`_component_leanness_pass`).
    collect_diagnostics, fast_diagnostics : bool
        As in :func:`_component_leanness_pass`.
    measure_options : MeasureOptions
        Measure policy of the retained diagnostics.

    Returns
    -------
    regions : list of CandidateRegion
        Regions after the pass. A deferred component keeps its starting region.
    diagnostics : list of CutDiagnostics
        Applied-cut diagnostics, empty when not collected.
    deferred : list of tuple
        Collected cuts of each deferred component, empty for the others.
    inside : BoolArray, shape (n_samples, n_components)
        Membership of each row after the pass; for a deferred component, the membership that
        its masks keep.

    Raises
    ------
    ValueError
        If a shortcut membership is malformed or differs from the applied update of its
        proposal on the current members.
    """
    current = list(starting)
    inside_component = starting_inside.copy()
    diagnostics: list[CutDiagnostics] = []
    inside_all = np.all(inside_component, axis=1)
    inside_all_keep = inside_all & keep
    # Box and hull trials of the current region of each component, keyed by the label bytes:
    # the trial region (None when rejected, unavailable, or decided by a shortcut), its
    # membership, whether it was a rejected rank-deficient trial, and whether a shortcut
    # decided it.
    trials_of: list[dict[bytes, tuple[CandidateRegion | None, BoolArray | None, bool, bool]]] = [
        {} for _ in current
    ]
    # Deferred cuts of each component, and the region of each component with its deferred
    # cuts so far: the region itself, or a temporary copy.
    deferred: list[tuple[object, ...]] = [() for _ in current]
    pass_regions: list[CandidateRegion | _TrialRegion] = list(current)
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
            # A region with exact proposal masks removes exactly the rows of a mask when it
            # applies that proposal (see RegionQuery), so its masks decide the trials without
            # building a region. A region is built only when it is needed below.
            exact_masks = bool(getattr(region, "exact_proposal_masks", False))
            # Each entry holds a cut, its region (None until built), its removed rows, its
            # labels, and the shortcut membership that decided it (None otherwise).
            proposals: list[
                tuple[object, CandidateRegion | None, BoolArray, BoolArray, BoolArray | None]
            ] = []
            if exact_masks:
                # Every returned mask removes the target row (see _region_removal_proposals),
                # and it is false outside the component, so it is the removal of its proposal.
                work.completed += len(payloads)
                candidate_matrix = removal_masks
            else:
                # A built-in box or hull refit reads only the labels of its rows. A repeated
                # label vector of the same region therefore gives the same trial, so the pass
                # reuses that result. The search then counts the same work and signals.
                reuses_trials = type(region) in (BoundingBoxRegion, ConvexHullRegion)
                for candidate_index, cut in enumerate(payloads):
                    work.completed += 1
                    labels = inside_component[:, component] & ~removal_masks[:, candidate_index]
                    key = labels.tobytes()
                    earlier = trials_of[component].get(key) if reuses_trials else None
                    shortcut: BoolArray | None
                    if earlier is None:
                        rejected_before = work.rank_deficient_trials
                        # The opt-in region shortcut answers first; it builds no region.
                        shortcut = _shortcut_leanness_membership(region, local, labels)
                        proposal: CandidateRegion | None = None
                        actual_inside: BoolArray | None = shortcut
                        if shortcut is None:
                            # The full update of one proposal is its trial, because a safe
                            # proposal can become the update (see the fallback below). A
                            # rank-deficient one is rejected.
                            proposal = _apply_region_trimming(
                                region, local, labels, (cut,), work=work, individual_trial=True
                            )
                            actual_inside = (
                                None if proposal is None else proposal.classify(local).is_inside
                            )
                        if reuses_trials:
                            trials_of[component][key] = (
                                proposal,
                                actual_inside,
                                work.rank_deficient_trials > rejected_before,
                                shortcut is not None,
                            )
                    else:
                        proposal, actual_inside, rank_deficient, from_shortcut = earlier
                        # A repeated rejected trial counts again, as in component trimming. A
                        # repeated unavailable trial has its reason recorded already.
                        work.rank_deficient_trials += int(rank_deficient)
                        shortcut = actual_inside if from_shortcut else None
                    if shortcut is not None:
                        # Every shortcut answer counts, also a repeated one.
                        work.leanness_shortcut_trials += 1
                    if actual_inside is None or actual_inside[remove_index]:
                        continue
                    removed = inside_component[:, component] & ~actual_inside
                    proposals.append((cut, proposal, removed, labels, shortcut))
                if not proposals:
                    continue
                candidate_matrix = np.column_stack([item[2] for item in proposals])
            perform_removal, trim_removal = _select_leanness_removal(
                candidate_matrix, inside_all_keep
            )
            if not np.any(trim_removal):
                continue
            if exact_masks and defer:
                # The masks give the membership; the cuts wait for one update after the pass.
                performed_indices = np.flatnonzero(perform_removal)
                work.diagnostics_generated += performed_indices.size
                if collect_diagnostics:
                    before = [
                        item() if isinstance(item, _TrialRegion) else item for item in pass_regions
                    ]
                    for index in performed_indices:
                        removed = removal_masks[:, index]
                        copy = _TrialRegion(
                            region,
                            local,
                            inside_component[:, component] & ~removed,
                            (*deferred[component], payloads[index]),
                            None,
                        )()
                        diagnostics.append(
                            _leanness_diagnostics(
                                component,
                                payloads[index],
                                copy,
                                inside_all & ~removed,
                                keep,
                                inside_component[:, component] & ~removed,
                                before,
                                measure_options,
                            )
                        )
                deferred[component] = (
                    *deferred[component],
                    *(payloads[index] for index in performed_indices),
                )
                inside_component[:, component] &= ~trim_removal
                inside_all &= ~trim_removal
                pass_regions[component] = _TrialRegion(
                    region,
                    local,
                    inside_component[:, component].copy(),
                    deferred[component],
                    None,
                )
                continue
            if exact_masks:
                # Labels are built only for the performed proposals.
                for index in np.flatnonzero(perform_removal):
                    cut = payloads[index]
                    labels = inside_component[:, component] & ~removal_masks[:, index]
                    # The diagnostics read the full update of each performed proposal.
                    proposals.append(
                        (
                            cut,
                            _apply_region_trimming(
                                region,
                                local,
                                labels,
                                (cut,),
                                work=work,
                                trial=fast_diagnostics and isinstance(region, PlanarRegion),
                            )
                            if collect_diagnostics
                            else None,
                            removal_masks[:, index],
                            labels,
                            None,
                        )
                    )
                performed = proposals
            else:
                performed = [
                    proposal
                    for proposal, flag in zip(proposals, perform_removal, strict=True)
                    if flag
                ]
                if collect_diagnostics:
                    # A shortcut answer built no region; the diagnostics read the full update
                    # of each performed proposal, as for an exact mask.
                    performed = [
                        (
                            cut,
                            _apply_region_trimming(region, local, labels, (cut,), work=work)
                            if built is None
                            else built,
                            removed,
                            labels,
                            shortcut,
                        )
                        for cut, built, removed, labels, shortcut in performed
                    ]
            labels = inside_component[:, component] & ~trim_removal
            updated = _apply_region_trimming(
                region, local, labels, tuple(item[0] for item in performed)
            )
            # One per-removal update ran, whatever its outcome (see Notes, "Update counts").
            work.per_removal_updates += 1
            actual_inside = None if updated is None else updated.classify(local).is_inside
            if (
                updated is None
                or actual_inside is None
                or np.any(inside_all_keep & ~actual_inside)
                or actual_inside[remove_index]
            ):
                # Individually safe proposal descriptions need not be safe when combined.
                # A repeatable safe trial still makes progress without losing kept evidence.
                performed = performed[:1]
                first_cut, updated, _, first_labels, first_shortcut = performed[0]
                if updated is None:
                    # An exact mask or a shortcut answer builds the first safe proposal only
                    # now.
                    updated = _apply_region_trimming(
                        region, local, first_labels, (first_cut,), work=work
                    )
                if updated is None:
                    # The update is unavailable; work records why, and the component stays.
                    continue
                actual_inside = updated.classify(local).is_inside
                if first_shortcut is not None and not np.array_equal(
                    inside_component[:, component] & actual_inside,
                    inside_component[:, component] & first_shortcut,
                ):
                    raise ValueError(
                        "trial_membership or shortcut_trial_membership must match the applied "
                        "region membership on current members"
                    )
            component_inside = inside_component[:, component]
            work.diagnostics_generated += len(performed)
            if collect_diagnostics:
                for performed_cut, performed_region, performed_removed, _, _ in performed:
                    if performed_region is None:
                        continue
                    diagnostics.append(
                        _leanness_diagnostics(
                            component,
                            performed_cut,
                            performed_region,
                            inside_all & ~performed_removed,
                            keep,
                            component_inside & ~performed_removed,
                            current,
                            measure_options,
                        )
                    )
            current[component] = updated
            # The earlier trials of this component belong to its earlier region.
            trials_of[component] = {}
            inside_component[:, component] &= actual_inside
            # The joint membership changes only in this component.
            inside_all &= actual_inside
            pass_regions[component] = updated
    return current, diagnostics, deferred, inside_component


def _leanness_diagnostics(
    component: int,
    cut: object,
    proposal: CandidateRegion | None,
    inside: BoolArray,
    keep: BoolArray,
    component_inside: BoolArray,
    regions: Sequence[CandidateRegion | None],
    measure_options: MeasureOptions,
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
    proposal : CandidateRegion or None
        Region of the component after the cut, or None for an unavailable temporary copy.
    inside : BoolArray, shape (n_samples,)
        Joint membership after the cut.
    keep : BoolArray, shape (n_samples,)
        Kept rows.
    component_inside : BoolArray, shape (n_samples,)
        Membership in the cut component after the cut.
    regions : Sequence[CandidateRegion or None]
        Component regions before the cut. None marks an unavailable temporary copy.
    measure_options : MeasureOptions
        Measure policy of the cut measures; component ``i`` uses the seed ``seed + i``.

    Returns
    -------
    CutDiagnostics
        Counts and measured values of the cut. The measures are NaN when a region is
        unavailable or has no measure, as in the retained trimming diagnostics.
    """
    excluded_inside = int(np.count_nonzero(inside & ~keep))
    measures = (float("nan"), float("nan"))
    if proposal is not None and all(item is not None for item in regions):
        try:
            measures = _product_measures(
                component, proposal, cast(Sequence[CandidateRegion], regions), measure_options
            )
        except GeometryUnavailableError:
            # A region without a measure keeps the NaN measures.
            measures = (float("nan"), float("nan"))
    return CutDiagnostics(
        component,
        cut,
        int(np.count_nonzero(component_inside & keep)),
        excluded_inside,
        int(np.count_nonzero(~inside & ~keep)),
        int(np.count_nonzero(inside)) - excluded_inside,
        measures,
    )
