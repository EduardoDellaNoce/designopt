# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Component trimming and leanness: cut component regions to exclude sampled rows.

Component solution space optimization (SSO) represents a solution space as a Cartesian product of
component regions (see :mod:`designoptpy.sso`). Each component region constrains a disjoint group
of design variables, its component coordinates. A row is inside the product when every component
region contains its component coordinates.

Trimming
--------
Trimming removes rejected rows from the product while it keeps the viable rows, the rows that the
caller marks to keep, inside. A pass processes one removal order of rejected rows. At each rejected
row that is still inside the product, each component region proposes cuts that remove the row
(``propose_trimming``). Each proposal has a removal mask: True for each row that the cut would
remove from the component. The pass ranks the proposals of each component (``cut_cost``), then ranks
the best proposals of the components against each other (``component_choice``), and applies the
winner. This greedy selection does not search every combination of cuts.

The rankings are lexicographic: they compare criteria in order, and the first unequal criterion
decides. Larger ranks are preferred. An exact tie keeps the first proposal in the proposal order of
the region and the first component in layout order. Equal ranks mean equal observed sample
consequences, so this first-tie rule needs no geometry, and the proposal order is deterministic, so
the choice is repeatable.

The excluded rows are the rows listed in any removal order. Every pass counts exclusions against
this one set, so passes with different orders are comparable. A pass chooser ranks the complete
passes and selects the returned one.

An anchor is a viable row, initially inside the product, that a pass tries to keep. Anchors
diversify the passes. A cut violates the anchor when it removes the anchor from the membership of
its component. A pass prefers anchor-keeping cuts and uses a violating cut only when no component
offers an anchor-keeping one. This is anchor relaxation. The primary job of a pass is to exclude the
rejected rows; without the relaxation, a strict pass could keep a known rejected row inside and
still win the pass selection. The coverage of the anchor is then left to other passes.
:class:`~designoptpy.sso.TrimmingPasses` selects the anchors to try.

Exact masks and trial regions
-----------------------------
A region with exact proposal masks (``exact_proposal_masks``) removes exactly the rows of a
proposal's mask from its current members. Planar regions and corner regions without anchor
detachment have exact masks. The proposals of such a region do not read its earlier cuts, so the
search ranks them on their masks without building a region. The accepted cuts of the selected pass
are applied in one update per region. One trim therefore advances the redundancy count of a region
once, and a discarded pass solves no redundancy program.

Other regions can refit their geometry, so the search ranks each proposal on a trial copy,
``apply_trimming(..., trial=True)``. A trial copy has the membership of the full update at a lower
cost: a planar copy skips the detailed redundancy check, and a box copy skips its evidence record. A
region can also state the trial membership without a copy (``trial_membership``), or with a shortcut
that skips part of the trial (``shortcut_trial_membership``, for example a hull region with
``fast_trial_membership=True``). A shortcut does not run the full update, so a fit that it skips
records no failure. The results count the shortcut trials.

Region measures are computed only when a ranking or a reader asks for them (lazy evaluation). The
default rankings read only counts, so they build no region for a measure.

Unavailable and rank-deficient geometry
---------------------------------------
Geometry is unavailable when floating-point arithmetic cannot represent it. An unavailable proposal
or trial keeps the affected component unchanged and is recorded as
:class:`~designoptpy.sso.geometry_policy.GeometryEvidence`. A trial whose measure alone is
unavailable leaves the ranking of a strategy that reads measures, and is recorded the same way.
Other proposals still compete, but the search can no longer certify completion. This differs from a
complete search that finds no useful cut.

A hull trial is rank-deficient when its inside evidence cannot span a full-dimensional hull: it has
at most ``d`` rows, or a numerical affine rank below ``d``, in ``d`` coordinates
(:class:`~designoptpy.sso.regions.base.RankDeficientEvidenceError`). The trial region would be
lower-dimensional, with zero measure. That set is well defined, but a hull region cannot represent
it, so it can never be the best proposal. The search therefore rejects the trial, counts it, and
records no unavailable geometry. A search with rejected trials can still be complete. Only trials
that rank or test one proposal are rejected this way; the evidence refresh and the update of a
selected cut keep the unavailable path.

Viable-volume estimate
----------------------
The criterion ``"VolumeInsideViable"`` ranks the viable volume that the product keeps, estimated
from the samples. The estimate is the volume of the bounding box of the retained viable rows, times
the fraction of all rows inside that box that are retained viable rows. For uniform samples, the
fraction estimates the viable fraction of the box. The estimate ranks viable evidence, not the
region measure: it penalizes a region that keeps few viable rows, and a large region with a single
viable row has a zero estimate.

Leanness
--------
Leanness removes geometry that no kept row supports, while it keeps every protected row: a kept row
inside the product. A leanness pass offers each rejected row that is still inside the product to
every component. A cut is safe when it removes at least one unprotected row and no protected row.
The pass applies all safe cuts of a component together and checks the combined region. Individually
safe cuts need not stay safe together, because a combined or refitted region can differ from each
single cut. When the combined region is unavailable, loses a protected row, or keeps the rejected
row, the pass applies the first safe cut alone. The accepted region can then remove fewer rows than
the union of the safe masks. Without a safe cut, the component stays unchanged for that row. The
guarantee covers evaluated protected rows only; it does not certify unsampled designs.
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
    """Result of a component trimming search: regions, measures, selected cuts, and counts.

    Tuples follow the component (layout) order. A pass chooser receives one such record per pass.
    For a region with exact proposal masks, the ``regions`` and ``component_measure`` of that record
    describe a temporary copy with the cuts of the pass, and its ``diagnostics`` can hold measuring
    functions until they are read. The record that :func:`trim_components` returns holds the applied
    regions and measured values.

    Attributes
    ----------
    regions : tuple[CandidateRegion, ...]
        Component regions.
    component_measure : FloatArray, shape (n_components,)
        Measure of each region. NaN when the trimmer did not measure
        (``ComponentTrimmingControls.measure_regions=False``).
    cuts : tuple[object | None, ...]
        Last selected cut of each component; None for a component without a cut in the selected
        pass.
    diagnostics : tuple[CutDiagnostics, ...], default=()
        Selected cuts of the selected pass, in execution order. Empty without
        ``ComponentTrimmingControls.retain_diagnostics``.
    passes_completed : int or None, default=None
        Number of evaluated passes; None when unavailable.
    search_complete : bool or None, default=None
        True when every requested pass ran and no proposal or trial geometry was unavailable.
        Rejected rank-deficient trials do not make the search incomplete. None when the trimmer does
        not report it.
    residual_exclusions : int or None, default=None
        Number of excluded rows still inside the product.
    final_viable_inside, final_nonexcluded_inside : int or None, default=None
        Numbers of viable rows and of rows that are not excluded inside the product. The default
        pass chooser requires them and ``residual_exclusions``.
    candidates_proposed, candidates_completed : int, default=0
        Proposals produced and proposals considered. Their difference is proposed work that did not
        run.
    diagnostics_generated : int, default=0
        Selected cuts over all evaluated passes, also when the history is not retained.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...], default=()
        One record per reason of unavailable proposal or trial geometry, each with ``change=None``
        and ``complete=False``.
    viable_volume : float or None, default=None
        Viable-volume estimate of the product in full-design units (see the module docstring); the
        ``"VolumeInsideViable"`` value of the pass chooser. None when the trimmer did not compute
        it.
    timings : TrimmingTimings or None, default=None
        Seconds of the propose, rank, and apply steps over all passes. None when the trimmer did not
        measure them.
    shortcut_trials : int, default=0
        Ranked trials whose membership came from ``shortcut_trial_membership``. A repeated trial
        counts again. Zero when no region offers a shortcut, as with the default
        ``fast_trial_membership=False`` of :class:`~designoptpy.sso.regions.ConvexHullRegion`. A
        complete search with a positive count relied on the shortcuts.
    rank_deficient_trials : int, default=0
        Rejected rank-deficient trials (see the module docstring). A repeated trial counts again.
    residual_exclusion_indices : IntArray or None, default=None
        Zero-based rows that ``residual_exclusions`` counts, ascending, as ``int64``. None when the
        trimmer did not report them; component SSO fills them for a custom trimmer from the returned
        regions.
    stopped_at_pass_cap : bool or None, default=None
        True when ``ComponentTrimmingControls.maximum_passes`` refused a requested pass. False when
        the cap refused no pass, also when the search used exactly the allowed passes or stopped for
        unavailable geometry. None when the trimmer does not report it. ``search_complete=False``
        alone does not tell a pass-cap stop from unavailable geometry, so component SSO reads this
        field for ``SsoOperationSummary.trimming_search_incomplete``.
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
        """True when no excluded row remains inside the product; None without the count."""
        return None if self.residual_exclusions is None else self.residual_exclusions == 0


@dataclass(frozen=True, slots=True, eq=False)
class CutDiagnostics(ImmutableArrayRecord):
    """Observed consequences of one proposed or applied cut.

    Counts refer to the input rows of :func:`trim_components`. In component SSO, these include
    the shape and padding rows. Product counts use the proposed product, and component
    counts use only the cut component. The measures can be lazy (see the module docstring): the
    record then holds a function that builds and measures the region on first read.
    :func:`trim_components` reads the history of the selected pass before it returns, so a returned
    history holds values. For a selected cut with an exact mask, the measures come from a temporary
    copy with the accepted cuts of the pass; NaN marks a measure whose temporary copy is
    unavailable.

    Attributes
    ----------
    component_index : int
        Zero-based index of the cut component.
    cut : object
        Cut description of the region.
    viable_inside : int
        Viable rows inside the proposed product.
    excluded_inside : int
        Excluded rows inside the proposed product.
    excluded_removed : int
        Excluded rows outside the proposed product, including rows that earlier cuts removed.
    nonexcluded_inside : int
        Rows that are not excluded inside the proposed product.
    measures : tuple[float, float] or Callable[[], tuple[float, float]]
        ``(component_measure, total_measure)``, or a function without arguments that returns them.
        The first read calls the function once and keeps its values. The function can raise
        ``TrimmingGeometryUnavailableError``.
    component_viable_inside : int, default=0
        Viable rows inside the cut component.
    component_excluded_removed : int, default=0
        Excluded rows that this cut removes from the component. A row already outside the component
        gives no credit.
    component_nonexcluded_inside : int, default=0
        Rows that are not excluded inside the cut component.
    viable_volume_source : float, Callable[[], float], or None, default=None
        Viable-volume estimate of the proposed product, or a function without arguments that returns
        it on first read. None marks an unavailable estimate.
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
        """Build a record from the seven counts of :func:`_cut_counts`, without a snapshot.

        Component trimming builds one record per offered proposal. For an immutable cut, such as the
        planar and corner cuts of the library, the snapshot of
        :class:`~designoptpy.core.arrays.ImmutableArrayRecord` would return every field unchanged,
        so this path stores the fields directly and skips its costly type checks. Any other cut goes
        through the constructor, which keeps a read-only copy.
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
        """Measure of the cut component after the cut.

        The first read can build geometry and raise ``TrimmingGeometryUnavailableError``.
        """
        return self._measured()[0]

    @property
    def total_measure(self) -> float:
        """Product of the component measures after the cut.

        The product is not checked: it can overflow to ``+inf``, or become NaN when an overflowed
        partial product meets a zero measure.
        """
        return self._measured()[1]

    @property
    def viable_volume(self) -> float | None:
        """Viable-volume estimate of the proposed product, or None when unavailable.

        This is the ``"VolumeInsideViable"`` value. The first read runs an estimating function once
        and keeps its value.
        """
        if callable(self.viable_volume_source):
            object.__setattr__(self, "viable_volume_source", float(self.viable_volume_source()))
        return cast(float | None, self.viable_volume_source)

    def _measured(self) -> tuple[float, float]:
        """Return the two measures; the first call replaces a measuring function by its values."""
        if callable(self.measures):
            object.__setattr__(self, "measures", tuple(self.measures()))
        return cast(tuple[float, float], self.measures)


class CutCostStrategy(Protocol):
    """Ranking of the cuts proposed within one component; larger ranks are preferred."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Return the lexicographic rank of one proposed cut.

        Parameters
        ----------
        diagnostic : CutDiagnostics
            Consequences of one cut proposed within one component.

        Returns
        -------
        tuple[float, ...]
            Nonempty tuple of finite values. Component trimming raises ``ValueError`` otherwise.
        """
        ...


class ComponentChoiceStrategy(Protocol):
    """Ranking of the best proposals of different components; larger ranks are preferred."""

    def __call__(self, diagnostic: CutDiagnostics) -> tuple[float, ...]:
        """Return the lexicographic rank of the best proposal of one component.

        Parameters
        ----------
        diagnostic : CutDiagnostics
            Consequences of the best cut proposed for one component.

        Returns
        -------
        tuple[float, ...]
            Nonempty tuple of finite values. Component trimming raises ``ValueError`` otherwise.
        """
        ...


class OptimalComponentChoiceStrategy(Protocol):
    """Pass chooser: decide whether a complete pass replaces the best pass so far."""

    def __call__(
        self,
        incumbent: ComponentTrimResult | None,
        candidate: ComponentTrimResult,
    ) -> bool:
        """Return whether ``candidate`` replaces ``incumbent``.

        Parameters
        ----------
        incumbent : ComponentTrimResult or None
            Best pass so far, or None before the first selection.
        candidate : ComponentTrimResult
            Pass just completed.

        Returns
        -------
        bool
            True to replace ``incumbent``. Component trimming raises ``TypeError`` for a result that
            is not a Python or NumPy Boolean.
        """
        ...


@dataclass(frozen=True, slots=True)
class ComponentTrimmingControls:
    """Work and retention caps that component SSO passes to every component trimmer.

    Component SSO calls each trimmer, built-in or custom, with the keyword ``controls``, so a
    wrapped trimmer keeps the same caps. A custom trimmer must honor every field. With a pass cap,
    it must also report ``passes_completed`` and ``search_complete``. :func:`trim_components`
    accepts these caps only through ``controls``.

    Attributes
    ----------
    maximum_passes : int or None, default=None
        Cap on the evaluated passes, at least 1. A capped search keeps its best pass and reports
        ``search_complete=False``. None sets no cap and does not change the pass chooser.
    retain_diagnostics : bool, default=True
        Retain the cut history of the selected pass. Memory grows with the number of selected cuts.
        The final counts and work counters are available without it.
    measure_regions : bool, default=True
        Measure the returned regions. False returns NaN in ``component_measure``. Component SSO sets
        False for the built-in trimmer when leanness always follows and no trimming history is
        retained, because leanness measures its own regions. A custom trimmer always receives True.
    measure_options : MeasureOptions, default=MeasureOptions()
        Monte Carlo policy of the region measures, from ``ComponentSsoOptions.measure_options``.
        Component ``i`` (zero-based, in layout order) uses the seed ``measure_options.seed + i``, so
        the components draw independent samples. A custom trimmer applies the same rule to measure
        like the run.

    Raises
    ------
    ValueError
        If ``maximum_passes`` is not a positive integer or None.
    TypeError
        If ``retain_diagnostics`` or ``measure_regions`` is not a bool, or ``measure_options`` is
        not a ``MeasureOptions``.
    """

    maximum_passes: int | None = None
    retain_diagnostics: bool = True
    measure_regions: bool = True
    measure_options: MeasureOptions = field(default_factory=MeasureOptions)

    def __post_init__(self) -> None:
        """Check the field types and domains; the class docstring states the errors."""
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
    """Return the viable-volume estimate of the retained viable rows (see the module docstring).

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, n_variables)
        Full-design rows.
    retained_viable : BoolArray, shape (n_samples,)
        True for the viable rows that the candidate keeps inside its product.

    Returns
    -------
    float
        Nonnegative estimate in full-design units. It is zero without a retained viable row, and for
        one row, whose box has zero width.

    Notes
    -----
    The box bounds are inclusive, so every retained viable row lies in the box and the fraction lies
    in ``(0, 1]``. The volume is a plain product of side lengths.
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
    """Return the lexicographic rank of a cut for named or custom criteria; larger is preferred.

    :func:`preserve_viable_cut_cost` lists the names. Each name describes a cost to minimize, and
    its rank is a count or estimate that orders cuts as that cost does. A custom criterion returns a
    cost, which the function negates. Names ignore case, underscores, and hyphens. Only the
    requested criteria are read, so an unread lazy value costs nothing.

    Raises
    ------
    ValueError
        If the criteria are empty, a name is unknown, a custom cost is not one finite value, or
        ``"VolumeInsideViable"`` is requested without the estimate.
    """

    def viable_volume() -> float:
        """Return the viable-volume estimate; raise ``ValueError`` when it is unavailable."""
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
    """Default ``cut_cost`` of :func:`trim_components`: rank cuts, viable rows first.

    Parameters
    ----------
    diagnostic : CutDiagnostics
        Consequences of one proposed cut.
    selection_criteria : Sequence[SelectionCriterion] or None, default=None
        Nonempty ordered criteria: names or functions. Names ignore case, underscores, and hyphens.
        Each name describes a cost to minimize and ranks by the count that orders cuts as that cost
        does:

        - ``"NumberInsideViable"``: ``viable_inside``.
        - ``"NumberViable"``: ``component_viable_inside``.
        - ``"NumberInsideExclude"``: ``excluded_removed``, which orders cuts as the cost "excluded
          rows still inside" does.
        - ``"NumberExclude"``: ``component_excluded_removed``.
        - ``"NumberInsideNotExclude"``: ``component_nonexcluded_inside``.
        - ``"VolumeInsideViable"``: :attr:`CutDiagnostics.viable_volume`.

        A function receives the diagnostic and returns one finite cost; smaller is better, so the
        rank is its negative. None selects ``viable_inside``, ``excluded_removed``,
        ``component_excluded_removed``, ``component_viable_inside``, and
        ``component_nonexcluded_inside``, in this order.

    Returns
    -------
    tuple[float, ...]
        Lexicographic rank; larger is preferred.

    Raises
    ------
    ValueError
        If the criteria are empty, a name is unknown, a custom cost is not one finite value, or
        ``"VolumeInsideViable"`` is requested without the estimate.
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
    """Return the first of ``rows`` whose ``values`` row is the lexicographic maximum.

    ``values`` has one row per candidate, with larger values preferred, and ``rows`` is nonempty and
    ascending. The result is the first-tie rule of a loop that replaces its best entry only when a
    later entry ranks strictly higher.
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
    """Default ``component_choice`` of :func:`trim_components`: rank component offers.

    The default order and the ``selection_criteria`` are those of :func:`preserve_viable_cut_cost`:
    viable rows in the product, excluded rows outside the product, then the component counts.

    Parameters
    ----------
    diagnostic : CutDiagnostics
        Consequences of the best cut of one component.
    selection_criteria : Sequence[SelectionCriterion] or None, default=None
        Ordered criteria, as in :func:`preserve_viable_cut_cost`. None selects the default order.

    Returns
    -------
    tuple[float, ...]
        Lexicographic rank; larger is preferred.

    Raises
    ------
    ValueError
        As in :func:`preserve_viable_cut_cost`.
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
    """Default pass chooser of :func:`trim_components`: compare two complete passes.

    The function returns whether ``candidate`` replaces ``incumbent``. It ranks the final product
    counts of each pass lexicographically; the length of the cut history adds no weight. An exact
    tie keeps the incumbent. Every pass takes part, also a pass whose product contains no sampled
    row: between two passes without a viable row, the pass with fewer excluded rows inside wins. The
    optimizers report a returned region without evidence with their retained-evidence check
    (``no-valid-sample``), so the outcome stays truthful.

    Parameters
    ----------
    incumbent : ComponentTrimResult or None
        Best pass so far. None accepts the candidate.
    candidate : ComponentTrimResult
        Pass to compare.
    selection_criteria : Sequence[SelectionCriterion]
        Ordered criteria, by default ``("NumberInsideViable", "NumberInsideExclude",
        "NumberInsideNotExclude")``. Names ignore case, underscores, and hyphens:

        - ``"NumberInsideViable"``: viable rows inside the product; more is better.
        - ``"NumberInsideExclude"``: excluded rows inside the product; fewer is better.
        - ``"NumberInsideNotExclude"``: rows that are not excluded inside the product; more is
          better.
        - ``"VolumeInsideViable"``: ``ComponentTrimResult.viable_volume``; larger is better.

        A function receives one ``ComponentTrimResult`` and returns one finite cost; smaller is
        better.

    Returns
    -------
    bool
        True when ``candidate`` is preferred.

    Raises
    ------
    ValueError
        If the criteria are empty or unknown, a custom cost is not one finite value, a compared
        result lacks ``final_viable_inside``, ``residual_exclusions``, or
        ``final_nonexcluded_inside``, or ``"VolumeInsideViable"`` is requested for a result without
        ``viable_volume``.
    """

    def ranking(result: ComponentTrimResult) -> tuple[float, ...]:
        """Return the ranks of one pass; costs and the excluded count are negated."""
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

    False for None, :func:`choose_component_trim_result`, and a :func:`functools.partial` of it
    without custom criteria. These read only counts and the viable-volume estimate, so the search
    builds no temporary region for them.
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
    """Call a ranking strategy and check its rank.

    Raises
    ------
    ValueError
        If the rank is empty or contains a value that is not finite.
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
    """Return the proposals of a region that remove one row, with removal masks over all rows.

    The region proposes on all its current inside rows, protected or not, because these rows can
    define the cut directions. The function expands the local masks to all rows and keeps only the
    proposals that remove ``remove_index``.

    Parameters
    ----------
    region : CandidateRegion
        Component region.
    points : FloatArray, shape (n_samples, n_local)
        Component coordinates of all rows.
    inside_component, keep : BoolArray, shape (n_samples,)
        Current component membership and protected rows.
    remove_index : int
        Zero-based row that each proposal must remove.

    Returns
    -------
    removal : BoolArray, shape (n_samples, n_proposals)
        Removal masks.
    payloads : tuple[object, ...]
        Cut descriptions. Both are empty when the row is outside the component or no protected row
        is inside.

    Raises
    ------
    ValueError
        If the region returns a non-Boolean or misaligned removal matrix.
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
    """Apply cuts to a region; return None, and record why, when the geometry is unavailable.

    Parameters
    ----------
    region : CandidateRegion
        Component region.
    points : FloatArray, shape (n_samples, n_local)
        Component coordinates of the rows.
    labels : BoolArray, shape (n_samples,)
        Wanted membership of each row.
    information : Sequence[object]
        Cut descriptions from the proposals of the region.
    work : _TrimWork or None, default=None
        Owner of the unavailable reasons and the rejected-trial count. None records nothing: the
        evidence refresh and the combined leanness update have their own safe fallback.
    trial : bool, default=False
        Build a trial copy that only ranks a proposal (see ``apply_trimming``).
    individual_trial : bool, default=False
        The call fits one proposal alone, to rank or test it. With ``work``, a
        ``RankDeficientEvidenceError`` then adds one to ``work.rank_deficient_trials`` and records
        no unavailable reason (see the module docstring). Every other failure, and the same error
        outside an individual trial, records its status, because the search could not decide the
        proposal.

    Returns
    -------
    CandidateRegion or None
        Applied region, or None when its geometry cannot be represented.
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
    """Update the evidence of each region before ranking, keeping the membership of every row.

    A refreshed region replaces the given region only when its update is available and every row
    keeps its initial membership; otherwise the given region stays. Later proposals and rankings use
    the refreshed regions.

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
    """Builder of a temporary trial copy of a region with some cuts, built on the first call.

    The first call applies ``cuts`` with ``trial=True`` as an individual trial (see
    :func:`_apply_region_trimming`). It returns the copy, or None when the copy is unavailable or
    rank-deficient; later calls reuse the result. A ``work`` record receives the reason or the
    count. A copy that only supplies a retained diagnostic has no ``work``, so history retention
    cannot change a search status or a count.
    """

    region: CandidateRegion
    local: FloatArray
    labels: BoolArray
    cuts: tuple[object, ...]
    work: _TrimWork | None
    built: bool = False
    result: CandidateRegion | None = None

    def __call__(self) -> CandidateRegion | None:
        """Return the trial copy, building it on the first call."""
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
    """Work counters, unavailable reasons, and step times of one trimming or leanness call.

    They are kept apart from the optional cut history. ``shortcut_trials`` and
    ``rank_deficient_trials`` have the meanings of :class:`ComponentTrimResult`. The leanness counts
    are: ``leanness_shortcut_trials``, the leanness trials that a shortcut decided;
    ``combined_updates``, the combined updates that ran, including one that failed its check;
    ``per_removal_updates``, the updates of the safe cuts of one rejected row and component,
    whatever their outcome; and ``combined_update_fallbacks``, the passes that repeated their
    exclusions after a failed combined update.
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
        """Return the accumulated propose, rank, and apply seconds."""
        return TrimmingTimings(self.propose_seconds, self.rank_seconds, self.apply_seconds)


@dataclass(slots=True)
class _PassReplay:
    """States of an unanchored pass, from which a later anchored pass resumes.

    ``exit_step[row, component]`` is the first step that removes the row from the component, or the
    number of steps when the row stays. ``states[step]`` is the pass state before that step. An
    anchored pass reuses the prefix that keeps its anchor.
    """

    exit_step: IntArray
    states: list[_PassState] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _PassState:
    """Immutable state of one trimming pass between its steps.

    Attributes
    ----------
    regions : tuple[CandidateRegion, ...]
        Applied regions. A region with exact proposal masks stays unchanged during a pass.
    measured : tuple[CandidateRegion | _TrialRegion, ...]
        Regions that give the measures of the pass: the applied region, or a temporary copy with the
        accepted cuts of a region with exact proposal masks.
    accepted : tuple[tuple[object, ...], ...]
        Accepted cuts of each region with exact proposal masks, waiting for the update of the
        selected pass.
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
    """What the search keeps from one completed trimming pass.

    Attributes
    ----------
    result : ComponentTrimResult
        Pass result for the pass chooser. Its regions can be temporary copies and its measures NaN
        (see :func:`_component_trim_pass`).
    inside : BoolArray, shape (n_samples,)
        Product membership after the pass.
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
    """Memoization of proposals and trial memberships of one trimming search.

    An entry is reused only for the same region object and identical inputs. ``entries`` maps
    (region identity, component, target row, membership, protected rows) to the removal masks and
    cuts of exact-mask proposals; other proposals are never stored. ``memberships`` maps (region
    identity, component, trial labels) to the result of :func:`_trial_membership`, None included.
    ``regions`` keeps the region objects alive, so their identities cannot be reused during the
    search. Every Boolean row set in a key or a value is stored with one bit per row
    (:func:`numpy.packbits`). The row count is fixed for one search, so the bytes identify the set
    exactly.

    Notes
    -----
    A stored None makes the caller build the trial again. A repeated rank-deficient trial is
    therefore rejected and counted again, as a repeated shortcut trial is counted again. The repeat
    is cheap: the rank test fails before any hull fit.

    Proposals are stored only where they can repeat. Passes in different removal orders rarely meet
    the same state, because each order removes other rows first, so ``store_proposals`` is False for
    single passes. With anchors, only unanchored passes store proposals. An anchored pass starts
    from a state of an unanchored pass, and its later states keep the anchor, so they rarely meet
    another pass. The entries are then bounded by orders times steps times components, whatever the
    number of anchors. A stored entry replaces only the identical computation, so these rules change
    no result.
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
    """Return the trial membership that a region states, and whether a shortcut gave it.

    The function asks ``shortcut_trial_membership`` first, and ``trial_membership`` only when the
    shortcut gives no answer. Both read only the rows and the labels, not the cuts, and the rows are
    fixed for one search. Their results are therefore functions of the region object and the labels,
    so the cache reuses the result of a repeated trial. Anchored passes repeat many trials of
    earlier passes.

    Parameters
    ----------
    region : CandidateRegion
        Component region. Its optional ``trial_membership(samples, is_inside)`` gives the exact
        membership of the trial ``apply_trimming(samples, is_inside, ...)``. Its optional
        ``shortcut_trial_membership(samples, is_inside)`` gives a membership from a shortcut that
        skips part of that trial. Either can return None.
    component : int
        Zero-based component index of ``region``.
    local : FloatArray, shape (n_samples, n_local)
        Component coordinates of the search rows.
    labels : BoolArray, shape (n_samples,)
        Trial labels: the current members without the rows of one proposal.
    cache : _ProposalCache or None
        Search cache, or None to ask the region every time.
    trial : _TrialRegion
        Builder of the trial copy of the proposal.

    Returns
    -------
    tuple[BoolArray or None, bool]
        The membership as a read-only copy that this function owns, so a region buffer cannot change
        it later; or None when the region states none, and the caller then builds the trial. The
        flag is True when the shortcut gave the membership, so the search can count shortcut trials.

    Raises
    ------
    ValueError
        If a method returns a mask that is not Boolean or has another length.

    Notes
    -----
    A built-in :class:`~designoptpy.sso.regions.ConvexHullRegion` (exact class) computes its exact
    trial membership from the full trial region and then discards that region. This function builds
    the region through ``trial`` instead and reads the labels with ``contains``. The builder keeps
    the region, so the update of a selected proposal can reuse it instead of a second fit. The
    builder records an unavailable or rank-deficient trial once.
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
        Measure policy; component ``i`` uses the seed ``seed + i``.

    Returns
    -------
    tuple[float, float]
        Finite nonnegative component measure and the product measure. The product is not checked: it
        can overflow to ``+inf``, or become NaN when an overflowed partial product meets a zero
        measure.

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
    """Count the rows that each of several cuts of one component keeps and removes.

    Parameters
    ----------
    component_inside : BoolArray, shape (n_samples, n_cuts)
        Component membership after each cut.
    combined_inside : BoolArray, shape (n_samples,)
        Product membership before the cuts.
    viable : BoolArray, shape (n_samples,)
        Protected rows.
    exclude : BoolArray, shape (n_samples,)
        Excluded rows.
    component_inside_before : BoolArray, shape (n_samples,)
        Component membership before the cuts.

    Returns
    -------
    IntArray, shape (n_cuts, 7)
        The counts of :class:`CutDiagnostics` in its field order: ``viable_inside``,
        ``excluded_inside``, ``excluded_removed``, ``nonexcluded_inside``,
        ``component_viable_inside``, ``component_excluded_removed``, and
        ``component_nonexcluded_inside``. A row is inside the proposed product when it is inside the
        product before the cut and inside the component after it.

    Notes
    -----
    Each count is the number of members of one column inside one fixed row set, so one column
    reduction of the membership matrix gives it for every cut. An outside count is the set total
    minus the inside count. One call for all cuts of a component replaces about ten passes over all
    rows per cut.
    """
    inside_before_excluded = component_inside_before & exclude

    def counted(rows: BoolArray) -> IntArray:
        """Return the number of members of each column of ``component_inside`` inside ``rows``."""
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
    """Return the :class:`CutDiagnostics` of one cut from its seven counts.

    ``joint_viable`` holds the protected rows inside the product before the cut, and the caller does
    not change it. The viable-volume estimate of the proposed product, from ``points`` and
    ``component_inside``, is computed on first read, because the default rankings never read it.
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
    """Return a function that builds the regions of a proposal and returns its measures.

    Parameters
    ----------
    proposed : CandidateRegion or _TrialRegion
        Region of the proposal, or the builder of its trial copy.
    component : int
        Zero-based index of the proposal component.
    regions : Sequence[CandidateRegion | _TrialRegion]
        Component regions before the proposal, or builders of their temporary copies. The function
        reads them later, so the caller must not change the sequence.
    measure_options : MeasureOptions
        Measure policy; component ``i`` uses the seed ``seed + i``.
    nan_when_unavailable : bool, default=False
        Return ``(nan, nan)`` instead of raising when a trial geometry or a measure is unavailable.
        A retained history uses this: its temporary copy cannot change the search, so its record
        states the measures as unavailable.

    Returns
    -------
    Callable[[], tuple[float, float]]
        Function that returns the component and product measures. Without ``nan_when_unavailable``,
        it raises ``TrimmingGeometryUnavailableError`` for an unavailable trial geometry and
        ``GeometryUnavailableError`` for a region without a measure.
    """

    def measures() -> tuple[float, float]:
        """Build the regions on the first use and return the component and product measures."""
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
    """Rank a proposal, or return None when a measure that the ranking reads is unavailable.

    The proposal then leaves the search like an unavailable trial. A trial that failed to build is
    already recorded or counted by its build (see :func:`_apply_region_trimming`). A trial region
    whose measure alone is unavailable, such as a hull whose volume underflows, is recorded here, so
    the search reports that it did not rank every proposal.

    Raises
    ------
    ValueError
        If the rank is empty or not finite.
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
        Component coordinates of the search rows.
    members : BoolArray, shape (n_samples,)
        Component membership before the proposal.
    labels : BoolArray, shape (n_samples,)
        Current members without the rows of the proposal mask.
    remove_index : int
        Rejected row that the proposal must remove.
    trial : _TrialRegion
        Builder of the trial copy. A region without a stated trial membership builds it here.
    work : _TrimWork
        Owner of the shortcut-trial count and of the unavailable reasons.
    proposal_cache : _ProposalCache or None
        Cache of stated trial memberships.
    exact_masks : bool, default=False
        The region has exact proposal masks, so ``labels`` is the membership.

    Returns
    -------
    tuple[BoolArray, BoolArray or None] or None
        The component membership after the proposal, and the same array again when the region stated
        it (the full update of a selected proposal must confirm it), else None. The function returns
        None when the trial is unavailable or rejected, or when the proposal keeps the rejected row.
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
    """Run one trimming pass over one removal order while protecting the viable rows.

    Parameters
    ----------
    points : FloatArray, shape (n_samples, n_variables)
        Full-design rows.
    viable : BoolArray, shape (n_samples,)
        Rows whose product membership is protected.
    exclude : BoolArray, shape (n_samples,)
        Excluded rows of the whole call, so that passes with different orders are comparable.
    column : numpy.ndarray
        Zero-based rejected rows, in removal order.
    regions : Sequence[CandidateRegion]
        Current component regions in layout order.
    anchor : int or None
        Anchor of this pass, or None. Anchor relaxation applies (see the module docstring).
    initial_component_inside : BoolArray, shape (n_samples, n_components)
        Membership of each row in each component before the search.
    cut_cost, component_choice : callable
        Rankings within a component and across the components.
    work : _TrimWork
        Shared work counters and unavailable reasons.
    local_points : Sequence[FloatArray]
        Component coordinates of each component, extracted once for the search.
    replay : _PassReplay or None, default=None
        Unanchored states of this order. An anchored pass resumes at the first step that removes its
        anchor. None runs every step.
    record_replay : bool, default=False
        Record this unanchored pass in ``replay`` for later anchored passes.
    proposal_cache : _ProposalCache or None, default=None
        Cache of exact-mask proposals and trial memberships.
    measure_regions : bool, default=False
        Give the result the regions and measures of the pass, with temporary copies for accepted
        exact-mask cuts, for a pass chooser that reads them. False gives the unchanged regions and
        NaN measures.
    measure_options : MeasureOptions
        Measure policy of the pass; component ``i`` uses the seed ``seed + i``.

    Returns
    -------
    _PassOutcome
        Pass result, memberships after the pass, and the accepted exact-mask cuts that wait for the
        selected pass.

    Raises
    ------
    ValueError
        If a ranking is invalid, or a stated trial membership differs from the applied membership.

    Notes
    -----
    At each rejected row still inside the product, each component offers its best anchor-keeping
    proposal, or else its best violating proposal. Across components, the anchor-keeping offers
    compete first.

    With the built-in ``preserve_viable_cut_cost``, a rank is five counts. The pass first decides
    the membership of every proposal, counts all proposals of a component with one
    :func:`_cut_counts` call, and takes the first lexicographic maximum among the anchor-keeping
    proposals and among the others (:func:`_first_lexicographic_maximum`). These are the offers that
    a loop under the first-tie rule selects. Only these at most two offers get a
    :class:`CutDiagnostics` record and keep their trial region. A built trial keeps its region only
    while it leads its anchor class, so at most two trial regions per component stay in memory.
    Every proposal still adds one to ``work.completed``. A custom ``cut_cost`` can read measures and
    record unavailable geometry, so it keeps the loop that ranks each proposal right after its
    trial, in proposal order.

    A selected cut with an exact mask only joins the accepted cuts; :func:`_apply_accepted_cuts`
    applies them for the selected pass. Any other selected cut is applied in full at once, so the
    kept membership and diagnostics describe the applied region. For a built-in hull without
    ``keep_only_defining_evidence`` whose trial was built, that trial region is the update and is
    reused. A stated trial membership must equal the full update on the current members.

    A retained diagnostic measures its cut on its first read, from regions that do not change during
    the search and with a fixed Monte Carlo seed, so the values do not depend on the time of the
    read. The temporary copies do not advance the redundancy count of the kept region.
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
        """Return the current state of this pass as immutable tuples."""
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

    Each update uses ``trial=False``, so it advances the redundancy count of its region once. An
    unavailable update leaves the region unchanged and records its reason in ``work``. The search is
    then incomplete, as for a dropped proposal, but the earlier region stays valid. The ranking
    treated the cut as available, so no other component competes for its rows.

    Returns
    -------
    tuple[CandidateRegion, ...]
        Regions of the selected pass in layout order.

    Raises
    ------
    ValueError
        If an applied membership differs from the proposal masks, which breaks the contract of
        ``exact_proposal_masks``.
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
    """Greedily trim a Cartesian product of component regions to exclude the rejected rows.

    The search runs one pass per removal order and anchor, and returns the best pass by
    ``optimal_choice``. The module docstring of :mod:`designoptpy.sso._component_trimming` describes
    the passes, the rankings, the anchors, and the geometry signals.

    Parameters
    ----------
    samples : array_like, shape (n_samples, layout.dimension)
        Evaluated full designs.
    is_viable : array_like of bool, shape (n_samples,)
        Rows to keep inside the product.
    order : array_like of int, shape (n_remove,) or (n_remove, n_orders)
        Zero-based removal orders, one per column. A row listed in any order is excluded.
    regions : Sequence[CandidateRegion]
        Current regions, in the order of ``layout.indices``. Each region proposes and applies its
        own cuts with its stored configuration.
    layout : ComponentLayout
        Disjoint mapping of full-design variables to components.
    cut_cost : CutCostStrategy, default=preserve_viable_cut_cost
        Ranking of the proposals within one component.
    component_choice : ComponentChoiceStrategy, default=balanced_component_choice
        Ranking of the best proposals of the components.
    optimal_choice : OptimalComponentChoiceStrategy or None, default=None
        Pass chooser, called as ``optimal_choice(incumbent, candidate)``; ``incumbent`` is None
        before the first selection. None selects :func:`choose_component_trim_result`. An exact tie
        keeps the pass found first.
    passes : TrimmingPasses or str, default=TrimmingPasses.REDUCED
        Anchor passes to try (see :class:`~designoptpy.sso.TrimmingPasses`). REDUCED chooses the
        best pass of each anchor group with ``optimal_choice``. Tradeoff: REDUCED can try fewer
        anchors than FULL and can return other geometry.
    controls : ComponentTrimmingControls, default=ComponentTrimmingControls()
        Pass cap, history retention, and measure policy.

    Returns
    -------
    ComponentTrimResult
        Selected pass with read-only regions, measures, cuts, history, and counts.

    Raises
    ------
    TypeError
        If ``controls`` is not a ``ComponentTrimmingControls``, or ``optimal_choice`` returns a
        value that is not Boolean.
    GeometryUnavailableError
        Status ``arithmetic-unavailable``: with ``controls.measure_regions``, a returned region has
        no measure, such as a fitted hull whose volume underflows or overflows. Its membership is
        available, but ``component_measure`` cannot hold a value. Component SSO then keeps its last
        accepted regions.
    ValueError
        If the samples, labels, or orders are invalid, ``passes`` is a string that names no
        ``TrimmingPasses`` value, the region and component counts differ, a region lacks the
        trimming methods, a ranking returns an empty tuple or a value that is not finite, or an
        update of accepted exact-mask cuts does not remove exactly the rows of their masks.

    Notes
    -----
    With the built-in rankings, an anchored pass reuses the unanchored pass up to the first step
    that removes its anchor. The earlier choices keep the anchor, so they stay admissible and
    preferred; an anchor that stays reuses the complete pass. Custom rankings run every step,
    because they can depend on the call order. Identical exact-mask proposals on the same region
    object are also reused. The selected regions and cut histories stay the same; the work counters
    describe the work that ran.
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
        """Call the pass chooser; raise ``TypeError`` for a non-Boolean answer."""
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
    """Select the safe candidate removals of one component.

    A candidate is safe when it removes at least one row outside ``inside_all_keep`` and no row
    inside it.

    Parameters
    ----------
    removal_candidate : BoolArray, shape (n_samples, n_candidates)
        Column ``j`` marks the rows that candidate ``j`` would remove.
    inside_all_keep : BoolArray, shape (n_samples,)
        Protected rows.

    Returns
    -------
    perform_removal : BoolArray, shape (n_candidates,)
        Safe candidates.
    trim_removal : BoolArray, shape (n_samples,)
        Union of the rows that the safe candidates remove.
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
    """Remove component geometry that no kept row supports, while keeping the protected rows.

    The module docstring of :mod:`designoptpy.sso._component_trimming` describes the safe-cut rule
    and its guarantee. A region with exact proposal masks is tested on its masks, and a built-in box
    or hull region reuses the trial of an earlier cut with the same labels; the regions are the same
    as with one trial per cut. A rejected rank-deficient hull trial counts as an unsafe cut and does
    not raise. Component SSO reports their count in
    ``ComponentIterationRecord.leanness_rank_deficient_trials``; this function does not return it.

    Parameters
    ----------
    samples : array_like, shape (n_samples, n_variables)
        Evaluated full designs.
    is_keep : array_like of bool, shape (n_samples,)
        Rows to keep. Kept rows inside every component are protected.
    order : array_like of int, shape (n_remove,) or (n_remove, n_orders)
        Zero-based removal order. A two-dimensional order uses its first column only.
    component_indices : ComponentLayout or Sequence[array_like]
        Layout, or one array of zero-based full-design variable indices per component.
    regions : Sequence[CandidateRegion]
        Regions in component order.

    Returns
    -------
    tuple[CandidateRegion, ...]
        Leaner regions in component order.

    Raises
    ------
    ValueError
        If the samples, mask, order, or region count are inconsistent.
    TrimmingGeometryUnavailableError
        If a proposal geometry is unavailable, because this function cannot report incomplete
        geometry in its result. A rejected rank-deficient trial does not raise it.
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
    """Run leanness and return the regions and the applied-cut diagnostics.

    :func:`component_trimming_leanness` wraps this function without the diagnostics. ``work`` can
    carry the counts of an earlier trimming search; its counts then cover both.

    A region with exact proposal masks is decided by its masks; only the combined update, the first
    safe cut after a failed combination, and a retained diagnostic build a region. A mask-decided
    proposal whose own update is unavailable is therefore found only when it is applied, and the
    component then stays unchanged for that row. Another region asks ``shortcut_trial_membership``
    first, with the trial rows and labels; a built-in hull answers only with
    ``fast_trial_membership=True``. Each answer adds one to ``work.leanness_shortcut_trials``, and
    the pass builds no trial region for it. The pass asks no other membership method. Without an
    answer, the full update of the proposal is its trial, and a rank-deficient one is rejected (see
    :func:`_apply_region_trimming`). A built-in box or hull refits from the labels only, so two
    proposals with equal labels on the same region share one trial (memoization). A repeated trial
    adds to the counts again, so the counts and signals equal those of one trial per proposal.

    Parameters
    ----------
    samples, is_keep, order, component_indices, regions
        As in :func:`component_trimming_leanness`.
    collect_diagnostics : bool, default=True
        Return one :class:`CutDiagnostics` per applied cut.
    work : _TrimWork or None, default=None
        Counters to update. None creates new counters.
    defer_updates : bool, default=False
        Apply the cuts of a region with exact proposal masks once per pass instead of once per
        rejected row (see Notes). Other regions keep one update per row.
    fast_diagnostics : bool, default=False
        Build the region of each retained diagnostic of a planar region with exact masks as a trial
        copy, which skips the detailed redundancy proof. The membership is the same, so the search
        does not change when every proof completes. Tradeoff: the copy can keep a redundant cut, so
        its evidence holds one more anchor, its Monte Carlo measure uses another sample count, and
        the stored measures can differ slightly. In rare floating-point cases, an unavailable-update
        record, and with it the completeness of the search, can also differ. Corner regions keep
        their detailed pruning for trial copies, so the option does not apply to them.
    measure_options : MeasureOptions, default=MeasureOptions()
        Measure policy of the retained diagnostics; component ``i`` uses the seed ``seed + i``. The
        pass itself reads no measure.

    Returns
    -------
    tuple[tuple[CandidateRegion, ...], tuple[CutDiagnostics, ...]]
        Leaner regions in component order, and the applied-cut diagnostics (empty when not
        collected).

    Raises
    ------
    ValueError
        If the samples, mask, order, or region count are inconsistent, or
        ``shortcut_trial_membership`` returns a malformed mask or a membership that differs from the
        applied update of its proposal on the current members.

    Notes
    -----
    **Deferred updates.** With ``defer_updates``, a region with exact proposal masks stays unchanged
    during the pass, as in :func:`trim_components`. Its proposals do not read its cuts, so the masks
    decide every row as with one update per row. After the last row, each such component, in
    component order, gets one combined update with all its cuts. The check requires an available
    update whose starting members inside it are exactly the rows that the masks keep. Region updates
    then fall from one per removed row and component to one per component. The membership of every
    row is the same, but the stored region can differ. The redundancy count advances once per pass,
    so the detailed redundancy proof runs less often and a region can keep redundant cuts longer.
    The evidence comes from one merge, so the Monte Carlo sample count of the measure can differ.
    Later iterations can therefore differ. A retained diagnostic measures its cut on a temporary
    copy with the earlier cuts of the pass, without a work record.

    **Fallback.** The first combined update that fails its check stops the combined updates. The
    pass discards its result, restores the signals to their values before the pass (the
    rank-deficient and shortcut trial counts, the unavailable reasons, and the generated-diagnostic
    count), repeats the exclusions from the same starting regions with one update per exclusion and
    component, and returns the result of that repeated pass. ``work.combined_update_fallbacks``
    counts the fallback. The work counts of both passes stay, because both passes ran:
    ``proposed``, ``completed``, ``combined_updates``, and ``per_removal_updates``.

    **Update counts.** ``work.combined_updates`` adds one per combined update that ran, including
    one that failed its check. ``work.per_removal_updates`` adds one per update of the safe cuts of
    a rejected row and component, whatever its outcome; the update of the first safe cut after a
    failed combination adds nothing. After a fallback, each count includes the discarded pass.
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
    """Return the trial membership that a region shortcut gives for a leanness proposal, or None.

    The answer is validated as in :func:`_trial_membership`; leanness asks no other membership
    method and uses no cache. The result is a read-only copy, so a region that writes its next
    answer into a reusable buffer cannot change it. None means that the region has no
    ``shortcut_trial_membership`` method or that the method gives no answer.

    Raises
    ------
    ValueError
        If the method returns a mask that is not Boolean or has another length.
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
    locals_ : Sequence[FloatArray]
        Component coordinates of each component, with the same row count.
    keep : BoolArray, shape (n_samples,)
        Kept rows.
    removal : IntArray, shape (n_removals,)
        Zero-based rows to remove, in order.
    starting : Sequence[CandidateRegion]
        Refreshed component regions at the start of the pass, in layout order.
    starting_inside : BoolArray, shape (n_samples, n_components)
        Membership of each row in each starting region. The function does not change it.
    work : _TrimWork
        Work counters and unavailable reasons of the call.
    defer : bool
        Collect the cuts of a region with exact proposal masks instead of applying them at each row
        (see :func:`_component_leanness_pass`).
    collect_diagnostics, fast_diagnostics : bool
        As in :func:`_component_leanness_pass`.
    measure_options : MeasureOptions
        Measure policy of the retained diagnostics.

    Returns
    -------
    regions : list[CandidateRegion]
        Regions after the pass. A deferred component keeps its starting region.
    diagnostics : list[CutDiagnostics]
        Applied-cut diagnostics, empty when not collected.
    deferred : list[tuple[object, ...]]
        Collected cuts of each deferred component, empty for the others.
    inside : BoolArray, shape (n_samples, n_components)
        Membership of each row after the pass; for a deferred component, the membership that its
        masks keep.

    Raises
    ------
    ValueError
        If a shortcut membership is malformed or differs from the applied update of its proposal on
        the current members.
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
    """Describe one applied leanness cut with the fields of :class:`CutDiagnostics`.

    The kept rows take the role of the viable rows, and every other row takes the role of the
    excluded rows. ``viable_inside`` counts kept rows inside the cut component; the other counts use
    ``inside``. The component counts keep their default of zero.

    Parameters
    ----------
    component : int
        Zero-based index of the cut component.
    cut : object
        Applied cut.
    proposal : CandidateRegion or None
        Region of the component after the cut, or None for an unavailable temporary copy.
    inside : BoolArray, shape (n_samples,)
        Product membership after the cut.
    keep : BoolArray, shape (n_samples,)
        Kept rows.
    component_inside : BoolArray, shape (n_samples,)
        Membership in the cut component after the cut.
    regions : Sequence[CandidateRegion or None]
        Component regions before the cut; None marks an unavailable temporary copy.
    measure_options : MeasureOptions
        Measure policy; component ``i`` uses the seed ``seed + i``.

    Returns
    -------
    CutDiagnostics
        Counts and measured values of the cut. The measures are NaN when a region is unavailable or
        has no measure.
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
