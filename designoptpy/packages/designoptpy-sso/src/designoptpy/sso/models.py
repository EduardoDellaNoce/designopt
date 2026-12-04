# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Options, strategy interfaces, and records of solution space optimization (SSO).

Box SSO and component SSO share the option classes, iteration records, result types, and metric
series of this module. :mod:`designoptpy.sso.box` explains the method itself: growth, sampling,
trimming, and the two phases.

Terms
-----
- Exploration is the phase that grows the candidate region before it trims it. Consolidation is
  the phase that trims without growth.
- The requirement space (:class:`~designoptpy.core.RequirementSpace`) maps the good and the
  physical feasibility label of a row to two labels: acceptable and useful. Trimming cuts the
  region so that rows that are not acceptable fall outside. Leanness removes geometry that no
  useful row supports. A viable row is both acceptable and useful; trimming and leanness keep
  viable rows inside when possible.
- Purity is the fraction of the evaluated rows of a batch that are acceptable.
- A rollback keeps the prior geometry when a batch is unsuitable for trimming.
- A strategy interface is a :class:`typing.Protocol`: a function or object qualifies when it has
  the stated call signature. No base class is necessary.

Growth-rate adaptation
----------------------
Adaptive growth changes the growth rate after each accepted exploration batch. The default
policies compare the acceptable fraction of the volume that growth added with a target purity.
Uniform samples of the grown region of volume ``Vg`` have purity ``p``, so ``p * Vg`` estimates
its acceptable volume. If the prior region of volume ``Vp`` is taken as acceptable, the
acceptable fraction of the added volume is ``max(Vg * p - Vp, 0) / (Vg - Vp)``. This estimate
needs geometric volumes: box runs use the normalized volume of the boxes, not the configured box
measure, and component runs use the product of the component measures. The fraction is undefined
without a positive size increase; :class:`GrowthRateUpdate` then names the skipped update. Sampled
purity and the acceptable-prior assumption make the factor a heuristic, not a quality guarantee.

Records
-------
Design arrays have shape ``(n_samples, n_variables)``, with one sample per row, and per-sample
arrays have shape ``(n_samples,)``, unless a docstring states otherwise. Record classes derived
from :class:`~designoptpy.core.arrays.ImmutableArrayRecord` copy their NumPy arrays and make them
read-only, so a later edit of an input array cannot change a saved trace.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, Self

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import (
    DeficitScoringPolicy,
    DesignEvaluation,
    DesignEvaluator,
    RequirementSpace,
)
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import choice_key, parse_choice
from designoptpy.core.geometry import Box

from .geometry_policy import GeometryEvidence, GeometryWorkPolicy
from .regions.base import MeasureEstimate, MeasureOptions

if TYPE_CHECKING:
    from ._component_regions import ShapeSamplingControls
    from ._component_trimming import (
        ComponentChoiceStrategy,
        ComponentTrimmingControls,
        ComponentTrimResult,
        CutCostStrategy,
        CutDiagnostics,
        OptimalComponentChoiceStrategy,
    )
    from .box import BoxTrimmingControls, BoxTrimResult
    from .regions import (
        CandidateRegion,
        ComponentLayout,
        SamplingControls,
        SamplingResult,
        TrimmableCandidateRegion,
    )

type Schedule = int | tuple[int, ...]
type EvaluatorSnapshot = Callable[[DesignEvaluator | Callable[[FloatArray], object]], object]
_DEFAULT_TOTAL_ITERATIONS = 40


def _resolve_logging_level(value: int | str | None) -> int | None:
    """Convert a ``logging_level`` option value to a severity threshold.

    Parameters
    ----------
    value : int, str, or None
        Integer severity, used as given, or a level name that :mod:`logging` knows, matched
        under the choice-name rule of :mod:`designoptpy.core.choices`. ``None`` and ``"off"``
        disable every record.

    Returns
    -------
    int or None
        Severity threshold, or ``None`` when records are disabled.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or is not an integer, a string, or ``None``.
    ValueError
        If a string is neither ``"off"`` nor a level name that :mod:`logging` knows.

    Notes
    -----
    The names come from :func:`logging.getLevelNamesMapping`, so a name registered with
    :func:`logging.addLevelName` is also accepted. An integer is a severity, not a position in a
    list of levels: ``1`` is a threshold below ``logging.DEBUG``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError("logging_level must be a logging severity integer, a level name, or None")
    if isinstance(value, int):
        return value
    if choice_key(value) == "off":
        return None
    severities = logging.getLevelNamesMapping()
    return severities[parse_choice(value, (*severities, "off"), name="logging_level")]


def _coerce_enum[EnumT: StrEnum](value: object, enum_type: type[EnumT], name: str) -> EnumT:
    """Convert an enum member, or the text of its value, to the member.

    Text matches a value under the choice-name rule of :mod:`designoptpy.core.choices`.

    Parameters
    ----------
    value : object
        Enum member, or text that names a member value.
    enum_type : type[EnumT]
        String enumeration to convert to.
    name : str
        Option name used in error messages.

    Returns
    -------
    EnumT
        The matching member.

    Raises
    ------
    TypeError
        If ``value`` is neither a member nor text.
    ValueError
        If the text names no member. The message lists the canonical values.
    """
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a {enum_type.__name__} or its text")
    return parse_choice(value, enum_type, name=name)


class GrowthAdaptationStrategy(Protocol):
    """Strategy interface that computes a multiplicative growth-rate factor.

    See "Growth-rate adaptation" in the module docstring for the estimate that the run passes.
    """

    def __call__(
        self,
        purity: float,
        target_purity: float,
        dimension: int,
        acceptable_fraction_of_increase: float,
    ) -> float:
        """Return a multiplicative growth-rate factor from purity and volume-growth data.

        Parameters
        ----------
        purity : float
            Observed purity, clipped to ``[minimum_purity_for_adaptation,
            maximum_purity_for_adaptation]``. Adaptive growth requires the upper clip limit to
            be below one, so ``purity`` lies in ``[0, 1)``.
        target_purity : float
            Desired purity, ``target_accepted_fraction``, in ``(0, 1]``.
        dimension : int
            Positive number of design variables.
        acceptable_fraction_of_increase : float
            Estimated acceptable fraction of the volume that growth added, in ``[0, 1]``. The
            run calls the strategy only for an accepted batch whose measured size grew. The
            fraction is NaN only when the grown size overflowed to infinity while the previous
            size is finite.

        Returns
        -------
        float
            Finite nonnegative factor. The SSO run raises ``ValueError`` for any other value.
            It then clips the factor to ``[minimum_growth_factor, maximum_growth_factor]`` and
            multiplies the growth rate by it.
        """
        ...


class TrimmingOrderStrategy(Protocol):
    """Strategy interface that returns removal orders of sample rows."""

    def __call__(
        self,
        is_exclude: ArrayLike,
        score: ArrayLike,
        *,
        mode: TrimmingOrderMode,
        rng: np.random.Generator,
    ) -> IntArray:
        """Return zero-based removal orders for the excluded sample rows.

        Parameters
        ----------
        is_exclude : array-like of bool, shape (n_samples,)
            Rows that trimming may remove: the rows that are not acceptable, or the rows that
            are not useful for leanness trimming.
        score : array-like of float, shape (n_samples,)
            Design score aligned with ``is_exclude``. ``+inf`` marks an explicit requirement
            rejection.
        mode : TrimmingOrderMode
            Ordering policy. Ordinary trimming passes ``CommonSsoOptions.trimming_order``;
            leanness trimming passes ``CommonSsoOptions.leanness_order``.
        rng : numpy.random.Generator
            Random number generator of the run. Only random orders use it.

        Returns
        -------
        IntArray
            Zero-based sample indices: one removal order as a vector, or one order per matrix
            column. The trimmer raises ``ValueError`` for an index outside
            ``[0, n_samples)``.
        """
        ...


class BoxTrimmingStrategy(Protocol):
    """Trim a box using evaluated sample labels.

    Box SSO always calls a box trimmer with these keywords. ``controls`` carries the pass cap,
    which the trimmer must honor.
    """

    def __call__(
        self,
        samples: ArrayLike,
        is_viable: ArrayLike,
        order: ArrayLike,
        candidate_box: Box,
        *,
        measure: Callable[[Box, float], float],
        slack: float,
        passes: TrimmingPasses,
        controls: BoxTrimmingControls,
    ) -> tuple[Box, float] | BoxTrimResult:
        """Return a contained box and finite nonnegative measure, with optional search evidence.

        Parameters
        ----------
        samples : array-like, shape (n_samples, n_variables)
            Evaluated designs, one sample per row.
        is_viable : array-like of bool, shape (n_samples,)
            Rows that are acceptable and useful; the trim should keep them when possible.
        order : array-like of int, shape (n_removals,) or (n_removals, n_orders)
            Zero-based indices of the rows to remove, in greedy order. Each column is one
            order.
        candidate_box : Box
            Box before trimming.
        measure : callable
            Box measure, called as ``measure(box, viable_fraction)``.
        slack : float
            Fraction in ``[0, 1]`` that places a cut between the nearest viable coordinate
            and the removed coordinate.
        passes : TrimmingPasses
            Order and anchor passes to try.
        controls : BoxTrimmingControls
            Pass cap that the trimmer must honor.

        Returns
        -------
        tuple[Box, float] or BoxTrimResult
            Trimmed box inside ``candidate_box`` and its measure. With a pass cap, return a
            :class:`BoxTrimResult` that reports ``passes_completed`` and ``search_complete``.
            Box SSO raises ``ValueError`` for a box outside ``candidate_box``, a measure that
            is not finite and nonnegative, or, with a pass cap, missing or invalid pass
            evidence.
        """
        ...


class ComponentSamplingStrategy(Protocol):
    """Generate evaluated designs and optional padding designs.

    Component SSO always passes ``controls``. The sampler must honor its proposal and padding
    caps.
    """

    def __call__(
        self,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        number_samples: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Generate full-design candidate samples and padding diagnostics.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Current candidate regions in component order.
        layout : ComponentLayout
            Zero-based mapping from each component to its full-design variables.
        number_samples : int
            Positive number of candidate designs to return.
        rng : numpy.random.Generator
            Random number generator of the run.
        controls : SamplingControls
            Proposal cap and padding cap that the sampler must honor.

        Returns
        -------
        SamplingResult
            Exactly ``number_samples`` designs inside every component region and inside the
            design space, padding rows inside the combined sampling box, and the proposal
            work. Component SSO raises ``ValueError`` for rows that break these rules.

        Raises
        ------
        SamplingLimitError
            If the proposal or batch budget runs out before the sample is full. Component SSO
            charges the reported work and stops with ``work-limit``.
        """
        ...


class ComponentTrimmingStrategy(Protocol):
    """Trim a sequence of component candidate regions.

    Component SSO always calls a component trimmer with these keywords. ``controls`` carries
    the pass cap and the diagnostics retention choice, which the trimmer must honor.
    """

    def __call__(
        self,
        samples: ArrayLike,
        is_viable: ArrayLike,
        order: ArrayLike,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        *,
        cut_cost: CutCostStrategy,
        component_choice: ComponentChoiceStrategy,
        optimal_choice: OptimalComponentChoiceStrategy | None,
        passes: TrimmingPasses,
        controls: ComponentTrimmingControls,
    ) -> ComponentTrimResult:
        """Trim component regions using aligned sample labels and removal orders.

        Parameters
        ----------
        samples : array-like, shape (n_samples, layout.dimension)
            Evaluated full designs, one sample per row.
        is_viable : array-like of bool, shape (n_samples,)
            Rows that are acceptable and useful; the trim should keep them when possible.
        order : array-like of int, shape (n_removals,) or (n_removals, n_orders)
            Zero-based removal orders of the rows that are not acceptable.
        regions : Sequence[CandidateRegion]
            Current candidate regions in component order.
        layout : ComponentLayout
            Zero-based mapping from each component to its full-design variables.
        cut_cost : CutCostStrategy
            Ranking of the cuts proposed within one component; larger is preferred.
        component_choice : ComponentChoiceStrategy
            Ranking of the best cuts of different components; larger is preferred.
        optimal_choice : OptimalComponentChoiceStrategy or None
            Rule that chooses the best complete pass. ``None`` selects
            :func:`choose_component_trim_result`.
        passes : TrimmingPasses
            Order and anchor passes to try.
        controls : ComponentTrimmingControls
            Pass cap and diagnostics retention choice that the trimmer must honor.

        Returns
        -------
        ComponentTrimResult
            One region per component with the input local bounds, inside the input region,
            and finite nonnegative component measures. Component SSO raises ``ValueError``
            for a result that breaks these rules or, with a pass cap, lacks valid pass
            evidence. For a custom trimmer, component SSO recomputes the residual exclusion
            and retained-row counts from the returned regions.
        """
        ...


class ComponentShapeStrategy(Protocol):
    """Generate full-design samples that define component boundaries.

    Component SSO always passes ``controls`` with the candidate sampler and its controls.
    The strategy returns its rows and sampling work in a ``SamplingResult`` with no padding
    rows.
    """

    def __call__(
        self,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        sampling_box: Box,
        shape_type: ShapeType,
        rng: np.random.Generator,
        *,
        controls: ShapeSamplingControls,
    ) -> SamplingResult:
        """Generate full-design points that define component-region boundaries.

        Parameters
        ----------
        regions : Sequence[CandidateRegion]
            Current candidate regions in component order.
        layout : ComponentLayout
            Zero-based mapping from each component to its full-design variables.
        sampling_box : Box
            Combined sampling box of the current regions. Every returned row must lie in it.
        shape_type : ShapeType
            Shape-sample construction of the current phase.
        rng : numpy.random.Generator
            Random number generator of the run.
        controls : ShapeSamplingControls
            Candidate sampler and its controls (proposal cap, no padding) for complement
            coordinates.

        Returns
        -------
        SamplingResult
            Shape rows with ``layout.dimension`` columns, no padding rows, and the sampling
            work. Component SSO raises ``ValueError`` for padding rows or for rows outside
            ``sampling_box``.

        Raises
        ------
        SamplingLimitError
            If the proposal budget of the candidate sampler runs out.
        """
        ...


class CandidateRegionFactory(Protocol):
    """Construct one configured component region from its local design domain."""

    def __call__(self, bounds: Box) -> TrimmableCandidateRegion:
        """Construct a configured region before its initial box is applied.

        Parameters
        ----------
        bounds : Box
            Local design domain of one component: the design-space limits of its variables.

        Returns
        -------
        TrimmableCandidateRegion
            Configured region with exactly these bounds. Component SSO then calls its
            ``initialize_from_box`` method with the initial box. It raises ``ValueError`` when
            the region bounds differ from ``bounds``.
        """
        ...


def coerce_box(value: Box | ArrayLike) -> Box:
    """Convert a point or a two-row bound array to a box.

    Parameters
    ----------
    value : Box or array-like
        Existing box, a point of shape ``(n_variables,)``, or lower/upper rows
        of shape ``(2, n_variables)``.  A point becomes a zero-length box.

    Returns
    -------
    Box
        Coerced box.  Existing ``Box`` objects are returned unchanged.

    Raises
    ------
    ValueError
        If an array is neither one-dimensional nor two-row.
    """

    if isinstance(value, Box):
        return value
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        return Box(array, array)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError("a box must be a point or a 2-by-dimension array")
    return Box(array[0], array[1])


@dataclass(frozen=True, slots=True, eq=False)
class ProjectionEvaluation(ImmutableArrayRecord):
    """Evaluated samples, deficits, and labels for one two-variable projection.

    Attributes
    ----------
    dimensions : tuple[int, int]
        Ordered unique zero-based coordinates shown on the axes.
    samples : FloatArray
        Design values with one sample per row.
    score : FloatArray
        One ranking score or one score per row.
    is_good : np.ndarray
        True for each row that meets all active performance requirements.
    is_feasible : np.ndarray
        True for each row that meets all physical feasibility requirements.
    requirement_violated : np.ndarray
        One-based performance-requirement index for a performance-bad,
        non-model-rejected row. Zero means no selected performance violation.
        This diagnostic does not define requirement-space acceptability.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    solution_box : Box
        Solution box whose coordinates outside the projection pair bound the samples.
    performance_measure, physical_feasibility_measure : FloatArray or None
        Raw measures of each row, or None when unavailable.
    performance_deficit, physical_feasibility_deficit : FloatArray or None
        Raw evaluator deficits of each row, or None when unavailable. An inactive
        performance column keeps its numerical margin here; ``performance_active`` decides
        only the labels, scores, and violation indices.
    evaluation_metadata : object or None
        Evaluator metadata of the projection, or None when unavailable.
    performance_active : np.ndarray of bool or None
        One entry per performance-deficit column. True marks a column that takes part in
        the labels, scores, and violation indices. None means this evidence is unavailable.
        Every physical feasibility column always takes part in the feasibility label.
    samples_are_projected : bool
        True when ``samples`` holds only the two displayed coordinates.
    model_rejected : np.ndarray of bool or None
        Explicit model rejection for each row. None means this evidence is unavailable.
        Rejected rows have no ordinary violation category, even when requirements are inactive.
    physical_feasibility_required : bool or None
        Whether the originating evaluator has physical feasibility requirement columns.
        This remains available when compact storage omits deficit arrays. None means the
        evaluator's requirement layout is unavailable.
    """

    dimensions: tuple[int, int]
    samples: FloatArray
    score: FloatArray
    is_good: np.ndarray
    is_feasible: np.ndarray
    requirement_violated: np.ndarray
    design_space: Box
    solution_box: Box
    performance_measure: FloatArray | None = None
    physical_feasibility_measure: FloatArray | None = None
    performance_deficit: FloatArray | None = None
    physical_feasibility_deficit: FloatArray | None = None
    evaluation_metadata: object | None = None
    performance_active: np.ndarray | None = None
    samples_are_projected: bool = False
    model_rejected: np.ndarray | None = None
    physical_feasibility_required: bool | None = None


@dataclass(frozen=True, slots=True, eq=False)
class StoredRowsEvaluation(ImmutableArrayRecord):
    """Labels, deficits, and measures of every stored observation of one X-Ray request.

    A stored-data X-Ray request labels all its observations once. Each panel of the request,
    a :class:`StoredProjectionEvaluation`, then holds only the indices of its rows into this
    one record. Every array has one row or one entry per stored observation, in observation
    order.

    Attributes
    ----------
    samples : FloatArray, shape (n_rows, n_variables)
        Design values of every observation, with the variable order of the domain.
    score : FloatArray, shape (n_rows,)
        Ranking score of each observation.
    is_good, is_feasible : np.ndarray of bool, shape (n_rows,)
        Good-performance and physical feasibility labels.
    requirement_violated : np.ndarray of int, shape (n_rows,)
        One-based performance-requirement index of the marker of each bad, non-rejected row.
        Zero means no selected performance violation.
    model_rejected : np.ndarray of bool, shape (n_rows,)
        True for a row with a positive-infinity deficit, the rejection signal.
    performance_deficit, physical_feasibility_deficit : FloatArray, shape (n_rows, n_columns)
        Raw normalized deficits under the limits of the request. An inactive performance
        column keeps its numerical margin; ``performance_active`` decides only the labels.
    row_metadata : Mapping[str, FloatArray]
        Named numeric arrays with one row per observation: the raw measures
        (``performance_measure``, ``physical_feasibility_measure``) and the normalization
        factors, repeated on each row.
    performance_active : np.ndarray of bool, shape (n_performance_columns,)
        True marks a performance column that takes part in the labels and markers.
    """

    samples: FloatArray
    score: FloatArray
    is_good: BoolArray
    is_feasible: BoolArray
    requirement_violated: IntArray
    model_rejected: BoolArray
    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    row_metadata: Mapping[str, FloatArray]
    performance_active: BoolArray


@dataclass(frozen=True, slots=True, eq=False)
class StoredProjectionEvaluation(ImmutableArrayRecord):
    """One stored-data X-Ray projection: a pair and the indices of its rows.

    The panel holds no row values of its own. Its properties select the rows of
    ``source_row_indices`` from the shared ``rows`` record, so the panels of one request store
    each observation once. The properties have the names and the meanings of the fields of
    :class:`ProjectionEvaluation`, so a reader of one projection reads both kinds alike.

    Attributes
    ----------
    dimensions : tuple[int, int]
        Ordered unique zero-based coordinates shown on the axes.
    source_row_indices : IntArray, shape (n_panel_rows,)
        Increasing zero-based indices of the observations inside the bounds of this panel.
        Panels can have different row counts, and a panel can be empty.
    rows : StoredRowsEvaluation
        Shared evaluation of every stored observation. All panels of one result hold the
        same record.
    design_space : Box
        Lower and upper bounds of each design coordinate.
    solution_box : Box
        Solution box whose coordinates outside the projection pair bound the selected rows.

    Notes
    -----
    Each property access returns a new array of the selected rows, because a NumPy index
    array selection is a copy. A reader that uses one array several times reads it once into
    a local name. :meth:`as_projection_evaluation` returns all arrays of the panel at once.
    """

    dimensions: tuple[int, int]
    source_row_indices: IntArray
    rows: StoredRowsEvaluation
    design_space: Box
    solution_box: Box

    @property
    def samples(self) -> FloatArray:
        """Full-dimensional design rows of this panel, shape ``(n_panel_rows, n_variables)``."""
        return self.rows.samples[self.source_row_indices]

    @property
    def score(self) -> FloatArray:
        """Ranking score of each row of this panel, shape ``(n_panel_rows,)``."""
        return self.rows.score[self.source_row_indices]

    @property
    def is_good(self) -> BoolArray:
        """Good label of each row of this panel, shape ``(n_panel_rows,)``."""
        return self.rows.is_good[self.source_row_indices]

    @property
    def is_feasible(self) -> BoolArray:
        """Physical feasibility label of each row of this panel, shape ``(n_panel_rows,)``."""
        return self.rows.is_feasible[self.source_row_indices]

    @property
    def requirement_violated(self) -> IntArray:
        """One-based marker requirement of each row of this panel; zero means no violation."""
        return self.rows.requirement_violated[self.source_row_indices]

    @property
    def model_rejected(self) -> BoolArray:
        """Model rejection flag of each row of this panel, shape ``(n_panel_rows,)``."""
        return self.rows.model_rejected[self.source_row_indices]

    @property
    def performance_deficit(self) -> FloatArray:
        """Raw normalized performance deficits of this panel, one row per panel row."""
        return self.rows.performance_deficit[self.source_row_indices]

    @property
    def physical_feasibility_deficit(self) -> FloatArray:
        """Physical feasibility deficits of this panel, one row per panel row."""
        return self.rows.physical_feasibility_deficit[self.source_row_indices]

    @property
    def evaluation_metadata(self) -> dict[str, object]:
        """Source row indices and each array of ``rows.row_metadata``, restricted to this panel.

        Each call builds new arrays.
        """
        indices = self.source_row_indices
        return {
            "source_row_indices": indices,
            **{name: value[indices] for name, value in self.rows.row_metadata.items()},
        }

    @property
    def performance_active(self) -> BoolArray:
        """Read-only performance activation mask of ``rows``, one entry per performance column."""
        return self.rows.performance_active

    @property
    def performance_measure(self) -> None:
        """Always None: the raw measures are in :attr:`evaluation_metadata`."""
        return None

    @property
    def physical_feasibility_measure(self) -> None:
        """Always None: the raw measures are in :attr:`evaluation_metadata`."""
        return None

    @property
    def samples_are_projected(self) -> bool:
        """Always False: a stored panel selects full-dimensional rows."""
        return False

    @property
    def physical_feasibility_required(self) -> bool:
        """True when the physical feasibility deficits have at least one column."""
        return bool(self.rows.physical_feasibility_deficit.shape[1] > 0)

    def as_projection_evaluation(self) -> ProjectionEvaluation:
        """Return the rows of this panel as a :class:`ProjectionEvaluation`.

        Returns
        -------
        ProjectionEvaluation
            New record with copies of the selected rows. A plot or another reader that needs
            every array of the panel calls this method once, instead of reading each property.
        """
        return ProjectionEvaluation(
            self.dimensions,
            self.samples,
            self.score,
            self.is_good,
            self.is_feasible,
            self.requirement_violated,
            self.design_space,
            self.solution_box,
            performance_deficit=self.performance_deficit,
            physical_feasibility_deficit=self.physical_feasibility_deficit,
            evaluation_metadata=self.evaluation_metadata,
            performance_active=self.performance_active,
            model_rejected=self.model_rejected,
            physical_feasibility_required=self.physical_feasibility_required,
        )


type ProjectionPanel = ProjectionEvaluation | StoredProjectionEvaluation
"""One retained X-Ray projection.

A model panel (:class:`ProjectionEvaluation`) owns its sampled rows. A stored-data panel
(:class:`StoredProjectionEvaluation`) holds the indices of its rows into one shared evaluation.
"""


class OptimizationPhase(StrEnum):
    """Phase of an SSO run: exploration or consolidation (see the module docstring)."""

    EXPLORATION = "exploration"
    CONSOLIDATION = "consolidation"


class LeannessPolicy(StrEnum):
    """When leanness removes geometry that no useful row supports.

    ``ALWAYS``
        After each accepted exploration batch, after each valid consolidation batch, and once
        at the end of the run.
    ``END_ONLY``
        Once at the end of the run.
    ``NEVER``
        Never.
    """

    ALWAYS = "always"
    END_ONLY = "end-only"
    NEVER = "never"


class GrowthRateUpdate(StrEnum):
    """Growth-rate update that one exploration batch applied.

    Each exploration batch updates the growth rate once, right after its rollback decision.
    ``SsoIterationRecord.growth_rate_update`` keeps the outcome, so a trace shows why the rate
    changed or stayed.

    ``NOT_ADAPTIVE``
        ``adaptive_growth`` is False; the rate does not change.
    ``REDUCED_AFTER_ROLLBACK``
        The batch rolled back. The rate is multiplied by the rollback factor (see
        ``CommonSsoOptions.minimum_growth_factor``) and then clipped to its bounds.
    ``ADAPTED``
        The batch was accepted, and the adaptation factor was applied.
    ``SKIPPED_FULL_PURITY``
        The batch was accepted with purity one and ``do_not_adapt_on_full_purity`` is True.
    ``SKIPPED_UNAVAILABLE_MEASURE``
        The batch was accepted, but the measured size increase is NaN, so the added volume
        has no value. This happens when a size is NaN or both sizes overflowed to infinity.
        The test is ``isnan(measure_grown - measure_previous)``.
    ``SKIPPED_NO_MEASURED_INCREASE``
        The batch was accepted, but the grown size does not exceed the previous size.

    Notes
    -----
    The adaptation formula divides by the measured size increase (see the module docstring).
    Skipping the update and naming the reason is more truthful than switching to another
    formula. A Monte Carlo component measure can make a small true increase look nonpositive;
    the record then shows the skip. A grown component product that overflows to infinity while
    the previous size is finite gives a NaN fraction. The default policies then return NaN, and
    the run raises ``ValueError``.
    """

    NOT_ADAPTIVE = "not-adaptive"
    REDUCED_AFTER_ROLLBACK = "reduced-after-rollback"
    ADAPTED = "adapted"
    SKIPPED_FULL_PURITY = "skipped-full-purity"
    SKIPPED_UNAVAILABLE_MEASURE = "skipped-unavailable-measure"
    SKIPPED_NO_MEASURED_INCREASE = "skipped-no-measured-increase"


class ShapeType(StrEnum):
    """How component boundary coordinates form full-design shape rows.

    Shape rows describe the boundaries of the component regions. They need no model
    evaluation.

    ``SIMPLE`` combines boundary coordinates from several components in shared
    rows. It groups inside and outside definitions separately. Each group uses
    the largest component row count. Missing coordinates are sampled uniformly
    within the proposal box; they need not lie inside the component region.

    ``ADVANCED`` handles each component's boundary rows separately. It samples
    full designs inside the current component regions, then replaces the
    selected component's coordinates. The complement coordinates remain
    inside their regions. Inserted boundary coordinates can describe outside
    evidence, so the completed row need not belong to the full product.

    Tradeoff: ADVANCED can require more rows and sampling work. Different completed rows
    can lead to different trimmed geometry.
    """

    ADVANCED = "advanced"
    SIMPLE = "simple"


class TrimmingPasses(StrEnum):
    """Which removal-order and anchor passes a trimming search tries.

    A pass processes one removal order. It can protect one viable sample,
    called an anchor. Only initially inside viable samples become anchors.
    An anchor group is the set of passes, one per order, that share one anchor
    choice. The first group has no anchor.
    ``SINGLE`` tries each requested order without an anchor. ``FULL`` also
    tries each order with every available anchor.

    ``REDUCED`` skips the anchors that earlier groups already cover. After each
    group, the anchors that the group's best pass retains become covered. The
    group's best pass is chosen with the same rule that selects the returned
    result. The current anchor is also marked processed, even when no pass could
    retain it. The search continues with the first uncovered anchor, in sample
    order, and stops when every anchor is covered. The covered set accumulates
    over all groups. Box and component trimming use this one rule. It meets the
    contract that every viable anchor occurs in at least one examined pass.

    Tradeoff: fewer passes reduce work but can select different geometry. FULL covers
    the requested orders and anchors, not every possible sequence of cuts.
    """

    SINGLE = "single"
    REDUCED = "reduced"
    FULL = "full"


class TrimmingOrderMode(StrEnum):
    """Order in which a trimming or leanness search tries to remove rows.

    ``SCORE_ASCENDING``, ``SCORE_DESCENDING``
        Lowest or highest design score first.
    ``SCORE_ASCENDING_THEN_DESCENDING``
        Both score orders as two passes; the trimming search keeps the better result.
    ``RANDOM``
        A permutation drawn from the generator of the run, so later draws of the run change.

    Score sorts are stable: equal scores keep their sample order. Greedy cuts can depend on
    which equal-score row is tested first.
    """

    SCORE_ASCENDING = "score-ascending"
    SCORE_DESCENDING = "score-descending"
    SCORE_ASCENDING_THEN_DESCENDING = "score-ascending-then-descending"
    RANDOM = "random"


@dataclass(frozen=True, slots=True, eq=False)
class DesignLabels(ImmutableArrayRecord):
    """Aligned labels and scores of the rows of one design evaluation.

    Attributes
    ----------
    score : numpy.ndarray, shape (n_samples,)
        One ranking score per row. Ordinary scores are finite; positive infinity
        denotes model rejection. The selected trimming order controls ranking direction.
    is_good_performance, is_physically_feasible : numpy.ndarray of bool
        Good and physical feasibility labels.
    is_acceptable, is_useful : numpy.ndarray of bool
        Labels that the requirement space (:class:`~designoptpy.core.RequirementSpace`)
        derives from the two labels above. Trimming uses acceptability; leanness uses
        usefulness. Acceptability can differ from good performance.
    """

    score: FloatArray
    is_good_performance: BoolArray
    is_physically_feasible: BoolArray
    is_acceptable: BoolArray
    is_useful: BoolArray

    @property
    def is_acceptable_and_useful(self) -> BoolArray:
        """Viable mask: ``is_acceptable & is_useful``, shape ``(n_samples,)``."""
        return self.is_acceptable & self.is_useful


@dataclass(frozen=True, slots=True)
class IterationTimings:
    """Wall-clock seconds of each step of one SSO iteration.

    ``None`` means that the stage did not run in this iteration. A recorded ``0.0`` is a
    measured duration. The stages do not overlap, so the sum of the recorded stages is at most
    ``total``.

    Availability rules, for an accepted exploration batch (not rolled back), a rolled-back
    exploration batch, a valid consolidation batch below or at its purity target, and an
    invalid consolidation batch (no acceptable and useful row):

    * ``adapt_growth_rate`` and ``grow`` run in every exploration batch and never in
      consolidation.
    * ``generate``, ``evaluate``, ``label``, and ``count`` run in every batch.
    * ``measure`` runs in every box batch. A component batch measures its regions in every
      batch except a rolled-back exploration batch, which keeps the measures of the accepted
      regions; component growth already measures the grown regions.
    * ``trimming_order`` and ``trim`` run when the batch is accepted and trimmed: an accepted
      exploration batch, also when every row is acceptable, and a valid consolidation batch
      below its purity target. A batch that meets ``consolidation_purity`` skips trimming.
    * ``leanness`` runs under ``LeannessPolicy.ALWAYS`` for an accepted exploration batch and a
      valid consolidation batch. A component trim that kept its regions, because a trimmed
      region was unavailable, skips it.
    * ``convergence`` runs for an accepted exploration batch and a valid consolidation batch.
    * ``shape`` and ``prepare`` are component stages and always ``None`` in box runs. In
      component runs, ``prepare`` runs with ``trim``, and ``shape`` runs with ``trim`` when
      the phase uses shape samples.

    Attributes
    ----------
    adapt_growth_rate : float or None
        Seconds of the rollback decision and the growth-rate update of an exploration batch.
    grow : float or None
        Seconds spent growing the candidate region. Component growth includes the measurement
        of the grown regions.
    generate : float or None
        Seconds spent generating candidate points, including padding rows and the sampler
        output checks.
    evaluate : float or None
        Seconds of the evaluator call and its output checks.
    label : float or None
        Seconds spent converting deficits to labels and scores.
    count : float or None
        Seconds spent counting label occurrences.
    shape : float or None
        Seconds spent generating boundary-shape samples. Component runs only.
    prepare : float or None
        Seconds spent assembling the trimming sample set: reused, padding, and shape rows.
        Component runs only.
    trimming_order : float or None
        Seconds spent computing the removal order of the trimming search. When a component
        trimmer raises because a trimmed region has no measure, its order time is part of
        ``trim``, and ``trimming_order`` is ``None``.
    trim : float or None
        Seconds spent trimming the candidate region: the check of the removal order, the
        trimming function, and the checks of its result. The removal order itself and the
        leanness pass are not included.
    leanness : float or None
        Seconds spent applying the iteration leanness pass, with its own order. The
        measurement of the lean region counts in ``measure``.
    measure : float or None
        Seconds spent measuring the candidate region outside growth and outside the trimming
        search, including the lean region after an iteration leanness pass.
    convergence : float or None
        Seconds spent checking convergence: the geometry comparison and the purity test.
    total : float
        Total iteration wall-clock time in seconds. Always measured.
    """

    adapt_growth_rate: float | None = None
    grow: float | None = None
    generate: float | None = None
    evaluate: float | None = None
    label: float | None = None
    count: float | None = None
    shape: float | None = None
    prepare: float | None = None
    trimming_order: float | None = None
    trim: float | None = None
    leanness: float | None = None
    measure: float | None = None
    convergence: float | None = None
    total: float = 0.0


@dataclass(frozen=True, slots=True)
class TrimmingTimings:
    """Wall-clock seconds of the three steps of one component trimming search.

    The search repeats three steps for each rejected row of each pass. The component regions
    propose cuts, the search ranks the proposals, and the search applies the selected cut.
    Each attribute sums one step over all passes. The sum is at most the ``trim`` time of the
    iteration: it excludes the evidence refresh before the first pass and the comparison of
    complete passes.

    Attributes
    ----------
    propose : float
        Seconds the regions spend proposing cuts (``propose_trimming``).
    rank : float
        Seconds spent finding the membership of each proposal and ranking it. This includes
        trial membership, trial copies, cut diagnostics, and both rankings.
    apply : float
        Seconds spent applying the selected cuts in full and measuring their membership.

    Notes
    -----
    The split shows which step limits a slow trim. Proposal time grows with the cost of the
    region's cut construction, such as planar hulls. Ranking time grows with the number of
    proposals and the cost of each trial. Apply time grows with the cost of one full refit.
    """

    propose: float = 0.0
    rank: float = 0.0
    apply: float = 0.0


@dataclass(frozen=True, slots=True)
class FinalizationTimings:
    """Wall-clock seconds of the final processing of one SSO run.

    Final processing starts after the last iteration of the phase loops. It applies the final
    leanness when the policy asks for it, checks the retained useful evidence (the witness
    check), classifies the stop, and measures the returned geometry. Iteration records do not
    contain this work.

    Attributes
    ----------
    leanness : float or None, default=None
        Seconds of the final leanness pass, including its removal order. ``None`` means that
        final leanness did not run: the policy is ``never``, or the run has no accepted
        evaluated evidence. A recorded ``0.0`` is a measured duration.
    total : float, default=0.0
        Seconds from the end of the phase loops until the final record is built: the final
        leanness, the witness check, the stop classification, and the final measures (for
        component runs also the final measure estimates and the final geometry evidence).
        ``total`` includes ``leanness``.
    """

    leanness: float | None = None
    total: float = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class SsoIterationRecord(ImmutableArrayRecord):
    """Retained state and metrics of one SSO iteration, common to box and component runs.

    Count and measure fields are always filled. Each optional array or evaluation object is
    ``None`` when its retention option (a ``save_*`` field of :class:`CommonSsoOptions`) is
    False; ``None`` means *not retained*, not an empty evaluation. All retained sample and
    label arrays are aligned along their first dimension.

    Attributes
    ----------
    phase : OptimizationPhase
        Exploration or consolidation phase for the record.
    growth_rate : float | None
        Rate that grew the region of this exploration batch; ``None`` in consolidation.
    growth_rate_update : GrowthRateUpdate | None
        Outcome of the growth-rate update of this exploration batch; ``None`` in
        consolidation. The next exploration batch grows with the updated rate.
    growth_rate_after_rollback : float | None
        Reduced rate after an adaptive rollback of this batch; ``None`` for an accepted
        batch, a run without adaptive growth, and consolidation.
    number_evaluated_samples : int
        Number of sample rows evaluated during this iteration.
    number_good_designs : int
        Number of evaluated rows labeled good.
    number_physically_feasible_designs : int
        Number of rows satisfying physical feasibility requirements.
    number_acceptable_and_useful_designs : int
        Number of rows that are both acceptable and useful.
    number_acceptable_designs : int
        Number of rows labeled acceptable under the selected requirement space.
        This can differ from ``number_good_designs``, which counts good performance.
    number_useful_designs : int
        Number of rows satisfying usefulness requirements.
    measure_before_trim : float
        Candidate-space measure immediately before trimming. Box runs use the sampled
        useful fraction, as the solution space measure defines it.
    measure_after_trim : float
        Candidate-space measure immediately after trimming. Box trimming uses the viable
        fraction: rows that are acceptable and useful among retained inside rows. Leanness
        remeasures its result with the useful fraction among inside rows.
    purity : float
        Purity of the evaluated batch, in ``[0, 1]``.
    evaluated_samples : FloatArray | None
        Evaluated designs (``save_evaluated_samples``).
    evaluation : DesignEvaluation | None
        Aligned performance and physical feasibility deficits and the evaluation metadata
        (``save_evaluation``).
    evaluation_metadata : object | None
        Evaluator metadata (``save_evaluation_metadata`` or ``save_evaluation``).
    design_score : FloatArray | None
        Ranking score of each row (``save_design_score``). Ordinary scores are finite;
        positive infinity denotes model rejection.
    is_good_performance, is_physically_feasible, is_acceptable, is_useful : BoolArray | None
        Label of each row, each retained by the ``save_*`` option of the same name.
    timings : IterationTimings
        Wall-clock contributions in seconds.
    trimming_search_complete : bool | None
        Whether every requested trimming pass ran; ``None`` when no trimming
        search was performed.
    trimming_passes_completed : int | None
        Number of evaluated order/anchor passes, when a search was performed.
    residual_exclusions : int | None
        Requested excluded rows remaining inside the selected search result. The count
        describes the trimmed geometry before iteration leanness.
    residual_exclusion_indices : IntArray | None
        Zero-based rows that ``residual_exclusions`` counts, ascending, as ``int64``. The rows
        index the trimming input of the iteration: the batch rows of a box run, and the
        trimming rows of a component run in the order that the trimmer received them (reused,
        batch, shape, and padding rows). Its length equals ``residual_exclusions``. ``None``
        when no trimming search ran.
    """

    phase: OptimizationPhase
    growth_rate: float | None
    number_evaluated_samples: int
    number_good_designs: int
    number_physically_feasible_designs: int
    number_acceptable_and_useful_designs: int
    number_acceptable_designs: int
    number_useful_designs: int
    measure_before_trim: float
    measure_after_trim: float
    purity: float
    evaluated_samples: FloatArray | None = None
    evaluation: DesignEvaluation | None = None
    evaluation_metadata: object | None = None
    design_score: FloatArray | None = None
    is_good_performance: BoolArray | None = None
    is_physically_feasible: BoolArray | None = None
    is_acceptable: BoolArray | None = None
    is_useful: BoolArray | None = None
    timings: IterationTimings = field(default_factory=IterationTimings)
    trimming_search_complete: bool | None = None
    trimming_passes_completed: int | None = None
    residual_exclusions: int | None = None
    growth_rate_update: GrowthRateUpdate | None = None
    growth_rate_after_rollback: float | None = None
    residual_exclusion_indices: IntArray | None = None

    @property
    def all_requested_exclusions_removed(self) -> bool | None:
        """True when the trimming search left no requested exclusion; None without a search."""
        return None if self.residual_exclusions is None else self.residual_exclusions == 0


@dataclass(frozen=True, slots=True, eq=False)
class BoxIterationRecord(SsoIterationRecord):
    """One box SSO iteration, with the candidate box around trimming.

    Attributes
    ----------
    box_before_trim : Box | None
        Grown candidate box before trimming. ``None`` unless
        ``save_candidate_box_before_trim`` is True.
    box_after_trim : Box | None
        Candidate box after trimming and any per-iteration leanness. ``None`` unless
        ``save_candidate_box_after_trim`` is True.
    interval_size_before_trim, interval_size_after_trim : FloatArray, shape (n_variables,)
        Candidate-box side lengths before or after trimming. Always recorded, unlike the boxes.
    geometry_change : float | None
        Convergence metric that compared the accepted box before and after this batch: the
        largest normalized endpoint change, or the value of
        ``BoxSsoOptions.geometry_change``. ``None`` when no comparison ran: in consolidation,
        for a rolled-back batch, and with ``fixed_exploration_iterations=True`` unless
        ``save_geometry_change`` is True.
    """

    box_before_trim: Box | None = None
    box_after_trim: Box | None = None
    interval_size_before_trim: FloatArray = field(default_factory=lambda: np.empty(0, dtype=float))
    interval_size_after_trim: FloatArray = field(default_factory=lambda: np.empty(0, dtype=float))
    geometry_change: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ComponentIterationRecord(SsoIterationRecord):
    """One component SSO iteration, with per-component and padding diagnostics.

    Attributes
    ----------
    component_measure_before_trim : FloatArray
        Pre-trim measure for each component, in layout order.
    component_measure_after_trim : FloatArray
        Post-trim measure for each component, in layout order.
    padding_samples : FloatArray | None
        Padding designs that the trim used (``save_padding_samples``); empty without
        ``use_padding``.
    sampling_box_before_trim : Box | None
        Full-design box assembled from the component sampling boxes before trimming.
        ``None`` unless ``save_sampling_box_before_trim`` is True.
    sampling_box_after_trim : Box | None
        Full-design box assembled from the component sampling boxes after trimming.
        ``None`` unless ``save_sampling_box_after_trim`` is True.
    candidate_regions_before_trim, candidate_regions_after_trim : tuple[object, ...] | None
        Component regions before or after trimming, in component order. ``None`` unless the
        ``save_candidate_regions_*`` option of the same name is True.
    trimming_diagnostics : tuple[CutDiagnostics, ...]
        One description per trimming and leanness cut applied in this iteration. Empty unless
        ``save_trimming_diagnostics`` is True.
    number_padding_samples_generated : int
        Padding rows available after maximum/minimum adjustment in this iteration.
        Sampler proposal counters separately report discarded sampling work.
    number_padding_samples_used : int
        Number of generated padding samples retained for trimming.
    number_shape_samples_used : int
        Number of boundary-shape samples used during trimming.
    sampler_proposals, sampler_batches : int
        Actual sampler work in its declared proposal-row and batch units.
    number_reused_samples : int
        Prior evaluated rows used again as evidence without new model work.
    trimming_candidates_proposed, trimming_candidates_completed : int
        Proposed cut descriptions and completed candidate-cut work.
    trimming_diagnostics_generated : int
        Applied-cut diagnostic count, also when the history is not retained.
    trimming_shortcut_trials : int
        Trials of the trimming search whose membership came from a region shortcut without the
        full trial update (``ComponentTrimResult.shortcut_trials``). Zero unless a region
        enables one, such as ``ConvexHullRegion(fast_trial_membership=True)``. A complete
        trimming search with a positive count relied on the shortcuts.
    trimming_rank_deficient_trials : int
        Trials of the trimming search that it rejected because their inside evidence cannot
        span a full-dimensional hull (``ComponentTrimResult.rank_deficient_trials``). Such a
        trial region is lower-dimensional, with zero measure, so a hull region cannot represent
        it. A rejected trial records no unavailable geometry and does not make the search
        incomplete. Zero when the iteration did not trim.
    leanness_rank_deficient_trials : int
        Individual leanness proposals that leanness rejected for the same reason. The count
        covers the iteration leanness only; the final leanness has its own record
        (``ComponentOptimizationResult.final_leanness``). Zero when no leanness ran.
    leanness_shortcut_trials : int
        Leanness trials whose membership came from a region shortcut without the full trial
        update, such as ``ConvexHullRegion(fast_trial_membership=True)``. A repeated trial that
        reuses such a membership counts again. Zero when no leanness ran or no region enables
        a shortcut. A complete leanness search with a positive count relied on the shortcuts.
    leanness_combined_updates : int or None
        Combined updates that the iteration leanness ran after its last exclusion: one per
        component with exact proposal masks and collected cuts, in component order, including
        an update whose check failed. Only ``defer_leanness_updates=True`` runs them. ``None``
        when the iteration ran no leanness.
    leanness_per_removal_updates : int or None
        Updates of the combined safe proposals of one rejected row and component that the
        iteration leanness ran, whatever their outcome, in a discarded deferred pass and in the
        repeated pass. ``None`` when the iteration ran no leanness.
    leanness_combined_update_fallbacks : int or None
        1 when a combined update failed its check, so the leanness pass repeated its exclusions
        with per-removal updates; else 0. ``None`` when the iteration ran no leanness.
    trimming_timings : TrimmingTimings | None
        Seconds of the propose, rank, and apply steps of the trimming search. ``None`` when
        the iteration did not trim or the trimming function does not report the steps, such
        as a custom trimmer. Iteration leanness is not included; its time is
        ``timings.leanness``.
    geometry_evidence : tuple[GeometryEvidence, ...]
        Boundary comparisons in component order. Empty means not processed. The comparison
        runs for an accepted exploration batch that can converge. Such a batch has convergence
        enabled, a completed trim, and purity at least ``exploration_purity``. The comparison
        also runs for every accepted exploration batch when ``save_geometry_change`` is True.
        Unavailable changes are ``None`` and cannot certify convergence.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...]
        Reasons trimming or leanness could not represent requested geometry.
        Nonempty evidence makes the trimming search incomplete. A rejected rank-deficient
        trial adds no reason, because its zero-measure region is well defined (see
        ``trimming_rank_deficient_trials``).
    """

    component_measure_before_trim: FloatArray = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    component_measure_after_trim: FloatArray = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    padding_samples: FloatArray | None = None
    sampling_box_before_trim: Box | None = None
    sampling_box_after_trim: Box | None = None
    candidate_regions_before_trim: tuple[object, ...] | None = None
    candidate_regions_after_trim: tuple[object, ...] | None = None
    trimming_diagnostics: tuple[CutDiagnostics, ...] = ()
    number_padding_samples_generated: int = 0
    number_padding_samples_used: int = 0
    number_shape_samples_used: int = 0
    sampler_proposals: int = 0
    sampler_batches: int = 0
    number_reused_samples: int = 0
    trimming_candidates_proposed: int = 0
    trimming_candidates_completed: int = 0
    trimming_diagnostics_generated: int = 0
    trimming_shortcut_trials: int = 0
    trimming_rank_deficient_trials: int = 0
    leanness_rank_deficient_trials: int = 0
    trimming_timings: TrimmingTimings | None = None
    geometry_evidence: tuple[GeometryEvidence, ...] = ()
    trimming_geometry_evidence: tuple[GeometryEvidence, ...] = ()
    leanness_shortcut_trials: int = 0
    leanness_combined_updates: int | None = None
    leanness_per_removal_updates: int | None = None
    leanness_combined_update_fallbacks: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ComponentFinalLeanness:
    """Work and evidence of the final leanness pass of one component SSO run.

    The final leanness runs once after the phase loops, under ``LeannessPolicy.ALWAYS`` or
    ``END_ONLY``, on the latest accepted evidence. Its work is not part of any iteration record.
    The sum of the iteration records and this record gives the leanness work of the run.

    Attributes
    ----------
    search_complete : bool
        False when a leanness proposal or update was unavailable, so the pass kept geometry
        that a complete search could have removed.
    shortcut_trials : int
        Leanness trials whose membership came from a region shortcut.
    rank_deficient_trials : int
        Leanness proposals rejected because their inside evidence cannot span a
        full-dimensional hull.
    combined_updates, per_removal_updates, combined_update_fallbacks : int
        Leanness update counts with the definitions of
        :class:`ComponentIterationRecord`.
    candidates_proposed, candidates_completed : int
        Proposed leanness cut descriptions and considered candidate cuts.
    diagnostics_generated : int
        Applied-cut diagnostic count, also when the history is not retained.
    trimming_diagnostics : tuple[CutDiagnostics, ...], default=()
        One description per applied cut when ``save_trimming_diagnostics`` is True.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...], default=()
        Reasons why the pass could not represent requested geometry. Nonempty evidence makes
        ``search_complete`` false.
    """

    search_complete: bool
    shortcut_trials: int
    rank_deficient_trials: int
    combined_updates: int
    per_removal_updates: int
    combined_update_fallbacks: int
    candidates_proposed: int
    candidates_completed: int
    diagnostics_generated: int
    trimming_diagnostics: tuple[CutDiagnostics, ...] = ()
    trimming_geometry_evidence: tuple[GeometryEvidence, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class SsoOptimizationResult(ImmutableArrayRecord):
    """Result fields common to box and component SSO: inputs, random state, options, and trace.

    Attributes
    ----------
    initial_design : Box or tuple of CandidateRegion
        Starting box of a numeric start, or the supplied regions of a region start.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    options : CommonSsoOptions
        Requested options: the validated options record of the call, unchanged. Edit it to
        configure a new run.
    effective_options : CommonSsoOptions or None, default=None
        Options that the run executed, from :meth:`CommonSsoOptions.effective_options`: the
        phase iteration limits and their total, the phase sample schedules, and the clipped
        initial growth rate are stated explicitly. ``options`` is the request;
        ``effective_options`` is what ran. The optimizers always fill it; ``None`` appears only
        in a hand-built result.
    evaluator_snapshot : object or None, default=None
        Value that ``CommonSsoOptions.evaluator_snapshot`` returned before the first batch,
        kept without a copy. ``None`` when the option is not set.
    operation_summary : SsoOperationSummary or None, default=None
        Evaluated rows and batches of each phase and the independent exhaustion, purity,
        convergence, invalid-batch, and incomplete-search facts of the run. The optimizers
        always fill it, also without retained history; ``None`` appears only in a hand-built
        result.
    finalization_timings : FinalizationTimings or None, default=None
        Seconds of the final processing after the phase loops, with the final leanness
        separate. ``None`` appears only in a hand-built result.
    elapsed_seconds : float or None, default=None
        Wall-clock seconds of the whole run, measured with :func:`time.perf_counter`: from the
        start of the run, after the first argument checks, to the end of final processing. It
        is at least the sum of the iteration totals plus ``finalization_timings.total``.
        ``None`` appears only in a hand-built result.
    initial_rng_state : Mapping[str, Any]
        ``bit_generator.state`` of the run's random number generator (RNG) before the first
        draw. A bit generator is the NumPy object that produces the raw random bits of a
        ``Generator``. Assign ``dict(initial_rng_state)`` to the ``state`` of a new bit
        generator of the recorded type and pass ``numpy.random.Generator(bit_generator)`` as
        ``rng`` to replay the run with the same inputs. The replay is exact only when every
        draw comes from that bit state. A sampler can spawn a child generator, as a SciPy
        quasi-Monte Carlo sampler does. Such a sampler draws from the seed sequence, which the
        bit state does not record. To replay such a run, pass a full copy of the generator made
        before the call, ``designoptpy.core.sampling.copy_generator(rng)``, or pass the same
        integer seed.
    iterations : tuple[SsoIterationRecord, ...]
        Iteration records in run order: exploration, then consolidation.
    has_useful_retained_evidence : bool, default=False
        True when the returned region, after final leanness, still contains at least one
        acceptable and useful evaluated row of the latest accepted evidence. Such a
        row is a witness. Box runs test the latest accepted batch; component runs test the
        latest trimming evidence without padding and shape rows, inside every returned
        component region. False when no witness remains or no batch was accepted. A run that
        evaluated a batch and keeps no witness reports ``no-valid-sample``.

    Notes
    -----
    A witness is sampled evidence. It does not prove that the region satisfies the
    requirements at unsampled designs. The check reuses rows already in memory, so it needs
    no model evaluation.
    """

    initial_design: Box | tuple[CandidateRegion, ...]
    design_space: Box
    options: CommonSsoOptions
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[SsoIterationRecord, ...]
    has_useful_retained_evidence: bool = field(default=False, kw_only=True)
    effective_options: CommonSsoOptions | None = field(default=None, kw_only=True)
    evaluator_snapshot: object | None = field(
        default=None, kw_only=True, metadata={"immutable": "opaque"}
    )
    operation_summary: SsoOperationSummary | None = field(default=None, kw_only=True)
    finalization_timings: FinalizationTimings | None = field(default=None, kw_only=True)
    elapsed_seconds: float | None = field(default=None, kw_only=True)


class SsoTerminationReason(StrEnum):
    """Reason a stochastic search stopped; this is not a feasibility proof.

    A run can meet several reasons at once, for example consolidation purity and a reached
    evaluation cap. ``termination_reasons`` of a result keeps every triggered reason in the
    priority order below, and ``termination_reason`` is the first one. The members are
    listed in that order:

    1. ``not-run``: the run evaluated no batch, so it returns its seed without evidence.
       This also holds when an evaluation cap refused the first batch. It also holds when a
       work limit stopped the run before its first evaluation. The stopping cause then
       follows in ``termination_reasons``.
    2. ``no-valid-sample``: the returned region has no supporting evaluated evidence. Either
       of two facts gives this reason. A consolidation sample had no row that is both
       acceptable and useful, which stops the run. Or the run evaluated a batch, and after
       final leanness the returned region keeps no acceptable and useful row of the latest
       accepted evidence (``has_useful_retained_evidence`` is False). A convergence or limit
       status would overstate a region without evidence. If no sampled design was acceptable
       in any iteration, a warning also asks the caller to check the initial design. A
       physically infeasible initial design typically causes this.
    3. ``consolidation-complete``: the last evaluated consolidation batch met
       ``consolidation_purity``. This is a sampled purity certificate of the final region,
       not a convergence of its geometry. It holds also with fixed consolidation
       iterations, where it does not stop the run. A fixed-iteration status then describes
       only the last batch: for a region of true purity ``p``, a batch of ``n`` independent
       uniform samples is pure with the probability ``p**n``. For example, ``p = 0.995``
       and ``n = 100`` give about 0.61, so this status can depend on the seed.
    4. ``exploration-converged``: exploration met its convergence criterion in a run
       without a consolidation phase. With a consolidation phase, consolidation decides
       the status.
    5. ``work-limit`` and ``geometry-unavailable``: a work budget stopped the run (sampler
       proposals or batches, trimming passes, or geometry work), or a
       trimming search was incomplete. ``geometry-unavailable`` means that requested growth,
       trimming, or leanness arithmetic could not preserve representable geometry; safe
       available work is retained, and no work budget need be exhausted. The reason that
       stopped the run comes first. An
       incomplete trim does not stop a run. A complete search could have changed the
       returned geometry, so these reasons precede every evaluation and iteration limit. An
       unavailable trimming search cannot certify convergence.
    6. ``evaluation-limit``: the run total reached ``maximum_function_evaluations``, or
       that cap refused a scheduled batch in either phase.
    7. ``consolidation-evaluation-limit``: in a run with a consolidation phase, the
       consolidation rows reached ``maximum_consolidation_evaluations``, or that cap refused
       a scheduled batch.
    8. ``exploration-evaluation-limit``: in a run without a consolidation phase, the
       exploration rows reached ``maximum_exploration_evaluations``, or that cap refused a
       scheduled batch. The exploration cap ends only exploration, so with a consolidation
       phase it does not name the run.
    9. ``iteration-limit``: no other reason applies.

    ``geometry-incomplete`` records that the last attempted exploration convergence
    comparison was unavailable. It is appended after the other reasons. It also replaces
    a lone ``iteration-limit`` as ``termination_reason``, because it says more than the end of a
    schedule. A diagnostic-only comparison under fixed iterations does not set this reason.

    A phase admits a scheduled batch only when the whole batch fits every remaining cap.
    Therefore up to one batch minus one row of a cap can stay unused. The row count alone
    then does not show that the cap stopped the work; the refusal fact does.
    """

    NOT_RUN = "not-run"
    NO_VALID_SAMPLE = "no-valid-sample"
    CONSOLIDATION_COMPLETE = "consolidation-complete"
    EXPLORATION_CONVERGED = "exploration-converged"
    WORK_LIMIT = "work-limit"
    GEOMETRY_UNAVAILABLE = "geometry-unavailable"
    EVALUATION_LIMIT = "evaluation-limit"
    CONSOLIDATION_EVALUATION_LIMIT = "consolidation-evaluation-limit"
    EXPLORATION_EVALUATION_LIMIT = "exploration-evaluation-limit"
    GEOMETRY_INCOMPLETE = "geometry-incomplete"
    ITERATION_LIMIT = "iteration-limit"


@dataclass(frozen=True, slots=True, kw_only=True)
class SsoOperationSummary:
    """Work counts and independent run facts of one SSO run.

    An evaluated batch is a batch whose rows reached the evaluator. A batch that an
    evaluation cap or a work limit stopped before evaluation is not an evaluated batch. A cap
    that is ``None`` is never exhausted.

    Attributes
    ----------
    total_evaluations, exploration_evaluations, consolidation_evaluations : int
        Evaluated design rows of the run and of each phase.
    exploration_iterations, consolidation_iterations : int
        Evaluated batches of each phase.
    total_budget_exhausted : bool
        ``total_evaluations`` reached ``maximum_function_evaluations``, or that cap refused a
        scheduled batch in either phase.
    exploration_budget_exhausted : bool
        ``exploration_evaluations`` reached ``maximum_exploration_evaluations``, or that cap
        refused an exploration batch.
    consolidation_budget_exhausted : bool
        ``consolidation_evaluations`` reached ``maximum_consolidation_evaluations``, or that cap
        refused a consolidation batch.
    exploration_iterations_exhausted, consolidation_iterations_exhausted : bool
        The evaluated batches of the phase reached its effective iteration limit
        (:meth:`CommonSsoOptions.phase_iterations`). A zero limit counts as exhausted.
    purity_satisfied : bool
        The last evaluated consolidation batch met ``consolidation_purity``. False for an
        invalid batch and for a run without an evaluated consolidation batch.
    converged_exploration : bool
        Exploration stopped at its convergence criterion.
    converged_consolidation : bool
        The purity test stopped consolidation early, which needs
        ``fixed_consolidation_iterations=False``.
    last_batch_invalid : bool
        The latest evaluated batch of either phase had no row that is both acceptable and
        useful. False for a run without an evaluated batch.
    trimming_search_incomplete : bool
        A trimming search of an iteration stopped at a work limit: the pass cap
        ``maximum_trimming_passes``, or, in a component search, a geometry work limit
        (evidence with status ``work-limit``). The built-in component trimmer reports a pass
        cap that refused a further requested pass (``ComponentTrimResult.stopped_at_pass_cap``).
        A custom component trimmer that does not report it counts as stopped at the pass cap
        when its search is incomplete and completed ``maximum_trimming_passes`` passes. A search
        that is incomplete only because of unavailable geometry does not set the flag;
        ``geometry-unavailable`` in ``termination_reasons`` records that fact. Final leanness
        is not an iteration search, so it does not set the flag.

    Notes
    -----
    The flags are independent facts. For example, a run with fixed consolidation iterations
    can meet the consolidation purity in its last batch and exhaust its consolidation
    iterations at the same time. A run status names one fact in a priority order, so
    ``termination_reasons`` can omit a fact that this record keeps. For example, the
    exploration cap names the run only without a consolidation phase, but
    ``exploration_budget_exhausted`` is set whenever the cap was reached or refused a batch.
    """

    total_evaluations: int
    exploration_evaluations: int
    consolidation_evaluations: int
    exploration_iterations: int
    consolidation_iterations: int
    total_budget_exhausted: bool
    exploration_budget_exhausted: bool
    consolidation_budget_exhausted: bool
    exploration_iterations_exhausted: bool
    consolidation_iterations_exhausted: bool
    purity_satisfied: bool
    converged_exploration: bool
    converged_consolidation: bool
    last_batch_invalid: bool
    trimming_search_incomplete: bool


@dataclass(frozen=True, slots=True, eq=False)
class BoxOptimizationResult(SsoOptimizationResult):
    """Final box candidate and its complete typed optimization trace.

    Attributes
    ----------
    candidate_box : Box
        Final candidate box, after the configured final leanness.
    options, effective_options : BoxSsoOptions
        Requested and executed box options (see :class:`SsoOptimizationResult`).
    iterations : tuple[BoxIterationRecord, ...]
        Iteration records in run order.
    termination_reason : SsoTerminationReason
        Run status. :class:`SsoTerminationReason` defines each status and how it follows from
        ``termination_reasons``.
    termination_reasons : tuple[SsoTerminationReason, ...]
        Every triggered stopping reason in the :class:`SsoTerminationReason` priority order.
        It keeps the stopping cause visible when a higher reason wins, for example the cap
        that refused the first batch of a ``not-run`` result.
    final_measure : float | None
        Returned geometry measured with useful fraction one, after leanness.
        ``None`` means unavailable; sampled objectives remain in the trace.
    """

    candidate_box: Box
    iterations: tuple[BoxIterationRecord, ...]
    termination_reason: SsoTerminationReason = SsoTerminationReason.ITERATION_LIMIT
    termination_reasons: tuple[SsoTerminationReason, ...] = (SsoTerminationReason.ITERATION_LIMIT,)
    final_measure: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ComponentOptimizationResult(SsoOptimizationResult):
    """Final component regions, layout, and complete typed optimization trace.

    Attributes
    ----------
    candidate_regions : tuple[object, ...]
        Final candidate regions in component order.
    component_indices : tuple[IntArray, ...]
        Zero-based design-variable indices for each candidate region, in the
        same component order as ``candidate_regions``.
    options, effective_options : ComponentSsoOptions
        Requested and executed component options (see :class:`SsoOptimizationResult`).
    iterations : tuple[ComponentIterationRecord, ...]
        Iteration records in run order.
    termination_reason : SsoTerminationReason
        Run status (see :class:`SsoTerminationReason`).
    termination_reasons : tuple[SsoTerminationReason, ...]
        Every triggered stopping reason, as in :class:`BoxOptimizationResult`.
    final_measure : float | None
        Product measure of returned regions after final leanness, when known.
    final_component_measure : FloatArray | None
        Returned component measures in layout order, when all are available. A region with
        ``estimate_measure`` gives the value of its entry in ``final_measure_estimates``, with
        the seed ``measure_options.seed + i`` of component ``i``. The ``measure`` property of
        a region always uses :data:`~designoptpy.sso.regions.MEASURE_ESTIMATION_SEED`, so for
        a component after the first it can differ from this value within the sampling error.
    final_measure_estimates : tuple[MeasureEstimate | None, ...]
        Measure evidence of each returned region, in layout order: the estimate with its
        sample count, seed, standard error, and Wilson intervals (see
        :class:`~designoptpy.sso.regions.MeasureEstimate`). ``None`` for a region without
        ``estimate_measure``, such as a box or hull region, which computes its measure
        exactly. Empty in a hand-built result.
    final_geometry_evidence : tuple[GeometryEvidence, ...]
        Boundary reconstruction status of each returned component. This is
        separate from a repeatable Monte Carlo measure estimate. Incomplete
        boundary work preserves the region and its available measure estimate.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...]
        Trimming and leanness failures retained across all executed iterations and the final
        leanness. An unavailable proposal leaves its trim incomplete. The run keeps the safe
        regions and continues.
    final_leanness : ComponentFinalLeanness or None
        Work and evidence of the final leanness pass, or ``None`` when it did not run (policy
        ``never``, or no accepted evidence).
    leanness_combined_updates, leanness_per_removal_updates : int or None
        Run totals of the leanness update counts: the sums over the iteration records and
        ``final_leanness``. ``None`` when no leanness ran.
    leanness_combined_update_fallbacks : int or None
        Run total of the leanness fallbacks, with the same rule.
    sampler_proposals, sampler_batches : int
        Sampler work of the whole run, summed in each sampler's declared units. A candidate
        sampler reports component-region membership tests; padding supplements report
        generated complete design rows; simple shape completion reports generated local
        rows. The totals include the work of an iteration that a sampling limit stopped,
        which has no iteration record.
    """

    candidate_regions: tuple[object, ...]
    component_indices: tuple[IntArray, ...]
    iterations: tuple[ComponentIterationRecord, ...]
    termination_reason: SsoTerminationReason = SsoTerminationReason.ITERATION_LIMIT
    termination_reasons: tuple[SsoTerminationReason, ...] = (SsoTerminationReason.ITERATION_LIMIT,)
    final_measure: float | None = None
    final_component_measure: FloatArray | None = None
    final_geometry_evidence: tuple[GeometryEvidence, ...] = ()
    trimming_geometry_evidence: tuple[GeometryEvidence, ...] = ()
    sampler_proposals: int = 0
    sampler_batches: int = 0
    final_measure_estimates: tuple[MeasureEstimate | None, ...] = ()
    final_leanness: ComponentFinalLeanness | None = None
    leanness_combined_updates: int | None = None
    leanness_per_removal_updates: int | None = None
    leanness_combined_update_fallbacks: int | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class CommonSsoOptions:
    """Options common to box and component SSO.

    Each field can be given as a keyword. Enum fields also accept the text of a member value.
    Purities, purity thresholds, and ``target_accepted_fraction`` are dimensionless values in
    ``[0, 1]``.

    Attributes
    ----------
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule that maps the good and the physical feasibility label to the acceptable and the
        useful label (see :class:`~designoptpy.core.RequirementSpace`).
    apply_leanness : LeannessPolicy, default=LeannessPolicy.ALWAYS
        When leanness runs.
    number_samples : int or tuple of int, default=100
        Sample schedule of both phases: positive rows per batch. A tuple is indexed by the
        zero-based phase iteration and repeats its last entry.
    exploration_samples, consolidation_samples : int or tuple of int or None, default=None
        Phase schedules with the same form. ``None`` uses ``number_samples``.
    growth_rate : float, default=0.1
        Initial growth rate, finite and nonnegative: one growth step moves each face outward by
        this fraction of the design-space width of its variable. With ``adaptive_growth=True``,
        the run clips it to ``[minimum_growth_rate, maximum_growth_rate]`` before the first
        growth.
    adaptive_growth : bool, default=True
        Update the growth rate once per exploration batch, right after the rollback decision:
        a rollback reduces the rate, and an accepted batch adapts it (see "Growth-rate
        adaptation" in the module docstring and :class:`GrowthRateUpdate`). False keeps
        ``growth_rate``.
    do_not_adapt_on_full_purity : bool, default=True
        Keep the rate after an accepted batch with purity one. A rollback still reduces the rate.
    minimum_growth_rate, maximum_growth_rate : float, default=0.0, 0.2
        Bounds of every executed rate under adaptive growth, finite, nonnegative, and ordered.
    minimum_purity_for_adaptation, maximum_purity_for_adaptation : float, default=0.001, 0.999
        Bounds of the purity that the growth policy receives, ordered. They keep the default
        ratio formulas away from singular endpoints. Adaptive growth requires the maximum to be
        below one.
    minimum_growth_factor, maximum_growth_factor : float, default=0.2, 1.5
        Bounds of the policy factor before the rate is clipped, finite, nonnegative, and
        ordered. A rollback multiplies the rate by ``min(0.5, minimum_growth_factor)``
        instead, or by 0.5 when ``minimum_growth_factor`` is zero, because a zero multiplier
        would prevent every later growth.
    target_accepted_fraction : float, default=0.7
        Target purity of the growth policy. Adaptive growth requires a positive value.
    minimum_purity_reset : float, default=0.15
        Under adaptive growth, an exploration batch with a lower purity rolls back. A batch
        without a viable row always rolls back.
    growth_adaptation : GrowthAdaptationStrategy or None, default=None
        Policy that returns the growth factor. ``None`` selects
        :func:`~designoptpy.sso.growth_rate_adaptation_volume`. Other built-ins are
        :func:`~designoptpy.sso.growth_rate_adaptation_linear` and
        :func:`~designoptpy.sso.growth_rate_adaptation_volume_conservative`. Batch tables and
        :func:`~designoptpy.sso.sso_stochastic_options` select them with the text ``linear``,
        ``volume``, or ``volume-conservative``; this field holds the function itself.
    trimming_orderer : TrimmingOrderStrategy or None, default=None
        Removal-order function of the trimming search. ``None`` selects
        :func:`~designoptpy.sso.trimming_order`.
    leanness_orderer : TrimmingOrderStrategy or None, default=None
        Removal-order function of the iteration and final leanness passes, independent of
        ``trimming_orderer``. It receives ``mode=leanness_order`` and may ignore it. ``None``
        selects :func:`~designoptpy.sso.trimming_order`.
    evaluator_snapshot : callable or None, default=None
        Function that records evaluator values in the result. The run calls it once, as
        ``evaluator_snapshot(evaluator)``, after input validation and before the first batch,
        also when no batch runs. The result keeps the return value without a copy in
        ``evaluator_snapshot``; the run copies no other evaluator state. An error of the
        function propagates. ``None`` records nothing. Batch tables have no text form for it;
        pass the function in the fixed options.
    maximum_iterations : int or None, default=None
        Total of the two phase iteration limits, at least 0. It only allocates the phase limits
        that are not given; ``None`` uses a total of 40. :meth:`phase_iterations` states the
        allocation rule.
    maximum_exploration_iterations, maximum_consolidation_iterations : int or None, default=None
        Explicit phase iteration limits, at least 0. ``None`` takes the limit from
        ``maximum_iterations``.
    maximum_function_evaluations : int or None, default=None
        Cap on the evaluated rows of the run, at least 0. ``None`` sets no cap. A phase admits
        a scheduled batch only when the whole batch fits every remaining evaluation cap;
        otherwise the phase stops, and ``evaluation-limit`` joins ``termination_reasons``.
        Whole batches keep the purity evidence of each iteration at its scheduled size; a
        truncated batch could accept a grown region from very few rows. So up to one batch
        minus one row of a cap can stay unused. Exploration can spend the whole cap; set
        ``maximum_exploration_evaluations`` to reserve consolidation work. Evaluation caps
        never change an iteration limit.
    maximum_exploration_evaluations, maximum_consolidation_evaluations : int or None, default=None
        Phase caps on newly evaluated rows, at least 0, with the same whole-batch rule. They
        never waive the run cap. ``None`` sets no cap. A stop at one of them reports
        ``consolidation-evaluation-limit``, or ``exploration-evaluation-limit`` in a run
        without a consolidation phase.
    fixed_exploration_iterations : bool, default=True
        Run every exploration iteration. False lets exploration stop at convergence: a
        completed trim, purity at least ``exploration_purity``, and an available geometry
        change at most ``exploration_geometry_tolerance``. Other stopping reasons and caps
        apply either way.
    fixed_consolidation_iterations : bool, default=True
        Run every consolidation iteration. False lets a valid consolidation batch with purity
        at least ``consolidation_purity`` stop the run.
    exploration_geometry_tolerance : float, default=0.01
        Largest normalized geometry change of a converged exploration batch, finite and
        nonnegative. Boxes compare endpoints; components compare their regions with
        :func:`~designoptpy.sso.regions.geometry.geometry_change`, which states the metric of
        each region type. A custom ``geometry_change`` option replaces the metric.
    exploration_purity : float, default=0.95
        Smallest purity of a converged exploration batch.
    consolidation_purity : float, default=1.0
        A valid consolidation batch with at least this purity skips ordinary trimming, also
        with fixed iterations. Iteration leanness still runs under ``LeannessPolicy.ALWAYS``,
        and the accepted rows remain evidence for final leanness and for reuse.
    maximum_trimming_passes : int or None, default=None
        Cap on the completed order and anchor passes of one trimming search, at least 1.
        ``None`` sets no cap. Every trimmer receives it as ``controls.maximum_passes``. With a
        cap, a trimmer must return ``passes_completed`` and ``search_complete`` evidence.
    performance_scoring : DeficitScoringPolicy, default=DeficitScoringPolicy()
        Policy that turns performance deficits into the ranking score. The labels come from
        the deficits directly, independent of this policy. The physical feasibility label needs
        no score, so there is no physical scoring policy.
    trimming_order : TrimmingOrderMode, default=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
        Removal order of the trimming search.
    leanness_order : TrimmingOrderMode, default=TrimmingOrderMode.SCORE_ASCENDING
        Removal order of the iteration and final leanness passes, independent of
        ``trimming_order``. Leanness runs one order, so ``SCORE_ASCENDING_THEN_DESCENDING``
        raises ``ValueError``.
    save_evaluated_samples, save_evaluation_metadata, save_design_score : bool, default=False
        Keep the iteration-record field of the same name.
    save_is_good_performance, save_is_physically_feasible : bool, default=False
        Keep the iteration-record label of the same name.
    save_is_acceptable, save_is_useful : bool, default=False
        Keep the iteration-record label of the same name.
    save_evaluation : bool, default=False
        Keep the complete :class:`~designoptpy.core.DesignEvaluation`, the only record of the
        raw deficits, and also ``evaluation_metadata``.
    save_geometry_change : bool, default=False
        Compute and record the geometry comparison of every accepted exploration batch, also
        under fixed iterations and, in component runs, for batches that cannot converge. Box
        runs record it in ``BoxIterationRecord.geometry_change`` and component runs in
        ``ComponentIterationRecord.geometry_evidence``. It changes no decision. Tradeoff:
        component comparisons can solve linear programs or build corner partitions, so they
        cost time. The first accepted batch of a numeric component seed has no earlier
        regions, so it has no comparison.
    logging_level : int, str, or None, default="info"
        Lowest severity of the progress records that the run writes. A severity is the
        importance number of a :mod:`logging` record, such as ``logging.INFO`` (20). Give the
        integer or a level name, such as ``"debug"`` or ``"warning"``, matched under the
        choice-name rule of :mod:`designoptpy.core.choices`. ``None`` and ``"off"`` disable
        every record, including warnings. The threshold changes no search decision or result.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain. Real-valued fields
        reject Booleans.

    Notes
    -----
    Retention flags default to False to keep traces compact.

    The convergence tests of ``fixed_exploration_iterations`` and
    ``fixed_consolidation_iterations`` read finite samples only. They describe this evidence,
    not the requirements at unsampled designs.

    A run writes progress records to the ``designoptpy.sso.box`` or
    ``designoptpy.sso.component`` logger. Each iteration writes its label counts at DEBUG after
    it labels its sample, and its purity and measure at INFO after it records the iteration.
    An iteration that a limit stops before it is recorded writes no INFO record. WARNING
    records report three conditions:

    1. An iteration keeps the prior geometry because its sample is unsuitable for trimming.
    2. A run ends with an invalid sample after no iteration found an acceptable design.
    3. In component runs only, a candidate or shape sampler raises ``SamplingLimitError``.

    The sampler-cap check before sampling stops a component run without a record. The library
    adds no log handlers, as the :mod:`logging` convention for libraries asks, so the
    application decides what is displayed. By default, Python displays only WARNING and higher
    records. Call ``logging.basicConfig(level=logging.INFO)`` to display the INFO records.
    """

    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2
    apply_leanness: LeannessPolicy = LeannessPolicy.ALWAYS
    number_samples: Schedule = 100
    exploration_samples: Schedule | None = None
    consolidation_samples: Schedule | None = None
    growth_rate: float = 0.1
    adaptive_growth: bool = True
    do_not_adapt_on_full_purity: bool = True
    minimum_growth_rate: float = 0.0
    maximum_growth_rate: float = 0.2
    minimum_purity_for_adaptation: float = 0.001
    maximum_purity_for_adaptation: float = 0.999
    minimum_growth_factor: float = 0.2
    maximum_growth_factor: float = 1.5
    target_accepted_fraction: float = 0.7
    minimum_purity_reset: float = 0.15
    exploration_geometry_tolerance: float = 1e-2
    exploration_purity: float = 0.95
    consolidation_purity: float = 1.0
    maximum_iterations: int | None = None
    maximum_function_evaluations: int | None = None
    maximum_exploration_evaluations: int | None = None
    maximum_consolidation_evaluations: int | None = None
    maximum_trimming_passes: int | None = None
    performance_scoring: DeficitScoringPolicy = field(default_factory=DeficitScoringPolicy)
    maximum_exploration_iterations: int | None = None
    maximum_consolidation_iterations: int | None = None
    fixed_exploration_iterations: bool = True
    fixed_consolidation_iterations: bool = True
    trimming_order: TrimmingOrderMode = TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING
    leanness_order: TrimmingOrderMode = TrimmingOrderMode.SCORE_ASCENDING
    growth_adaptation: GrowthAdaptationStrategy | None = None
    trimming_orderer: TrimmingOrderStrategy | None = None
    leanness_orderer: TrimmingOrderStrategy | None = None
    evaluator_snapshot: EvaluatorSnapshot | None = None
    # Retention controls; each one retains one iteration-record field.
    save_evaluated_samples: bool = False
    save_evaluation_metadata: bool = False
    save_design_score: bool = False
    save_is_good_performance: bool = False
    save_is_physically_feasible: bool = False
    save_is_acceptable: bool = False
    save_is_useful: bool = False
    save_evaluation: bool = False
    save_geometry_change: bool = False
    logging_level: int | str | None = "info"

    def __post_init__(self) -> None:
        """Validate the fields, convert enum text to members, and store schedules as tuples."""
        if not isinstance(self.performance_scoring, DeficitScoringPolicy):
            raise TypeError("performance_scoring must be DeficitScoringPolicy")
        # A text or other value would pass here and fail only at the first growth update, or
        # be ignored without adaptive growth. Batch tables map the policy names to functions.
        if self.growth_adaptation is not None and not callable(self.growth_adaptation):
            raise TypeError("growth_adaptation must be callable or None")
        if self.evaluator_snapshot is not None and not callable(self.evaluator_snapshot):
            raise TypeError("evaluator_snapshot must be callable or None")
        object.__setattr__(
            self,
            "requirement_space",
            _coerce_enum(self.requirement_space, RequirementSpace, "requirement_space"),
        )
        object.__setattr__(
            self,
            "apply_leanness",
            _coerce_enum(self.apply_leanness, LeannessPolicy, "apply_leanness"),
        )
        object.__setattr__(
            self,
            "trimming_order",
            _coerce_enum(self.trimming_order, TrimmingOrderMode, "trimming_order"),
        )
        object.__setattr__(
            self,
            "leanness_order",
            _coerce_enum(self.leanness_order, TrimmingOrderMode, "leanness_order"),
        )
        # Leanness runs one pass with one order, so a two-order mode has no meaning there.
        if self.leanness_order is TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING:
            raise ValueError(
                "leanness_order must give one order: score-ascending, score-descending, or random"
            )
        # A Boolean passes the range checks as 1 or 0, so it is rejected first.
        for name in (
            "growth_rate",
            "minimum_growth_rate",
            "maximum_growth_rate",
            "minimum_purity_for_adaptation",
            "maximum_purity_for_adaptation",
            "minimum_growth_factor",
            "maximum_growth_factor",
            "target_accepted_fraction",
            "minimum_purity_reset",
            "exploration_geometry_tolerance",
            "exploration_purity",
            "consolidation_purity",
        ):
            if isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f"{name} must be a real number, not a Boolean")
        for name in ("growth_rate", "minimum_growth_rate", "maximum_growth_rate"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.minimum_growth_rate > self.maximum_growth_rate:
            raise ValueError("minimum_growth_rate must not exceed maximum_growth_rate")
        for name in (
            "minimum_purity_for_adaptation",
            "maximum_purity_for_adaptation",
            "target_accepted_fraction",
            "minimum_purity_reset",
            "consolidation_purity",
            "exploration_purity",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.minimum_purity_for_adaptation > self.maximum_purity_for_adaptation:
            raise ValueError(
                "minimum_purity_for_adaptation must not exceed maximum_purity_for_adaptation"
            )
        if self.minimum_growth_factor > self.maximum_growth_factor:
            raise ValueError("minimum_growth_factor must not exceed maximum_growth_factor")
        for name in ("minimum_growth_factor", "maximum_growth_factor"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not np.isfinite(self.exploration_geometry_tolerance) or (
            self.exploration_geometry_tolerance < 0
        ):
            raise ValueError("exploration_geometry_tolerance must be finite and nonnegative")
        if self.target_accepted_fraction == 0 and self.adaptive_growth:
            raise ValueError("target_accepted_fraction must be positive for adaptive growth")
        if self.maximum_purity_for_adaptation == 1 and self.adaptive_growth:
            raise ValueError("maximum_purity_for_adaptation must be below one for adaptive growth")
        for name in (
            "maximum_iterations",
            "maximum_function_evaluations",
            "maximum_exploration_evaluations",
            "maximum_consolidation_evaluations",
            "maximum_trimming_passes",
            "maximum_exploration_iterations",
            "maximum_consolidation_iterations",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if self.maximum_trimming_passes == 0:
            raise ValueError("maximum_trimming_passes must be positive or None")
        for name in (
            "adaptive_growth",
            "do_not_adapt_on_full_purity",
            "fixed_exploration_iterations",
            "fixed_consolidation_iterations",
            "save_evaluated_samples",
            "save_evaluation_metadata",
            "save_design_score",
            "save_is_good_performance",
            "save_is_physically_feasible",
            "save_is_acceptable",
            "save_is_useful",
            "save_evaluation",
            "save_geometry_change",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        _resolve_logging_level(self.logging_level)
        for name in ("number_samples", "exploration_samples", "consolidation_samples"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, int):
                object.__setattr__(self, name, tuple(value))
        _validate_schedule(self.number_samples, "number_samples", positive=True)
        if self.exploration_samples is not None:
            _validate_schedule(self.exploration_samples, "exploration_samples", positive=True)
        if self.consolidation_samples is not None:
            _validate_schedule(self.consolidation_samples, "consolidation_samples", positive=True)

    def sample_count(self, phase: OptimizationPhase, iteration: int) -> int:
        """Return the sample count of one zero-based phase iteration.

        Parameters
        ----------
        phase : OptimizationPhase
            Phase whose schedule applies.
        iteration : int
            Zero-based iteration index within the phase, at least 0.

        Returns
        -------
        int
            Positive sample count. A tuple schedule repeats its last entry.

        Raises
        ------
        ValueError
            If ``iteration`` is negative.
        """
        schedule = (
            self.exploration_samples
            if phase is OptimizationPhase.EXPLORATION
            else self.consolidation_samples
        )
        return _schedule_value(self.number_samples if schedule is None else schedule, iteration)

    def allows_logging(self, severity: int) -> bool:
        """Return whether the ``logging_level`` threshold admits a record of one severity.

        Parameters
        ----------
        severity : int
            Standard :mod:`logging` severity of the record to test.

        Returns
        -------
        bool
            True when ``logging_level`` is enabled and ``severity`` is at least its
            threshold. False when ``logging_level`` is ``None`` or ``"off"``.

        Notes
        -----
        This test only selects the records that the run writes. The logger level and the
        application handlers still decide which written records are displayed.
        """
        threshold = _resolve_logging_level(self.logging_level)
        return threshold is not None and severity >= threshold

    def phase_iterations(self) -> tuple[int, int]:
        """Return the executed exploration and consolidation iteration limits.

        An explicit phase limit takes precedence over ``maximum_iterations``, as every phase
        setting does over its generic setting:

        1. Two explicit phase limits are used as given. ``maximum_iterations`` does not take
           part, so the run executes their sum, also when a given total differs.
        2. Otherwise, the total (``None`` uses 40) allocates each missing phase limit. Without
           explicit phase limits, exploration receives ``total // 2`` and consolidation the
           remainder. With one explicit limit, the other phase receives
           ``max(0, total - explicit limit)``.

        Evaluation caps do not take part; they only stop a phase whose next whole batch does
        not fit. So ``maximum_iterations`` and ``maximum_function_evaluations`` can be given
        together, for example at most 40 iterations and at most 1000 rows.

        Returns
        -------
        exploration, consolidation : tuple of int
            Nonnegative phase iteration limits.

        Notes
        -----
        One precedence rule for all phase settings is easier to apply than a special case, so
        a total that disagrees with explicit phase limits does not raise.
        """
        exploration = self.maximum_exploration_iterations
        consolidation = self.maximum_consolidation_iterations
        if exploration is not None and consolidation is not None:
            return exploration, consolidation
        total = self.maximum_iterations
        if total is None:
            total = _DEFAULT_TOTAL_ITERATIONS
        if exploration is None and consolidation is None:
            exploration = total // 2
            return exploration, total - exploration
        if exploration is None:
            assert consolidation is not None
            return max(0, total - consolidation), consolidation
        return exploration, max(0, total - exploration)

    def effective_options(self) -> Self:
        """Return the options that a run executes, with every derived setting stated.

        A run derives some settings from others when it starts. This method applies the same
        rules and returns a validated record of the same class:

        1. The phase iteration limits are those of :meth:`phase_iterations`.
        2. ``maximum_iterations`` is the sum of the two phase limits.
        3. ``exploration_samples`` and ``consolidation_samples`` are the phase schedules: the
           phase setting, or ``number_samples`` when the phase has none. A schedule keeps its
           stored form, an integer or a tuple.
        4. ``number_samples`` becomes ``c`` when both phase schedules state one constant count
           ``c``, each as the integer ``c`` or the one-entry tuple ``(c,)``. Otherwise it keeps
           its value.
        5. With ``adaptive_growth=True``, ``growth_rate`` is clipped to
           ``[minimum_growth_rate, maximum_growth_rate]``, as the run clips its first rate.

        Every other field keeps its value, and a function keeps its identity.

        Returns
        -------
        Self
            New record of the same options class, validated by its ``__post_init__``. Resolving
            the result again gives an equal record, so the rules are idempotent.

        Notes
        -----
        The effective record is a record, not a template for a new run: its explicit phase
        limits and phase schedules take precedence over a later edit of ``maximum_iterations``
        or ``number_samples``. To configure a new run, edit the requested options.

        Rule 4 restates only one constant count. A schedule with several entries has no single
        count to restate, and the phase fields already state every executed schedule, so no
        executed setting is lost. :class:`ComponentSsoOptions` needs no extra rule for its
        shape types: a set ``shape_type`` already replaces both phase shape types when the
        record is created.

        Examples
        --------
        >>> effective = BoxSsoOptions(maximum_iterations=7, growth_rate=0.5).effective_options()
        >>> effective.maximum_exploration_iterations, effective.maximum_consolidation_iterations
        (3, 4)
        >>> effective.number_samples, effective.exploration_samples, effective.growth_rate
        (100, 100, 0.2)
        """
        exploration, consolidation = self.phase_iterations()
        exploration_samples = self._phase_schedule(OptimizationPhase.EXPLORATION)
        consolidation_samples = self._phase_schedule(OptimizationPhase.CONSOLIDATION)
        counts = {_constant_count(exploration_samples), _constant_count(consolidation_samples)}
        common = counts.pop() if len(counts) == 1 else None
        growth_rate = (
            float(np.clip(self.growth_rate, self.minimum_growth_rate, self.maximum_growth_rate))
            if self.adaptive_growth
            else self.growth_rate
        )
        return replace(
            self,
            maximum_exploration_iterations=exploration,
            maximum_consolidation_iterations=consolidation,
            maximum_iterations=exploration + consolidation,
            exploration_samples=exploration_samples,
            consolidation_samples=consolidation_samples,
            number_samples=self.number_samples if common is None else common,
            growth_rate=growth_rate,
        )

    def _phase_schedule(self, phase: OptimizationPhase) -> Schedule:
        """Return the schedule of ``phase``, or ``number_samples`` when the phase has none."""
        schedule = (
            self.exploration_samples
            if phase is OptimizationPhase.EXPLORATION
            else self.consolidation_samples
        )
        return self.number_samples if schedule is None else schedule


@dataclass(frozen=True, kw_only=True, slots=True)
class BoxSsoOptions(CommonSsoOptions):
    """Options of box SSO, in addition to :class:`CommonSsoOptions`.

    A ``None`` strategy selects the built-in function that its entry names.

    Attributes
    ----------
    trimming_slack : float, default=0.5
        Position of a new face between the nearest viable coordinate (0) and the removed
        coordinate (1), in ``[0, 1]``.
    trimming_passes : TrimmingPasses, default=TrimmingPasses.FULL
        Removal-order and anchor passes of the trimming search; see :class:`TrimmingPasses`
        for the work-versus-geometry tradeoff.
    measure : Callable[[Box, float | None], float] or None, default=None
        Box measure, called as ``measure(box, fraction)`` with a fraction in ``[0, 1]``; it
        returns a finite nonnegative value. Ordinary measurement passes the useful fraction.
        Trimming passes the viable fraction; :func:`~designoptpy.sso.trim_box` (``measure``)
        explains this choice and the call cost of a function other than the default.
        Leanness passes the useful fraction inside its box, or ``None`` when the lean box holds
        no row: no rows give no information, and a zero would state an empty box. ``None``
        selects :func:`~designoptpy.sso.box_measure_volume`.
    sampler : Callable[[Box, int, numpy.random.Generator], FloatArray] or None, default=None
        Box sampler that returns a finite array of shape ``(n_samples, box.dimension)``.
        ``None`` selects uniform sampling (:func:`~designoptpy.sso.sample_box`).
    trimmer : BoxTrimmingStrategy or None, default=None
        Function that trims the candidate box. ``None`` selects
        :func:`~designoptpy.sso.trim_box`.
    geometry_change : Callable[[Box, Box], float] or None, default=None
        Exploration convergence metric, called as ``geometry_change(previous, current)`` with
        the accepted box before and after one batch. It must return a finite nonnegative real
        scalar; box SSO raises ``ValueError`` otherwise. ``None`` uses the largest endpoint
        change in unit coordinates of the design space. The metric runs for every accepted
        exploration batch when ``fixed_exploration_iterations`` is False or
        ``save_geometry_change`` is True. Pass extra settings with a closure or
        :func:`functools.partial`.
    save_candidate_box_before_trim, save_candidate_box_after_trim : bool, default=False
        Keep ``BoxIterationRecord.box_before_trim`` or ``box_after_trim``.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.

    Notes
    -----
    Unit coordinates divide each endpoint change by the design-space width of its variable,
    so one tolerance applies to variables with different units. A custom metric can state
    convergence in problem terms, for example a relative volume change.
    """

    trimming_slack: float = 0.5
    trimming_passes: TrimmingPasses = TrimmingPasses.FULL
    measure: Callable[[Box, float | None], float] | None = None
    sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None
    trimmer: BoxTrimmingStrategy | None = None
    geometry_change: Callable[[Box, Box], float] | None = None
    save_candidate_box_before_trim: bool = False
    save_candidate_box_after_trim: bool = False

    def __post_init__(self) -> None:
        """Validate the fields and convert enum text to members."""
        super(BoxSsoOptions, self).__post_init__()
        object.__setattr__(
            self,
            "trimming_passes",
            _coerce_enum(self.trimming_passes, TrimmingPasses, "trimming_passes"),
        )
        if isinstance(self.trimming_slack, (bool, np.bool_)):
            raise TypeError("trimming_slack must be a real number, not a Boolean")
        if not 0 <= self.trimming_slack <= 1:
            raise ValueError("trimming_slack must lie in [0, 1]")
        if self.geometry_change is not None and not callable(self.geometry_change):
            raise TypeError("geometry_change must be callable or None")
        for name in (
            "save_candidate_box_before_trim",
            "save_candidate_box_after_trim",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")


@dataclass(frozen=True, kw_only=True, slots=True)
class ComponentSsoOptions(CommonSsoOptions):
    """Options of component SSO, in addition to :class:`CommonSsoOptions`.

    Component SSO trims one candidate region per component. Two kinds of rows supplement the
    evaluated batch in a trim, without model evaluation. Padding rows are generated designs
    that trimming treats as acceptable but not useful. Shape rows describe the boundaries of
    the component regions (see :class:`ShapeType`). A schedule has the form of
    ``number_samples``: an integer, or a tuple whose last entry repeats. A ``None`` strategy
    selects the built-in function that its entry names.

    Attributes
    ----------
    minimum_padding, maximum_padding : int or tuple of int or None, default=None
        Smallest and largest number of padding rows per iteration, as nonnegative schedules.
        The run truncates the padding rows of the candidate sampler to the maximum and adds
        rows from ``padding_sampler`` up to the minimum. ``None`` means no minimum or no
        maximum. Every resolved minimum entry, including the repeated tails, must not exceed
        the maximum entry.
    maximum_sampler_evaluations : int or None, default=None
        Proposal cap of each candidate-sampler call, at least 1, passed as
        ``SamplingControls.maximum_evaluations``. A proposal is one candidate-region membership
        test, not a model evaluation. The same cap applies to each call that completes shape
        rows. Before each call, component SSO stops with ``work-limit`` when the scheduled
        sample count times the number of components exceeds the cap. A rejection sampler that
        reaches the cap, or its batch limit, raises ``SamplingLimitError``; component SSO then also
        stops with ``work-limit`` and keeps the completed iterations. ``None`` sets no cap.
    use_padding : bool, default=True
        Use the padding rows in component trimming. False uses none.
    use_shape_samples_exploration, use_shape_samples_consolidation : bool, default=True
        Add shape rows to the trimming rows of the phase.
    shape_samples_useful_exploration, shape_samples_useful_consolidation : bool, default=False
        Treat the shape rows of the phase as viable anchors of the trimming search. Shape rows
        never protect geometry in iteration or final leanness.
    shape_type : ShapeType or None, default=None
        Shape-row construction of both phases. A value replaces both phase choices when the
        record is created. ``None`` keeps the phase choices.
    shape_type_exploration : ShapeType, default=ShapeType.ADVANCED
        Shape-row construction of exploration.
    shape_type_consolidation : ShapeType, default=ShapeType.SIMPLE
        Shape-row construction of consolidation.
    reuse_previous_samples : bool, default=False
        Consolidation trims with earlier evaluated rows as well as its own batch. The reused
        rows are the last accepted exploration batch and every earlier accepted consolidation
        batch, so they accumulate. Reuse adds no model evaluation.
    maximum_reused_samples : int or None, default=None
        Nonnegative cap on the reused rows of one consolidation iteration. Before it appends
        its batch, consolidation keeps only the newest ``maximum_reused_samples`` reused rows.
        ``None`` keeps them all. The cap bounds the trimming rows, so the trim cost of an
        iteration stops growing with the iteration index. Fewer reused rows give each cut and
        each leanness and witness check less evidence, so the regions, the record counts, and
        the final status can change: this trades solution quality for speed. The iteration
        records keep every evaluated row; ``number_reused_samples`` counts the kept reused rows.
    save_padding_samples : bool, default=False
        Keep ``ComponentIterationRecord.padding_samples``.
    save_sampling_box_before_trim, save_sampling_box_after_trim : bool, default=False
        Keep the iteration-record sampling box of the same name.
    save_candidate_regions_before_trim, save_candidate_regions_after_trim : bool, default=False
        Keep the iteration-record regions of the same name.
    trimming_passes : TrimmingPasses, default=TrimmingPasses.REDUCED
        Removal-order and anchor passes of the trimming search; see :class:`TrimmingPasses`
        for the work-versus-geometry tradeoff.
    candidate_sampler : ComponentSamplingStrategy or None, default=None
        Function that returns the candidate designs and padding rows. ``None`` selects
        :func:`~designoptpy.sso.sample_individual_feasible`.
    padding_sampler : callable or None, default=None
        Function ``padding_sampler(box, n_rows, rng)`` that returns ``n_rows`` padding rows
        inside the combined sampling box. ``None`` selects :func:`~designoptpy.sso.sample_box`.
    shape_sampler : ComponentShapeStrategy or None, default=None
        Function that returns shape rows. ``None`` selects
        :func:`~designoptpy.sso.sample_component_shapes`.
    candidate_factories : CandidateRegionFactory, tuple of them, or None, default=None
        One shared factory, or one per component, that creates the region of a numeric initial
        design (see :class:`CandidateRegionFactory`). Bind region settings, such as trimming
        options, in the factory, for example with :func:`functools.partial`: the returned region
        owns its initialization and trimming methods. A list becomes a tuple. ``None`` creates a
        :class:`~designoptpy.sso.regions.PlanarRegion` with default settings.
    trimmer : ComponentTrimmingStrategy or None, default=None
        Function that trims the component regions. ``None`` selects
        :func:`~designoptpy.sso.trim_components`.
    optimal_choice : OptimalComponentChoiceStrategy or None, default=None
        Rule that chooses the best complete trimming pass. ``None`` selects
        :func:`~designoptpy.sso.choose_component_trim_result` with its default criteria.
    cut_cost : CutCostStrategy or None, default=None
        Ranking of the cuts proposed within one component; larger is preferred. ``None``
        selects :func:`~designoptpy.sso.preserve_viable_cut_cost`.
    component_choice : ComponentChoiceStrategy or None, default=None
        Ranking of the best cuts of different components; larger is preferred. ``None``
        selects :func:`~designoptpy.sso.balanced_component_choice`.
    geometry_change : callable or None, default=None
        Exploration convergence metric, called as ``geometry_change(previous,
        current)`` with the accepted region tuples before and after one batch. It must return
        a finite nonnegative real scalar; component SSO raises ``ValueError`` otherwise.
        Exploration converges only when this value is at most
        ``exploration_geometry_tolerance``. ``None`` compares each component with
        :func:`~designoptpy.sso.regions.geometry_change_evidence`. A custom metric can state
        convergence in problem terms and needs no comparison work. The metric runs only when
        the batch can converge or ``save_geometry_change`` is true.
    geometry_work : GeometryWorkPolicy, default=GeometryWorkPolicy()
        Work limits (comparison cells, planar combinations, and solves) and the rounding
        precision of geometric comparisons. They apply to convergence, the final geometry
        evidence, and the containment check of a custom trimmer result.
    measure_options : MeasureOptions, default=MeasureOptions()
        Monte Carlo measure policy of every component measurement of the run: the initial,
        grown, trimmed, lean, and final regions, and the measures inside the built-in trimmer.
        A region with ``estimate_measure`` (planar and corner regions) is measured with it;
        another region gives its exact ``measure``. Component ``i`` (zero-based) uses the seed
        ``measure_options.seed + i``, so the components draw independent samples. The default
        reproduces the ``measure`` property for component 0; components after the first then
        differ from the property within the sampling error. A custom trimmer receives the
        options in ``ComponentTrimmingControls.measure_options``. Batch tables have no text
        form for it; pass a :class:`~designoptpy.sso.regions.MeasureOptions` in the fixed
        options.
    save_trimming_diagnostics : bool, default=False
        Keep one cut description per applied trimming and leanness cut in each iteration
        record. Memory grows with the number of applied cuts and the size of their geometry.
        The work and completion counts are kept either way.
    defer_leanness_updates : bool, default=False
        If true, leanness applies the cuts of a region with exact proposal masks (planar
        regions, and corner regions without anchor detachment) in one update per component
        and pass, not in one update per removed row. The masks decide the same cuts, and every
        evaluated row keeps its membership. Region updates then fall from one per removed row
        and component to one per component, which saves most of the leanness time when many
        rows are not useful. Tradeoff: the redundancy count advances once per pass, so the
        detailed redundancy proof runs less often and a region can keep redundant cuts longer.
        The stored cuts, the evidence rows, and the Monte Carlo sample count of the measure
        can differ, so the measures and later iterations can differ. Each combined update is
        checked: it must be available, and the starting members inside the updated region must
        be exactly the rows that the masks keep. The first failed check makes the pass repeat
        its exclusions with one update per row and component from the same starting regions,
        which can fall back to the first safe cut of a row; the records count the fallback in
        ``leanness_combined_update_fallbacks``. Other regions keep one update per row.
    fast_leanness_diagnostics : bool, default=False
        With ``save_trimming_diagnostics``, leanness builds the region of each retained cut of
        a planar region as a trial copy without the detailed redundancy proof, as trimming
        does for its trial copies. The regions of the search stay the same when every proof
        completes. Tradeoff: a stored diagnostic measure can differ slightly, because the copy
        can keep a redundant cut. A diagnostic copy whose update is unavailable makes the
        search incomplete, and the copy geometry differs, so ``trimming_search_complete`` can
        differ in rare floating-point cases. Corner regions keep their detailed pruning, so the
        option does not apply to them.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    minimum_padding: Schedule | None = None
    maximum_padding: Schedule | None = None
    maximum_sampler_evaluations: int | None = None
    use_padding: bool = True
    use_shape_samples_exploration: bool = True
    use_shape_samples_consolidation: bool = True
    shape_samples_useful_exploration: bool = False
    shape_samples_useful_consolidation: bool = False
    shape_type: ShapeType | None = None
    shape_type_exploration: ShapeType = ShapeType.ADVANCED
    shape_type_consolidation: ShapeType = ShapeType.SIMPLE
    reuse_previous_samples: bool = False
    maximum_reused_samples: int | None = None
    save_padding_samples: bool = False
    save_sampling_box_before_trim: bool = False
    save_sampling_box_after_trim: bool = False
    save_candidate_regions_before_trim: bool = False
    save_candidate_regions_after_trim: bool = False
    trimming_passes: TrimmingPasses = TrimmingPasses.REDUCED
    candidate_sampler: ComponentSamplingStrategy | None = None
    padding_sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None
    shape_sampler: ComponentShapeStrategy | None = None
    candidate_factories: CandidateRegionFactory | tuple[CandidateRegionFactory, ...] | None = None
    trimmer: ComponentTrimmingStrategy | None = None
    optimal_choice: OptimalComponentChoiceStrategy | None = None
    cut_cost: CutCostStrategy | None = None
    component_choice: ComponentChoiceStrategy | None = None
    geometry_change: (
        Callable[[tuple[CandidateRegion, ...], tuple[CandidateRegion, ...]], float] | None
    ) = None
    geometry_work: GeometryWorkPolicy = field(default_factory=GeometryWorkPolicy)
    measure_options: MeasureOptions = field(default_factory=MeasureOptions)
    save_trimming_diagnostics: bool = False
    defer_leanness_updates: bool = False
    fast_leanness_diagnostics: bool = False

    def __post_init__(self) -> None:
        """Validate the fields, convert enum text, and store schedules and factories as tuples.

        The checks keep the sampler controls consistent; they do not certify that rejection
        sampling can fill a requested sample.
        """
        super(ComponentSsoOptions, self).__post_init__()
        if not isinstance(self.geometry_work, GeometryWorkPolicy):
            raise TypeError("geometry_work must be GeometryWorkPolicy")
        if not isinstance(self.measure_options, MeasureOptions):
            raise TypeError("measure_options must be MeasureOptions")
        if self.geometry_change is not None and not callable(self.geometry_change):
            raise TypeError("geometry_change must be callable or None")
        object.__setattr__(
            self,
            "trimming_passes",
            _coerce_enum(self.trimming_passes, TrimmingPasses, "trimming_passes"),
        )
        for name in ("minimum_padding", "maximum_padding"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, int):
                object.__setattr__(self, name, tuple(value))
        if self.minimum_padding is not None:
            _validate_schedule(self.minimum_padding, "minimum_padding")
        if self.maximum_padding is not None:
            _validate_schedule(self.maximum_padding, "maximum_padding")
            minimum_values = (
                (self.minimum_padding,)
                if isinstance(self.minimum_padding, int)
                else self.minimum_padding or (0,)
            )
            maximum_values = (
                (self.maximum_padding,)
                if isinstance(self.maximum_padding, int)
                else self.maximum_padding
            )
            for index in range(max(len(minimum_values), len(maximum_values))):
                if (
                    minimum_values[min(index, len(minimum_values) - 1)]
                    > maximum_values[min(index, len(maximum_values) - 1)]
                ):
                    raise ValueError("minimum_padding must not exceed maximum_padding")
        if self.maximum_sampler_evaluations is not None and (
            isinstance(self.maximum_sampler_evaluations, bool)
            or not isinstance(self.maximum_sampler_evaluations, int)
            or self.maximum_sampler_evaluations <= 0
        ):
            raise ValueError("maximum_sampler_evaluations must be a positive integer or None")
        if self.maximum_reused_samples is not None and (
            isinstance(self.maximum_reused_samples, bool)
            or not isinstance(self.maximum_reused_samples, int)
            or self.maximum_reused_samples < 0
        ):
            raise ValueError("maximum_reused_samples must be a nonnegative integer or None")
        for name in (
            "use_padding",
            "use_shape_samples_exploration",
            "use_shape_samples_consolidation",
            "shape_samples_useful_exploration",
            "shape_samples_useful_consolidation",
            "reuse_previous_samples",
            "save_padding_samples",
            "save_trimming_diagnostics",
            "save_sampling_box_before_trim",
            "save_sampling_box_after_trim",
            "save_candidate_regions_before_trim",
            "save_candidate_regions_after_trim",
            "defer_leanness_updates",
            "fast_leanness_diagnostics",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        factories = self.candidate_factories
        if factories is not None and not callable(factories):
            if not isinstance(factories, (tuple, list)) or not all(
                callable(item) for item in factories
            ):
                raise TypeError("candidate_factories must be a factory or sequence of factories")
            object.__setattr__(self, "candidate_factories", tuple(factories))
        shape_override = (
            None
            if self.shape_type is None
            else _coerce_enum(self.shape_type, ShapeType, "shape_type")
        )
        object.__setattr__(self, "shape_type", shape_override)
        for name in ("shape_type_exploration", "shape_type_consolidation"):
            object.__setattr__(
                self,
                name,
                shape_override
                if shape_override is not None
                else _coerce_enum(getattr(self, name), ShapeType, name),
            )

    def padding_limits(self, iteration: int) -> tuple[int, int | None]:
        """Return the padding row limits of one zero-based iteration.

        Parameters
        ----------
        iteration : int
            Zero-based iteration index within the phase, at least 0.

        Returns
        -------
        minimum, maximum : tuple[int, int | None]
            Smallest and largest number of padding rows. A missing schedule gives 0 or
            ``None`` (no maximum).

        Raises
        ------
        ValueError
            If ``iteration`` is negative and a schedule is set.
        """
        minimum = (
            0 if self.minimum_padding is None else _schedule_value(self.minimum_padding, iteration)
        )
        maximum = (
            None
            if self.maximum_padding is None
            else _schedule_value(self.maximum_padding, iteration)
        )
        return minimum, maximum


def _validate_schedule(schedule: Schedule, name: str, *, positive: bool = False) -> None:
    """Validate an integer schedule: an integer or a nonempty tuple whose last entry repeats.

    Parameters
    ----------
    schedule : Schedule
        Schedule to check.
    name : str
        Option name used in the error message.
    positive : bool, default=False
        If True, require entries of at least one; otherwise of at least zero.

    Raises
    ------
    ValueError
        If the schedule is empty or an entry is not an integer in the required range.
    """
    values: Sequence[int] = (schedule,) if isinstance(schedule, int) else schedule
    minimum = 1 if positive else 0
    if len(values) == 0 or any(
        isinstance(value, bool) or not isinstance(value, int) or value < minimum for value in values
    ):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must contain {qualifier} integers")


def _constant_count(schedule: Schedule) -> int | None:
    """Return the one count that a schedule states for every iteration, or None.

    Parameters
    ----------
    schedule : Schedule
        Validated integer schedule.

    Returns
    -------
    int or None
        ``c`` for the integer ``c`` or the one-entry tuple ``(c,)``. ``None`` for a tuple with
        several entries, also when the entries are equal.
    """
    if isinstance(schedule, int):
        return schedule
    return schedule[0] if len(schedule) == 1 else None


def _schedule_value(schedule: Schedule, iteration: int) -> int:
    """Return a schedule entry, repeating the final entry when necessary.

    Parameters
    ----------
    schedule : Schedule
        Validated integer schedule.
    iteration : int
        Zero-based iteration index within its phase.

    Returns
    -------
    int
        ``schedule[iteration]``, the last entry for a later iteration, or the scalar schedule.

    Raises
    ------
    ValueError
        If ``iteration`` is negative.
    """
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if isinstance(schedule, int):
        return schedule
    return schedule[min(iteration, len(schedule) - 1)]


def _empty_int_series() -> IntArray:
    """Return a new empty integer series, so records do not share a default array."""
    return np.empty(0, dtype=int)


def _empty_float_series() -> FloatArray:
    """Return a new empty float series of shape ``(0,)``."""
    return np.empty(0, dtype=float)


def _empty_float_matrix() -> FloatArray:
    """Return a new empty float matrix of shape ``(0, 0)``."""
    return np.empty((0, 0), dtype=float)


@dataclass(frozen=True, slots=True, eq=False)
class BoxRunMetrics(ImmutableArrayRecord):
    """Per-iteration metric series of a box result, from :func:`~designoptpy.sso.postprocess_box`.

    Every array has ``n_iterations`` rows. Measures use the units of the configured measure
    function, normalized measures and change ratios are dimensionless, and all time series
    are in seconds. Per-design-variable series have shape ``(n_iterations, n_variables)``.

    Change ratios divide each iteration by its predecessor. A ratio is NaN where the
    predecessor is zero, NaN, or infinite, or where the quotient is not finite. The first
    iteration has a zero predecessor, so the first entry is NaN.

    Attributes
    ----------
    phase : tuple[OptimizationPhase, ...]
        Phase of each iteration.
    evaluations : IntArray
        Number of design samples evaluated at each recorded iteration.
    cumulative_evaluations : IntArray
        Cumulative evaluation count at each recorded iteration.
    purity : FloatArray
        Candidate-box purity at each recorded iteration.
    measure_before_trim : FloatArray
        Candidate-box measure before trimming at each recorded iteration.
    measure_after_trim : FloatArray
        Candidate-box measure after trimming at each recorded iteration.
    normalized_measure : FloatArray or None
        Post-trim candidate-box measure normalized by the design-space
        measure, both evaluated with the configured measure function. ``None`` means that the
        design-space measure is not finite, so the normalization is unavailable.
    growth_rate : FloatArray
        Growth rate of each exploration iteration; NaN in consolidation.
    cumulative_time : FloatArray
        Cumulative sum of ``time_elapsed_iteration`` in seconds.
    final_measure : float | None
        Measure of the returned geometry, evaluated after final leanness.
        This is separate from sampled iteration measures; ``None`` means
        unavailable, also for a measure that is not finite.
    index_exploration_start : int | None
        Zero-based index of the first exploration iteration, or ``None``
        when the phase is absent.
    index_exploration_end : int | None
        Zero-based index of the last exploration iteration, or ``None``.
    index_consolidation_start : int | None
        Zero-based index of the first consolidation iteration, or ``None``.
    index_consolidation_end : int | None
        Zero-based index of the last consolidation iteration, or ``None``.
    is_using_requirement_spaces : bool
        True when any iteration evaluated a row that is not useful, so the requirement space
        affects the run.
    phase_iteration_number : IntArray
        One-based iteration ordinal restarting at each algorithm phase.
    number_good_designs : IntArray
        Number of rows labeled good at each recorded iteration.
    number_physically_feasible_designs : IntArray
        Number of physically feasible rows at each recorded iteration.
    number_acceptable_designs : IntArray
        Number of acceptable rows at each recorded iteration.
    number_useful_designs : IntArray
        Number of useful rows at each recorded iteration.
    number_acceptable_and_useful_designs : IntArray
        Number of jointly acceptable and useful rows at each iteration.
    normalized_measure_before_trim : FloatArray or None
        Pre-trim candidate-box measure normalized by the design-space measure. ``None`` as for
        ``normalized_measure``.
    interval_size_before_trim : FloatArray
        Per-design-variable candidate-box side lengths before trimming.
    normalized_interval_size_before_trim : FloatArray
        ``interval_size_before_trim`` divided by the design-space side lengths.
    interval_size_after_trim : FloatArray
        Per-design-variable candidate-box side lengths after trimming.
    normalized_interval_size_after_trim : FloatArray
        ``interval_size_after_trim`` divided by the design-space side lengths.
    ratio_measure_change_before_trim : FloatArray
        Iteration-over-iteration ratio of the pre-trim measure.
    ratio_measure_change_after_trim : FloatArray
        Iteration-over-iteration ratio of the post-trim measure.
    ratio_interval_size_change_before_trim : FloatArray
        Iteration-over-iteration ratio of the pre-trim interval sizes.
    ratio_interval_size_change_after_trim : FloatArray
        Iteration-over-iteration ratio of the post-trim interval sizes.
    time_elapsed_adapt_growth_rate : FloatArray
        Per-iteration seconds spent adapting the growth rate.
    time_elapsed_grow : FloatArray
        Per-iteration seconds spent growing the candidate region.
    time_elapsed_generate : FloatArray
        Per-iteration seconds spent generating candidate points.
    time_elapsed_evaluate : FloatArray
        Per-iteration seconds spent evaluating candidate points.
    time_elapsed_label : FloatArray
        Per-iteration seconds spent labeling evaluated points.
    time_elapsed_count : FloatArray
        Per-iteration seconds spent counting label occurrences.
    time_elapsed_measure : FloatArray
        Per-iteration seconds spent measuring the candidate region.
    time_elapsed_trimming_order : FloatArray
        Per-iteration seconds spent computing the removal order.
    time_elapsed_trim : FloatArray
        Per-iteration seconds spent trimming the candidate region.
    time_elapsed_leanness : FloatArray
        Per-iteration seconds spent applying the leanness pass.
    time_elapsed_convergence : FloatArray
        Per-iteration seconds spent checking convergence.
    time_elapsed_iteration : FloatArray
        Total per-iteration wall-clock seconds.

    Notes
    -----
    Every ``time_elapsed_*`` stage series holds NaN in the rows of iterations that did not run
    the stage (``None`` in :class:`IterationTimings`), so each row keeps its iteration
    position. A ``0.0`` is a measured duration. The iteration total is always measured, so
    ``time_elapsed_iteration`` and ``cumulative_time`` hold no NaN.
    """

    phase: tuple[OptimizationPhase, ...]
    evaluations: IntArray
    cumulative_evaluations: IntArray
    purity: FloatArray
    measure_before_trim: FloatArray
    measure_after_trim: FloatArray
    normalized_measure: FloatArray | None
    growth_rate: FloatArray
    cumulative_time: FloatArray
    final_measure: float | None = None
    index_exploration_start: int | None = None
    index_exploration_end: int | None = None
    index_consolidation_start: int | None = None
    index_consolidation_end: int | None = None
    is_using_requirement_spaces: bool = False
    phase_iteration_number: IntArray = field(default_factory=_empty_int_series)
    number_good_designs: IntArray = field(default_factory=_empty_int_series)
    number_physically_feasible_designs: IntArray = field(default_factory=_empty_int_series)
    number_acceptable_designs: IntArray = field(default_factory=_empty_int_series)
    number_useful_designs: IntArray = field(default_factory=_empty_int_series)
    number_acceptable_and_useful_designs: IntArray = field(default_factory=_empty_int_series)
    normalized_measure_before_trim: FloatArray | None = field(default_factory=_empty_float_series)
    interval_size_before_trim: FloatArray = field(default_factory=_empty_float_matrix)
    normalized_interval_size_before_trim: FloatArray = field(default_factory=_empty_float_matrix)
    interval_size_after_trim: FloatArray = field(default_factory=_empty_float_matrix)
    normalized_interval_size_after_trim: FloatArray = field(default_factory=_empty_float_matrix)
    ratio_measure_change_before_trim: FloatArray = field(default_factory=_empty_float_series)
    ratio_measure_change_after_trim: FloatArray = field(default_factory=_empty_float_series)
    ratio_interval_size_change_before_trim: FloatArray = field(default_factory=_empty_float_matrix)
    ratio_interval_size_change_after_trim: FloatArray = field(default_factory=_empty_float_matrix)
    time_elapsed_adapt_growth_rate: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_grow: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_generate: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_evaluate: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_label: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_count: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_measure: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_trim: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_convergence: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_iteration: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_trimming_order: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_leanness: FloatArray = field(default_factory=_empty_float_series)


@dataclass(frozen=True, slots=True, eq=False)
class ComponentRunMetrics(BoxRunMetrics):
    """Per-iteration metric series of a component result, with component and padding series.

    :func:`~designoptpy.sso.postprocess_components` builds it.

    Attributes
    ----------
    generated_padding : IntArray
        Padding rows available after maximum/minimum adjustment at each iteration.
    used_padding : IntArray
        Number of generated padding points retained at each iteration.
    padding_ratio : FloatArray
        Padding share of evaluated-plus-used rows at each iteration.
    shape_samples : IntArray
        Number of boundary-shape samples used at each iteration.
    component_measure_before_trim : FloatArray
        Pre-trim component measures indexed by iteration and component.
    component_measure_after_trim : FloatArray
        Post-trim component measures indexed by iteration and component.
    normalized_component_measure_before_trim : FloatArray or None
        ``component_measure_before_trim`` divided by the design-space volume
        of the corresponding component. ``None`` when such a volume is not finite.
    normalized_component_measure_after_trim : FloatArray or None
        ``component_measure_after_trim`` divided by the design-space volume
        of the corresponding component. ``None`` when such a volume is not finite.
    ratio_component_measure_change_before_trim : FloatArray
        Iteration-over-iteration ratio of the pre-trim component measures.
    ratio_component_measure_change_after_trim : FloatArray
        Iteration-over-iteration ratio of the post-trim component measures.
    time_elapsed_shape : FloatArray
        Per-iteration seconds spent generating boundary-shape samples; NaN where the
        iteration built no shape rows.
    time_elapsed_prepare : FloatArray
        Per-iteration seconds spent assembling the trimming sample set; NaN where the
        iteration did not trim.

    Notes
    -----
    ``measure_before_trim`` and ``measure_after_trim`` are the total (all-component)
    series, as are their normalized and ratio counterparts inherited from
    :class:`BoxRunMetrics`. The total measures are normalized by the volume of the full
    design space.
    """

    generated_padding: IntArray = field(default_factory=_empty_int_series)
    used_padding: IntArray = field(default_factory=_empty_int_series)
    padding_ratio: FloatArray = field(default_factory=_empty_float_series)
    shape_samples: IntArray = field(default_factory=_empty_int_series)
    component_measure_before_trim: FloatArray = field(default_factory=_empty_float_matrix)
    component_measure_after_trim: FloatArray = field(default_factory=_empty_float_matrix)
    normalized_component_measure_before_trim: FloatArray | None = field(
        default_factory=_empty_float_matrix
    )
    normalized_component_measure_after_trim: FloatArray | None = field(
        default_factory=_empty_float_matrix
    )
    ratio_component_measure_change_before_trim: FloatArray = field(
        default_factory=_empty_float_matrix
    )
    ratio_component_measure_change_after_trim: FloatArray = field(
        default_factory=_empty_float_matrix
    )
    time_elapsed_shape: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_prepare: FloatArray = field(default_factory=_empty_float_series)
