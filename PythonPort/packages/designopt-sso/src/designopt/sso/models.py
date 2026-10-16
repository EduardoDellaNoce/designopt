"""Define options, configured function input and result rules, and records for solution space
optimization (SSO).

Box and component workflows exchange these option objects, iteration records, and processed metric
series.
Unless stated otherwise, design arrays have shape ``(n_samples, n_variables)``, with one sample per
row.
Per-sample arrays have shape ``(n_samples,)``.
Read-only records copy NumPy arrays and make them read-only. This prevents later array edits from
changing saved traces.
A required interface specifies required methods and properties without requiring a particular base
class.
An enum defines a fixed set of named choices. A mask contains true or false for each sample.
A seed initializes a random generator; its state identifies the current point in its draw sequence.

Values that can change in place are mutable. The stored numeric array elements cannot change here;
these arrays are immutable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from designopt.core import DeficitScoringPolicy
from designopt.core import DesignEvaluation as DesignEvaluation
from designopt.core import RequirementSpace as RequirementSpace
from designopt.core.arrays import BoolArray as BoolArray
from designopt.core.arrays import FloatArray as FloatArray
from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.arrays import IntArray as IntArray
from designopt.core.geometry import Box as Box

from ._geometry_policy import GeometryEvidence, GeometryWorkPolicy
from ._work import ModelWorkPolicy, ModelWorkSummary

if TYPE_CHECKING:
    from .box import BoxTrimmingControls, BoxTrimResult
    from .component import (
        ComponentChoiceStrategy,
        ComponentTrimmingControls,
        ComponentTrimResult,
        CutCostStrategy,
        CutDiagnostics,
        OptimalComponentChoiceStrategy,
        ShapeSamplingControls,
    )
    from .regions import (
        CandidateRegion,
        ComponentLayout,
        SamplingControls,
        SamplingResult,
        TrimmableCandidateRegion,
    )

type Schedule = int | tuple[int, ...]
_LOGGING_LEVELS = ("all", "trace", "debug", "info", "warn", "error", "off")
_DEFAULT_TOTAL_ITERATIONS = 40


def _coerce_enum[EnumT: StrEnum](value: object, enum_type: type[EnumT]) -> EnumT:
    """Convert a named option choice or its case-insensitive string spelling.

    An enum is a fixed set of named choices.

    Hyphens and underscores are treated equivalently.
    """
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        normalized = value.casefold().replace("-", "_")
        for member in enum_type:
            if normalized in (
                member.name.casefold().replace("-", "_"),
                member.value.casefold().replace("-", "_"),
            ):
                return member
    raise TypeError(f"value must be a {enum_type.__name__}")


class GrowthAdaptationStrategy(Protocol):
    """Required interface for computing a multiplicative exploration-growth factor.

    A function or object qualifies by providing the stated call method. This is structural typing,
    declared with Python Protocol.
    """

    def __call__(
        self,
        purity: float,
        target_purity: float,
        dimension: int,
        acceptable_fraction_of_increase: float,
    ) -> float:
        """Return a multiplicative growth-rate factor from purity and volume-growth data."""
        ...


class TrimmingOrderStrategy(Protocol):
    """Return full-sample trimming indices, with one order per column."""

    def __call__(
        self,
        is_exclude: object,
        score: object,
        *,
        mode: TrimmingOrderMode,
        rng: np.random.Generator,
    ) -> IntArray:
        """Return zero-based removal orders for the excluded sample rows."""
        ...


class BoxTrimmingStrategy(Protocol):
    """Trim a box using evaluated sample labels.

    Box SSO always calls a box trimmer with these keywords. ``controls`` carries the pass cap,
    which the trimmer must honor.
    """

    def __call__(
        self,
        samples: object,
        is_viable: object,
        order: object,
        candidate_box: Box,
        *,
        measure: Callable[[Box, float], float],
        slack: float,
        passes: TrimmingPasses,
        controls: BoxTrimmingControls,
    ) -> tuple[Box, float] | BoxTrimResult:
        """Return a contained box and finite nonnegative measure, with optional search evidence."""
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
        """Generate full-design candidate samples and padding diagnostics."""
        ...


class ComponentTrimmingStrategy(Protocol):
    """Trim a sequence of component candidate regions.

    Component SSO always calls a component trimmer with these keywords. ``controls`` carries
    the pass cap, the geometric work limit, and the diagnostics retention choice, which the
    trimmer must honor.
    """

    def __call__(
        self,
        samples: object,
        is_viable: object,
        order: object,
        regions: Sequence[CandidateRegion],
        layout: ComponentLayout,
        *,
        cut_cost: CutCostStrategy,
        component_choice: ComponentChoiceStrategy,
        optimal_choice: OptimalComponentChoiceStrategy | None,
        passes: TrimmingPasses,
        controls: ComponentTrimmingControls,
    ) -> ComponentTrimResult:
        """Trim component regions using aligned sample labels and removal orders."""
        ...


class ComponentShapeStrategy(Protocol):
    """Generate full-design samples that define component boundaries.

    Component SSO always passes ``controls`` with the shape-row cap, the candidate sampler,
    and its controls. The strategy returns its rows and sampling work in a ``SamplingResult``
    with no padding rows.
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
        """Generate full-design points that define component-region boundaries."""
        ...


class CandidateRegionFactory(Protocol):
    """Construct one configured component region from its local design domain."""

    def __call__(self, bounds: Box) -> TrimmableCandidateRegion:
        """Construct a configured region before its initial box is applied."""
        ...


def coerce_box(value: object) -> Box:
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

    ``samples`` is arranged with one sample per row; deficit matrices share its row count and label
    arrays have shape ``(n_samples,)``.

    Attributes
    ----------
    dimensions : tuple[int, int]
        Ordered unique zero-based coordinates shown on the axes.
    samples : FloatArray
        Design values with one sample per row.
    score : FloatArray
        One ranking score or one score per row.
    is_good : np.ndarray
        One Boolean state or one Boolean classification per sample row.
    is_feasible : np.ndarray
        One Boolean state or one Boolean classification per sample row.
    requirement_violated : np.ndarray
        One-based performance-requirement index for a performance-bad,
        non-model-rejected row. Zero means no selected performance violation.
        This diagnostic does not define requirement-space acceptability.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    solution_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    model_rejected : np.ndarray of bool or None
        Explicit model rejection for each row. None means this evidence is unavailable.
        Rejected rows have no ordinary violation category, even when requirements are inactive.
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
    evaluator_output: object | None = None
    performance_active: np.ndarray | None = None
    physical_feasibility_active: np.ndarray | None = None
    samples_are_projected: bool = False
    model_rejected: np.ndarray | None = None


class OptimizationPhase(StrEnum):
    """Exploration or consolidation phase of stochastic solution space optimization (SSO)."""

    EXPLORATION = "exploration"
    CONSOLIDATION = "consolidation"


class LeannessPolicy(StrEnum):
    """Policy controlling when redundant candidate-space geometry is removed."""

    ALWAYS = "always"
    END_ONLY = "end_only"
    NEVER = "never"


class ShapeType(StrEnum):
    """Choose how component boundary coordinates form full-design shape rows.

    ``SIMPLE`` combines boundary coordinates from several components in shared
    rows. It groups inside and outside definitions separately. Each group uses
    the largest component row count. Missing coordinates are sampled uniformly
    within the proposal box; they need not lie inside the component region.

    ``ADVANCED`` handles each component's boundary rows separately. It samples
    full designs inside the current component regions, then replaces the
    selected component's coordinates. The complement coordinates remain
    inside their regions. Inserted boundary coordinates can describe outside
    evidence, so the completed row need not belong to the full product.

    Shape rows support geometric construction without new model evaluations.
    ADVANCED can require more rows and sampling work. Different completed rows
    can lead to different trimmed geometry. Component optimization defaults
    to ADVANCED in exploration and SIMPLE in consolidation.
    """

    ADVANCED = "advanced"
    SIMPLE = "simple"


class TrimmingPasses(StrEnum):
    """Choose which removal-order and anchor passes a trimming search tries.

    A pass processes one removal order. It can protect one viable sample,
    called an anchor. Only initially inside viable samples become anchors.
    ``SINGLE`` tries each requested order without an anchor. ``FULL`` also
    tries each order with every available anchor.

    ``REDUCED`` uses algorithm-specific shortcuts. Box trimming stops when
    the order results for one anchor choice collectively retain every
    available anchor. The initial unanchored choice can meet this condition.
    Component trimming skips anchors retained by the best order result for
    the current anchor choice; this need not be the global best result.

    Fewer passes reduce work but can select different geometry. FULL covers
    the requested orders and anchors, not every possible sequence of cuts.
    The defaults are FULL for boxes and REDUCED for components.
    """

    SINGLE = "single"
    REDUCED = "reduced"
    FULL = "full"


class TrimmingOrderMode(StrEnum):
    """Ordering strategy used when testing candidate cuts.

    ``BOTH`` proposes independently stable ascending and descending score orders.
    Equal scores retain their original sample order in both directions.
    The trimming operation keeps the order that yields the better candidate.
    Greedy cuts can depend on which equal-score row is tested first.
    """

    LOW_TO_HIGH = "low_to_high"
    HIGH_TO_LOW = "high_to_low"
    BOTH = "both"
    RANDOM = "random"


@dataclass(frozen=True, slots=True, eq=False)
class DesignLabels(ImmutableArrayRecord):
    """Aligned labels derived from a design evaluation.

    Attributes
    ----------
    score : numpy.ndarray, shape (n_samples,)
        One ranking score per row. Ordinary scores are finite; positive infinity
        denotes model rejection. The selected trimming order controls ranking direction.
    is_good_performance, is_physically_feasible : numpy.ndarray of bool
        Primitive response labels.
    is_acceptable, is_useful : numpy.ndarray of bool
        Requirement-space labels used respectively for trimming and leanness.

    Notes
    -----
    A requirement space combines good performance G and physical feasibility F.
    Omega0 maps them to acceptable G and useful True.
    Omega1 uses acceptable G and F, with useful True.
    Omega2, the default, uses acceptable G and useful F.
    Omega3 uses acceptable G or not F, with useful F.
    Thus acceptability can differ from good performance. Their intersection
    with usefulness identifies the viable rows preserved by trimming and leanness.
    """

    score: FloatArray
    is_good_performance: BoolArray
    is_physically_feasible: BoolArray
    is_acceptable: BoolArray
    is_useful: BoolArray

    @property
    def is_acceptable_and_useful(self) -> BoolArray:
        """Return the elementwise intersection of acceptable and useful masks.

        Returns
        -------
        BoolArray
            Elementwise conjunction of ``is_acceptable`` and ``is_useful``,
            with shape ``(n_samples,)``.
        """
        return self.is_acceptable & self.is_useful


@dataclass(frozen=True, slots=True)
class IterationTimings:
    """Wall-clock contributions recorded for one solution space optimization (SSO) iteration, in
    seconds.

    Attributes
    ----------
    adapt_growth_rate : float
        Seconds spent adapting the growth rate.
    grow : float
        Seconds spent growing the candidate region.
    generate : float
        Seconds spent generating candidate points.
    evaluate : float
        Seconds spent evaluating candidate points.
    label : float
        Seconds spent labeling evaluated points.
    count : float
        Seconds spent counting label occurrences.
    shape : float
        Seconds spent generating boundary-shape samples.  Component runs only.
    prepare : float
        Seconds spent assembling the trimming sample set.  Component runs only.
    trimming_order : float
        Seconds spent computing the removal order.  Component runs only; the
        box workflow includes its ordering in ``trim``.
    trim : float
        Seconds spent trimming the candidate region.
    leanness : float
        Seconds spent applying the leanness pass.  Component runs only; the
        box workflow includes its leanness pass in ``trim``.
    measure : float
        Seconds spent measuring the candidate region.
    convergence : float
        Seconds spent checking convergence.
    total : float
        Total iteration wall-clock time in seconds.
    """

    adapt_growth_rate: float = 0.0
    grow: float = 0.0
    generate: float = 0.0
    evaluate: float = 0.0
    label: float = 0.0
    count: float = 0.0
    shape: float = 0.0
    prepare: float = 0.0
    trimming_order: float = 0.0
    trim: float = 0.0
    leanness: float = 0.0
    measure: float = 0.0
    convergence: float = 0.0
    total: float = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class SsoIterationRecord(ImmutableArrayRecord):
    """Common retained state and metrics for one stochastic solution space optimization (SSO)
    iteration.

    Count and measure fields are always populated.  Optional arrays and
    evaluation objects are ``None`` when their corresponding save option was
    disabled; ``None`` means *not retained*, not an empty evaluation.  All
    retained sample and label arrays are aligned along their first dimension.

    Attributes
    ----------
    phase : OptimizationPhase
        Exploration or consolidation phase for the record.
    growth_rate : float | None
        Region growth rate in exploration; ``None`` in consolidation.
    number_evaluated_samples : int
        Number of sample rows evaluated during this iteration.
    number_good_designs : int
        Number of evaluated rows labeled good.
    number_physically_feasible_designs : int
        Number of rows satisfying physical-feasibility requirements.
    number_acceptable_and_useful_designs : int
        Number of rows that are both acceptable and useful.
    number_acceptable_designs : int
        Number of rows labeled acceptable under the selected requirement space.
        This can differ from ``number_good_designs``, which counts good performance.
    number_useful_designs : int
        Number of rows satisfying usefulness requirements.
    measure_before_trim : float
        Candidate-space measure immediately before trimming.
    measure_after_trim : float
        Candidate-space measure immediately after trimming.
    purity : float
        Fraction of evaluated points carrying the target label.
    evaluated_samples : FloatArray | None
        Evaluated designs with shape ``(n_samples, n_variables)``, or ``None``
        when sample retention is disabled.
    evaluation : DesignEvaluation | None
        Aligned performance and physical-feasibility deficits.
    labels : DesignLabels | None
        Display labels aligned with the corresponding labels entries.
    evaluation_output : object | None
        Raw evaluator output retained for this iteration, or ``None`` when disabled.
    design_score : FloatArray | None
        Ranking scores with shape ``(n_samples,)``. Ordinary scores are finite;
        positive infinity denotes model rejection. ``None`` means not retained.
    is_good_performance : BoolArray | None
        One Boolean state or one Boolean classification per sample row.
    is_physically_feasible : BoolArray | None
        One Boolean state or one Boolean classification per sample row.
    is_acceptable : BoolArray | None
        One Boolean state or one Boolean classification per sample row.
    is_useful : BoolArray | None
        One Boolean state or one Boolean classification per sample row.
    timings : IterationTimings
        Wall-clock contributions in seconds.
    trimming_search_complete : bool | None
        Whether every requested trimming pass ran; ``None`` when no trimming
        search was performed.
    trimming_passes_completed : int | None
        Number of evaluated order/anchor passes, when a search was performed.
    residual_exclusions : int | None
        Requested excluded rows remaining inside the selected search result.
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
    labels: DesignLabels | None = None
    evaluation_output: object | None = None
    design_score: FloatArray | None = None
    is_good_performance: BoolArray | None = None
    is_physically_feasible: BoolArray | None = None
    is_acceptable: BoolArray | None = None
    is_useful: BoolArray | None = None
    timings: IterationTimings = field(default_factory=IterationTimings)
    trimming_search_complete: bool | None = None
    trimming_passes_completed: int | None = None
    residual_exclusions: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class BoxIterationRecord(SsoIterationRecord):
    """One box solution space optimization (SSO) iteration with candidate geometry before and after
    trimming.

    Attributes
    ----------
    box_before_trim : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    box_after_trim : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    interval_size_before_trim : FloatArray
        Per-design-variable candidate-box side lengths before trimming, with
        shape ``(n_variables,)``.  Always recorded, unlike ``box_before_trim``.
    interval_size_after_trim : FloatArray
        Per-design-variable candidate-box side lengths after trimming, with
        shape ``(n_variables,)``.  Always recorded, unlike ``box_after_trim``.
    """

    box_before_trim: Box | None = None
    box_after_trim: Box | None = None
    interval_size_before_trim: FloatArray = field(default_factory=lambda: np.empty(0, dtype=float))
    interval_size_after_trim: FloatArray = field(default_factory=lambda: np.empty(0, dtype=float))


@dataclass(frozen=True, slots=True, eq=False)
class ComponentIterationRecord(SsoIterationRecord):
    """One component solution space optimization (SSO) iteration with per-component and padding
    diagnostics.

    Attributes
    ----------
    component_measure_before_trim : FloatArray
        Pre-trim measure for each component, in layout order.
    component_measure_after_trim : FloatArray
        Post-trim measure for each component, in layout order.
    padding_samples : FloatArray | None
        Rejected or auxiliary padding designs with one sample per row.
    sampling_box_before_trim : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    sampling_box_after_trim : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    candidate_regions_before_trim : tuple[object, ...] | None
        Component regions before trimming, in component order.
    candidate_regions_after_trim : tuple[object, ...] | None
        Component regions after trimming, in component order.
    trimming_diagnostics : tuple[CutDiagnostics, ...]
        Consequences recorded for the candidate cuts applied during this iteration.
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
    geometry_evidence : tuple[GeometryEvidence, ...]
        Boundary comparisons in component order. Empty means not processed.
        Unavailable changes are ``None`` and cannot certify convergence.
    geometry_tie_evidence : tuple[GeometryEvidence, ...]
        Reasons exact ranking ties could not use a canonical geometry key.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...]
        Reasons trimming or leanness could not represent requested geometry.
        Nonempty evidence makes the trimming search incomplete.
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
    geometry_evidence: tuple[GeometryEvidence, ...] = ()
    geometry_tie_evidence: tuple[GeometryEvidence, ...] = ()
    trimming_geometry_evidence: tuple[GeometryEvidence, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class SsoOptimizationResult(ImmutableArrayRecord):
    """Common reproducible inputs, random state, options, and iteration trace.

    ``initial_rng_state`` is captured before the first draw, and ``iterations``
    is ordered chronologically across exploration then consolidation.

    Attributes
    ----------
    initial_design : object
        Initial design or region specification supplied to the optimization.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    options : CommonSsoOptions
        Validated or pending scoped workflow options.
    initial_rng_state : Mapping[str, Any]
        Random-state input used to make operations that draw random samples reproducible.
    iterations : tuple[SsoIterationRecord, ...]
        Chronological read-only optimization iteration records.
    model_work : ModelWorkSummary
        Actual underlying-model row totals for the operation, separately from logical
        evaluated-design counts and optional retained evaluator output.
    """

    initial_design: object
    design_space: Box
    options: CommonSsoOptions
    initial_rng_state: Mapping[str, Any]
    iterations: tuple[SsoIterationRecord, ...]
    model_work: ModelWorkSummary = field(default_factory=ModelWorkSummary, kw_only=True)


class SsoTerminationReason(StrEnum):
    """Reason a stochastic search stopped; this is not a feasibility proof.

    ``geometry-unavailable`` means requested growth, trimming, or leanness arithmetic
    could not preserve representable geometry. Safe available work is retained.
    This reason differs from ``work-limit``, which reports an exhausted work budget.
    An unavailable trimming search cannot certify convergence.
    An incomplete trim does not stop a run. A run that then reaches its iteration limit or
    its evaluation limit reports ``work-limit`` or ``geometry-unavailable`` instead of
    ``iteration-limit`` or ``evaluation-limit``.
    ``invalid-consolidation-sample`` means a consolidation sample had no row usable for
    trimming. If no sampled design was acceptable in any iteration, a warning also asks the
    caller to check the initial design; an infeasible initial design typically causes this.
    """

    ITERATION_LIMIT = "iteration-limit"
    EVALUATION_LIMIT = "evaluation-limit"
    CONVERGED = "converged"
    NOT_RUN = "not-run"
    WORK_LIMIT = "work-limit"
    GEOMETRY_UNAVAILABLE = "geometry-unavailable"
    INVALID_SAMPLE = "invalid-consolidation-sample"


@dataclass(frozen=True, slots=True, eq=False)
class BoxOptimizationResult(SsoOptimizationResult):
    """Final box candidate and its complete typed optimization trace.

    Attributes
    ----------
    candidate_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    iterations : tuple[BoxIterationRecord, ...]
        Chronological read-only optimization iteration records.
    termination_reason : SsoTerminationReason
        Observed stopping condition, separate from sampled feasibility.
    final_measure : float | None
        Returned geometry measured with useful fraction one, after leanness.
        ``None`` means unavailable; sampled objectives remain in the trace.
    """

    candidate_box: Box
    iterations: tuple[BoxIterationRecord, ...]
    termination_reason: SsoTerminationReason = SsoTerminationReason.ITERATION_LIMIT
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
    iterations : tuple[ComponentIterationRecord, ...]
        Chronological read-only optimization iteration records.
    termination_reason : SsoTerminationReason
        Observed stopping condition, separate from sampled feasibility.
        ``GEOMETRY_UNAVAILABLE`` retains safe regions when grown or trimmed geometry
        is unavailable. It cannot certify convergence or imply an exhausted work budget.
    final_measure : float | None
        Product measure of returned regions after final leanness, when known.
    final_component_measure : FloatArray | None
        Returned component measures in layout order, when all are available.
    final_geometry_evidence : tuple[GeometryEvidence, ...]
        Boundary reconstruction status of each returned component. This is
        separate from a repeatable Monte Carlo measure estimate. Incomplete
        boundary work preserves the region and its available measure estimate.
    trimming_geometry_evidence : tuple[GeometryEvidence, ...]
        Trimming and leanness failures retained across all executed iterations.
        An unavailable proposal leaves its trim incomplete. The run keeps the safe regions
        and continues.
    """

    candidate_regions: tuple[object, ...]
    component_indices: tuple[IntArray, ...]
    iterations: tuple[ComponentIterationRecord, ...]
    termination_reason: SsoTerminationReason = SsoTerminationReason.ITERATION_LIMIT
    final_measure: float | None = None
    final_component_measure: FloatArray | None = None
    final_geometry_evidence: tuple[GeometryEvidence, ...] = ()
    trimming_geometry_evidence: tuple[GeometryEvidence, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class CommonSsoOptions:
    """Options common to box and component stochastic optimization.
    Stochastic optimization draws random samples. Exploration grows regions; consolidation refines
    them without growth.
    Purity is the fraction of acceptable evaluated rows. A budget specifies the maximum evaluated
    sample rows.
    Leanness removes geometry unsupported by retained useful samples.

    Parameters
    ----------
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule mapping good performance and physical feasibility to acceptable
        and useful labels. Omega2 uses good performance as acceptable and
        physical feasibility as useful. See :class:`DesignLabels` for all rules.
    apply_leanness : LeannessPolicy
        Whether unsupported candidate geometry is removed every iteration,
        only at the end, or never.
    number_samples : int or tuple of int
        Default per-iteration sample schedule.  A tuple is indexed by the
        zero-based phase iteration and repeats its last value thereafter.
    exploration_samples, consolidation_samples : int or tuple of int, optional
        Phase-specific schedules overriding ``number_samples``.
    growth_rate : float, default=0.1
        Initial fraction of full design-domain widths used for exploration.
    adaptive_growth : bool, default=True
        Adapt growth after the first exploration iteration using preceding
        sampled purity and measured growth.
    do_not_adapt_on_full_purity : bool, default=True
        Keep the previous rate when sampled purity reaches one. This bypass
        occurs before purity, factor, or rate clipping.
    minimum_growth_rate, maximum_growth_rate : float, default=0.0, 0.2
        Bounds applied to the adapted rate. They do not clip the initial rate
        or a rate retained by the full-purity bypass.
    minimum_purity_for_adaptation, maximum_purity_for_adaptation : float, default=0.001, 0.999
        Bounds applied to purity before computing the growth factor.
        They keep the default ratio formulas away from singular endpoints.
    minimum_growth_factor, maximum_growth_factor : float, default=0.2, 1.5
        Bounds applied to the policy's multiplicative factor before rate clipping.
    target_accepted_fraction : float, default=0.7
        Desired acceptable fraction passed to the growth policy as its target purity.
    minimum_purity_reset : float, default=0.15
        During adaptive exploration, keep prior geometry when sampled purity
        falls below this threshold. Other unsuitable-sample checks still apply.
    growth_adaptation : GrowthAdaptationStrategy or None
        Custom factor function called with clipped purity, target purity,
        design dimension, and estimated acceptable fraction of added volume.
        ``None`` selects volume-model adaptation. Return a finite nonnegative factor.
    maximum_iterations : int or None, default=None
        Optional total of the exploration and consolidation iteration limits. ``None``
        uses a total of 40 when no evaluation budget allocates the phases.
        See Notes for the allocation rule and the conflicts that raise ``ValueError``.
    maximum_function_evaluations : int, optional
        Hard sample-evaluation budget.  An iteration is not partially sampled.
    maximum_exploration_evaluations, maximum_consolidation_evaluations : int, optional
        Additional phase caps; explicit phase iteration limits never waive
        the hard run total. Only newly evaluated sample rows consume these caps.
    maximum_exploration_iterations, maximum_consolidation_iterations : int or None
        Explicit phase iteration limits. A missing limit comes from the total
        iteration or evaluation allowance; see Notes.
    fixed_exploration_iterations : bool, default=True
        Disable exploration convergence stopping. Other stopping reasons and
        budgets still apply. False enables the criterion below.
    fixed_consolidation_iterations : bool, default=True
        Disable consolidation convergence stopping. False permits a suitable
        consolidation sample to stop at ``consolidation_purity``.
    exploration_geometry_tolerance : float, default=0.01
        Maximum normalized candidate-set change when exploration stopping is enabled.
        Boxes compare endpoints. Convex components use symmetric L-infinity
        Hausdorff distance: the largest nearest-set coordinate displacement
        in either direction. Corner components compare canonical exposed-face arrays
        after twelve-decimal rounding in normalized coordinates. Differing array shapes
        or face-axis columns return one. Otherwise, corresponding face coordinates
        determine the maximum change. This representation surrogate does not explicitly
        test face connectivity. See :func:`designopt.sso.regions.geometry.geometry_change`
        for the full comparison contract.
    exploration_purity : float, default=0.95
        Required sampled acceptability together with successful trimming and
        complete, sufficiently small geometry change.
    consolidation_purity : float, default=1.0
        Accept a suitable consolidation sample before trimming at this purity.
        This acceptance can skip trimming even in fixed-iteration mode.
        Early stopping additionally requires ``fixed_consolidation_iterations=False``.
    maximum_trimming_passes : int, optional
        Hard cap on completed order/anchor passes. Direct trimming results
        expose incomplete search independently of residual rejected samples.
        Every trimmer receives this cap as ``controls.maximum_passes``. With a cap, a
        trimmer must return ``passes_completed`` and ``search_complete`` evidence.
    performance_scoring, physical_scoring : DeficitScoringPolicy
        Read-only performance and physical-deficit ranking policies. Satisfaction labels are derived
        directly from deficits, independently of configured function score signs.
    model_work : ModelWorkPolicy
        Hard operation-total actual underlying-model row policy. Logical design
        budgets remain separate; the unrestricted default is preserved.
    trimming_order : TrimmingOrderMode
        Ordering used to propose exclusions. The default, ``BOTH``, evaluates
        independently stable ascending and descending score orders. Equal scores
        preserve their original sample order in both directions. The better outcome
        is kept.
    random_state : int, numpy.random.Generator, or None
        Seed or reusable generator.  An explicit method argument takes
        precedence.
    logging_level : str or int
        Logging threshold from ``all`` through ``off``, or 1--7.

    Notes
    -----
    Purities and accepted fractions are dimensionless values in ``[0, 1]``.
    Small change alone does not establish exploration convergence. The method
    also needs sampled acceptance and a completed trim. An unavailable
    component geometry comparison cannot certify convergence.
    Consolidation checks sampled purity without a geometry-change test.
    These criteria describe finite evidence, not feasibility at unsampled designs.

    Growth adaptation interprets measured size as volume. It estimates accepted
    added volume by treating the prior size as acceptable. Sampled purity and
    this modeling assumption make the factor a heuristic, not a quality guarantee.
    Clipping means replacing values outside an interval by its nearest endpoint.
    Purity clipping occurs first, factor clipping second, and rate clipping last.
    The low-purity reset retains geometry instead of adopting an unsuitable expansion.

    The phase iteration limits come from one source each, in this order:

    1. Two explicit phase limits are used as given. A given ``maximum_iterations``
       must equal their sum.
    2. With ``maximum_function_evaluations``, the evaluation budget allocates each missing
       phase limit. Without explicit phase limits, each phase receives half of the budget.
       A given ``maximum_iterations`` raises ``ValueError``, because the budget and the
       total would both allocate the same limit.
    3. Otherwise, the total allocates each missing phase limit. Without explicit phase
       limits, exploration receives ``total // 2`` and consolidation the remainder.
       With one explicit limit, the other phase receives the rest of the total. A given
       ``maximum_iterations`` must not be smaller than the explicit limit. ``None`` uses a
       total of 40, and the other phase receives ``max(0, 40 - explicit limit)``.

    The evaluation budget also stops a run early when it cannot fund the next iteration.
    Phase allocation from the budget prevents exploration from spending the whole budget
    and leaving no consolidation iterations.

    Retention flags deliberately default to false to keep traces compact.
    Grouped ``save_samples``, ``save_evaluation``, ``save_labels``, and
    ``save_spaces`` flags are Python conveniences that enable their related
    independent fields.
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
    physical_scoring: DeficitScoringPolicy = field(default_factory=DeficitScoringPolicy)
    model_work: ModelWorkPolicy = field(default_factory=ModelWorkPolicy)
    maximum_exploration_iterations: int | None = None
    maximum_consolidation_iterations: int | None = None
    fixed_exploration_iterations: bool = True
    fixed_consolidation_iterations: bool = True
    trimming_order: TrimmingOrderMode = TrimmingOrderMode.BOTH
    growth_adaptation: GrowthAdaptationStrategy | None = None
    trimming_orderer: TrimmingOrderStrategy | None = None
    # Independent retention controls.  The four grouped
    # fields below remain as backwards-compatible Python conveniences; a
    # grouped field enables its corresponding independent controls.
    save_evaluated_samples: bool = False
    save_evaluation_output: bool = False
    save_design_score: bool = False
    save_is_good_performance: bool = False
    save_is_physically_feasible: bool = False
    save_is_acceptable: bool = False
    save_is_useful: bool = False
    save_samples: bool = False
    save_evaluation: bool = False
    save_labels: bool = False
    save_spaces: bool = False
    random_state: int | np.random.Generator | None = None
    logging_level: str | int = "info"

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        for name in ("performance_scoring", "physical_scoring"):
            if not isinstance(getattr(self, name), DeficitScoringPolicy):
                raise TypeError(f"{name} must be DeficitScoringPolicy")
        if not isinstance(self.model_work, ModelWorkPolicy):
            raise TypeError("model_work must be ModelWorkPolicy")
        object.__setattr__(
            self,
            "requirement_space",
            _coerce_enum(self.requirement_space, RequirementSpace),
        )
        object.__setattr__(
            self,
            "apply_leanness",
            _coerce_enum(self.apply_leanness, LeannessPolicy),
        )
        object.__setattr__(
            self,
            "trimming_order",
            _coerce_enum(self.trimming_order, TrimmingOrderMode),
        )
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
        self._check_iteration_limits()
        for name in (
            "adaptive_growth",
            "do_not_adapt_on_full_purity",
            "fixed_exploration_iterations",
            "fixed_consolidation_iterations",
            "save_evaluated_samples",
            "save_evaluation_output",
            "save_design_score",
            "save_is_good_performance",
            "save_is_physically_feasible",
            "save_is_acceptable",
            "save_is_useful",
            "save_samples",
            "save_evaluation",
            "save_labels",
            "save_spaces",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        if self.random_state is not None and not isinstance(
            self.random_state,
            (int, np.random.Generator),
        ):
            raise TypeError("random_state must be an integer seed, Generator, or None")
        if isinstance(self.random_state, bool):
            raise TypeError("random_state integer seeds cannot be boolean")
        if not isinstance(self.logging_level, (str, int)) or isinstance(
            self.logging_level,
            bool,
        ):
            raise TypeError("logging_level must be a logging level name or integer")
        if isinstance(self.logging_level, str):
            if self.logging_level.casefold() not in _LOGGING_LEVELS:
                raise ValueError(f"logging_level must be one of {_LOGGING_LEVELS}")
        elif not 1 <= self.logging_level <= len(_LOGGING_LEVELS):
            raise ValueError("numeric logging_level must lie between 1 and 7")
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
        """Resolve the sample count for a zero-based phase iteration.

        Tuple schedules repeat their final value once ``iteration`` exceeds
        the explicitly supplied entries.

        Parameters
        ----------
        phase : OptimizationPhase
            Strategy identifier selecting the phase behavior.
        iteration : int
            Zero-based iteration index.

        Returns
        -------
        int
            Positive sample count selected for this phase and iteration.
        """
        schedule = (
            self.exploration_samples
            if phase is OptimizationPhase.EXPLORATION
            else self.consolidation_samples
        )
        return _schedule_value(self.number_samples if schedule is None else schedule, iteration)

    def random_generator(
        self,
        rng: np.random.Generator | None = None,
    ) -> np.random.Generator:
        """Resolve the explicit generator before the configured random state.

        Parameters
        ----------
        rng : numpy.random.Generator, optional
            Generator supplied by the current optimization call.

        Returns
        -------
        numpy.random.Generator
            ``rng`` if supplied, the configured generator if present, or a new
            generator constructed from the configured integer seed/``None``.
        """

        if rng is not None:
            return rng
        if isinstance(self.random_state, np.random.Generator):
            return self.random_state
        return np.random.default_rng(self.random_state)

    def allows_logging(self, event_level: str) -> bool:
        """Return whether the configured threshold admits an event.

        Parameters
        ----------
        event_level : {"trace", "debug", "info", "warn", "error"}
            Severity to test, case insensitive.

        Returns
        -------
        bool
            Whether the event should be emitted.

        Raises
        ------
        ValueError
            If ``event_level`` is not a supported event severity.
        """

        normalized = event_level.casefold()
        if normalized not in _LOGGING_LEVELS[1:-1]:
            raise ValueError("event_level must be trace, debug, info, warn, or error")
        threshold = (
            _LOGGING_LEVELS.index(self.logging_level.casefold())
            if isinstance(self.logging_level, str)
            else self.logging_level - 1
        )
        return (
            threshold < len(_LOGGING_LEVELS) - 1 and _LOGGING_LEVELS.index(normalized) >= threshold
        )

    def _check_iteration_limits(self) -> None:
        """Reject a total iteration limit that disagrees with another phase-limit source.

        Raises
        ------
        ValueError
            If ``maximum_iterations`` differs from the sum of two explicit phase limits,
            is smaller than one explicit phase limit, or competes with the evaluation
            budget for the allocation of a missing phase limit.
        """
        total = self.maximum_iterations
        if total is None:
            return
        exploration = self.maximum_exploration_iterations
        consolidation = self.maximum_consolidation_iterations
        if exploration is not None and consolidation is not None:
            if exploration + consolidation != total:
                raise ValueError(
                    "maximum_iterations must equal maximum_exploration_iterations + "
                    "maximum_consolidation_iterations when all three are given"
                )
        elif self.maximum_function_evaluations is not None:
            raise ValueError(
                "maximum_iterations conflicts with maximum_function_evaluations: the evaluation "
                "budget allocates a missing phase iteration limit; give both phase limits or "
                "omit maximum_iterations"
            )
        elif max(exploration or 0, consolidation or 0) > total:
            raise ValueError("a phase iteration limit must not exceed maximum_iterations")

    def phase_iterations(self) -> tuple[int, int]:
        """Resolve exploration and consolidation iteration limits.

        Returns
        -------
        exploration, consolidation : tuple of int
            Nonnegative phase limits. Two explicit phase limits are used as given.
            Otherwise, an evaluation budget allocates each missing limit, and the
            budget is split evenly when neither phase limit is explicit. Without a
            budget, the total iteration limit allocates each missing limit.
        """
        exploration = self.maximum_exploration_iterations
        consolidation = self.maximum_consolidation_iterations
        if exploration is not None and consolidation is not None:
            return exploration, consolidation
        if self.maximum_function_evaluations is not None:
            budget = self.maximum_function_evaluations
            if exploration is None and consolidation is None:
                exploration_budget = budget // 2
                consolidation_budget = budget - exploration_budget
                exploration = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.EXPLORATION), exploration_budget
                )
                consolidation = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.CONSOLIDATION),
                    consolidation_budget,
                )
            elif consolidation is None:
                assert exploration is not None
                remaining = max(
                    0,
                    budget
                    - _evaluations_for_iterations(
                        self._phase_schedule(OptimizationPhase.EXPLORATION), exploration
                    ),
                )
                consolidation = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.CONSOLIDATION), remaining
                )
            else:
                remaining = max(
                    0,
                    budget
                    - _evaluations_for_iterations(
                        self._phase_schedule(OptimizationPhase.CONSOLIDATION), consolidation
                    ),
                )
                exploration = _iterations_within_budget(
                    self._phase_schedule(OptimizationPhase.EXPLORATION), remaining
                )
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

    def _phase_schedule(self, phase: OptimizationPhase) -> Schedule:
        """Return the effective sample schedule for ``phase``."""
        schedule = (
            self.exploration_samples
            if phase is OptimizationPhase.EXPLORATION
            else self.consolidation_samples
        )
        return self.number_samples if schedule is None else schedule


@dataclass(frozen=True, kw_only=True, slots=True)
class BoxSsoOptions(CommonSsoOptions):
    """Box-specific trimming, measurement, sampling, and strategy controls.

    ``measure`` receives ``(box, fraction_useful)``; ``sampler`` must return a
    finite array of shape ``(n_samples, box.dimension)``.  ``trimming_slack``
    lies in ``[0, 1]`` and interpolates new boundaries between a removed point
    and the nearest viable point.  ``None`` strategies select the built-ins.

    Attributes
    ----------
    trimming_slack : float
        Fractional cut interpolation between rejected and retained evidence.
    trimming_passes : TrimmingPasses
        Removal-order and anchor search policy. See :class:`TrimmingPasses`
        for the distinct box/component shortcuts and work-versus-geometry tradeoff.
    measure : Callable[[Box, float], float] | None
        Function that receives the candidate box and useful-sample fraction, then returns its finite
        nonnegative measure.
    sampler : Callable[[Box, int, np.random.Generator], FloatArray] | None
        Optional box sampler returning ``(n_samples, n_variables)`` designs;
        ``None`` selects uniform sampling.
    trimmer : BoxTrimmingStrategy | None
        Optional strategy that removes excluded sample rows from the candidate box while protecting
        viable rows. Box SSO calls it with ``controls=BoxTrimmingControls(...)``.
    save_candidate_box_before_trim : bool
        Whether each iteration retains the candidate box before trimming.
    save_candidate_box_after_trim : bool
        Whether each iteration retains the candidate box after trimming.
    """

    trimming_slack: float = 0.5
    trimming_passes: TrimmingPasses = TrimmingPasses.FULL
    measure: Callable[[Box, float], float] | None = None
    sampler: Callable[[Box, int, np.random.Generator], FloatArray] | None = None
    trimmer: BoxTrimmingStrategy | None = None
    save_candidate_box_before_trim: bool = False
    save_candidate_box_after_trim: bool = False

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        super(BoxSsoOptions, self).__post_init__()
        object.__setattr__(
            self,
            "trimming_passes",
            _coerce_enum(self.trimming_passes, TrimmingPasses),
        )
        if not 0 <= self.trimming_slack <= 1:
            raise ValueError("trimming_slack must lie in [0, 1]")
        for name in (
            "save_candidate_box_before_trim",
            "save_candidate_box_after_trim",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")


@dataclass(frozen=True, kw_only=True, slots=True)
class ComponentSsoOptions(CommonSsoOptions):
    """Component-specific padding, shape, construction, and trimming controls.

    Padding schedules use the same repeat-last convention as sample schedules.
    ``None`` for ``maximum_padding`` means no explicit cap; ``None`` for a
    strategy selects the package default.  Shape samples can be enabled and
    labelled useful independently in exploration and consolidation.  Region
    snapshots are ``None`` unless their retention flags (or ``save_spaces``)
    are enabled.
    Padding rows supplement region construction without new model evaluations. Shape rows describe
    component boundaries.
    A factory is a function that creates a configured candidate-region object from its local design
    bounds.

    Attributes
    ----------
    minimum_padding : Schedule | None
        Total full-design padding row minimum, supplemented after truncation.
    maximum_padding : Schedule | None
        Hard total full-design padding row maximum. All resolved minimum and
        maximum entries must be ordered, including repeat-last tails.
    maximum_shape_samples : int | None, default=100000
        Maximum generated shape rows. Every shape sampler receives it through
        ``ShapeSamplingControls``. The built-in shape sampler checks it before construction.
        Component SSO rejects a returned shape sample with more rows.
    maximum_sampler_evaluations : int | None, default=None
        Hard proposal cap for each candidate-sampler call, passed as
        ``SamplingControls.maximum_evaluations``. A proposal is one candidate-region membership
        test, not a model evaluation. The same cap applies to each call that completes shape
        rows. Before each call, component SSO stops with ``work-limit`` when
        ``number_samples * n_components`` exceeds the cap. ``None`` sets no cap.
    use_padding : bool
        If true, include generated padding rows as acceptable, non-useful
        evidence during component trimming.
    use_shape_samples_exploration : bool
        Whether exploration trimming includes boundary-shape samples.
    use_shape_samples_consolidation : bool
        Whether consolidation trimming includes boundary-shape samples.
    shape_samples_useful_exploration : bool
        Whether exploration shape samples are intermediate viable anchors.
        Shape rows never protect per-iteration or final leanness.
    shape_samples_useful_consolidation : bool
        Whether consolidation shape samples are intermediate viable anchors.
        Shape rows never protect per-iteration or final leanness.
    shape_type : ShapeType | None
        If supplied, override both phase choices. ``None`` preserves their
        separate settings. See :class:`ShapeType` for construction and work tradeoffs.
    shape_type_exploration : ShapeType, default=ShapeType.ADVANCED
        Construct each component's shape evidence with complements inside the
        other component regions. This can require more sampling work.
    shape_type_consolidation : ShapeType, default=ShapeType.SIMPLE
        Combine component shape coordinates in shared rows. Fill missing local
        coordinates from the proposal box. Changed evidence can change trimmed geometry.
    reuse_previous_samples : bool
        Whether retained samples from the prior iteration are reused.
    save_padding_samples : bool
        Whether generated padding samples are retained in iteration records.
    save_sampling_box_before_trim : bool
        Whether per-component sampling boxes are retained before trimming.
    save_sampling_box_after_trim : bool
        Whether per-component sampling boxes are retained after trimming.
    save_candidate_regions_before_trim : bool
        Whether component candidate regions are retained before trimming.
    save_candidate_regions_after_trim : bool
        Whether component candidate regions are retained after trimming.
    trimming_passes : TrimmingPasses
        Removal-order and anchor search policy. See :class:`TrimmingPasses`
        for the distinct box/component shortcuts and work-versus-geometry tradeoff.
    candidate_sampler : ComponentSamplingStrategy | None
        Optional strategy returning candidate full designs and diagnostics. Component SSO calls
        it with ``controls=SamplingControls(...)``.
    padding_sampler : Callable[[Box, int, np.random.Generator], FloatArray] | None
        Optional sampler for padding designs inside component proposal boxes.
    shape_sampler : ComponentShapeStrategy | None
        Optional strategy for generating component boundary-shape samples. Component SSO calls
        it with ``controls=ShapeSamplingControls(...)``.
    candidate_factories : callable or tuple of callable, optional
        One shared factory or one per component. A factory receives local outer
        bounds and returns a configured region whose initialize_from_box method
        applies the numeric seed. None uses PlanarRegion with default settings.
    trimmer : ComponentTrimmingStrategy | None
        Optional strategy that trims component regions while preserving viable full-design rows.
        Component SSO calls it with ``controls=ComponentTrimmingControls(...)``.
    optimal_choice : OptimalComponentChoiceStrategy | None
        Optional strategy for choosing among eligible trimming candidates.
    cut_cost : CutCostStrategy | None
        Optional function or object that can be called assigning a cost to each proposed component
        cut.
    component_choice : ComponentChoiceStrategy | None
        Optional function or object that can be called that ranks the best cut proposed for each
        component;
        ``None`` selects balanced component choice.
    geometry_work : GeometryWorkPolicy
        Scoped geometric comparison cell limit used for convergence,
        repeatable trimming ties, and custom-result containment.
    save_trimming_diagnostics : bool, default=False
        Retain one cut description per applied trimming and leanness cut in each
        iteration record. Memory grows with the number of applied cuts and the
        size of their geometry. Small work/completion counters remain available
        when history is omitted.
    """

    minimum_padding: Schedule | None = None
    maximum_padding: Schedule | None = None
    maximum_shape_samples: int | None = 100_000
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
    geometry_work: GeometryWorkPolicy = field(default_factory=GeometryWorkPolicy)
    save_trimming_diagnostics: bool = False

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        super(ComponentSsoOptions, self).__post_init__()
        if not isinstance(self.geometry_work, GeometryWorkPolicy):
            raise TypeError("geometry_work must be GeometryWorkPolicy")
        object.__setattr__(
            self,
            "trimming_passes",
            _coerce_enum(self.trimming_passes, TrimmingPasses),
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
        if self.maximum_shape_samples is not None and (
            isinstance(self.maximum_shape_samples, bool)
            or not isinstance(self.maximum_shape_samples, int)
            or self.maximum_shape_samples < 0
        ):
            raise ValueError("maximum_shape_samples must be nonnegative or None")
        if self.maximum_sampler_evaluations is not None and (
            isinstance(self.maximum_sampler_evaluations, bool)
            or not isinstance(self.maximum_sampler_evaluations, int)
            or self.maximum_sampler_evaluations <= 0
        ):
            raise ValueError("maximum_sampler_evaluations must be a positive integer or None")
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
            None if self.shape_type is None else _coerce_enum(self.shape_type, ShapeType)
        )
        object.__setattr__(self, "shape_type", shape_override)
        for name in ("shape_type_exploration", "shape_type_consolidation"):
            object.__setattr__(
                self,
                name,
                shape_override
                if shape_override is not None
                else _coerce_enum(getattr(self, name), ShapeType),
            )

    def padding_limits(self, iteration: int) -> tuple[int, int | None]:
        """Resolve minimum and maximum padding counts for an iteration.

        Returns ``(0, None)`` for unspecified schedules.  Tuple schedules
        repeat their last element.

        Parameters
        ----------
        iteration : int
            Zero-based iteration index.

        Returns
        -------
        tuple[int, int | None]
            Total-row lower and hard upper padding limits.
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
    """Validate a nonempty scalar or repeat-last integer schedule."""
    values: Sequence[int] = (schedule,) if isinstance(schedule, int) else schedule
    minimum = 1 if positive else 0
    if len(values) == 0 or any(
        isinstance(value, bool) or not isinstance(value, int) or value < minimum for value in values
    ):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must contain {qualifier} integers")


def _schedule_value(schedule: Schedule, iteration: int) -> int:
    """Return a schedule entry, repeating the final entry when necessary."""
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if isinstance(schedule, int):
        return schedule
    return schedule[min(iteration, len(schedule) - 1)]


def _evaluations_for_iterations(schedule: Schedule, iterations: int) -> int:
    """Return total evaluations consumed by ``iterations`` schedule entries."""
    if isinstance(schedule, int):
        return schedule * iterations
    specified = min(iterations, len(schedule))
    total = sum(schedule[:specified])
    return total + max(0, iterations - len(schedule)) * schedule[-1]


def _iterations_within_budget(schedule: Schedule, budget: int) -> int:
    """Return the largest whole-iteration count fitting an evaluation budget."""
    if isinstance(schedule, int):
        return budget // schedule
    used = 0
    for specified, count in enumerate(schedule):
        if used + count > budget:
            return specified
        used += count
    return len(schedule) + (budget - used) // schedule[-1]


def _empty_int_series() -> IntArray:
    """Return an empty per-iteration integer series."""
    return np.empty(0, dtype=int)


def _empty_float_series() -> FloatArray:
    """Return an empty per-iteration floating-point series."""
    return np.empty(0, dtype=float)


def _empty_float_matrix() -> FloatArray:
    """Return an empty per-iteration, per-variable floating-point matrix."""
    return np.empty((0, 0), dtype=float)


@dataclass(frozen=True, slots=True, eq=False)
class BoxRunMetrics(ImmutableArrayRecord):
    """Aligned one-dimensional time series derived from a box result.

    Every array has ``n_iterations`` rows.  Measures use the measure
    configured function's units, normalized measures and change ratios are
    dimensionless, and all time series are in seconds.  Per-design-variable
    series have shape ``(n_iterations, n_variables)``.

    Change ratios divide each iteration by its predecessor, with a zero
    predecessor for the first iteration; the first entry is therefore
    ``inf`` (or ``nan`` for a zero measure).

    Attributes
    ----------
    phase : tuple[OptimizationPhase, ...]
        Exploration or consolidation phase for the record.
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
    normalized_measure : FloatArray
        Post-trim candidate-box measure normalized by the design-space
        measure, both evaluated with the configured measure function.
    growth_rate : FloatArray
        Growth rate applied at each recorded iteration.
    cumulative_time : FloatArray
        Wall-clock duration or cumulative time in seconds.
    final_measure : float | None
        Measure of the returned geometry, evaluated after final leanness.
        This is separate from sampled iteration measures; ``None`` means
        unavailable.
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
        Whether any iteration produced a useless design, meaning requirement
        spaces are relevant for the run.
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
    normalized_measure_before_trim : FloatArray
        Pre-trim candidate-box measure normalized by the design-space measure.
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
    time_elapsed_trim : FloatArray
        Per-iteration seconds spent trimming the candidate region.
    time_elapsed_convergence : FloatArray
        Per-iteration seconds spent checking convergence.
    time_elapsed_iteration : FloatArray
        Total per-iteration wall-clock seconds; ``cumulative_time`` is its
        cumulative sum.
    """

    phase: tuple[OptimizationPhase, ...]
    evaluations: IntArray
    cumulative_evaluations: IntArray
    purity: FloatArray
    measure_before_trim: FloatArray
    measure_after_trim: FloatArray
    normalized_measure: FloatArray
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
    normalized_measure_before_trim: FloatArray = field(default_factory=_empty_float_series)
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


@dataclass(frozen=True, slots=True, eq=False)
class ComponentRunMetrics(BoxRunMetrics):
    """Box-style metrics augmented with component and padding time series.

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
    normalized_component_measure_before_trim : FloatArray
        ``component_measure_before_trim`` divided by the design-space volume
        of the corresponding component.
    normalized_component_measure_after_trim : FloatArray
        ``component_measure_after_trim`` divided by the design-space volume
        of the corresponding component.
    ratio_component_measure_change_before_trim : FloatArray
        Iteration-over-iteration ratio of the pre-trim component measures.
    ratio_component_measure_change_after_trim : FloatArray
        Iteration-over-iteration ratio of the post-trim component measures.
    time_elapsed_shape : FloatArray
        Per-iteration seconds spent generating boundary-shape samples.
    time_elapsed_prepare : FloatArray
        Per-iteration seconds spent assembling the trimming sample set.
    time_elapsed_trimming_order : FloatArray
        Per-iteration seconds spent computing the removal order.
    time_elapsed_leanness : FloatArray
        Per-iteration seconds spent applying the leanness pass.

    Notes
    -----
    ``measure_before_trim``/``measure_after_trim`` and their normalized and
    ratio counterparts inherited from :class:`BoxRunMetrics` are the total
    (all-component) series; the total measures are normalized by the volume
    design space.
    """

    generated_padding: IntArray = field(default_factory=_empty_int_series)
    used_padding: IntArray = field(default_factory=_empty_int_series)
    padding_ratio: FloatArray = field(default_factory=_empty_float_series)
    shape_samples: IntArray = field(default_factory=_empty_int_series)
    component_measure_before_trim: FloatArray = field(default_factory=_empty_float_matrix)
    component_measure_after_trim: FloatArray = field(default_factory=_empty_float_matrix)
    normalized_component_measure_before_trim: FloatArray = field(
        default_factory=_empty_float_matrix
    )
    normalized_component_measure_after_trim: FloatArray = field(default_factory=_empty_float_matrix)
    ratio_component_measure_change_before_trim: FloatArray = field(
        default_factory=_empty_float_matrix
    )
    ratio_component_measure_change_after_trim: FloatArray = field(
        default_factory=_empty_float_matrix
    )
    time_elapsed_shape: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_prepare: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_trimming_order: FloatArray = field(default_factory=_empty_float_series)
    time_elapsed_leanness: FloatArray = field(default_factory=_empty_float_series)
