"""Define region interfaces, evidence records, and input validation.

Membership queries return aligned inside labels and scores. Each point-matrix row is one sample.
The shared records preserve region evidence, classification results, and measure estimates.
Validation checks dimensions and values before region algorithms use them.
The evidence helpers merge labeled rows, derive evidence boxes, and mark shape rows. Planar and
corner regions also label their evidence by their own geometric membership.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_samples,
)
from designopt.core.geometry import Box, bounding_boxes
from designopt.core.validation import validate_integer

from .._sample_contracts import _binary_labels as _binary_labels
from .._sample_contracts import _points as _points
from ..geometry_policy import GeometryUnavailableError, GeometryWorkPolicy

if TYPE_CHECKING:
    from .bounding_box import BoundingBoxRegion
    from .convex_hull import ConvexHullRegion
    from .corner import CornerRemovalRegion
    from .planar import PlanarRegion

MEASURE_ESTIMATION_SEED = 0
"""Seed of the local generator used by Monte Carlo region-measure estimates.

Region ``measure`` properties deliberately do not accept an injected
generator: a fixed seed keeps repeated queries of the same region equal and
leaves any caller-supplied generator untouched.
"""

_MEASURE_PROPERTY_MAXIMUM_SAMPLES = 100_000
"""Largest evidence-derived sample count of the planar and corner ``measure`` property.

It equals the default ``maximum_evaluations`` of ``estimate_measure``, so the derived count of
the property always fits that budget.
"""


class TrimmingGeometryUnavailableError(ValueError):
    """Report trimming geometry that lacks sufficient evidence or reliable arithmetic.

    An unavailable proposal cannot certify a removal mask or retained geometry.
    It must not be treated as an ordinary proposal that removes no points.
    """


def _binary_logical(value: object, name: str) -> bool:
    """Normalize a scalar Boolean or a numeric zero or one to a Boolean.

    Parameters
    ----------
    value : object
        Boolean, or a real number equal to 0 or 1.
    name : str
        Option name used in the error message.

    Returns
    -------
    bool
        The logical value.

    Raises
    ------
    TypeError
        If ``value`` is neither a Boolean nor a finite 0 or 1.
    """

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(numeric)
    raise TypeError(f"{name} must be bool or numeric zero/one")


def _strict_logical(value: object, name: str) -> bool:
    """Normalize a scalar Boolean while rejecting numeric substitutes.

    Parameters
    ----------
    value : object
        Python or NumPy Boolean.
    name : str
        Option name used in the error message.

    Returns
    -------
    bool
        The value as a Python Boolean.

    Raises
    ------
    TypeError
        If ``value`` is not a Boolean.
    """

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be bool")
    return bool(value)


def _validate_region_fields(bounds: Box, definition: RegionDefinition | None) -> None:
    """Require a positive-width design domain and evidence rows with one column per variable.

    Parameters
    ----------
    bounds : Box
        Design domain of the region.
    definition : RegionDefinition | None
        Retained evidence, or ``None``.

    Raises
    ------
    ValueError
        If the domain has no dimension or a zero-width coordinate, or the evidence width
        differs from the domain dimension.
    """
    if bounds.dimension == 0 or np.any(bounds.lengths <= 0):
        raise ValueError("candidate-region bounds must have positive width")
    if definition is not None and definition.samples.shape[1] != bounds.dimension:
        raise ValueError("definition and bounds dimensions differ")


def _validate_contained_box(bounds: Box, box: object, name: str) -> None:
    """Require a candidate or proposal box that lies inside the region domain.

    ``name`` is the checked argument or field, such as ``initial_box`` or ``sampling_bounds``.
    A value that is not a :class:`~designopt.core.geometry.Box` raises the dimension error.

    Parameters
    ----------
    bounds : Box
        Design domain of the region.
    box : object
        Candidate box.
    name : str
        Argument name used in error messages.

    Raises
    ------
    ValueError
        If ``box`` is not a ``Box`` of the domain dimension or extends outside ``bounds``.
    """
    if not isinstance(box, Box) or box.dimension != bounds.dimension:
        raise ValueError(f"{name} and candidate-region dimensions differ")
    if np.any(box.lower < bounds.lower) or np.any(box.upper > bounds.upper):
        raise ValueError(f"{name} must lie inside candidate-region bounds")


def _merge_labeled_evidence(
    region: BoundingBoxRegion | ConvexHullRegion, samples: ArrayLike, is_inside: ArrayLike | None
) -> tuple[FloatArray, BoolArray]:
    """Merge evidence, restricting prior inside rows by the new labeled fit.

    New labels override old labels at duplicate coordinates. When new evidence
    includes both inside and outside rows, the geometry fitted to its inside
    rows restricts which previously inside rows may remain inside.

    Parameters
    ----------
    region : CandidateRegion
        Box or hull candidate whose previous definition supplies retained evidence.
    samples : array_like
        New finite rows with one column per local design variable.
    is_inside : array_like or None
        Binary row labels. ``None`` labels every new row inside.

    Returns
    -------
    tuple of numpy.ndarray and numpy.ndarray
        Unique sample rows and aligned labels. The last label at each coordinate wins.

    Notes
    -----
    A mixed-label fit supplies a geometric restriction on prior inside evidence.
    Labels alone do not establish membership between the sampled points.
    """
    points = _points(samples, region.bounds.dimension)
    labels = (
        np.ones(points.shape[0], dtype=bool)
        if is_inside is None
        else _binary_labels(is_inside, points.shape[0])
    )
    if region.definition is not None:
        prior_labels = region.definition.is_inside.copy()
        if np.any(labels) and np.any(~labels):
            fresh = region.generated(points, labels)
            prior_labels &= fresh.classify(region.definition.samples).is_inside
        points = np.vstack((region.definition.samples, points))
        labels = np.r_[prior_labels, labels]
    if points.shape[0]:
        _, last = np.unique(points[::-1], axis=0, return_index=True)
        indices = points.shape[0] - 1 - last
        points, labels = points[indices], labels[indices]
    return points, labels


def _inside_evidence_box(definition: RegionDefinition, bounds: Box) -> Box:
    """Return the tight box of inside evidence rows, clipped to the design domain.

    The box uses the coordinate extrema of the inside rows. Without inside evidence, it is
    ``bounds``. Planar and corner regions use it as their default proposal box.

    Parameters
    ----------
    definition : RegionDefinition
        Evidence rows and inside labels.
    bounds : Box
        Design domain of the region.

    Returns
    -------
    Box
        Tight inside-evidence box clipped to ``bounds``, or ``bounds``.
    """
    inside = definition.samples[definition.is_inside]
    if inside.shape[0] == 0:
        return bounds
    return Box(
        np.maximum(np.min(inside, axis=0), bounds.lower),
        np.minimum(np.max(inside, axis=0), bounds.upper),
    )


def _definition_boxes(definition: RegionDefinition, bounds: Box) -> tuple[Box, Box]:
    """Return tight and relaxed evidence boxes clipped to the design domain.

    Parameters
    ----------
    definition : RegionDefinition
        Finite sample rows and aligned inside labels.
    bounds : Box
        Outer domain containing the inside evidence.

    Returns
    -------
    tuple of Box and Box
        Tight and relaxed boxes. Without inside evidence, both equal ``bounds``.

    Notes
    -----
    The tight box uses inside coordinate extrema. The relaxed box extends each face
    to the nearest outside point whose other coordinates project inside the tight box.
    If no such point exists, the corresponding data extremum sets that face.
    """

    if not np.any(definition.is_inside):
        return bounds, bounds
    _, relaxed = bounding_boxes(definition.samples, definition.is_inside)
    return (
        _inside_evidence_box(definition, bounds),
        Box(np.maximum(relaxed.lower, bounds.lower), np.minimum(relaxed.upper, bounds.upper)),
    )


def _shape_definition(
    samples: FloatArray,
    is_inside: BoolArray,
    anchors: Sequence[FloatArray] = (),
    *,
    include_anchors: bool = True,
) -> BoolArray:
    """Mark coordinate extrema and optional cut anchors as shape evidence.

    Parameters
    ----------
    samples : FloatArray
        Finite sample matrix with shape ``(n_samples, dimension)``.
    is_inside : BoolArray
        Aligned membership labels.
    anchors : sequence of FloatArray
        Cut anchors in the same coordinates as ``samples``.
    include_anchors : bool
        Also mark rows exactly equal to an anchor.

    Returns
    -------
    BoolArray
        Row mask marking global extrema, inside extrema, and selected anchors.

    Notes
    -----
    Extrema retain evidence for coordinate bounds. Anchors retain known cut locations.
    This finite evidence does not describe every point on the geometric boundary.
    """

    shape = np.zeros(samples.shape[0], dtype=bool)
    if samples.shape[0] == 0:
        return shape
    shape[np.argmin(samples, axis=0)] = True
    shape[np.argmax(samples, axis=0)] = True
    inside_indices = np.flatnonzero(is_inside)
    if inside_indices.size:
        inside = samples[inside_indices]
        shape[inside_indices[np.argmin(inside, axis=0)]] = True
        shape[inside_indices[np.argmax(inside, axis=0)]] = True
    if include_anchors:
        for anchor in anchors:
            shape[np.all(samples == anchor, axis=1)] = True
    return shape


def _extreme_evidence(definition: RegionDefinition) -> FloatArray:
    """Return the evidence rows that hold coordinate extrema of all rows and of inside rows.

    Corner and planar updates, and corner growth, keep only these earlier rows. They add the
    new samples, moved copies, and cut anchors. The kept
    rows preserve the lower and upper bound of every coordinate, for all and for inside
    evidence. Without this rule the evidence grows every iteration. Measure estimates draw
    ``measure_estimation_factor`` samples per evidence row, so their cost would grow with it.

    Parameters
    ----------
    definition : RegionDefinition
        Evidence rows and inside labels.

    Returns
    -------
    FloatArray, shape (n_kept, n_variables)
        Rows that hold a coordinate minimum or maximum of all rows or of the inside rows.
    """
    keep = _shape_definition(definition.samples, definition.is_inside, include_anchors=False)
    return np.asarray(definition.samples[keep], dtype=np.float64)


def _with_geometric_labels[R: (PlanarRegion, CornerRemovalRegion)](
    region: R,
    evidence: FloatArray,
    cuts: tuple[Any, ...],
    sampling_bounds: Box | None,
    redundancy_check_count: int,
    *,
    include_anchors: bool = True,
) -> R:
    """Return a cut region whose evidence labels come from its own geometric membership.

    Give ``region`` the new cuts, proposal envelope, and cadence count. Classify every evidence
    row against the design bounds and the cuts, without the evidence box. Store these labels
    and the shape rows of :func:`_shape_definition` as the new definition.

    Parameters
    ----------
    region : PlanarRegion or CornerRemovalRegion
        Region whose configuration the result keeps.
    evidence : FloatArray
        Finite rows with shape ``(n_samples, dimension)``.
    cuts : tuple
        Cuts of the result, of the cut type of ``region``.
    sampling_bounds : Box or None
        Explicit proposal envelope of the result. ``None`` uses the inside-evidence box.
    redundancy_check_count : int
        Completed pruning events since the last detailed redundancy check.
    include_anchors : bool, default=True
        Also mark rows equal to a cut anchor as shape rows.

    Returns
    -------
    PlanarRegion or CornerRemovalRegion
        New read-only region with the same type as ``region``.

    Notes
    -----
    Planar and corner membership is a geometric rule. Supplied labels cannot define membership
    between sampled rows, so these regions recompute every label from their cuts. The first
    definition labels every row inside only so that the region counts as generated while it
    classifies its own evidence.
    """
    provisional = replace(
        region,
        cuts=cuts,
        definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
        sampling_bounds=sampling_bounds,
        redundancy_check_count=redundancy_check_count,
    )
    labels = provisional.classify(evidence, include_bounding_box=False).is_inside
    shape = _shape_definition(
        evidence, labels, [cut.anchor for cut in cuts], include_anchors=include_anchors
    )
    return replace(provisional, definition=RegionDefinition(evidence, labels, shape))


@dataclass(frozen=True, slots=True, eq=False)
class RegionClassification(ImmutableArrayRecord):
    """Inclusive region-membership mask and signed or ranked score.

    Both arrays have shape ``(n_samples,)``.  ``is_inside`` is authoritative;
    implemented region scores use nonpositive values for inside points.

    Attributes
    ----------
    is_inside : BoolArray
        Row-aligned inclusive region-membership mask.
    score : FloatArray
        One ranking score or one score per row.
    """

    is_inside: BoolArray
    score: FloatArray


@dataclass(frozen=True, slots=True)
class MeasureEstimate:
    """Report a bounded Monte Carlo measure estimate and its sampling inputs.

    Monte Carlo estimation multiplies proposal-box volume by the fraction of sampled points inside
    the region.

    ``standard_error`` estimates sampling uncertainty from the observed inside fraction and proposal
    volume.
    It does not prove feasibility or give a guaranteed error bound. ``evaluations`` is zero on a
    cache hit. ``sample_count`` describes the estimate actually returned.

    Attributes
    ----------
    value : float or None
        Estimated geometric measure in physical coordinates. ``None`` means undefined geometry.
    sample_count : int
        Number of rows used for the returned estimate; zero for undefined geometry.
    evaluations : int
        Membership rows evaluated during this request; zero on a cache hit.
    seed : int
        Seed of the local random number generator.
    cache_hit : bool
        Whether an existing estimate supplied the result.
    standard_error : float or None
        Estimated sampling error in measure units; ``None`` for undefined geometry.
    """

    value: float | None
    sample_count: int
    evaluations: int
    seed: int
    cache_hit: bool
    standard_error: float | None


def _estimate_measure(
    region: PlanarRegion | CornerRemovalRegion,
    number_samples: int | None,
    seed: int,
    maximum_evaluations: int | None,
    refresh: bool,
) -> MeasureEstimate:
    """Estimate one read-only region without changing caller random number generator (RNG) state.

    Count uniformly sampled points inside the region and multiply their fraction by proposal-box
    volume. This is Monte Carlo estimation.
    Reusing the saved estimate for an identical count and seed is memoization. A local generator
    isolates sampling from caller state.

    Parameters
    ----------
    region : PlanarRegion or CornerRemovalRegion
        Read-only geometry whose proposal box and membership define the estimate.
    number_samples : int or None
        Positive requested count. ``None`` uses the region count or evidence-row factor.
    seed : int
        Local random number generator seed.
    maximum_evaluations : int or None
        Nonnegative cap on new membership rows. ``None`` removes this cap.
    refresh : bool
        Recompute even when the count and seed already have a cached estimate.

    Returns
    -------
    MeasureEstimate
        Value and sampling evidence. Undefined geometry returns ``None`` and zero work.

    Raises
    ------
    TypeError
        ``seed``, ``number_samples``, or ``maximum_evaluations`` is not an integer.
    ValueError
        ``number_samples`` is below one or ``maximum_evaluations`` is negative.
    GeometryUnavailableError
        An uncached estimate exceeds ``maximum_evaluations``. Its status is ``work-limit``.
        This error is a ValueError.
    """
    seed = validate_integer(seed, "seed")
    count = (
        validate_integer(number_samples, "number_samples", minimum=1)
        if number_samples is not None
        else (
            region.measure_samples
            or region.measure_estimation_factor
            * max(1, region.definition.samples.shape[0] if region.definition else 1)
        )
    )
    if maximum_evaluations is not None:
        maximum_evaluations = validate_integer(
            maximum_evaluations, "maximum_evaluations", minimum=0
        )
    cache = region._estimate_cache
    key = (count, seed)
    if not refresh and key in cache:
        prior = cache[key]
        return MeasureEstimate(prior.value, count, 0, seed, True, prior.standard_error)
    if region.definition is None:
        return MeasureEstimate(None, 0, 0, seed, False, None)
    if maximum_evaluations is not None and count > maximum_evaluations:
        raise GeometryUnavailableError(
            "measure estimate exceeds maximum_evaluations", status="work-limit"
        )
    box = region.sampling_box
    points = box.interpolate(np.random.default_rng(seed).random((count, box.dimension)))
    fraction = float(np.mean(region.classify(points).is_inside))
    result = MeasureEstimate(
        box.measure * fraction,
        count,
        count,
        seed,
        False,
        box.measure * float(np.sqrt(fraction * (1 - fraction) / count)),
    )
    cache[key] = result
    return result


def _measure_property_count(region: PlanarRegion | CornerRemovalRegion) -> int:
    """Return the Monte Carlo sample count of the scalar ``measure`` property.

    An explicit ``measure_samples`` is the caller's choice and is returned unchanged. Otherwise
    the count is ``measure_estimation_factor`` rows per evidence row, at most 100,000.

    Parameters
    ----------
    region : PlanarRegion or CornerRemovalRegion
        Generated region whose configuration and evidence set the count.

    Returns
    -------
    int
        Positive sample count.

    Notes
    -----
    The bound keeps the derived count inside the default 100,000-row budget of
    ``estimate_measure``, so the property gives a value for any number of evidence rows. Without
    it, more than 10,000 evidence rows with the default factor of 10 would exceed the budget and
    the property would raise a work-limit error. Below the bound the count, and so the estimate,
    is the same as the default count of ``estimate_measure``. Above it, the estimate uses fewer
    rows than the evidence-row rule asks for. Its standard error is then at most
    ``0.5 * V / sqrt(100,000)``, about ``0.0016 * V``, where ``V`` is the proposal-box volume.
    """
    if region.measure_samples is not None:
        return region.measure_samples
    rows = region.definition.samples.shape[0] if region.definition is not None else 1
    return min(region.measure_estimation_factor * max(1, rows), _MEASURE_PROPERTY_MAXIMUM_SAMPLES)


class SamplingMethod(Protocol):
    """Generate samples from a box with scoped keyword options. Each row is one point."""

    def __call__(
        self,
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: object,
    ) -> object:
        """Generate the requested number of points inside a box.

        Parameters
        ----------
        box : Box
            Inclusive proposal bounds.
        number_samples : int
            Required row count.
        rng : numpy.random.Generator
            Generator for the method's draws.
        **options : object
            Scoped keyword choices interpreted by this method.

        Returns
        -------
        object
            Finite real matrix with shape ``(number_samples, box.dimension)`` inside the box.
            The configured method determines the proposal distribution.
        """
        ...


@runtime_checkable
class RegionQuery(Protocol):
    """Declare read-only membership rules for region and family interfaces.

    Built-in box, planar, corner, hull and analytical regions implement these rules.
    Classification returns an authoritative label for each sample row.
    Sampling and trimming are independent capabilities. A caller-supplied analytical score
    controls its own boundary convention. Product-family searches accept any object with these
    members, including small adapters that have no sampling or trimming.

    Objects qualify by providing the listed methods and properties. This is structural typing;
    Protocol declares the required interface.

    Notes
    -----
    A membership box is an axis-aligned box outside which :meth:`classify` accepts no point.
    Every design that the region accepts therefore lies in it. Product-family searches intersect
    membership boxes: an empty intersection proves that no design lies in all regions. The
    declared domain ``bounds`` and a proposal box such as ``sampling_box`` cannot give this proof,
    because a region can accept points outside them. The membership box and the proposal box
    coincide only for some regions. ``None`` states that the region gives no membership box; it
    then constrains no coordinate of the intersection.
    """

    @property
    def bounds(self) -> Box:
        """Return the read-only declared design domain.

        Returns
        -------
        Box
            Coordinate limits used by the region's declared domain and proposals.
        """
        ...

    @property
    def membership_box(self) -> Box | None:
        """Return a box outside which :meth:`classify` accepts no point.

        Returns
        -------
        Box | None
            Finite box with ``bounds.dimension`` coordinates that contains every accepted point,
            or ``None`` when the region gives no such box.
        """
        ...

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Return row-aligned membership and geometric scores.

        Parameters
        ----------
        samples : array_like
            Finite matrix with one sample per row and one column per local coordinate.

        Returns
        -------
        RegionClassification
            Authoritative labels and nonpositive-inside scores in the same row order.
        """
        ...


@runtime_checkable
class GeometryComparable(Protocol):
    """Custom geometry hooks used by bounded component optimization.

    Hooks accept a scoped ``policy`` keyword, honor its applicable work limits,
    and raise when a proof cannot be completed. Change is a finite nonnegative
    normalized distance; subset returns a Boolean result supported by a containment proof.
    """

    def geometry_change(self, current: RegionQuery, *, policy: GeometryWorkPolicy) -> float:
        """Return normalized geometric change against the matching domain.

        Parameters
        ----------
        current : RegionQuery
            Region with the same declared domain.
        policy : GeometryWorkPolicy
            Applicable reconstruction and comparison work limits.

        Returns
        -------
        float
            Finite nonnegative change supported by the custom geometric comparison.

        Raises
        ------
        GeometryUnavailableError
            The comparison cannot be certified.
        """
        ...

    def is_geometry_subset_of(self, container: RegionQuery, *, policy: GeometryWorkPolicy) -> bool:
        """Prove that every retained point also belongs to the container.

        Parameters
        ----------
        container : RegionQuery
            Proposed containing region with the same declared domain.
        policy : GeometryWorkPolicy
            Applicable reconstruction and comparison work limits.

        Returns
        -------
        bool
            Containment result supported by a geometric proof.

        Raises
        ------
        GeometryUnavailableError
            Containment cannot be certified. Finite sample agreement alone is insufficient.
        """
        ...


@runtime_checkable
class CandidateRegion(RegionQuery, Protocol):
    """Portable geometry required interface shared by component candidate regions.

    ``bounds`` is the read-only outer design domain, while ``sampling_box`` is
    a possibly tighter proposal box. ``membership_box``, inherited from :class:`RegionQuery`,
    contains every accepted point; product-family searches use it for their proofs. Component
    optimization does not read it. ``measure`` may be ``None`` when no
    candidate geometry has yet been generated. ``definition`` exposes retained
    evidence semantically without requiring an ``active_design`` convenience
    property or a particular internal storage layout.
    A required interface specifies methods and properties. Any region object providing them can use
    this interface.

    Accepting any object that provides this interface is structural typing. Python Protocol declares
    the required geometry methods and properties.
    """

    @property
    def bounds(self) -> Box:
        """Return the read-only outer design-space box.

        Returns
        -------
        Box
            Lower and upper limits shared by all geometry in the region.
        """
        ...

    @property
    def sampling_box(self) -> Box:
        """Return the box from which new candidate points should be sampled.

        Returns
        -------
        Box
            Proposal limits, which may be tighter than :attr:`bounds`.
        """
        ...

    @property
    def measure(self) -> float | None:
        """Return the region's geometric measure when available.

        Returns
        -------
        float | None
            Region volume, or ``None`` when it has not been computed.
        """
        ...

    @property
    def definition(self) -> RegionDefinition | None:
        """Return retained candidate-region evidence when available.

        Returns
        -------
        RegionDefinition | None
            Samples and membership/shape labels, or ``None`` before the region
            has retained definition evidence.
        """
        ...

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Classify sample rows against the candidate-region geometry.

        Parameters
        ----------
        samples : array_like
            Values with samples on the first axis.

        Returns
        -------
        RegionClassification
            Inclusive membership mask and nonpositive-inside score for each row.
        """
        ...

    def expanded(self, growth_rate: float) -> Self:
        """Return a copy whose geometry is expanded within ``bounds``.

        Parameters
        ----------
        growth_rate : float
            Nonnegative fractional or absolute growth amount defined by the
            concrete region type.

        Returns
        -------
        Self
            New read-only region expanded within its design bounds.

        Raises
        ------
        GeometryUnavailableError
            The grown geometry cannot be constructed or represented.
        """
        ...


@runtime_checkable
class TrimmableCandidateRegion(CandidateRegion, Protocol):
    """Candidate geometry that performs its own initialization and trimming.

    The component coordinator passes proposal data back to its region without interpreting that
    data. Proposal masks have one row per supplied sample and one column per geometry description.
    Each creation or update method returns a separate read-only region while retaining object
    configuration.
    Component factories must additionally produce a supported built-in shape or
    implement GeometryComparable; capability validation precedes evaluator work.

    An optional Boolean attribute ``exact_proposal_masks`` states that applying a proposal
    removes from the current members exactly the rows of its mask, and that proposals do not
    depend on the cuts already applied. Component trimming then ranks proposals on their masks
    without building trial regions. A region without the attribute, or with False, is ranked
    on trial copies; a region that refits its geometry, such as a box or a hull, can remove
    other rows too.
    """

    def initialize_from_box(self, initial_box: Box) -> Self:
        """Return a region initialized from a local box inside its design bounds.

        Parameters
        ----------
        initial_box : Box
            Proposal envelope contained in the declared domain.

        Returns
        -------
        Self
            Separate read-only region with the same configuration. The representation decides
            whether initialization also constructs explicit geometry.
        """
        ...

    def propose_trimming(
        self, samples: ArrayLike, remove_index: int, is_keep: ArrayLike
    ) -> tuple[BoolArray, Sequence[object]]:
        """Return candidate removal masks for one rejected sample row.

        Parameters
        ----------
        samples : array_like
            Local component rows currently inside this region.
        remove_index : int
            Zero-based rejected-row index within ``samples``.
        is_keep : array_like
            Binary row mask selecting evidence to protect.

        Returns
        -------
        tuple of numpy.ndarray and sequence
            Boolean masks with shape ``(n_samples, n_proposals)`` and aligned opaque descriptions.

        Raises
        ------
        TrimmingGeometryUnavailableError
            Evidence or arithmetic cannot establish a proposal.
        GeometryUnavailableError
            A geometry proof is unavailable under the applicable policy.
        """
        ...

    def apply_trimming(
        self,
        samples: ArrayLike,
        is_inside: ArrayLike,
        information: Sequence[object],
        *,
        trial: bool = False,
    ) -> Self:
        """Return an updated region from labels and selected proposal descriptions.

        Parameters
        ----------
        samples : array_like
            Local component rows used to refresh evidence.
        is_inside : array_like
            Membership labels after applying selected removal masks.
        information : sequence of object
            Selected descriptions returned by this region's proposal method.
        trial : bool, default=False
            If true, the result only ranks this proposal. The region can then skip work that
            changes membership at most within its own redundancy tolerance. Component trimming
            applies the selected proposal again with ``trial=False``.

        Returns
        -------
        Self
            Separate read-only region retaining its configured options.

        Notes
        -----
        Each representation interprets its own descriptions. Box and hull regions refit labels.
        Planar and corner regions add cuts and recompute geometric membership.
        Of the built-in regions, only planar regions have a cheaper trial form: they skip the
        detailed redundancy check.
        Unavailable geometry raises an error instead of producing a false empty result.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class RegionDefinition(ImmutableArrayRecord):
    """Samples and membership/shape labels retained as region evidence.

    Parameters
    ----------
    samples : array-like, shape (n_samples, dimension)
        Finite evaluated or constructed points.
    is_inside : array-like of bool, shape (n_samples,)
        Region-membership evidence.
    is_shape : array-like of bool, optional
        Rows defining the boundary.  Defaults to ``is_inside``.
    """

    samples: FloatArray
    is_inside: BoolArray
    is_shape: BoolArray | None = None

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data."""
        samples = as_samples(self.samples, name="definition samples")
        inside = _binary_labels(self.is_inside, samples.shape[0])
        shape = (
            inside
            if self.is_shape is None
            else _binary_labels(self.is_shape, samples.shape[0], "is_shape")
        )
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "is_inside", inside)
        object.__setattr__(self, "is_shape", shape)
        ImmutableArrayRecord.__post_init__(self)
