# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define region interfaces, evidence records, and input validation.

Membership queries return aligned inside labels and scores. Each point-matrix row is one sample.
The shared records preserve region evidence, classification results, and measure estimates.
Validation checks dimensions and values before region algorithms use them.
The evidence helpers merge labeled rows, derive evidence boxes, and mark shape rows. Planar and
corner regions also label their evidence by their own geometric membership.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Protocol, Self, cast, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_samples,
)
from designoptpy.core.geometry import Box, bounding_boxes
from designoptpy.core.validation import validate_integer

from .._sample_contracts import _binary_labels as _binary_labels
from .._sample_contracts import _points as _points
from ..geometry_policy import GeometryWorkPolicy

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


class TrimmingGeometryUnavailableError(ValueError):
    """Report trimming geometry that lacks sufficient evidence or reliable arithmetic.

    An unavailable proposal cannot certify a removal mask or retained geometry.
    It must not be treated as an ordinary proposal that removes no points.
    """


class RankDeficientEvidenceError(TrimmingGeometryUnavailableError):
    """Report hull evidence that cannot span a full-dimensional hull.

    :meth:`~designoptpy.sso.regions.ConvexHullRegion.apply_trimming` raises this error when
    the rows that its hull fit needs have at most ``d`` rows, or their differences have a
    numerical rank below ``d``, in ``d`` coordinates. Those rows are the new inside rows of a
    mixed-label update and the merged inside evidence.

    Such rows span a lower-dimensional set: a point, a segment, or a flat polygon. The set is
    well defined, but its measure is zero, and a hull region in ``d`` coordinates cannot
    represent it. The error therefore marks a rank-deficient region, not a failure of the
    floating-point arithmetic. Component trimming rejects a proposal trial that raises it and
    counts the trial in ``rank_deficient_trials`` (see
    :class:`~designoptpy.sso.ComponentTrimResult`). Every other caller sees
    the parent class, so evidence refresh and the update of a selected proposal keep the
    unavailable-geometry path.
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

    Returns
    -------
    None
        No return value.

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
    A value that is not a :class:`~designoptpy.core.geometry.Box` raises the dimension error.

    Parameters
    ----------
    bounds : Box
        Design domain of the region.
    box : object
        Candidate box.
    name : str
        Argument name used in error messages.

    Returns
    -------
    None
        No return value.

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
    The region's ``_fitted_membership`` performs this fit and test. A built-in box region fits
    only its box; hull regions and box subclasses fit a complete region and classify with it.
    A built-in box or hull region tests only the prior rows that are still labeled inside,
    because a row labeled outside stays outside; other regions test every prior row.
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
            if _labels_are_row_independent(region):
                # A prior row labeled outside stays outside, so only the prior inside rows need
                # the fitted test. A built-in region labels each row alone, so the labels of
                # these rows are the same as in a test of every prior row.
                inside_rows = np.flatnonzero(prior_labels)
                prior_labels[inside_rows] = region._fitted_membership(
                    points, labels, region.definition.samples[inside_rows]
                )
            else:
                prior_labels &= region._fitted_membership(points, labels, region.definition.samples)
        points = np.vstack((region.definition.samples, points))
        labels = np.r_[prior_labels, labels]
    if points.shape[0]:
        _, last = np.unique(points[::-1], axis=0, return_index=True)
        indices = points.shape[0] - 1 - last
        points, labels = points[indices], labels[indices]
    return points, labels


def _inside_evidence_box(definition: RegionDefinition, bounds: Box) -> Box:
    """Return the tight box of the inside evidence rows that lie in the design domain.

    The box uses the coordinate extrema of the inside rows inside ``bounds``, so it lies in
    ``bounds``. Planar and corner regions without an explicit envelope use it as their envelope:
    their membership is the domain, this box, and the cuts. Box and hull regions use the
    clipped extrema of :func:`_definition_boxes` instead.

    Parameters
    ----------
    definition : RegionDefinition
        Evidence rows and inside labels.
    bounds : Box
        Design domain of the region.

    Returns
    -------
    Box
        Tight box of the in-domain inside rows.

    Raises
    ------
    ValueError
        No inside row lies in ``bounds``. A cut region then has no envelope, and the
        domain is not a substitute: the cuts alone do not state where evidence supports the
        region.
    """
    rows = definition.samples
    inside = rows[definition.is_inside & bounds.contains(rows)]
    if inside.shape[0] == 0:
        raise ValueError("cut region needs an envelope or inside evidence")
    return Box(np.min(inside, axis=0), np.max(inside, axis=0))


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
    strict, relaxed = bounding_boxes(definition.samples, definition.is_inside)
    # Clip, not filter: a box or hull fitted to an inside row outside the domain still
    # reaches the domain face, so the clipped extrema contain its accepted points.
    return (
        Box(np.maximum(strict.lower, bounds.lower), np.minimum(strict.upper, bounds.upper)),
        Box(np.maximum(relaxed.lower, bounds.lower), np.minimum(relaxed.upper, bounds.upper)),
    )


#: Most row-anchor-coordinate comparisons in one block of :func:`_shape_definition`. The limit
#: bounds the temporary Boolean array; it changes only time and memory, not a shape row.
_SHAPE_BLOCK_ENTRIES = 2**20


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
    if include_anchors and len(anchors):
        anchor_rows = np.stack(anchors)
        # Rows equal to any anchor, in row blocks that bound the rows-by-anchors-by-coordinates
        # comparison. The comparison is numeric, so -0.0 matches 0.0, as one anchor at a time.
        step = max(1, _SHAPE_BLOCK_ENTRIES // anchor_rows.size)
        for start in range(0, samples.shape[0], step):
            block = samples[start : start + step]
            shape[start : start + step] |= np.any(
                np.all(block[:, None, :] == anchor_rows[None, :, :], axis=2), axis=1
            )
    return shape


def _extreme_evidence(definition: RegionDefinition) -> FloatArray:
    """Return the evidence rows that hold coordinate extrema of all rows and of inside rows.

    Corner and planar updates, and corner growth, keep only these earlier rows. They add the
    new samples, moved copies, and cut anchors. Corner
    growth also keeps every row outside the design domain unchanged. The kept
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


def _inside_labels(region: RegionQuery, samples: ArrayLike) -> BoolArray:
    """Return the inside labels of ``region.classify(samples)``, without scores where possible.

    Parameters
    ----------
    region : RegionQuery
        Region that labels the rows.
    samples : array_like
        Rows with one column per region coordinate.

    Returns
    -------
    BoolArray, shape (n_samples,)
        The labels of ``region.classify(samples).is_inside``.

    Raises
    ------
    ValueError
        As for the label query of ``region``.

    Notes
    -----
    Most callers read only the labels. A built-in box, hull, corner, or planar region answers
    with its label-only ``contains`` method, which gives the labels of ``classify`` without
    the score arithmetic. Errors that only that score arithmetic, or a skipped cut of a planar
    region, raises therefore do not occur for these regions. Every other region answers with
    ``classify``. This includes a subclass of a built-in class, because a subclass can change
    ``classify``.
    """
    from .bounding_box import BoundingBoxRegion
    from .convex_hull import ConvexHullRegion
    from .corner import CornerRemovalRegion
    from .planar import PlanarRegion

    if type(region) in (BoundingBoxRegion, ConvexHullRegion, CornerRemovalRegion, PlanarRegion):
        return cast(
            "BoundingBoxRegion | ConvexHullRegion | CornerRemovalRegion | PlanarRegion", region
        ).contains(samples)
    return region.classify(samples).is_inside


def _labels_are_row_independent(region: RegionQuery) -> bool:
    """Return whether the label of each row of ``region`` is independent of the other rows.

    Parameters
    ----------
    region : RegionQuery
        Region whose label queries a caller wants to group.

    Returns
    -------
    bool
        True for the exact built-in box, hull, corner, and planar classes. Their labels are
        comparisons and deficits of one row, summed in a fixed coordinate order, so a row gets
        the same label in any call. False for every other region, also a subclass, because the
        region protocol does not promise it. A caller may then group rows into one call only
        when the result cannot depend on the grouping.
    """
    from .bounding_box import BoundingBoxRegion
    from .convex_hull import ConvexHullRegion
    from .corner import CornerRemovalRegion
    from .planar import PlanarRegion

    return type(region) in (BoundingBoxRegion, ConvexHullRegion, CornerRemovalRegion, PlanarRegion)


def _with_geometric_labels[R: (PlanarRegion, CornerRemovalRegion)](
    region: R,
    evidence: FloatArray,
    cuts: tuple[Any, ...],
    sampling_bounds: Box | None,
    redundancy_check_count: int,
    *,
    shape_definition: str = "extremes-and-anchors",
) -> R:
    """Return a cut region whose evidence labels come from its own geometric membership.

    The function gives ``region`` the new cuts, envelope, and cadence count. It classifies
    every evidence row with the default membership: the design bounds, the envelope, and the
    cuts. It stores these labels and the shape rows of :func:`_shape_definition` as the new
    definition.

    Parameters
    ----------
    region : PlanarRegion or CornerRemovalRegion
        Region whose configuration the result keeps.
    evidence : FloatArray
        Finite rows with shape ``(n_samples, dimension)``.
    cuts : tuple
        Cuts of the result, of the cut type of ``region``.
    sampling_bounds : Box or None
        Explicit envelope of the result. ``None`` uses the box of the in-domain inside rows.
    redundancy_check_count : int
        Completed pruning events since the last detailed redundancy check.
    shape_definition : str, default="extremes-and-anchors"
        ``none`` marks no shape row. ``extremes`` marks coordinate extrema of all and inside
        evidence. ``extremes-and-anchors`` also marks rows equal to a cut anchor. The region
        constructor validates and normalizes this setting.

    Returns
    -------
    PlanarRegion or CornerRemovalRegion
        New read-only region with the same type as ``region``.

    Raises
    ------
    ValueError
        ``sampling_bounds`` is ``None`` and no evidence row lies in the domain and on the
        retained side of every cut. The region then has no envelope.

    Notes
    -----
    Planar and corner membership is a geometric rule. Supplied labels cannot define membership
    between sampled rows, so these regions recompute every label from their cuts. Without an
    explicit envelope, the first definition labels every row inside only so that the region
    counts as generated while it classifies its own evidence; its inside rows then give the
    provisional envelope. With an explicit envelope, membership reads only that envelope and
    the cuts, so the provisional region has no definition.

    The labels use the same test as :meth:`classify` with its default
    ``include_bounding_box=True``, so every row labeled inside is a member. A row outside the
    envelope is labeled outside, even when it satisfies every cut. With an explicit envelope,
    the provisional and the returned region have the same envelope and cuts, so the labels
    equal the membership of the returned region exactly. Without one, the provisional envelope
    is the box of every in-domain row; the returned envelope is the box of the inside rows,
    which contains every inside row.
    """
    # With an explicit envelope, membership reads only the envelope and the cuts, so the
    # provisional region needs no evidence record. Without one, the provisional record of every
    # row defines the envelope.
    provisional = replace(
        region,
        cuts=cuts,
        definition=None
        if sampling_bounds is not None
        else RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
        sampling_bounds=sampling_bounds,
        redundancy_check_count=redundancy_check_count,
    )
    labels = _inside_labels(provisional, evidence)
    if sampling_bounds is None and not np.any(labels):
        raise ValueError("cut region needs an envelope or inside evidence")
    shape = (
        np.zeros(evidence.shape[0], dtype=bool)
        if shape_definition == "none"
        else _shape_definition(
            evidence,
            labels,
            [cut.anchor for cut in cuts],
            include_anchors=shape_definition == "extremes-and-anchors",
        )
    )
    # The labels read only the envelope, not the planar proposal box. The result computes that
    # box (up to 2 * dimension linear programs) at its first use.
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
    """Report a Monte Carlo measure estimate, its sampling inputs, and its uncertainty.

    Monte Carlo estimation multiplies proposal-box volume by the fraction of sampled points inside
    the region.

    ``standard_error`` estimates sampling uncertainty from the observed inside fraction and proposal
    volume. It is zero when no sample or every sample is inside, although such a sample does not
    certify an empty or a full box. The Wilson score intervals keep a positive width in these
    cases. Neither value proves feasibility or gives a guaranteed error bound. ``evaluations`` is
    zero on a cache hit. ``sample_count`` describes the estimate actually returned.

    A region without cuts is exactly its envelope box, so its measure is exact. A corner region
    whose anchor-coordinate cells fit their cap also has an exact measure. The estimate
    then draws no sample. ``sample_count`` and ``evaluations`` are zero, ``standard_error`` is
    zero, ``accepted_count`` is ``None``, and both intervals have zero width.

    Attributes
    ----------
    value : float or None
        Estimated geometric measure in physical coordinates. ``None`` means undefined geometry.
    sample_count : int
        Number of rows used for the returned estimate; zero for undefined geometry and for an
        exact measure.
    evaluations : int
        Membership rows evaluated during this request; zero on a cache hit and for an exact
        measure.
    seed : int
        Seed of the local random number generator.
    cache_hit : bool
        Whether an existing estimate supplied the result.
    standard_error : float or None
        Estimated sampling error in measure units; ``None`` for undefined geometry and zero for
        an exact measure.
    accepted_count : int or None
        Number of sampled rows inside the region; ``None`` for undefined geometry and for an
        exact measure, which samples no row.
    confidence_level : float
        Coverage requested for the intervals, strictly between zero and one.
    fraction_interval : tuple of float or None
        Wilson score interval ``(lower, upper)`` of the inside fraction, within ``[0, 1]``.
        An exact measure has one value, its measure divided by the proposal-box volume, or
        ``1.0`` for a zero-volume box. It is ``None`` for undefined geometry.
    measure_interval : tuple of float or None
        ``fraction_interval`` multiplied by the proposal-box volume, in measure units;
        ``None`` for undefined geometry.
    evaluation_batch_size : int or None, default=None
        Requested positive cap on the rows drawn and classified per batch, or ``None`` for one
        batch. Every return path echoes the request, also an exact measure, undefined
        geometry, and a cache hit, which draw no row. The batch size bounds temporary memory;
        it does not change the other fields.

    Notes
    -----
    Each sampled row is a Bernoulli trial: inside or outside. With ``k`` inside rows of ``n``,
    the fraction is ``p = k / n``. The Wilson score interval inverts the normal approximation of
    the score test. Let ``z`` be the normal quantile ``NormalDist().inv_cdf(0.5 + c / 2)`` for
    the confidence level ``c``. The center is ``(p + z**2 / (2 n)) / (1 + z**2 / n)``. The
    radius is ``z * sqrt(p (1 - p) / n + z**2 / (4 n**2)) / (1 + z**2 / n)``. The interval is
    clipped to ``[0, 1]``. Zero hits set the lower end to exactly zero and ``n`` hits set the
    upper end to exactly one. The other end then stays away from the observed fraction, for
    example ``z**2 / (n + z**2)`` for zero hits. The finite-sample coverage of the interval is
    approximate.
    """

    value: float | None
    sample_count: int
    evaluations: int
    seed: int
    cache_hit: bool
    standard_error: float | None
    accepted_count: int | None
    confidence_level: float
    fraction_interval: tuple[float, float] | None
    measure_interval: tuple[float, float] | None
    evaluation_batch_size: int | None = None


@dataclass(frozen=True, slots=True)
class MeasureOptions:
    """Monte Carlo measure policy of the component measurements of a component SSO run.

    Component solution space optimization (SSO) measures each component region with
    ``region.estimate_measure(number_samples, seed=..., confidence_level=..., refresh=...,
    evaluation_batch_size=...)`` when the region has that method, and with its ``measure``
    property otherwise. The options hold these five inputs. Planar and corner regions have the
    method; box and hull regions compute their measure exactly.

    Attributes
    ----------
    number_samples : int or None, default=None
        Positive Monte Carlo sample count of each estimate. ``None`` uses the default count
        of the region: its ``measure_samples`` when set, otherwise
        ``measure_estimation_factor`` rows per evidence row.
    seed : int, default=MEASURE_ESTIMATION_SEED
        Nonnegative seed of component 0. Component ``i`` (zero-based, in layout order) uses
        the seed ``seed + i``, so the estimates of different components use independent
        draws, and each estimate records its seed in :attr:`MeasureEstimate.seed`.
    confidence_level : float, default=0.95
        Coverage of the Wilson score intervals of each estimate, strictly between zero and
        one. It changes the reported intervals, not the measure value.
    refresh : bool, default=False
        Recompute an estimate even when the region already holds one for the same count and
        seed. The value is the same, because the seed fixes the draws; only the work grows.
    evaluation_batch_size : int or None, default=None
        Positive cap on the Monte Carlo rows that each estimate draws and classifies per
        batch, or ``None`` for one batch. It bounds the temporary memory of the sample and its
        labels. For the built-in regions, every batch size gives the same estimate, bit for
        bit: the batches continue one row-major generator stream, and the membership of a row
        does not depend on the other rows of its batch. Each estimate records the value in
        :attr:`MeasureEstimate.evaluation_batch_size`.

    Raises
    ------
    TypeError
        If ``number_samples``, ``seed``, or ``evaluation_batch_size`` is not an integer (a
        Boolean is not an integer), or ``refresh`` is not a Boolean.
    ValueError
        If ``number_samples`` or ``evaluation_batch_size`` is below one, ``seed`` is negative,
        or ``confidence_level`` is not a real number strictly between zero and one.

    Notes
    -----
    The defaults reproduce the ``measure`` property of component 0: the property estimates
    with the default count and :data:`MEASURE_ESTIMATION_SEED`. The estimates never draw from
    the run generator, so they never change the design draws of the run. The other fields
    pass unchanged to every component.
    """

    number_samples: int | None = None
    seed: int = MEASURE_ESTIMATION_SEED
    confidence_level: float = 0.95
    refresh: bool = False
    evaluation_batch_size: int | None = None

    def __post_init__(self) -> None:
        """Validate the measure policy with the rules of ``estimate_measure``.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``number_samples``, ``seed``, or ``evaluation_batch_size`` is not an integer,
            or ``refresh`` is not a Boolean.
        ValueError
            If ``number_samples`` or ``evaluation_batch_size`` is below one, ``seed`` is
            negative, or ``confidence_level`` is not strictly between zero and one.
        """
        if self.number_samples is not None:
            object.__setattr__(
                self,
                "number_samples",
                validate_integer(self.number_samples, "number_samples", minimum=1),
            )
        if self.evaluation_batch_size is not None:
            object.__setattr__(
                self,
                "evaluation_batch_size",
                validate_integer(self.evaluation_batch_size, "evaluation_batch_size", minimum=1),
            )
        object.__setattr__(self, "seed", validate_integer(self.seed, "seed", minimum=0))
        if (
            isinstance(self.confidence_level, (bool, np.bool_))
            or not isinstance(self.confidence_level, (int, float, np.integer, np.floating))
            or not 0.0 < float(self.confidence_level) < 1.0
        ):
            raise ValueError("confidence_level must be a real number strictly between zero and one")
        object.__setattr__(self, "confidence_level", float(self.confidence_level))
        if not isinstance(self.refresh, bool):
            raise TypeError("refresh must be bool")


def _wilson_interval(accepted: int, count: int, confidence_level: float) -> tuple[float, float]:
    """Return the Wilson score interval of a binomial fraction.

    Parameters
    ----------
    accepted : int
        Number of successes, from zero to ``count``.
    count : int
        Positive number of trials.
    confidence_level : float
        Coverage strictly between zero and one.

    Returns
    -------
    tuple of float
        ``(lower, upper)`` within ``[0, 1]``. Zero successes give the lower end zero, and
        ``count`` successes give the upper end one.

    Notes
    -----
    See :class:`MeasureEstimate` for the formula and its theory.
    """
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    fraction = accepted / count
    denominator = 1.0 + z**2 / count
    center = (fraction + z**2 / (2.0 * count)) / denominator
    radius = (
        z * float(np.sqrt(fraction * (1.0 - fraction) / count + z**2 / (4.0 * count**2)))
    ) / denominator
    lower = 0.0 if accepted == 0 else max(0.0, center - radius)
    upper = 1.0 if accepted == count else min(1.0, center + radius)
    return lower, upper


def _estimate_measure(
    region: PlanarRegion | CornerRemovalRegion,
    number_samples: int | None,
    seed: int,
    confidence_level: float,
    refresh: bool,
    exact_measure: float | None = None,
    evaluation_batch_size: int | None = None,
) -> MeasureEstimate:
    """Estimate one read-only region without changing caller random number generator (RNG) state.

    The function counts uniformly sampled points inside the region and multiplies their
    fraction by proposal-box volume. This is Monte Carlo estimation.
    Reusing the saved estimate for an identical count and seed is memoization. A local generator
    isolates sampling from caller state. The rows are drawn and classified in consecutive
    batches of at most ``evaluation_batch_size`` rows, and the inside counts are added.

    Parameters
    ----------
    region : PlanarRegion or CornerRemovalRegion
        Read-only geometry whose proposal box and membership define the estimate.
    number_samples : int or None
        Positive requested count. ``None`` uses ``measure_samples``, or
        ``measure_estimation_factor`` rows per evidence row.
    seed : int
        Local random number generator seed.
    confidence_level : float
        Coverage of the Wilson intervals, strictly between zero and one.
    refresh : bool
        Recompute even when the count and seed already have a cached estimate.
    exact_measure : float or None, default=None
        Exact measure that the region computed, or ``None`` to draw the samples.
    evaluation_batch_size : int or None, default=None
        Positive cap on the rows drawn and classified per batch, or ``None`` for one batch.

    Returns
    -------
    MeasureEstimate
        Value, inside count, standard error, and Wilson intervals. A region without evidence
        and without an envelope (``definition`` and ``sampling_bounds`` both ``None``) is
        undefined: it returns ``None`` fields and zero work. A region without cuts returns the
        exact envelope measure with zero work and zero-width intervals. A supplied
        ``exact_measure`` has the same form. Every return echoes ``evaluation_batch_size``.

    Raises
    ------
    TypeError
        ``seed``, ``number_samples``, or ``evaluation_batch_size`` is not an integer.
    ValueError
        ``number_samples`` or ``evaluation_batch_size`` is below one, or ``confidence_level``
        is not a real number strictly between zero and one.

    Notes
    -----
    The cache stores the inside count of each count-and-seed pair, so a cache hit with another
    confidence level computes its intervals without new membership work. Without cuts,
    membership is the domain intersected with the envelope, and the envelope lies in the
    domain, so the region is exactly the envelope box. Its measure is then known without
    sampling. This covers a region initialized from a box, which has an envelope but no
    evidence.

    NumPy fills a ``(rows, d)`` sample row by row from one generator stream, so consecutive
    batches from one generator give the rows of one large draw. The membership of a row does
    not depend on the other rows of its batch for the built-in regions. The estimate, its
    counts, and its intervals therefore do not depend on the batch size, bit for bit, and the
    count-and-seed cache stays valid for every batch size. The batch size bounds only the
    temporary memory of the sample and its labels.
    """
    seed = validate_integer(seed, "seed")
    if evaluation_batch_size is not None:
        evaluation_batch_size = validate_integer(
            evaluation_batch_size, "evaluation_batch_size", minimum=1
        )
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float, np.integer, np.floating))
        or not 0.0 < float(confidence_level) < 1.0
    ):
        raise ValueError("confidence_level must be a real number strictly between zero and one")
    confidence_level = float(confidence_level)
    count = (
        validate_integer(number_samples, "number_samples", minimum=1)
        if number_samples is not None
        else _measure_property_count(region)
    )
    if region.definition is None and region.sampling_bounds is None:
        return MeasureEstimate(
            None,
            0,
            0,
            seed,
            False,
            None,
            None,
            confidence_level,
            None,
            None,
            evaluation_batch_size=evaluation_batch_size,
        )
    if exact_measure is None and not region.cuts:
        # Without cuts, membership is the whole envelope box, so its measure is exact.
        exact_measure = region.sampling_box.measure
    if exact_measure is not None:
        # A zero-volume proposal box has no fraction to resolve, and its measure is zero.
        box_measure = region.sampling_box.measure
        fraction = min(exact_measure / box_measure, 1.0) if box_measure > 0.0 else 1.0
        return MeasureEstimate(
            exact_measure,
            0,
            0,
            seed,
            False,
            0.0,
            None,
            confidence_level,
            (fraction, fraction),
            (exact_measure, exact_measure),
            evaluation_batch_size=evaluation_batch_size,
        )
    box = region.sampling_box
    cache = region._estimate_cache
    key = (count, seed)
    cache_hit = not refresh and key in cache
    if cache_hit:
        accepted = cache[key]
    else:
        generator = np.random.default_rng(seed)
        batch = count if evaluation_batch_size is None else evaluation_batch_size
        accepted = 0
        # Each batch continues the same row-major stream, so the rows equal one large draw.
        for start in range(0, count, batch):
            rows = min(batch, count - start)
            points = box.interpolate(generator.random((rows, box.dimension)))
            accepted += int(np.count_nonzero(_inside_labels(region, points)))
        cache[key] = accepted
    fraction = accepted / count
    lower, upper = _wilson_interval(accepted, count, confidence_level)
    return MeasureEstimate(
        box.measure * fraction,
        count,
        0 if cache_hit else count,
        seed,
        cache_hit,
        box.measure * float(np.sqrt(fraction * (1 - fraction) / count)),
        accepted,
        confidence_level,
        (lower, upper),
        (box.measure * lower, box.measure * upper),
        evaluation_batch_size=evaluation_batch_size,
    )


def _measure_property_count(region: PlanarRegion | CornerRemovalRegion) -> int:
    """Return the Monte Carlo sample count of the scalar ``measure`` property.

    An explicit ``measure_samples`` is the caller's choice and is returned unchanged. Otherwise
    the count is ``measure_estimation_factor`` rows per evidence row, with at least one row.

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
    The count has no upper cap. A region with many evidence rows therefore uses
    more samples and gets a smaller sampling error. The work grows linearly with the evidence.
    Updates keep only the coordinate extrema of earlier evidence, so the evidence of a
    component run stays bounded.
    """
    if region.measure_samples is not None:
        return region.measure_samples
    rows = region.definition.samples.shape[0] if region.definition is not None else 1
    return region.measure_estimation_factor * max(1, rows)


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
    Every design that the region accepts therefore lies in it. The membership box and the
    proposal box coincide only for some regions. ``None`` states that the region gives no
    membership box.

    Product-family searches intersect the declared domains ``bounds`` and the available
    membership boxes. A product's solution space lies inside its declared design space, so a
    shared design must lie in every member's ``bounds``, also when ``classify`` accepts points
    outside them. A shared design must also lie in every membership box. An empty intersection
    of these boxes therefore proves that the family problem has no shared design. A proposal box
    such as ``sampling_box`` cannot give this proof, because a region can accept points outside
    it.
    """

    @property
    def bounds(self) -> Box:
        """Return the read-only declared design domain.

        No call-time inputs.

        Returns
        -------
        Box
            Coordinate limits used by the region's declared domain and proposals.
        """
        ...

    @property
    def membership_box(self) -> Box | None:
        """Return a box outside which :meth:`classify` accepts no point.

        No call-time inputs.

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
    candidate geometry has yet been generated; component optimization then uses the measure
    of ``sampling_box``. Built-in regions initialized from a box report the exact box measure.
    ``plot_envelope`` is the box that the candidate-space plotters cover with their grid.
    ``definition`` exposes retained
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

        No call-time inputs.

        Returns
        -------
        Box
            Lower and upper limits shared by all geometry in the region.
        """
        ...

    @property
    def sampling_box(self) -> Box:
        """Return the box from which new candidate points should be sampled.

        No call-time inputs.

        Returns
        -------
        Box
            Proposal limits, which may be tighter than :attr:`bounds`.
        """
        ...

    @property
    def plot_envelope(self) -> Box:
        """Return the box that the candidate-space plotters cover with their grid.

        No call-time inputs.

        :func:`designoptpy.sso.plotting.plot_candidate_space_1d`, ``_2d``, and ``_3d`` classify
        a regular grid over this box at the displayed coordinates. They can draw only the
        membership inside it.

        Returns
        -------
        Box
            Box inside :attr:`bounds` that contains every point of the region inside
            :attr:`bounds`. The region class owns the rule.

        Notes
        -----
        A box close to the region gives the same number of grid nodes a finer spacing near
        the region, so a plot resolves smaller features. A box that cuts the region would
        hide part of it. A class whose membership can extend past its evidence must therefore
        use a larger box, for example the domain.
        """
        ...

    @property
    def measure(self) -> float | None:
        """Return the region's geometric measure when available.

        No call-time inputs.

        Returns
        -------
        float | None
            Region volume, or ``None`` when it has not been computed.
        """
        ...

    @property
    def definition(self) -> RegionDefinition | None:
        """Return retained candidate-region evidence when available.

        No call-time inputs.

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
    on trial copies. A region that refits its geometry, such as a box or a hull, can remove
    other rows too.

    An optional method ``trial_membership(samples, is_inside)`` returns the exact membership of
    the trial that ``apply_trimming(samples, is_inside, ...)`` would give, or ``None``. Component
    trimming then ranks the proposal on that membership and builds the trial copy only when a
    ranking reads a measure. The built-in box and hull regions provide it. The method receives no
    cuts, so component trimming can reuse its result for a repeated trial of the same region
    object and labels.

    An optional method ``shortcut_trial_membership(samples, is_inside)`` has the same inputs. It
    returns a membership from a shortcut that skips part of the trial update, or ``None``.
    Component trimming asks it first, and it counts each trial that it decides in
    ``ComponentTrimResult.shortcut_trials``. The built-in hull region provides it, active only
    with ``fast_trial_membership=True``.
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
            whether initialization also constructs explicit geometry. Every built-in region
            initialized from a box is that box until evidence arrives. Its membership is the
            box and its measure is the box measure, zero for a flat box.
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
            If true, the result is a temporary copy that only ranks or measures a proposal. The
            region can then skip work that changes membership at most within its own redundancy
            tolerance. Component trimming keeps only a result of ``trial=False``. For a region
            with exact proposal masks, that is one update with all accepted cuts of the
            selected pass.

        Returns
        -------
        Self
            Separate read-only region retaining its configured options.

        Notes
        -----
        Each representation interprets its own descriptions. Box and hull regions refit labels.
        Planar and corner regions add cuts and recompute geometric membership.
        Of the built-in regions, planar and box regions have a cheaper trial form. Planar
        regions skip the detailed redundancy check. Box regions keep the fitted box but skip the
        evidence record, so their trial membership and measure are exact. Box subclasses return the
        full result.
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
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads ``samples``, ``is_inside``, and optional ``is_shape`` from the
        definition. Samples are a finite real matrix with one row per point. Binary label
        vectors have one entry per row. Missing shape labels use the inside labels. Read-only
        copies preserve the association between coordinates and classification evidence.

        Returns
        -------
        None
            No return value.
        """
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
