# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Region interfaces, evidence records, and measure estimates shared by all candidate regions.

The :mod:`designoptpy.sso.regions` package docstring defines a candidate region of component
solution space optimization (SSO). The interfaces are :class:`typing.Protocol` classes. An
object qualifies when it has the listed members (structural typing), so a custom region needs no
base class:

- :class:`RegionQuery` answers membership only.
- :class:`CandidateRegion` adds the boxes, the measure, the evidence, and growth.
- :class:`TrimmableCandidateRegion` adds initialization from a box and trimming.
- :class:`GeometryComparable`, a separate interface, declares the geometry hooks that a
  custom region needs for the convergence tests of :mod:`designoptpy.sso.regions.geometry`.

Evidence (:class:`RegionDefinition`) is the finite set of labeled sample rows that a region
keeps. Labels alone do not define membership between the rows. Each region type turns its
evidence into geometry by its own rule. Box and hull regions fit their geometry to the inside
rows. Planar and corner regions define membership by their cuts and recompute every evidence
label from that membership. Shape rows are the evidence rows that a region keeps to describe
its extent: coordinate extrema and, for cut regions, the cut anchors. Finite evidence does not
describe every point of the boundary.

Three boxes describe a region. They coincide only for some region types:

- ``bounds`` is the declared design domain.
- ``sampling_box`` is the proposal box. Samplers draw new candidates from it. A region can
  accept points outside it.
- ``membership_box`` contains every accepted point. Unlike ``sampling_box``, it can prove,
  together with ``bounds``, that a set of regions has no common design.

Planar and corner regions are cut regions: a box without the points that their cuts remove.
They share three terms:

- The envelope is the box that the default membership requires: ``sampling_bounds`` when set,
  else the tight box of the in-domain inside evidence rows. An update keeps the envelope; growth
  enlarges it.
- A pending region is a region made by ``initialize_from_box``: an envelope without cuts and
  without evidence. It is exactly its envelope box.
- An uninitialized region has neither evidence nor ``sampling_bounds``. It has no envelope, so
  membership uses ``bounds``, and it has no measure. Its first update defines the envelope from
  the new evidence.

Box and hull regions compute their measure exactly. Planar and corner regions with cuts
estimate it by Monte Carlo integration: they draw uniform rows in the proposal box and multiply
the box volume by the inside fraction. Each row is a Bernoulli trial. With ``k`` inside rows of
``n``, the fraction is ``p = k / n``. The Wilson score interval inverts the normal approximation
of the score test. Let ``z = NormalDist().inv_cdf(0.5 + c / 2)`` for the confidence level ``c``.
The center is ``(p + z**2 / (2 n)) / (1 + z**2 / n)``, and the radius is
``z * sqrt(p (1 - p) / n + z**2 / (4 n**2)) / (1 + z**2 / n)``. The interval is clipped to
``[0, 1]``. Zero hits set the lower end to exactly zero, and ``n`` hits set the upper end to
exactly one. The other end keeps a positive width, for example ``z**2 / (n + z**2)`` for zero
hits. The coverage of the interval is approximate. Neither the interval nor the standard error
is a guaranteed error bound. A local generator with a fixed seed draws the rows, so a repeated
query gives the same value and leaves every caller-supplied generator unchanged.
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
"""Seed of the local generator of the Monte Carlo measure estimates (see the module docstring)."""


class TrimmingGeometryUnavailableError(ValueError):
    """Report trimming geometry that lacks sufficient evidence or reliable arithmetic.

    Callers must not treat an unavailable proposal as a proposal that removes no points.
    """


class RankDeficientEvidenceError(TrimmingGeometryUnavailableError):
    """Report hull evidence that cannot span a full-dimensional hull.

    :meth:`~designoptpy.sso.regions.ConvexHullRegion.apply_trimming` raises this error when the
    rows of a hull fit, in ``d`` coordinates, are at most ``d`` rows or their differences have
    a numerical rank below ``d``. Such rows span a set of zero measure, such as a point, a
    segment, or a flat polygon, or a set so thin that the relative rank tolerance cannot tell it
    from one. A hull region does not represent such a set. The error marks a rank-deficient
    region, not an arithmetic failure. Component trimming rejects a proposal
    trial that raises it and counts the trial in ``rank_deficient_trials`` (see
    :class:`~designoptpy.sso.ComponentTrimResult`). Other callers handle it as the parent class.
    """


def _binary_logical(value: object, name: str) -> bool:
    """Return a Boolean, or a finite real number equal to 0 or 1, as a Boolean.

    Raises
    ------
    TypeError
        If ``value`` is neither a Boolean nor a finite 0 or 1. ``name`` labels the message.
    """

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(numeric)
    raise TypeError(f"{name} must be bool or numeric zero/one")


def _strict_logical(value: object, name: str) -> bool:
    """Return a Python or NumPy Boolean as a Python Boolean; reject numbers.

    Raises
    ------
    TypeError
        If ``value`` is not a Boolean. ``name`` labels the message.
    """

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be bool")
    return bool(value)


def _validate_region_fields(bounds: Box, definition: RegionDefinition | None) -> None:
    """Require a positive-width design domain and evidence rows with one column per variable.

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
    """Require a candidate or proposal box that lies inside the region domain ``bounds``.

    Raises
    ------
    ValueError
        If ``box`` is not a ``Box`` of the domain dimension or extends outside ``bounds``.
        ``name`` labels the message, for example ``initial_box`` or ``sampling_bounds``.
    """
    if not isinstance(box, Box) or box.dimension != bounds.dimension:
        raise ValueError(f"{name} and candidate-region dimensions differ")
    if np.any(box.lower < bounds.lower) or np.any(box.upper > bounds.upper):
        raise ValueError(f"{name} must lie inside candidate-region bounds")


def _merge_labeled_evidence(
    region: BoundingBoxRegion | ConvexHullRegion, samples: ArrayLike, is_inside: ArrayLike | None
) -> tuple[FloatArray, BoolArray]:
    """Merge new labeled rows into the evidence of a box or hull region.

    New labels override old labels at repeated coordinates. When the new rows have both
    labels, the region's ``_fitted_membership`` fits geometry to the new rows. A prior inside
    row stays inside only when that geometry accepts it.

    Parameters
    ----------
    region : BoundingBoxRegion or ConvexHullRegion
        Region whose definition supplies the prior evidence.
    samples : array_like
        New finite rows with one column per region coordinate.
    is_inside : array_like or None
        Binary row labels. ``None`` labels every new row inside.

    Returns
    -------
    tuple of FloatArray and BoolArray
        Unique sample rows and aligned labels. The last label at each coordinate wins.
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

    Planar and corner regions without an explicit envelope use this box as their envelope.
    Box and hull regions use the clipped boxes of :func:`_definition_boxes` instead.

    Raises
    ------
    ValueError
        No inside row lies in ``bounds``. The domain is not a substitute envelope, because
        the cuts alone do not state where evidence supports the region.
    """
    rows = definition.samples
    inside = rows[definition.is_inside & bounds.contains(rows)]
    if inside.shape[0] == 0:
        raise ValueError("cut region needs an envelope or inside evidence")
    return Box(np.min(inside, axis=0), np.max(inside, axis=0))


def _definition_boxes(definition: RegionDefinition, bounds: Box) -> tuple[Box, Box]:
    """Return the tight and relaxed evidence boxes, clipped to the design domain ``bounds``.

    The tight box spans the inside coordinate extrema. The relaxed box extends each face to
    the nearest outside row whose other coordinates project inside the tight box. Without
    such a row, the extremum of all rows sets that face.

    Returns
    -------
    tuple of Box and Box
        Tight and relaxed boxes. Without inside evidence, both equal ``bounds``.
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
    """Return the shape-row mask: coordinate extrema and, optionally, rows equal to a cut anchor.

    Parameters
    ----------
    samples : FloatArray, shape (n_samples, dimension)
        Finite sample rows.
    is_inside : BoolArray, shape (n_samples,)
        Aligned membership labels.
    anchors : sequence of FloatArray
        Cut anchors in the coordinates of ``samples``.
    include_anchors : bool, default=True
        Also mark rows numerically equal to an anchor.

    Returns
    -------
    BoolArray, shape (n_samples,)
        True for a row that holds a coordinate minimum or maximum of all rows or of the
        inside rows, or that equals a selected anchor.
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
    """Return the evidence rows that hold a coordinate extremum of all rows or of inside rows.

    Corner and planar updates, and corner growth, keep only these earlier rows, so the
    evidence stays bounded while every coordinate keeps its limits. Unbounded evidence would
    also raise the default sample count of the measure estimate, which grows with the rows.

    Returns
    -------
    FloatArray, shape (n_kept, n_variables)
        The kept rows, in their stored order.
    """
    keep = _shape_definition(definition.samples, definition.is_inside, include_anchors=False)
    return np.asarray(definition.samples[keep], dtype=np.float64)


def _inside_labels(region: RegionQuery, samples: ArrayLike) -> BoolArray:
    """Return ``region.classify(samples).is_inside``, without the scores where possible.

    The exact built-in box, hull, corner, and planar classes answer with their label-only
    ``contains`` method. Errors that only the score arithmetic raises therefore do not occur
    for them, nor do the errors of a skipped planar cut. Every other region, also a subclass,
    answers with ``classify``, because a subclass can change ``classify``.

    Returns
    -------
    BoolArray, shape (n_samples,)
        Inside label of each row.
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
    """Return whether ``region`` labels each row independently of the other rows of a call.

    Returns
    -------
    bool
        True for the exact built-in box, hull, corner, and planar classes. Their labels are
        comparisons and deficits of one row, summed in a fixed coordinate order. False for
        every other region, also a subclass, because the region protocol does not promise it.
        A caller may group rows of such a region into one call only when the result cannot
        depend on the grouping.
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

    The function gives ``region`` the new cuts, envelope, and redundancy-check count. It labels
    every evidence row with the default membership: the domain, the envelope, and the cuts. It
    stores these labels and the shape rows as the new definition. Every row labeled inside is
    a member of the result. A row outside the envelope is labeled outside, even when it
    satisfies every cut.

    Parameters
    ----------
    region : PlanarRegion or CornerRemovalRegion
        Region whose configuration the result keeps.
    evidence : FloatArray, shape (n_samples, dimension)
        Finite evidence rows.
    cuts : tuple
        Cuts of the result, of the cut type of ``region``.
    sampling_bounds : Box or None
        Explicit envelope of the result. ``None`` uses the box of the in-domain inside rows.
    redundancy_check_count : int
        Completed pruning events since the last detailed redundancy check.
    shape_definition : str, default="extremes-and-anchors"
        ``"none"`` marks no shape row. ``"extremes"`` marks the coordinate extrema of all and
        of inside rows. ``"extremes-and-anchors"`` also marks rows equal to a cut anchor.

    Returns
    -------
    PlanarRegion or CornerRemovalRegion
        New read-only region of the type of ``region``.

    Raises
    ------
    ValueError
        ``sampling_bounds`` is ``None`` and no evidence row lies in the domain and on the
        retained side of every cut. The region then has no envelope.

    Notes
    -----
    With an explicit envelope, the labels equal the membership of the result exactly. Without
    one, a provisional definition labels every row inside, so that the provisional envelope is
    the box of every in-domain row. The returned envelope is the box of the inside rows, which
    contains every inside row, so the labels stay members.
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
    """Membership labels and ranking scores of sample rows, in row order.

    Attributes
    ----------
    is_inside : BoolArray, shape (n_samples,)
        Inclusive membership: a point on the boundary is inside. The labels decide
        membership; the scores only rank.
    score : FloatArray, shape (n_samples,)
        Ranking score of each row. The built-in geometric regions give inside rows a
        nonpositive score. A score is not necessarily a physical distance.
    """

    is_inside: BoolArray
    score: FloatArray


@dataclass(frozen=True, slots=True)
class MeasureEstimate:
    """Report a Monte Carlo measure estimate, its sampling inputs, and its uncertainty.

    The module docstring states the estimator and the Wilson score interval. An exact measure
    draws no sample: a region without cuts is exactly its envelope box, and a corner region
    whose anchor-coordinate cells fit their cap is computed exactly. Undefined geometry is a
    region without evidence and without an envelope.

    Attributes
    ----------
    value : float or None
        Measure in physical coordinates. ``None`` for undefined geometry.
    sample_count : int
        Rows of the returned estimate. Zero for undefined geometry and for an exact measure.
    evaluations : int
        Membership rows evaluated by this request. Zero on a cache hit, for undefined geometry,
        and for an exact measure.
    seed : int
        Seed of the local random number generator.
    cache_hit : bool
        Whether a stored estimate of the same sample count and seed supplied the result.
    standard_error : float or None
        Estimated sampling error in measure units. ``None`` for undefined geometry, zero for
        an exact measure. It is also zero when no sampled row or every sampled row is inside,
        although such a sample does not prove an empty or a full box; the intervals keep a
        positive width in these cases.
    accepted_count : int or None
        Sampled rows inside the region. ``None`` for undefined geometry and for an exact
        measure.
    confidence_level : float
        Coverage requested for the intervals, in (0, 1).
    fraction_interval : tuple of float or None
        Wilson score interval ``(lower, upper)`` of the inside fraction, within ``[0, 1]``.
        For an exact measure, both ends are the measure divided by the proposal-box volume,
        at most ``1.0``, or ``1.0`` for a zero-volume box. ``None`` for undefined geometry.
    measure_interval : tuple of float or None
        ``fraction_interval`` multiplied by the proposal-box volume, in measure units.
        ``None`` for undefined geometry.
    evaluation_batch_size : int or None, default=None
        Requested positive cap on the rows drawn and classified per batch, or ``None`` for one
        batch. Every result echoes the request, also when no row is drawn. The batch size
        bounds temporary memory; it does not change the other fields.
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
    """Monte Carlo measure policy of the component regions of a component SSO run.

    Component SSO measures each region with ``region.estimate_measure(number_samples, seed=...,
    confidence_level=..., refresh=..., evaluation_batch_size=...)`` when the region has that
    method, and with its ``measure`` property otherwise. Planar and corner regions have the
    method; box and hull regions compute their measure exactly. The defaults reproduce the
    ``measure`` property for component 0. The estimates never draw from the run generator, so
    they do not change the design draws of the run.

    Attributes
    ----------
    number_samples : int or None, default=None
        Positive sample count of each estimate. ``None`` uses the default count of the
        region: its ``measure_samples`` when set, otherwise ``measure_estimation_factor`` rows
        per evidence row.
    seed : int, default=MEASURE_ESTIMATION_SEED
        Nonnegative seed of component 0. Component ``i`` (zero-based, in layout order) uses
        ``seed + i``, so different components use independent draws.
    confidence_level : float, default=0.95
        Coverage of the Wilson score intervals, in (0, 1). It changes the intervals, not the
        measure value.
    refresh : bool, default=False
        Recompute an estimate even when the region holds one for the same count and seed.
        The value is the same, because the seed fixes the draws; only the work grows.
    evaluation_batch_size : int or None, default=None
        Positive cap on the rows that each estimate draws and classifies per batch, or
        ``None`` for one batch. It bounds temporary memory. For the built-in regions, every
        batch size gives the same estimate, bit for bit.

    Raises
    ------
    TypeError
        If ``number_samples``, ``seed``, or ``evaluation_batch_size`` is not an integer (a
        Boolean is not an integer), or ``refresh`` is not a Boolean.
    ValueError
        If ``number_samples`` or ``evaluation_batch_size`` is below one, ``seed`` is negative,
        or ``confidence_level`` is not a real number in (0, 1).
    """

    number_samples: int | None = None
    seed: int = MEASURE_ESTIMATION_SEED
    confidence_level: float = 0.95
    refresh: bool = False
    evaluation_batch_size: int | None = None

    def __post_init__(self) -> None:
        """Validate and normalize the fields; the class docstring states their domains."""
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
    """Return the Wilson score interval of ``accepted`` successes in ``count`` trials.

    The module docstring states the formula. ``count`` is positive, ``accepted`` lies in
    ``[0, count]``, and ``confidence_level`` lies in (0, 1).

    Returns
    -------
    tuple of float
        ``(lower, upper)`` within ``[0, 1]``.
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
    """Estimate the measure of a planar or corner region with a local generator.

    The region caches the inside count of each sample-count-and-seed pair. A cache hit with
    another confidence level therefore needs no new membership work.

    Parameters
    ----------
    region : PlanarRegion or CornerRemovalRegion
        Region whose proposal box and membership define the estimate.
    number_samples : int or None
        Positive sample count. ``None`` uses ``measure_samples``, or
        ``measure_estimation_factor`` rows per evidence row.
    seed : int
        Seed of the local generator.
    confidence_level : float
        Coverage of the Wilson intervals, in (0, 1).
    refresh : bool
        Recompute even when the count and seed have a cached estimate.
    exact_measure : float or None, default=None
        Exact measure that the region computed, or ``None`` to sample.
    evaluation_batch_size : int or None, default=None
        Positive cap on the rows drawn and classified per batch, or ``None`` for one batch.

    Returns
    -------
    MeasureEstimate
        The estimate. :class:`MeasureEstimate` states the fields of undefined geometry and of
        an exact measure. A region without cuts gives the exact envelope measure.

    Raises
    ------
    TypeError
        ``seed``, ``number_samples``, or ``evaluation_batch_size`` is not an integer.
    ValueError
        ``number_samples`` or ``evaluation_batch_size`` is below one, or ``confidence_level``
        is not a real number in (0, 1).

    Notes
    -----
    NumPy fills a ``(rows, d)`` sample row by row from one generator stream, so consecutive
    batches give the rows of one large draw. A built-in region labels each row independently
    of the other rows. The estimate therefore does not depend on the batch size, bit for bit,
    and the cache stays valid for every batch size.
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
    """Return the sample count of the ``measure`` property of a planar or corner region.

    The count is ``measure_samples`` when set. Otherwise it is ``measure_estimation_factor``
    rows per evidence row, counting at least one row, without an upper cap. More evidence
    therefore gives a smaller sampling error at a linearly larger cost; updates keep the
    evidence bounded (see :func:`_extreme_evidence`).
    """
    if region.measure_samples is not None:
        return region.measure_samples
    rows = region.definition.samples.shape[0] if region.definition is not None else 1
    return region.measure_estimation_factor * max(1, rows)


class SamplingMethod(Protocol):
    """Box sampler that the region samplers call to draw proposals or hit-and-run directions."""

    def __call__(
        self,
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: object,
    ) -> object:
        """Return ``number_samples`` points inside ``box``, one point per row.

        Parameters
        ----------
        box : Box
            Inclusive proposal bounds.
        number_samples : int
            Required row count.
        rng : numpy.random.Generator
            Generator of the draws.
        **options : object
            Keyword options of this sampler only.

        Returns
        -------
        object
            Finite real matrix of shape ``(number_samples, box.dimension)`` inside ``box``.
            The sampler chooses the proposal distribution.
        """
        ...


@runtime_checkable
class RegionQuery(Protocol):
    """Read-only membership interface of a region.

    The built-in box, hull, planar, corner, and analytical regions implement it. Sampling and
    trimming are separate capabilities, so product-family searches accept any object with
    these members, also a small adapter without sampling or trimming. Product-family searches
    intersect ``bounds`` and the available membership boxes; the
    :mod:`designoptpy.sso.family.common_design` module docstring explains why an empty
    intersection proves that no shared design exists.
    """

    @property
    def bounds(self) -> Box:
        """Read-only declared design domain."""
        ...

    @property
    def membership_box(self) -> Box | None:
        """Finite box of ``bounds.dimension`` coordinates that contains every accepted point.

        ``None`` when the region gives no such box.
        """
        ...

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Return the membership labels and scores of finite rows, one column per coordinate."""
        ...


@runtime_checkable
class GeometryComparable(Protocol):
    """Geometry hooks that a custom region needs for the component convergence tests.

    :func:`~designoptpy.sso.regions.geometry_change` and
    :func:`~designoptpy.sso.regions.geometry_is_subset` call these hooks for a region that is
    not built in. Each hook honors the work limits of ``policy`` that apply to it, and raises
    when it cannot complete a proof.
    """

    def geometry_change(self, current: RegionQuery, *, policy: GeometryWorkPolicy) -> float:
        """Return the normalized geometric change from this region to ``current``.

        Returns
        -------
        float
            Finite nonnegative change. ``current`` has the same declared domain.

        Raises
        ------
        GeometryUnavailableError
            The comparison cannot be certified.
        """
        ...

    def is_geometry_subset_of(self, container: RegionQuery, *, policy: GeometryWorkPolicy) -> bool:
        """Return whether a geometric proof shows that every member lies in ``container``.

        Raises
        ------
        GeometryUnavailableError
            Containment cannot be certified. Agreement on finite samples is not a proof.
        """
        ...


@runtime_checkable
class CandidateRegion(RegionQuery, Protocol):
    """Geometry interface of a component candidate region.

    The module docstring defines the three boxes. Component optimization does not read
    ``membership_box``; product-family searches use it.
    """

    @property
    def bounds(self) -> Box:
        """Read-only declared design domain."""
        ...

    @property
    def sampling_box(self) -> Box:
        """Proposal box of new candidate points; it can be tighter than :attr:`bounds`."""
        ...

    @property
    def plot_envelope(self) -> Box:
        """Return the box that the candidate-space plotters cover with their grid.

        The plotters draw only the membership inside this box. The "Candidate-space slices"
        section of the :mod:`designoptpy.sso.plotting` module docstring describes the grid.

        Returns
        -------
        Box
            Box inside :attr:`bounds` that contains every member of the region inside
            :attr:`bounds`. The region class owns the rule.

        Notes
        -----
        A box close to the region gives the grid a finer spacing near the region, so a plot
        resolves smaller features. A box that cuts the region would hide part of it, so a
        class whose membership can extend past its evidence uses a larger box, such as the
        domain.
        """
        ...

    @property
    def measure(self) -> float | None:
        """Volume of the region, or ``None`` when it is not available.

        ``None`` before any candidate geometry exists makes component optimization use the
        measure of :attr:`sampling_box`. A built-in region initialized from a box reports the
        exact box measure. A fitted :class:`~designoptpy.sso.regions.ConvexHullRegion` reports
        ``None`` when its volume is outside the floating-point range; component optimization
        then reports unavailable geometry (status ``arithmetic-unavailable``).
        """
        ...

    @property
    def definition(self) -> RegionDefinition | None:
        """Retained evidence, or ``None`` before the region holds evidence."""
        ...

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Return the membership labels and scores of rows, one column per coordinate."""
        ...

    def expanded(self, growth_rate: float) -> Self:
        """Return a new read-only region whose geometry grows within :attr:`bounds`.

        Parameters
        ----------
        growth_rate : float
            Nonnegative growth amount. The region type defines its unit.

        Raises
        ------
        GeometryUnavailableError
            The grown geometry cannot be constructed or represented.
        """
        ...


@runtime_checkable
class TrimmableCandidateRegion(CandidateRegion, Protocol):
    """Candidate region that performs its own initialization and trimming.

    Component trimming passes the proposal descriptions back to the region without reading
    them. Each method returns a new read-only region with the same configuration. A component
    factory must also produce a built-in shape or a :class:`GeometryComparable` region; the
    run checks this before any evaluator call.

    Optional members let component trimming rank proposals without building trial regions:

    - ``exact_proposal_masks`` (bool): True states that applying a proposal removes exactly
      the rows of its mask from the current members, and that proposals do not depend on the
      cuts already applied. Trimming then ranks proposals on their masks. A region without the
      attribute, or with False, is ranked on trial copies. A region that refits its geometry,
      such as a box or a hull, can remove other rows too.
    - ``trial_membership(samples, is_inside)``: the exact membership of the trial that
      ``apply_trimming(samples, is_inside, ...)`` gives, or ``None``. Trimming then ranks the
      proposal on that membership and builds the trial copy only when a ranking reads a
      measure. The method receives no cuts, so trimming
      can reuse its result for a repeated trial with the same region and labels. The built-in
      box and hull regions provide it.
    - ``shortcut_trial_membership(samples, is_inside)``: a membership from a shortcut that
      skips part of the trial update, or ``None``. Trimming asks it first and counts each
      trial that it decides in ``ComponentTrimResult.shortcut_trials``. The built-in hull
      region provides it, active only with ``fast_trial_membership=True``.
    """

    def initialize_from_box(self, initial_box: Box) -> Self:
        """Return a new region initialized from ``initial_box``, a box inside :attr:`bounds`.

        Every built-in region initialized from a box is that box until evidence arrives: its
        membership is the box and its measure is the box measure, zero for a flat box.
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
            Zero-based index of the rejected row in ``samples``.
        is_keep : array_like
            Binary row mask of the rows to protect.

        Returns
        -------
        tuple of BoolArray and sequence
            Removal masks of shape ``(n_samples, n_proposals)`` and one opaque description
            per proposal.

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
        """Return a new region from updated labels and the selected proposal descriptions.

        Box and hull regions refit their geometry to the labels. Planar and corner regions add
        the selected cuts and recompute their membership. Unavailable geometry raises an error
        instead of giving a false empty region.

        Parameters
        ----------
        samples : array_like
            Local component rows that refresh the evidence.
        is_inside : array_like
            Membership labels after the selected removals.
        information : sequence of object
            Selected descriptions from :meth:`propose_trimming`.
        trial : bool, default=False
            True returns a temporary copy that only ranks or measures a proposal. The region can
            then skip work that changes membership at most within its own redundancy tolerance.
            Component trimming keeps only a result of ``trial=False``. Of the built-in regions,
            a planar trial skips the detailed redundancy check, and a box trial skips the
            evidence record but keeps an exact membership and measure. Box subclasses return
            the full result.
        """
        ...


@dataclass(frozen=True, slots=True, eq=False)
class RegionDefinition(ImmutableArrayRecord):
    """Evidence of a region: sample rows with inside and shape labels (see the module docstring).

    The record keeps read-only copies of the arrays.

    Parameters
    ----------
    samples : array_like, shape (n_samples, dimension)
        Finite evaluated or constructed rows.
    is_inside : array_like of bool, shape (n_samples,)
        Inside label of each row. Numeric zero and one are accepted.
    is_shape : array_like of bool, shape (n_samples,), default=None
        Shape label of each row. ``None`` uses ``is_inside``.

    Raises
    ------
    ValueError
        The samples are not a finite real matrix, or a label vector does not have one binary
        entry per row.
    """

    samples: FloatArray
    is_inside: BoolArray
    is_shape: BoolArray | None = None

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies; the class docstring states the rules."""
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
