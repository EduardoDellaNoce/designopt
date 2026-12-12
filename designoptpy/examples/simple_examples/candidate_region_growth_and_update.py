# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit, grow, and update candidate regions from labeled samples, one step at a time.

Run from designoptpy with ``python examples/simple_examples/candidate_region_growth_and_update.py``.

A candidate region is the geometry that component solution space optimization (SSO) keeps for
one group of design variables. Each SSO iteration grows the regions and then trims them with a
new labeled sample batch. This script shows these steps alone, on small problems with known
answers. It compares two convex representations of a region:

- ``"planar-trimming"``: a :class:`~designoptpy.sso.PlanarRegion`. It starts as the domain box,
  and component trimming (:func:`~designoptpy.sso.trim_components`) adds planar cuts. Each cut
  keeps one side of a line (a half-plane) and removes one rejected sample with as few acceptable
  samples as possible.
- ``"convex-hull"``: a :class:`~designoptpy.sso.ConvexHullRegion`, the convex hull of the
  acceptable samples. The convex hull is the set of every convex combination of the samples:
  weighted sums with nonnegative weights that sum to one.

The three lessons:

- :func:`fit_and_grow`. One thousand uniform samples in ``[0, 1]^2`` are acceptable when their
  distance ``r`` from ``(0.5, 0.5)`` lies in ``[0.2, 0.4]``: an annulus, the region between two
  concentric circles. The accepted samples surround the rejected center, so the accepted
  region is not convex. Planar trimming excludes every rejected sample, the center included,
  so it keeps only a part of the ring. The convex hull keeps every acceptable sample, but it
  also holds the rejected center. Expansion then moves the region outward by the growth rate
  times the domain width and stays inside the domain. The grown region contains the fitted
  region and can hold rejected designs again; SSO trims it with the next sample batch.
- :func:`fit_and_update`. A first batch is acceptable for ``r`` in ``[0.15, 0.3]``, a second
  batch from the same stream for ``r`` in ``[0.15, 0.25]``. The second batch rejects the
  designs between the radii 0.25 and 0.3, which the first batch accepted. Planar trimming only
  adds cuts, so the updated region lies inside the fitted region and excludes the rejected
  samples of both batches. The hull update first removes the earlier acceptable samples that
  the new outside labels contradict, then refits; the hull can still hold the rejected center,
  and it gives no subset guarantee.
- :func:`trim_grow_trim`. Full designs have three variables in ``[-6, 6]^3``. The component
  layout ``[[0, 2], [1]]`` gives two components: ``[x1, x3]`` and ``[x2]``. Each component
  starts as an undefined corner-removal region (:class:`~designoptpy.sso.CornerRemovalRegion`):
  a constructed region without evidence, whose membership is only its declared domain and
  whose measure is unavailable. Fifty Latin hypercube samples in ``[-3, 3]^3`` are acceptable
  within distance 4 of the origin. Component trimming selects cuts that exclude rejected full
  designs; a full design is inside the product when every component region holds its
  coordinates. The first trimming attaches the samples as evidence, so an undefined region
  takes the box of its evidence instead of the whole domain. Expansion moves the corner anchors
  and the envelope outward. A second batch then trims the grown regions again. A not
  acceptable sample can lie inside the drawn component region when the other component
  excludes it, because the product, not one component, decides membership.

Every result is sampled evidence. A count of acceptable samples inside a region describes the
drawn samples, not the whole region.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
one block for each lesson and representation: the sample counts, the shape of each region
(cuts or vertices), the samples that it keeps and holds, and its measure. It records the
console output and saves three Portable Network Graphics (PNG) figures, ``fit_and_grow.png``,
``fit_and_update.png``, and ``trim_grow_trim.png``, in a new
``RESULTS/candidate_region_growth_and_update/<timestamp>`` folder below the current folder.
Each figure shows the stages of one lesson, with one row for each representation. Then it shows
the figures and waits until their windows close. ``results_folder=None``, or the script option
``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, opens no window.

Interactive path. Import the module and call a lesson function without a figure:

>>> from examples.simple_examples.candidate_region_growth_and_update import fit_and_grow
>>> lesson = fit_and_grow(candidate_method="convex-hull", growth_rate=0.2)  # doctest: +SKIP

Change ``growth_rate`` and watch how many rejected samples the grown region holds. Change
``passes`` to ``TrimmingPasses.REDUCED`` and compare the acceptable samples that planar
trimming keeps. Call :func:`trim_grow_trim` with ``acceptance_radius=5.0`` and watch the
trimming find almost no rejected sample. Draw a lesson with :func:`draw_growth`,
:func:`draw_update`, or :func:`draw_growth_update`.
"""

from __future__ import annotations

import argparse
import logging
import math
import numbers
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import copy_generator, latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    CandidateRegion,
    ComponentLayout,
    ComponentTrimResult,
    ConvexHullRegion,
    CornerRemovalRegion,
    PlanarRegion,
    TrimmingPasses,
    trim_components,
    trimming_order,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

type CandidateMethod = Literal["planar-trimming", "convex-hull"]
"""Name of a candidate-region representation: planar trimming or the convex hull."""

#: The two representations, in the order of :func:`run`.
CANDIDATE_METHODS: Final[tuple[CandidateMethod, ...]] = ("planar-trimming", "convex-hull")

#: Design domain of the two annulus lessons.
UNIT_DOMAIN: Final = Box(np.zeros(2), np.ones(2))

#: Center of the annulus of the two annulus lessons.
_ANNULUS_CENTER: Final = 0.5

#: One component with both variables, for planar trimming of the annulus lessons.
_ANNULUS_LAYOUT: Final = ComponentLayout((np.array([0, 1]),), dimension=2)

#: Grid step of the region panels, a fraction of each axis of the drawn region: 251 nodes per
#: axis, 63,001 nodes per region.
_STAGE_STEP: Final = 0.004


@dataclass(frozen=True, slots=True, eq=False)
class GrowthLesson(ImmutableArrayRecord):
    """Store the fit-and-grow lesson of one representation.

    Attributes
    ----------
    candidate_method : {"planar-trimming", "convex-hull"}
        Representation of the regions.
    samples : FloatArray
        Uniform samples of shape ``(n, 2)`` in ``[0, 1)^2``.
    labels : BoolArray
        Acceptance labels of shape ``(n,)``: true when the distance from ``(0.5, 0.5)`` lies
        in ``[0.2, 0.4]``.
    candidate : PlanarRegion or ConvexHullRegion
        Fitted region (borrowed library record).
    grown_candidate : PlanarRegion or ConvexHullRegion
        Fitted region expanded by the growth rate (borrowed library record).
    fit_trim : ComponentTrimResult or None
        Component trimming result of the planar fit. None for the convex hull, which needs no
        trimming.
    growth_rate : float
        Executed growth rate, a nonnegative fraction of the domain width.
    """

    candidate_method: CandidateMethod
    samples: FloatArray
    labels: BoolArray
    candidate: PlanarRegion | ConvexHullRegion
    grown_candidate: PlanarRegion | ConvexHullRegion
    fit_trim: ComponentTrimResult | None
    growth_rate: float


@dataclass(frozen=True, slots=True, eq=False)
class UpdateLesson(ImmutableArrayRecord):
    """Store the fit-and-update lesson of one representation.

    Attributes
    ----------
    candidate_method : {"planar-trimming", "convex-hull"}
        Representation of the regions.
    samples : FloatArray
        First batch of shape ``(n, 2)`` in ``[0, 1)^2``.
    labels : BoolArray
        First-batch labels: true when the distance from ``(0.5, 0.5)`` lies in ``[0.15, 0.3]``.
    new_samples : FloatArray
        Second batch of shape ``(n, 2)``, drawn after the first batch from the same stream.
    new_labels : BoolArray
        Second-batch labels: true when the distance lies in ``[0.15, 0.25]``.
    candidate : PlanarRegion or ConvexHullRegion
        Region fitted to the first batch (borrowed library record).
    updated_candidate : PlanarRegion or ConvexHullRegion
        Fitted region updated with the second batch (borrowed library record).
    fit_trim : ComponentTrimResult or None
        Planar trimming result of the first batch; None for the convex hull.
    update_trim : ComponentTrimResult or None
        Planar trimming result of the second batch; None for the convex hull.
    """

    candidate_method: CandidateMethod
    samples: FloatArray
    labels: BoolArray
    new_samples: FloatArray
    new_labels: BoolArray
    candidate: PlanarRegion | ConvexHullRegion
    updated_candidate: PlanarRegion | ConvexHullRegion
    fit_trim: ComponentTrimResult | None
    update_trim: ComponentTrimResult | None


@dataclass(frozen=True, slots=True, eq=False)
class GrowthUpdateLesson(ImmutableArrayRecord):
    """Store the trim, grow, and trim-again lesson of the corner-removal components.

    Attributes
    ----------
    layout : ComponentLayout
        Component layout ``[[0, 2], [1]]`` of the three full-design variables.
    samples : FloatArray
        First Latin hypercube batch of shape ``(n, 3)`` in ``[-3, 3]^3``.
    labels : BoolArray
        First-batch labels: true when the distance from the origin is at most the acceptance
        radius.
    new_samples : FloatArray
        Second batch of shape ``(n, 3)``, drawn after the first batch from the same stream.
    new_labels : BoolArray
        Second-batch labels.
    candidates : tuple of CornerRemovalRegion
        Component regions trimmed with the first batch, in layout order.
    grown_candidates : tuple of CornerRemovalRegion
        Trimmed regions expanded by the growth rate.
    trimmed_candidates : tuple of CornerRemovalRegion
        Grown regions trimmed again with the second batch.
    first_trim : ComponentTrimResult
        Component trimming result of the first batch.
    second_trim : ComponentTrimResult
        Component trimming result of the second batch.
    growth_rate : float
        Executed growth rate, a nonnegative fraction of the domain width.
    acceptance_radius : float
        Executed positive acceptance radius.
    """

    layout: ComponentLayout
    samples: FloatArray
    labels: BoolArray
    new_samples: FloatArray
    new_labels: BoolArray
    candidates: tuple[CornerRemovalRegion, ...]
    grown_candidates: tuple[CornerRemovalRegion, ...]
    trimmed_candidates: tuple[CornerRemovalRegion, ...]
    first_trim: ComponentTrimResult
    second_trim: ComponentTrimResult
    growth_rate: float
    acceptance_radius: float


@dataclass(frozen=True, slots=True, eq=False)
class CandidateRegionLessons(ImmutableArrayRecord):
    """Store the three lessons of one call of :func:`run`.

    Attributes
    ----------
    growth : tuple of GrowthLesson
        One fit-and-grow lesson for each requested representation, in request order.
    update : tuple of UpdateLesson
        One fit-and-update lesson for each requested representation, in request order.
    growth_update : GrowthUpdateLesson
        The trim, grow, and trim-again lesson.
    """

    growth: tuple[GrowthLesson, ...]
    update: tuple[UpdateLesson, ...]
    growth_update: GrowthUpdateLesson


def _checked_method(candidate_method: object) -> CandidateMethod:
    """Return a representation name of :data:`CANDIDATE_METHODS`, or raise ``ValueError``."""
    for name in CANDIDATE_METHODS:
        if name == candidate_method:
            return name
    raise ValueError("candidate_method must be planar-trimming or convex-hull")


def _checked_real(value: object, name: str, *, positive: bool) -> float:
    """Return a finite nonnegative, or with ``positive`` a positive, real setting as a ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a real number (a Boolean is not a number here).
    ValueError
        If ``value`` is not finite, or lies below its minimum.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or (positive and number == 0.0):
        requirement = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {requirement}")
    return number


def _checked_passes(passes: object) -> TrimmingPasses:
    """Return a :class:`~designoptpy.sso.TrimmingPasses` value, or raise ``TypeError``."""
    if not isinstance(passes, TrimmingPasses):
        raise TypeError("passes must be a TrimmingPasses value")
    return passes


def _annulus(samples: FloatArray, inner: float, outer: float) -> tuple[BoolArray, FloatArray]:
    """Return the annulus labels and violations of two-coordinate samples.

    Parameters
    ----------
    samples : FloatArray
        Samples of shape ``(n, 2)``.
    inner, outer : float
        Radii with ``0 <= inner < outer`` around ``(0.5, 0.5)``.

    Returns
    -------
    tuple of (BoolArray, FloatArray)
        Labels of shape ``(n,)``, true for ``inner <= r <= outer``, and the violation
        ``max(inner - r, r - outer)``, which is positive exactly for the rejected samples.
    """
    radius = np.linalg.norm(samples - _ANNULUS_CENTER, axis=1)
    labels = (radius >= inner) & (radius <= outer)
    return labels, np.maximum(inner - radius, radius - outer)


def _trim_planar(
    samples: FloatArray,
    labels: BoolArray,
    violation: FloatArray,
    region: PlanarRegion,
    passes: TrimmingPasses,
) -> ComponentTrimResult:
    """Trim one planar region until it excludes every rejected sample.

    Parameters
    ----------
    samples : FloatArray
        Samples of shape ``(n, 2)``.
    labels : BoolArray
        Acceptance labels of shape ``(n,)``; the acceptable samples are the viable rows.
    violation : FloatArray
        Violation of shape ``(n,)``; it orders the rejected rows.
    region : PlanarRegion
        Region to trim.
    passes : TrimmingPasses
        Trimming passes of :func:`~designoptpy.sso.trim_components`.

    Returns
    -------
    ComponentTrimResult
        Trimming result with one region.

    Notes
    -----
    :func:`~designoptpy.sso.trimming_order` orders the rejected rows by their violation, with
    its default order mode: ascending, then descending.
    """
    order = trimming_order(~labels, violation)
    return trim_components(samples, labels, order, (region,), _ANNULUS_LAYOUT, passes=passes)


def fit_and_grow(
    *,
    candidate_method: CandidateMethod = "planar-trimming",
    number_samples: int = 1000,
    growth_rate: float = 0.1,
    passes: TrimmingPasses = TrimmingPasses.SINGLE,
    rng: np.random.Generator | int | None = 4,
) -> GrowthLesson:
    """Fit a candidate region to annulus samples and grow it once.

    The function draws ``number_samples`` uniform samples in ``[0, 1)^2`` and labels a sample
    acceptable when its distance ``r`` from ``(0.5, 0.5)`` lies in ``[0.2, 0.4]``. Planar
    trimming initializes a planar region as the domain box and trims it with one component
    that holds both variables; the violation ``max(0.2 - r, r - 0.4)`` orders the rejected
    samples. The convex hull is fitted to the acceptable samples. The fitted region is then
    expanded by ``growth_rate``. The function draws no figure and writes no file.

    Parameters
    ----------
    candidate_method : {"planar-trimming", "convex-hull"}, default="planar-trimming"
        Representation of the region.
    number_samples : int, default=1000
        Samples, at least 4. The convex hull also needs at least three acceptable samples
        that do not lie on one line (see Raises), so a small count can fail for it.
    growth_rate : float, default=0.1
        Finite nonnegative expansion as a fraction of the domain width.
    passes : TrimmingPasses, default=TrimmingPasses.SINGLE
        Trimming passes of planar trimming; the convex hull ignores it. ``SINGLE`` is fast;
        ``REDUCED``, the component SSO default, can keep slightly more acceptable samples.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the sample stream, converted once with ``numpy.random.default_rng``. A
        supplied Generator advances. NumPy's global random state stays unchanged.

    Returns
    -------
    GrowthLesson
        Samples, labels, fitted and grown regions, and the planar trimming result.

    Raises
    ------
    ValueError
        If ``candidate_method`` names no representation, ``number_samples`` is below 4, or
        ``growth_rate`` is not finite or is negative. For ``"convex-hull"``, also if the
        acceptable samples hold fewer than three points that do not lie on one line (three
        noncollinear points), which a two-dimensional hull with an area needs. With
        ``number_samples=4`` and ``rng=4``, none of the four samples is acceptable.
    TypeError
        If ``number_samples`` is not an integer, ``growth_rate`` is not a real number, or
        ``passes`` is not a :class:`~designoptpy.sso.TrimmingPasses` value.

    Notes
    -----
    Every input check runs before the first draw, so a supplied generator does not advance on
    invalid input. The hull requirement depends on the drawn labels, so the hull fit checks it
    after the draw, and a supplied generator has then advanced. The annulus covers the area
    ``pi * (0.4**2 - 0.2**2)``, about 38 percent of the domain. With seed 4, ``SINGLE`` passes
    keep 109 of 361 acceptable samples and ``REDUCED`` passes keep 119.
    """
    method = _checked_method(candidate_method)
    count = validate_integer(number_samples, "number_samples", minimum=4)
    rate = _checked_real(growth_rate, "growth_rate", positive=False)
    selected_passes = _checked_passes(passes)
    generator = np.random.default_rng(rng)
    samples = generator.uniform(size=(count, 2))
    labels, violation = _annulus(samples, 0.2, 0.4)
    candidate: PlanarRegion | ConvexHullRegion
    if method == "planar-trimming":
        region = PlanarRegion(UNIT_DOMAIN).initialize_from_box(UNIT_DOMAIN)
        fit_trim = _trim_planar(samples, labels, violation, region, selected_passes)
        candidate = cast(PlanarRegion, fit_trim.regions[0])
    else:
        fit_trim = None
        candidate = ConvexHullRegion(UNIT_DOMAIN).generated(samples, labels)
    return GrowthLesson(
        method, samples, labels, candidate, candidate.expanded(rate), fit_trim, rate
    )


def fit_and_update(
    *,
    candidate_method: CandidateMethod = "planar-trimming",
    number_samples: int = 1000,
    passes: TrimmingPasses = TrimmingPasses.SINGLE,
    rng: np.random.Generator | int | None = 4,
) -> UpdateLesson:
    """Fit a candidate region to one annulus batch and update it with a narrower batch.

    The function draws two batches of ``number_samples`` uniform samples in ``[0, 1)^2`` from
    one stream. The first batch is acceptable for a distance ``r`` from ``(0.5, 0.5)`` in
    ``[0.15, 0.3]``, the second for ``r`` in ``[0.15, 0.25]``. Planar trimming trims the domain
    box with the first batch and the fitted region again with the second batch. The convex hull
    is fitted to the first batch and updated with the second batch
    (:meth:`~designoptpy.sso.ConvexHullRegion.update_candidate_space`). The function draws no
    figure and writes no file.

    Parameters
    ----------
    candidate_method : {"planar-trimming", "convex-hull"}, default="planar-trimming"
        Representation of the region.
    number_samples : int, default=1000
        Samples of each batch, at least 4. The convex hull also needs enough acceptable
        samples in each batch (see Raises), so a small count can fail for it.
    passes : TrimmingPasses, default=TrimmingPasses.SINGLE
        Trimming passes of both planar trims; the convex hull ignores it.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the sample stream, converted once with ``numpy.random.default_rng``. A
        supplied Generator advances. NumPy's global random state stays unchanged.

    Returns
    -------
    UpdateLesson
        Both batches with their labels, the fitted and updated regions, and the planar
        trimming results.

    Raises
    ------
    ValueError
        If ``candidate_method`` names no representation, or ``number_samples`` is below 4.
        For ``"convex-hull"``, also if a hull has no area, because it has fewer than three
        noncollinear points. The first fit needs them among the acceptable first-batch
        samples. The update needs them among the acceptable second-batch samples when the
        second batch also holds not acceptable samples, because the hull of these points
        restricts the earlier evidence. The refit needs them in the merged acceptable
        evidence. ``number_samples=4`` with ``rng=4`` gives this error.
    TypeError
        If ``number_samples`` is not an integer, or ``passes`` is not a
        :class:`~designoptpy.sso.TrimmingPasses` value.

    Notes
    -----
    Every input check runs before the first draw. The hull requirements depend on the drawn
    labels, so the hull functions check them after the draw, and a supplied generator has then
    advanced.
    """
    method = _checked_method(candidate_method)
    count = validate_integer(number_samples, "number_samples", minimum=4)
    selected_passes = _checked_passes(passes)
    generator = np.random.default_rng(rng)
    samples = generator.uniform(size=(count, 2))
    new_samples = generator.uniform(size=(count, 2))
    labels, violation = _annulus(samples, 0.15, 0.3)
    new_labels, new_violation = _annulus(new_samples, 0.15, 0.25)
    candidate: PlanarRegion | ConvexHullRegion
    updated: PlanarRegion | ConvexHullRegion
    fit_trim: ComponentTrimResult | None
    update_trim: ComponentTrimResult | None
    if method == "planar-trimming":
        region = PlanarRegion(UNIT_DOMAIN).initialize_from_box(UNIT_DOMAIN)
        fit_trim = _trim_planar(samples, labels, violation, region, selected_passes)
        candidate = cast(PlanarRegion, fit_trim.regions[0])
        update_trim = _trim_planar(
            new_samples, new_labels, new_violation, candidate, selected_passes
        )
        updated = cast(PlanarRegion, update_trim.regions[0])
    else:
        fit_trim = update_trim = None
        hull = ConvexHullRegion(UNIT_DOMAIN).generated(samples, labels)
        candidate = hull
        updated = hull.update_candidate_space(new_samples, new_labels)
    return UpdateLesson(
        method,
        samples,
        labels,
        new_samples,
        new_labels,
        candidate,
        updated,
        fit_trim,
        update_trim,
    )


def trim_grow_trim(
    *,
    number_samples: int = 50,
    growth_rate: float = 0.01,
    acceptance_radius: float = 4.0,
    rng: np.random.Generator | int | None = 4,
) -> GrowthUpdateLesson:
    """Trim corner-removal components, grow them, and trim them again with a second batch.

    The function builds two undefined corner-removal regions for the layout ``[[0, 2], [1]]``
    in ``[-6, 6]^3``. It draws ``number_samples`` Latin hypercube samples in ``[-3, 3]^3`` and
    labels a sample acceptable when its distance from the origin is at most
    ``acceptance_radius``. The score ``distance - acceptance_radius`` orders the rejected
    samples, and component trimming (default ``REDUCED`` passes and default corner settings)
    trims the regions. Each trimmed region is then expanded by ``growth_rate``. A second batch
    from the same stream trims the grown regions again. The function draws no figure and
    writes no file.

    Parameters
    ----------
    number_samples : int, default=50
        Samples of each batch, at least 4.
    growth_rate : float, default=0.01
        Finite nonnegative expansion as a fraction of the domain width (0.01 of 12 is 0.12).
    acceptance_radius : float, default=4.0
        Finite positive radius of the acceptable ball around the origin.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the sample stream, converted once with ``numpy.random.default_rng``. A
        supplied Generator advances. NumPy's global random state stays unchanged.

    Returns
    -------
    GrowthUpdateLesson
        Layout, both batches with their labels, the regions of the three stages, and both
        trimming results.

    Raises
    ------
    ValueError
        If ``number_samples`` is below 4, ``growth_rate`` is not finite or is negative, or
        ``acceptance_radius`` is not finite and positive.
    TypeError
        If ``number_samples`` is not an integer, or a radius or rate is not a real number.

    Notes
    -----
    The default acceptance radius is 4 so that the lesson trims, which is its subject. With
    radius 4, 7.9 percent of ``[-3, 3]^3`` lies outside the ball, about four rejected samples
    per batch. With radius 5, only 0.024 percent lies outside, about 0.012 rejected samples per
    batch of 50, so the lesson would almost never trim. Every check runs before the first
    draw.
    """
    count = validate_integer(number_samples, "number_samples", minimum=4)
    rate = _checked_real(growth_rate, "growth_rate", positive=False)
    radius = _checked_real(acceptance_radius, "acceptance_radius", positive=True)
    generator = np.random.default_rng(rng)
    layout = ComponentLayout((np.array([0, 2]), np.array([1])), dimension=3)
    regions = (
        CornerRemovalRegion(Box(np.full(2, -6.0), np.full(2, 6.0))),
        CornerRemovalRegion(Box(np.array([-6.0]), np.array([6.0]))),
    )
    sample_box = Box(np.full(3, -3.0), np.full(3, 3.0))
    samples = latin_hypercube_sample(sample_box, count, rng=generator)
    score = np.linalg.norm(samples, axis=1) - radius
    labels = score <= 0.0
    first_trim = trim_components(samples, labels, trimming_order(~labels, score), regions, layout)
    candidates = tuple(cast(CornerRemovalRegion, region) for region in first_trim.regions)
    grown = tuple(region.expanded(rate) for region in candidates)
    new_samples = latin_hypercube_sample(sample_box, count, rng=generator)
    new_score = np.linalg.norm(new_samples, axis=1) - radius
    new_labels = new_score <= 0.0
    second_trim = trim_components(
        new_samples, new_labels, trimming_order(~new_labels, new_score), grown, layout
    )
    trimmed = tuple(cast(CornerRemovalRegion, region) for region in second_trim.regions)
    return GrowthUpdateLesson(
        layout,
        samples,
        labels,
        new_samples,
        new_labels,
        candidates,
        grown,
        trimmed,
        first_trim,
        second_trim,
        rate,
        radius,
    )


def _measure_text(value: float | None) -> str:
    """Return a region measure with four significant digits in fixed notation.

    Parameters
    ----------
    value : float or None
        Region measure, or None when the measure is unavailable.

    Returns
    -------
    str
        ``unavailable`` for None, ``0.000`` for zero, and otherwise ``d`` decimals with
        ``d = max(0, 3 - floor(log10(|value|)))``, trailing zeros kept (``5.900``, ``0.06935``).

    Notes
    -----
    The ``g`` format drops trailing zeros, so it would print ``5.9`` for ``5.900``.
    """
    if value is None:
        return "unavailable"
    if value == 0.0:
        return "0.000"
    if not math.isfinite(value):
        return str(value)
    decimals = max(0, 3 - math.floor(math.log10(abs(value))))
    return f"{value:.{decimals}f}"


def _optional_text(value: int | bool | None) -> str:
    """Return a count as decimal text, a flag as ``yes`` or ``no``, or ``unavailable`` for None."""
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _plural(count: int, noun: str) -> str:
    """Return ``"<count> <noun>"`` with an ``s`` for every count but one."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _shape_text(region: PlanarRegion | ConvexHullRegion) -> str:
    """Return the size of a region's definition: its cuts or its hull vertices.

    The text is ``"<k> cuts"`` or ``"convex hull with <k> vertices"``; an unfitted hull has
    ``unavailable`` vertices.
    """
    if isinstance(region, PlanarRegion):
        return _plural(len(region.cuts), "cut")
    vertices = region.vertices
    count = "unavailable" if vertices is None else str(vertices.shape[0])
    return f"convex hull with {count} vertices"


def _inside(region: CandidateRegion, rows: FloatArray) -> BoolArray:
    """Return the membership labels of shape ``(n,)`` of rows in the coordinates of a region."""
    return np.asarray(region.classify(rows).is_inside, dtype=bool)


def _print_growth(lesson: GrowthLesson, passes: TrimmingPasses, seconds: float) -> None:
    """Print the counts and measures of one fit-and-grow lesson.

    Parameters
    ----------
    lesson : GrowthLesson
        Lesson of :func:`fit_and_grow`.
    passes : TrimmingPasses
        Executed trimming passes; printed for planar trimming only.
    seconds : float
        Elapsed seconds of the lesson call: sampling, fitting, and growing.

    Notes
    -----
    "Keeps" and "holds" count the samples that the region classifies as inside.
    """
    labels = lesson.labels
    accepted = int(np.count_nonzero(labels))
    print(
        f"Fit and grow, {lesson.candidate_method}: {labels.size} samples in [0, 1]^2, "
        f"{accepted} acceptable (distance from (0.5, 0.5) in [0.2, 0.4])"
        + (f"; trimming passes {passes.value}" if lesson.fit_trim is not None else ""),
        flush=True,
    )
    inside = _inside(lesson.candidate, lesson.samples)
    search = ""
    if lesson.fit_trim is not None:
        search = (
            f"; {_optional_text(lesson.fit_trim.passes_completed)} passes, search complete: "
            f"{_optional_text(lesson.fit_trim.search_complete)}"
        )
    print(
        f"  fitted region: {_shape_text(lesson.candidate)}; keeps "
        f"{int(np.count_nonzero(inside & labels))} of {accepted} acceptable samples; holds "
        f"{int(np.count_nonzero(inside & ~labels))} not acceptable samples; measure "
        f"{_measure_text(lesson.candidate.measure)}{search}; {seconds:.2f} s",
        flush=True,
    )
    grown = _inside(lesson.grown_candidate, lesson.samples)
    print(
        f"  grown region (growth rate {lesson.growth_rate:g}): holds "
        f"{int(np.count_nonzero(grown & labels))} acceptable and "
        f"{int(np.count_nonzero(grown & ~labels))} not acceptable samples; measure "
        f"{_measure_text(lesson.grown_candidate.measure)}",
        flush=True,
    )


def _print_update(lesson: UpdateLesson, seconds: float) -> None:
    """Print the counts and measures of one fit-and-update lesson.

    Parameters
    ----------
    lesson : UpdateLesson
        Lesson of :func:`fit_and_update`.
    seconds : float
        Elapsed seconds of the lesson call: sampling, fitting, and updating.

    Notes
    -----
    The last line checks the subset relation at the samples of both batches only. Planar
    trimming guarantees it; the hull update does not, so the line can print ``no`` there.
    """
    labels, new_labels = lesson.labels, lesson.new_labels
    accepted, new_accepted = int(np.count_nonzero(labels)), int(np.count_nonzero(new_labels))
    print(
        f"Fit and update, {lesson.candidate_method}: first batch {labels.size} samples, "
        f"{accepted} acceptable (distance in [0.15, 0.3]); second batch {new_labels.size} "
        f"samples, {new_accepted} acceptable (distance in [0.15, 0.25])",
        flush=True,
    )
    inside = _inside(lesson.candidate, lesson.samples)
    print(
        f"  fitted region (first batch): {_shape_text(lesson.candidate)}; keeps "
        f"{int(np.count_nonzero(inside & labels))} of {accepted} acceptable first-batch "
        f"samples; holds {int(np.count_nonzero(inside & ~labels))} not acceptable first-batch "
        f"samples; measure {_measure_text(lesson.candidate.measure)}; {seconds:.2f} s",
        flush=True,
    )
    new_inside = _inside(lesson.updated_candidate, lesson.new_samples)
    print(
        f"  updated region (second batch): {_shape_text(lesson.updated_candidate)}; keeps "
        f"{int(np.count_nonzero(new_inside & new_labels))} of {new_accepted} acceptable "
        f"second-batch samples; holds {int(np.count_nonzero(new_inside & ~new_labels))} not "
        f"acceptable second-batch samples; measure "
        f"{_measure_text(lesson.updated_candidate.measure)}",
        flush=True,
    )
    both = np.vstack((lesson.samples, lesson.new_samples))
    subset = bool(
        np.all(_inside(lesson.candidate, both) | ~_inside(lesson.updated_candidate, both))
    )
    print(
        "  updated region inside the fitted region at every sample of both batches: "
        f"{'yes' if subset else 'no'}",
        flush=True,
    )


def _print_growth_update(lesson: GrowthUpdateLesson) -> None:
    """Print the counts and measures of the trim, grow, and trim-again lesson.

    Parameters
    ----------
    lesson : GrowthUpdateLesson
        Lesson of :func:`trim_grow_trim`.

    Notes
    -----
    "Left inside the product" is ``ComponentTrimResult.residual_exclusions``: the rejected
    samples that every component region still holds.
    """

    def trimmed(regions: Sequence[CornerRemovalRegion], result: ComponentTrimResult) -> str:
        """Return the cut count and measure of each component, then the residual count."""
        items = [
            f"component {index}: {_plural(len(region.cuts), 'corner cut')}, measure "
            f"{_measure_text(region.measure)}"
            for index, region in enumerate(regions)
        ]
        return (
            "; ".join(items) + "; not acceptable samples left inside the product: "
            f"{_optional_text(result.residual_exclusions)}"
        )

    def batch(labels: BoolArray) -> str:
        """Return the counts of one batch, for example ``"46 acceptable, 4 not acceptable"``."""
        accepted = int(np.count_nonzero(labels))
        return f"{accepted} acceptable, {labels.size - accepted} not acceptable"

    components = " and ".join(
        f"{index} [{', '.join(f'x{column + 1}' for column in columns)}]"
        for index, columns in enumerate(lesson.layout.indices)
    )
    print(
        f"Trim, grow, trim again: corner-removal components {components} in [-6, 6]^3; "
        f"{lesson.labels.size} Latin hypercube samples per batch in [-3, 3]^3; acceptable when "
        f"the distance from the origin is at most {lesson.acceptance_radius:g}",
        flush=True,
    )
    print(f"  first batch: {batch(lesson.labels)}", flush=True)
    print(f"  trimmed: {trimmed(lesson.candidates, lesson.first_trim)}", flush=True)
    grown = "; ".join(
        f"component {index} measure {_measure_text(region.measure)}"
        for index, region in enumerate(lesson.grown_candidates)
    )
    print(f"  grown (growth rate {lesson.growth_rate:g}): {grown}", flush=True)
    print(f"  second batch: {batch(lesson.new_labels)}", flush=True)
    print(
        f"  trimmed again: {trimmed(lesson.trimmed_candidates, lesson.second_trim)}",
        flush=True,
    )


_CLASS_ORDER = (
    "acceptable sample",
    "not acceptable sample",
    "not acceptable, inside the candidate region,\nexcluded by another component",
    "not acceptable, inside every component region",
)
"""Legend labels of the sample classes of a stage panel, in legend order."""

type _Stage = tuple[
    FloatArray, BoolArray, CandidateRegion | None, str, BoolArray | None, CandidateRegion | None
]
"""One stage panel: samples, their labels, the region (None for samples only), a title,
which samples the regions of the other components hold (None when no other component exists),
and the region of the stage before (None for no outline)."""


def _draw_stage(
    axes: Axes,
    samples: FloatArray,
    labels: BoolArray,
    region: CandidateRegion | None,
    *,
    coordinates: tuple[int, int],
    limits: tuple[float, float],
    title: str,
    held_by_others: BoolArray | None = None,
    previous: CandidateRegion | None = None,
) -> None:
    """Draw one stage: a region with its labeled samples, or the samples alone.

    Parameters
    ----------
    axes : Axes
        Two-dimensional panel axes.
    samples : FloatArray
        Full designs of shape ``(n, d)``.
    labels : BoolArray
        Acceptance labels of shape ``(n,)``.
    region : CandidateRegion or None
        Two-coordinate region drawn under the samples, or None for a samples-only panel.
    coordinates : tuple of int
        Zero-based full-design columns of the horizontal and the vertical axis.
    limits : tuple of float
        Lower and upper limit of both axes.
    title : str
        Panel title; it names the region.
    held_by_others : BoolArray or None, default=None
        Labels of shape ``(n,)``: true when the regions of every other component hold the
        sample. None when the drawn region is the only component.
    previous : CandidateRegion or None, default=None
        Region of the stage before, drawn as a dashed outline without fill, so that a small
        change such as a growth step shows inside one panel. None draws no outline.

    Notes
    -----
    The region is drawn with the default style of
    :func:`~designoptpy.sso.plotting.plot_region`, a blue fill with a darker outline, from a
    grid of 251 nodes per axis of the region's envelope. Acceptable samples are green circles,
    not acceptable samples red crosses. With other components, a not acceptable sample inside
    the drawn region is an open triangle when another component excludes it and a square when
    every component region holds it, as in the component evolution figures. The samples lie
    above the outline. An empty class draws nothing and gets no legend entry.
    """
    from matplotlib.colors import to_hex
    from matplotlib.contour import QuadContourSet
    from matplotlib.patches import PathPatch

    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        GOOD_COLOR,
        ITEM_COLORS,
        darker_color,
    )
    from designoptpy.sso.plotting import plot_region

    if region is not None:
        plot_region(axes, region, step_size=_STAGE_STEP)
    if previous is not None:
        # The boundary of the fill that plot_region draws on the same grid, as a dashed line.
        fill = plot_region(axes, previous, step_size=_STAGE_STEP, colors=ITEM_COLORS[0], alpha=0.0)
        if isinstance(fill, QuadContourSet):
            for path in fill.get_paths():
                axes.add_patch(
                    PathPatch(
                        path,
                        facecolor="none",
                        edgecolor=to_hex(darker_color(ITEM_COLORS[0])),
                        linestyle="--",
                        linewidth=0.8,
                        zorder=2,
                    )
                )
            fill.remove()
    shown = samples[:, list(coordinates)]
    bad = ~labels
    excluded = np.zeros_like(labels)
    held = np.zeros_like(labels)
    if region is not None and held_by_others is not None:
        inside = bad & _inside(region, shown)
        excluded = inside & ~held_by_others
        held = inside & held_by_others
    # The samples lie above the region outline (zorder 3), so the outline cannot hide a mark.
    crosses = bad & ~excluded & ~held
    if np.any(labels):
        axes.scatter(
            shown[labels, 0],
            shown[labels, 1],
            marker="o",
            s=8,
            linewidths=0.0,
            color=GOOD_COLOR,
            zorder=3,
            label="acceptable sample",
        )
    if np.any(crosses):
        axes.scatter(
            shown[crosses, 0],
            shown[crosses, 1],
            marker="x",
            s=8,
            linewidths=0.9,
            color=BAD_COLOR,
            zorder=3,
            label="not acceptable sample",
        )
    if np.any(excluded):
        axes.scatter(
            shown[excluded, 0],
            shown[excluded, 1],
            marker="^",
            s=13,
            linewidths=0.9,
            facecolors="none",
            edgecolors=BAD_COLOR,
            zorder=3,
            label="not acceptable, inside the candidate region,\nexcluded by another component",
        )
    if np.any(held):
        axes.scatter(
            shown[held, 0],
            shown[held, 1],
            marker="s",
            s=13,
            linewidths=0.8,
            color=BAD_COLOR,
            edgecolors=[darker_color(BAD_COLOR)],
            zorder=3,
            label="not acceptable, inside every component region",
        )
    axes.set_aspect("equal")
    axes.set_xlim(*limits)
    axes.set_ylim(*limits)
    axes.set_xlabel(f"$x_{{{coordinates[0] + 1}}}$")
    axes.set_ylabel(f"$x_{{{coordinates[1] + 1}}}$")
    # Left-aligned titles start at the axes edge; _stage_figure breaks a title wider than its panel.
    axes.set_title(title, loc="left")


def _stage_figure(
    rows: Sequence[Sequence[_Stage]],
    *,
    coordinates: tuple[int, int],
    limits: tuple[float, float],
    note: str,
) -> Figure:
    """Draw a grid of stage panels with one legend of the sample classes above it.

    Parameters
    ----------
    rows : sequence of sequence of _Stage
        Stages of each row; every row has three stages.
    coordinates : tuple of int
        Zero-based full-design columns shown on every panel.
    limits : tuple of float
        Axis limits of every panel.
    note : str
        Note lines below the panels; they state the label rule.

    Returns
    -------
    Figure
        Pyplot figure. Pyplot keeps it until ``matplotlib.pyplot.close(figure)``.

    Notes
    -----
    The function draws inside ``matplotlib.pyplot.rc_context(figure_style())``. The legend
    holds one "candidate region" key and the sample classes that the panels draw. The note is
    the shared figure footer of :func:`~designoptpy.core.plotting.figures.set_omission_note`.
    The panel title names the stage of each region: fitted, grown, trimmed, or updated. A
    figure that fails to draw is closed before the error propagates.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex, to_rgba
    from matplotlib.patches import Patch

    from designoptpy.core.plotting.figures import set_omission_note, use_exact_decimal_ticks
    from designoptpy.core.plotting.style import (
        COLUMN_LAYOUTS,
        ITEM_COLORS,
        darker_color,
        figure_style,
        nearest_shape_size,
    )

    with plt.rc_context(figure_style()):
        # The three panels of a row share the full print width. The legend row and each note
        # line take about 0.25 inch above and below the panels.
        width = COLUMN_LAYOUTS["full"].width
        height = len(rows) * width / 3 + 0.65 + 0.25 * (note.count("\n") + 1)
        figure = plt.figure(figsize=nearest_shape_size(width, height))
        try:
            # Every panel spans the same limits, so the panels share their axes and only the
            # outer panels carry tick labels and axis labels.
            panels = figure.subplots(len(rows), 3, squeeze=False, sharex=True, sharey=True)
            # One key for every region, in the default style of plot_region.
            handles: dict[str, Artist] = {
                "candidate region": Patch(
                    facecolor=to_rgba(ITEM_COLORS[0], 0.25),
                    edgecolor=to_hex(darker_color(ITEM_COLORS[0])),
                )
            }
            for row_axes, stages in zip(panels, rows, strict=True):
                for axes, (samples, labels, region, title, held, previous) in zip(
                    row_axes, stages, strict=True
                ):
                    _draw_stage(
                        axes,
                        samples,
                        labels,
                        region,
                        coordinates=coordinates,
                        limits=limits,
                        title=title,
                        held_by_others=held,
                        previous=previous,
                    )
                    axes.label_outer()
                    for handle, label in zip(*axes.get_legend_handles_labels(), strict=True):
                        handles.setdefault(label, handle)
            # The sample classes follow the drawing order of _draw_stage, whichever panel
            # shows a class first.
            order = [key for key in _CLASS_ORDER if key in handles]
            regions = {"candidate region": handles["candidate region"]}
            if any(stage[5] is not None for row in rows for stage in row):
                regions["previous stage"] = Patch(
                    facecolor="none",
                    edgecolor=to_hex(darker_color(ITEM_COLORS[0])),
                    linestyle="--",
                    linewidth=0.8,
                )
            handles = regions | {key: handles[key] for key in order}
            figure.legend(
                list(handles.values()),
                list(handles),
                loc="outside upper center",
                # One row up to four keys; five keys take two rows.
                ncols=len(handles) if len(handles) <= 4 else 3,
                markerscale=2.0,
            )
            set_omission_note(figure, (), footer=note)

            def fit_height() -> None:
                # A row box wider than tall leaves blank columns beside its square panels, and
                # a box taller than wide leaves blank bands. The figure height changes until
                # each box is square, so the panels take the full figure width.
                for _ in range(4):
                    figure.draw_without_rendering()
                    box = panels[0, 0].get_position(original=True)
                    change = len(rows) * (
                        box.width * figure.get_figwidth() - box.height * figure.get_figheight()
                    )
                    if abs(change) < 0.01:
                        break
                    figure.set_figheight(figure.get_figheight() + change)

            # A title wider than its panel would run past the figure edge in the right column,
            # so it breaks into two lines at the space nearest its middle. The titles of one
            # column then all break, so a column has one title form.
            fit_height()
            for column in panels.T:
                # set_title returns the artist of the left title, which the extent needs.
                titles = [axes.set_title(axes.get_title(loc="left"), loc="left") for axes in column]
                if not any(
                    title.get_window_extent().width > axes.get_window_extent().width
                    for title, axes in zip(titles, column, strict=True)
                ):
                    continue
                for title in titles:
                    text = title.get_text()
                    if " " in text:
                        spaces = [index for index, mark in enumerate(text) if mark == " "]
                        cut = min(spaces, key=lambda index: abs(index - len(text) // 2))
                        title.set_text(f"{text[:cut]}\n{text[cut + 1 :]}")
            # Equal ranges on a square panel get one tick step on both axes, the step of the
            # horizontal axis, so the grid cells are square as the scales are.
            corner = panels[-1, 0]
            corner.set_yticks(
                [tick for tick in corner.get_xticks() if limits[0] <= tick <= limits[1]]
            )
            # The labels of an axis share the fewest decimals: 0, 0.5, 1.
            use_exact_decimal_ticks(figure)
            fit_height()
        except BaseException:
            plt.close(figure)
            raise
    return figure


def draw_growth(lessons: Sequence[GrowthLesson]) -> Figure:
    """Draw the fit-and-grow stages, with one row for each lesson.

    Parameters
    ----------
    lessons : sequence of GrowthLesson
        Lessons of :func:`fit_and_grow`, at least one.

    Returns
    -------
    Figure
        Pyplot figure with three panels per row: the labeled samples, the fitted region, and
        the grown region, each with the samples on ``[0, 1]^2``.

    Raises
    ------
    ValueError
        If ``lessons`` is empty.
    """
    if not lessons:
        raise ValueError("lessons must hold at least one lesson")
    rows = [
        (
            (
                item.samples,
                item.labels,
                None,
                f"{item.candidate_method}: labeled samples",
                None,
                None,
            ),
            (
                item.samples,
                item.labels,
                item.candidate,
                f"{item.candidate_method}: fitted region",
                None,
                None,
            ),
            (
                item.samples,
                item.labels,
                item.grown_candidate,
                f"{item.candidate_method}: grown by {item.growth_rate:g}",
                None,
                None,
            ),
        )
        for item in lessons
    ]
    # Every panel of a row shows the same samples again; the note says so once.
    shared = all(np.array_equal(item.samples, lessons[0].samples) for item in lessons)
    note = (
        "acceptable: distance from (0.5, 0.5) in [0.2, 0.4]; the same "
        f"{len(lessons[0].samples)} samples in {'every panel' if shared else 'each row'}"
    )
    rates = {item.growth_rate for item in lessons}
    if len(rates) == 1:
        note += "\n" + _growth_note(rates.pop(), 0.0, 1.0)
    return _stage_figure(rows, coordinates=(0, 1), limits=(0.0, 1.0), note=note)


def _counts(counts: Sequence[int]) -> str:
    """Return the counts of the panels, separated by commas."""
    return ", ".join(str(count) for count in counts)


def _growth_note(rate: float, lower: float, upper: float) -> str:
    """Return the note line that states the growth distance of a growth rate.

    Parameters
    ----------
    rate : float
        Nonnegative growth rate, a fraction of the design-space width.
    lower, upper : float
        Design-space bounds of the drawn coordinates, with ``lower < upper``. The axes can show
        less than the design space, so the line states the bounds.

    Returns
    -------
    str
        The distance in axis units, then the rate as a percentage of the width. The panel
        titles give the distance alone, so a reader can read it against the axes.
    """
    width = upper - lower
    return (
        f"grown by {rate * width:g}: {100.0 * rate:g} % of the design-space width,"
        f" from ${lower:g}$ to ${upper:g}$"
    )


def draw_update(lessons: Sequence[UpdateLesson]) -> Figure:
    """Draw the fit-and-update stages, with one row for each lesson.

    Parameters
    ----------
    lessons : sequence of UpdateLesson
        Lessons of :func:`fit_and_update`, at least one.

    Returns
    -------
    Figure
        Pyplot figure with three panels per row: the first batch, the region fitted to the
        first batch, and the updated region with the second batch, on ``[0, 1]^2``.

    Raises
    ------
    ValueError
        If ``lessons`` is empty.
    """
    if not lessons:
        raise ValueError("lessons must hold at least one lesson")
    rows = [
        (
            (item.samples, item.labels, None, f"{item.candidate_method}: first batch", None, None),
            (
                item.samples,
                item.labels,
                item.candidate,
                f"{item.candidate_method}: fitted to the first batch",
                None,
                None,
            ),
            (
                item.new_samples,
                item.new_labels,
                item.updated_candidate,
                f"{item.candidate_method}: updated with the second batch",
                None,
                None,
            ),
        )
        for item in lessons
    ]
    return _stage_figure(
        rows,
        coordinates=(0, 1),
        limits=(0.0, 1.0),
        note=(
            "acceptable: distance from (0.5, 0.5) in [0.15, 0.3] (first batch), "
            "[0.15, 0.25] (second batch)"
        ),
    )


def draw_growth_update(lesson: GrowthUpdateLesson) -> Figure:
    """Draw the first component at the three stages of the trim, grow, and trim-again lesson.

    Parameters
    ----------
    lesson : GrowthUpdateLesson
        Lesson of :func:`trim_grow_trim`.

    Returns
    -------
    Figure
        Pyplot figure with three panels: the first component (index 0, "component 1" in the
        titles) trimmed with the first batch, grown, and trimmed again with the second batch.
        The samples are projected on the full-design columns ``x1`` and ``x3`` of that
        component, and the axes span ``[-4, 4]^2``.

    Notes
    -----
    A projected not acceptable sample can lie inside the drawn region when the region of
    component 2 of the same stage excludes it: the product of the component regions decides
    membership. Such a sample is an open triangle, and a not acceptable sample that both
    regions hold is a square. The note gives the count of each class in each panel, only for a
    class that a panel shows.
    """
    # The growth rate is a fraction of the design-space width of the component.
    bounds = lesson.candidates[0].bounds
    width = float(bounds.upper[0] - bounds.lower[0])
    first, second = (int(index) for index in lesson.layout.indices[0])
    other = [int(index) for index in lesson.layout.indices[1]]
    # Each later panel draws the outline of the stage before, so the growth step of 1 % of the
    # width shows.
    stages = (
        (
            lesson.samples,
            lesson.labels,
            lesson.candidates,
            "component 1: trimmed with batch 1",
            None,
        ),
        (
            lesson.samples,
            lesson.labels,
            lesson.grown_candidates,
            f"component 1: grown by {lesson.growth_rate * width:g}, batch 1",
            lesson.candidates[0],
        ),
        (
            lesson.new_samples,
            lesson.new_labels,
            lesson.trimmed_candidates,
            "component 1: trimmed with batch 2",
            lesson.grown_candidates[0],
        ),
    )
    # Component 2 holds a sample when its region of the same stage classifies it as inside.
    rows = [
        tuple(
            (samples, labels, regions[0], title, _inside(regions[1], samples[:, other]), previous)
            for samples, labels, regions, title, previous in stages
        )
    ]
    # Not acceptable samples inside the candidate region of component 1, split by component 2.
    excluded, held = [], []
    for samples, labels, region, _, held_by_others, _ in rows[0]:
        inside = ~labels & _inside(region, samples[:, [first, second]])
        excluded.append(int(np.count_nonzero(inside & ~held_by_others)))
        held.append(int(np.count_nonzero(inside & held_by_others)))
    membership = (
        "The markers classify full designs. The product region holds a design only when"
        " every component region holds it."
    )
    if any(excluded):
        membership = membership.removesuffix(".") + (
            ", so component 2 ($x_2$) excludes the not acceptable samples inside the candidate"
            " region of component 1 (triangles; count by panel, left to right:"
            f" {_counts(excluded)})."
        )
    if any(held):
        membership += (
            "\nThe product region holds not acceptable samples"
            f" (squares; count by panel, left to right: {_counts(held)})."
        )
    return _stage_figure(
        rows,
        coordinates=(first, second),
        limits=(-4.0, 4.0),
        note=(
            "acceptable: distance of $(x_1, x_2, x_3)$ from the origin at most "
            f"{lesson.acceptance_radius:g}\n"
            f"{_growth_note(lesson.growth_rate, float(bounds.lower[0]), float(bounds.upper[0]))}\n"
            f"{membership}"
        ),
    )


def _checked_methods(candidate_methods: object) -> tuple[CandidateMethod, ...]:
    """Return the requested representation names in request order after their checks.

    Raises
    ------
    TypeError
        If ``candidate_methods`` is a string or not a sequence.
    ValueError
        If the sequence is empty, repeats a name, or holds an unknown name.
    """
    if isinstance(candidate_methods, str) or not isinstance(candidate_methods, Sequence):
        raise TypeError("candidate_methods must be a sequence of representation names")
    methods = tuple(_checked_method(name) for name in candidate_methods)
    if not methods:
        raise ValueError("candidate_methods must name at least one representation")
    if len(set(methods)) != len(methods):
        raise ValueError("candidate_methods must not repeat a representation")
    return methods


def run(
    *,
    candidate_methods: Sequence[CandidateMethod] = CANDIDATE_METHODS,
    number_samples: int = 1000,
    passes: TrimmingPasses = TrimmingPasses.SINGLE,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CandidateRegionLessons:
    """Run the three candidate-region lessons, print their results, and draw their stages.

    The function runs :func:`fit_and_grow` and :func:`fit_and_update` for each requested
    representation, then :func:`trim_grow_trim` once with its own defaults. It prints one block
    after each lesson call and draws one figure for each lesson.

    Parameters
    ----------
    candidate_methods : sequence of {"planar-trimming", "convex-hull"}, default=both
        Representations of the two annulus lessons, without repetition, in row order.
    number_samples : int, default=1000
        Samples of each annulus batch, at least 4. :func:`trim_grow_trim` keeps its own 50.
        The convex hull also needs enough acceptable samples (see Raises).
    passes : TrimmingPasses, default=TrimmingPasses.SINGLE
        Trimming passes of planar trimming in the annulus lessons.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the sample streams. It is converted once with ``numpy.random.default_rng``,
        and each lesson call receives a copy of that generator, so both representations of a
        lesson see the same samples. A supplied Generator therefore does not advance. NumPy's
        global random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/candidate_region_growth_and_update/<timestamp>``
        run folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) files ``fit_and_grow.png``, ``fit_and_update.png``, and
        ``trim_grow_trim.png``. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    CandidateRegionLessons
        The lessons of the call.

    Raises
    ------
    TypeError
        If ``candidate_methods`` is not a sequence, ``number_samples`` is not an integer,
        ``passes`` is not a :class:`~designoptpy.sso.TrimmingPasses` value, or ``rng`` has a
        type that ``numpy.random.default_rng`` rejects.
    ValueError
        If ``candidate_methods`` is empty, repeats a name, or holds an unknown name,
        ``number_samples`` is below 4, or ``numpy.random.default_rng`` rejects the value of
        ``rng``. With ``"convex-hull"``, also if the drawn acceptable samples are too few for
        a hull with an area (the requirements of :func:`fit_and_grow` and
        :func:`fit_and_update`). This error depends on the drawn samples, so it occurs after
        the run folder is created; the run folder then holds the console output up to the
        error.

    Notes
    -----
    Every input check runs before the run folder is created. The default run prints, for
    example (DesignOptPy, seed 4)::

        Fit and grow, planar-trimming: 1000 samples in [0, 1]^2, 361 acceptable (distance from (0.5, 0.5) in [0.2, 0.4]); trimming passes single
          fitted region: 38 cuts; keeps 109 of 361 acceptable samples; holds 0 not acceptable samples; measure 0.1113; 2 passes, search complete: yes; 1.78 s

    A planar measure is a repeatable Monte Carlo estimate; hull and corner measures are exact
    when the library can compute them. The figures are shown only after the run folder
    closes, because the open run folder copies the console output of the whole process. A
    figure that fails to draw or save is closed before the error propagates.
    """  # noqa: E501
    methods = _checked_methods(candidate_methods)
    validate_integer(number_samples, "number_samples", minimum=4)
    _checked_passes(passes)
    base = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("candidate_region_growth_and_update", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        growth: list[GrowthLesson] = []
        for method in methods:
            start = time.perf_counter()
            growth_lesson = fit_and_grow(
                candidate_method=method,
                number_samples=number_samples,
                passes=passes,
                rng=copy_generator(base),
            )
            _print_growth(growth_lesson, passes, time.perf_counter() - start)
            growth.append(growth_lesson)
        update: list[UpdateLesson] = []
        for method in methods:
            start = time.perf_counter()
            update_lesson = fit_and_update(
                candidate_method=method,
                number_samples=number_samples,
                passes=passes,
                rng=copy_generator(base),
            )
            _print_update(update_lesson, time.perf_counter() - start)
            update.append(update_lesson)
        growth_update = trim_grow_trim(rng=copy_generator(base))
        _print_growth_update(growth_update)
        lessons = CandidateRegionLessons(tuple(growth), tuple(update), growth_update)
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also
            # with show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    figures.append(draw_growth(lessons.growth))
                    figures.append(draw_update(lessons.update))
                    figures.append(draw_growth_update(lessons.growth_update))
                    if archive is not None:
                        assert archive.path is not None
                        stems = ("fit_and_grow", "fit_and_update", "trim_grow_trim")
                        for figure, stem in zip(figures, stems, strict=True):
                            save_figure(figure, archive.path / f"{stem}.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return lessons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Fit, grow, and update candidate regions from labeled samples, record the run "
            "below RESULTS in the current folder, and show one figure for each lesson."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
