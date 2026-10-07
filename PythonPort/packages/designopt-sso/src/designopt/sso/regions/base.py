"""Define region input and result rules, evidence records, and input validation.

Membership queries return aligned inside labels and scores for point matrices. Each row is one
sample.
The shared records preserve region evidence, classification results, and measure estimates.
Validation checks dimensions and values before region algorithms use them.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

import numpy as np

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_samples,
)
from designopt.core.geometry import Box, bounding_boxes

from .._geometry_policy import GeometryWorkPolicy
from .._sample_contracts import _binary_labels as _binary_labels
from .._sample_contracts import _points as _points
from .._sample_contracts import _trim_inputs as _trim_inputs

if TYPE_CHECKING:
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


def _positive_integer(value: object, name: str) -> int:
    """Return a positive built-in integer without accepting Boolean values."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    converted = int(value)
    if converted <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return converted


def _integer(value: object, name: str) -> int:
    """Return any finite built-in integer without accepting Boolean values."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _binary_logical(value: object, name: str) -> bool:
    """Normalize a scalar logical or a numeric zero/one value."""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(numeric)
    raise TypeError(f"{name} must be bool or numeric zero/one")


def _strict_logical(value: object, name: str) -> bool:
    """Normalize a scalar Boolean while rejecting numeric substitutes."""

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be bool")
    return bool(value)


def _validate_design_bounds(bounds: Box) -> None:
    """Enforce the positive-width candidate-space design-domain input and result rules."""

    if bounds.dimension == 0 or np.any(bounds.lengths <= 0):
        raise ValueError("candidate-region bounds must have positive width")


def _validate_initial_box(bounds: Box, initial_box: Box) -> None:
    """Require an initial proposal envelope contained by the region domain."""
    if not isinstance(initial_box, Box) or initial_box.dimension != bounds.dimension:
        raise ValueError("initial_box and candidate-region dimensions differ")
    if np.any(initial_box.lower < bounds.lower) or np.any(initial_box.upper > bounds.upper):
        raise ValueError("initial_box must lie inside candidate-region bounds")


def _merge_labeled_evidence(
    region: CandidateRegion, samples: object, is_inside: object | None
) -> tuple[FloatArray, BoolArray]:
    """Merge evidence, restricting prior inside rows by the new labeled fit.

    New labels override old labels at duplicate coordinates. When new evidence
    includes both inside and outside rows, the geometry fitted to its inside
    rows restricts which previously inside rows may remain inside.
    """
    points = _points(samples, region.bounds.dimension)
    labels = (
        np.ones(points.shape[0], dtype=bool)
        if is_inside is None
        else _binary_labels(is_inside, points.shape[0])
    )
    if labels.shape != (points.shape[0],):
        raise ValueError("is_inside must have one entry per sample")
    if region.definition is not None:
        prior_labels = region.definition.is_inside.copy()
        if np.any(labels) and np.any(~labels):
            fresh = region.generated(points, labels)  # type: ignore[attr-defined]
            prior_labels &= fresh.classify(region.definition.samples).is_inside
        points = np.vstack((region.definition.samples, points))
        labels = np.r_[prior_labels, labels]
    if points.shape[0]:
        _, last = np.unique(points[::-1], axis=0, return_index=True)
        indices = points.shape[0] - 1 - last
        points, labels = points[indices], labels[indices]
    return points, labels


def _definition_boxes(definition: RegionDefinition, bounds: Box) -> tuple[Box, Box]:
    """Return clipped evidence boxes, or domain proposals without inside evidence."""

    if not np.any(definition.is_inside):
        return bounds, bounds
    strict, relaxed = bounding_boxes(definition.samples, definition.is_inside)
    return (
        Box(np.maximum(strict.lower, bounds.lower), np.minimum(strict.upper, bounds.upper)),
        Box(np.maximum(relaxed.lower, bounds.lower), np.minimum(relaxed.upper, bounds.upper)),
    )


def _shape_definition(
    samples: FloatArray,
    is_inside: BoolArray,
    anchors: Sequence[FloatArray] = (),
    *,
    include_anchors: bool = True,
) -> BoolArray:
    """Identify global, inside, and optional anchor boundary definition rows."""

    shape = np.zeros(samples.shape[0], dtype=bool)
    if samples.shape[0] == 0:
        return shape
    dimensions = np.arange(samples.shape[1])
    shape[np.argmin(samples, axis=0)] = True
    shape[np.argmax(samples, axis=0)] = True
    inside_indices = np.flatnonzero(is_inside)
    if inside_indices.size:
        inside = samples[inside_indices]
        shape[inside_indices[np.argmin(inside, axis=0)]] = True
        shape[inside_indices[np.argmax(inside, axis=0)]] = True
    if include_anchors:
        for anchor in anchors:
            matches = np.all(samples[:, dimensions] == anchor[dimensions], axis=1)
            shape[matches] = True
    return np.asarray(shape, dtype=bool)


def _bounding_box_shape_definition(
    samples: FloatArray,
    is_inside: BoolArray,
    box: Box,
) -> BoolArray:
    """Mark the closest inside and outside boundary evidence of a box."""

    shape = np.zeros(samples.shape[0], dtype=bool)
    dimensions = np.arange(box.dimension)
    for dimension in dimensions:
        other = dimensions[dimensions != dimension]
        if other.size:
            projected = Box(box.lower[other], box.upper[other])
            in_projection = projected.classify(samples[:, other])[0]
        else:
            in_projection = np.ones(samples.shape[0], dtype=bool)
        candidates = np.flatnonzero(in_projection)
        if candidates.size == 0:
            continue
        lower_distance = samples[candidates, dimension] - box.lower[dimension]
        upper_distance = box.upper[dimension] - samples[candidates, dimension]
        for distance in (lower_distance, upper_distance):
            order = np.argsort(np.abs(distance), kind="stable")
            outside = order[distance[order] < 0]
            inside = order[distance[order] >= 0]
            if outside.size:
                shape[candidates[outside[0]]] = True
            if inside.size:
                shape[candidates[inside[0]]] = True
    return shape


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
    cache hit;
    ``sample_count`` describes the estimate actually returned.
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
    """
    seed = _integer(seed, "seed")
    count = (
        _positive_integer(number_samples, "number_samples")
        if number_samples is not None
        else (
            region.measure_samples
            or region.measure_estimation_factor
            * max(1, region.definition.samples.shape[0] if region.definition else 1)
        )
    )
    if maximum_evaluations is not None and (
        isinstance(maximum_evaluations, bool)
        or not isinstance(maximum_evaluations, int)
        or maximum_evaluations < 0
    ):
        raise ValueError("maximum_evaluations must be a nonnegative integer or None")
    cache = region._estimate_cache
    key = (count, seed)
    if not refresh and key in cache:
        prior = cache[key]
        return MeasureEstimate(prior.value, count, 0, seed, True, prior.standard_error)
    if region.definition is None:
        return MeasureEstimate(None, 0, 0, seed, False, None)
    if maximum_evaluations is not None and count > maximum_evaluations:
        raise ValueError("measure estimate exceeds maximum_evaluations")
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


class SamplingMethod(Protocol):
    """Generate samples from a box with scoped keyword options. Each row is one point."""

    def __call__(
        self,
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: object,
    ) -> object:
        """Generate the requested number of points inside a box. Each row is one sample."""
        ...


@runtime_checkable
class RegionQuery(Protocol):
    """Read-only bounded membership input and result rules accepted by region and family programming
    interfaces.

    Built-in box, planar, corner, hull and analytical regions implement these
    input and result rules. Classification uses rows containing one sample each and authoritative
    inclusive
    membership labels. Sampling and trimming are independent capabilities.

    Objects qualify by providing the listed methods and properties. This is structural typing;
    Protocol declares the required interface.
    """

    @property
    def bounds(self) -> Box:
        """Return the read-only outer design domain."""
        ...

    def classify(self, samples: object) -> RegionClassification:
        """Return row-aligned membership and geometric scores at or below zero for inside points."""
        ...


@runtime_checkable
class GeometryComparable(Protocol):
    """Custom geometry hooks used by bounded component optimization.

    Hooks accept a scoped ``policy`` keyword, honor its maximum cell-work cap,
    and raise when a proof cannot be completed. Keys represent geometry rather
    than evidence; change is a finite nonnegative normalized distance; subset
    returns a Boolean result supported by a containment proof.
    """

    def geometry_key(self, *, policy: GeometryWorkPolicy) -> Sequence[float]:
        """Return a canonical normalized key, beginning with interleaved bounds."""
        ...

    def geometry_change(self, current: RegionQuery, *, policy: GeometryWorkPolicy) -> float:
        """Return normalized geometric change against the matching domain."""
        ...

    def is_geometry_subset_of(self, container: RegionQuery, *, policy: GeometryWorkPolicy) -> bool:
        """Prove that every retained point also belongs to the container."""
        ...


@runtime_checkable
class CandidateRegion(RegionQuery, Protocol):
    """Portable geometry required interface shared by component candidate regions.

    ``bounds`` is the read-only outer design domain, while ``sampling_box`` is
    a possibly tighter proposal box.  ``measure`` may be ``None`` when no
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

    def classify(self, samples: object) -> RegionClassification:
        """Classify sample rows against the candidate-region geometry.

        Parameters
        ----------
        samples : object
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
        """
        ...


@runtime_checkable
class TrimmableCandidateRegion(CandidateRegion, Protocol):
    """Candidate geometry that performs its own initialization and trimming.

    The component coordinator passes proposal data back to its region without interpreting that
    data. Proposal masks have one
    row per supplied sample and one column per geometry description. Each creation or update method
    returns a separate read-only region while retaining object configuration.
    Component factories must additionally produce a supported built-in shape or
    implement GeometryComparable; capability validation precedes evaluator work.
    """

    def initialize_from_box(self, initial_box: Box) -> Self:
        """Return a region initialized from a local box inside its design bounds."""
        ...

    def propose_trimming(
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[BoolArray, Sequence[object]]:
        """Return removal masks and data descriptions supplied by the region for one rejected sample
        row.
        """
        ...

    def apply_trimming(
        self, samples: object, is_inside: object, information: Sequence[object]
    ) -> Self:
        """Return an updated region using labels and selected data descriptions supplied by the
        region.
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
        if not np.all(np.isfinite(samples)):
            raise ValueError("definition samples must be finite")
        inside = _binary_labels(self.is_inside, samples.shape[0])
        if samples.ndim != 2 or inside.shape != (samples.shape[0],):
            raise ValueError("definition samples and labels have incompatible shapes")
        shape = (
            inside.copy()
            if self.is_shape is None
            else _binary_labels(self.is_shape, samples.shape[0], "is_shape")
        )
        if shape.shape != inside.shape:
            raise ValueError("is_shape must have one value per sample")
        object.__setattr__(self, "samples", samples.copy())
        object.__setattr__(self, "is_inside", inside.copy())
        object.__setattr__(self, "is_shape", shape.copy())
        ImmutableArrayRecord.__post_init__(self)
