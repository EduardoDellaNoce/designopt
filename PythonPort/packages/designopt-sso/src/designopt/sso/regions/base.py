"""Region protocols, shared records, and validation helpers.

Every candidate-region implementation in this package builds on the contracts
defined here: the :class:`CandidateRegion` and :class:`SamplingMethod`
protocols, the :class:`RegionDefinition` evidence record, the
:class:`RegionClassification` result, and the coercion helpers that validate
sample-major point arrays and design bounds.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.geometry import bounding_boxes

from ..models import BoolArray, Box, FloatArray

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
    """A proposal leaves insufficient evidence to represent its region geometry."""


def _points(value: object, dimension: int, name: str = "samples") -> FloatArray:
    """Coerce finite sample-major points with a required column count."""
    if np.iscomplexobj(np.asarray(value)):
        raise ValueError(f"{name} must contain real points")
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != dimension or np.any(~np.isfinite(points)):
        raise ValueError(f"{name} must be finite with shape (n_samples, {dimension})")
    return points


def _trim_inputs(
    samples: object, mask: object, order: object, dimension: int | None, mask_name: str
) -> tuple[FloatArray, BoolArray, np.ndarray]:
    """Validate observable sample, binary-label and zero-based-index contracts."""
    points = np.asarray(samples)
    raw_mask, raw_order = np.asarray(mask), np.asarray(order)
    if (
        np.iscomplexobj(points)
        or points.ndim != 2
        or (dimension is not None and points.shape[1] != dimension)
    ):
        raise ValueError("samples must be a finite real matrix with the layout dimension")
    points = np.asarray(points, dtype=float)
    if np.any(~np.isfinite(points)):
        raise ValueError("samples must be finite")
    if raw_mask.shape != (points.shape[0],) or not np.all(np.isin(raw_mask, [False, True])):
        raise ValueError(f"{mask_name} must contain one binary entry per sample")
    if raw_order.ndim not in (1, 2) or (raw_order.size and raw_order.dtype.kind not in "iu"):
        raise ValueError("order must contain zero-based integer sample indices")
    removal = np.asarray(raw_order, dtype=int)
    if np.any((removal < 0) | (removal >= points.shape[0])):
        raise ValueError("order must contain valid nonnegative sample indices")
    return points, np.asarray(raw_mask, dtype=bool), removal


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
    """Enforce the positive-width candidate-space design-domain contract."""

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
        else np.asarray(is_inside, dtype=bool)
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


@dataclass(frozen=True, slots=True)
class RegionClassification(ImmutableArrayRecord):
    """Inclusive region-membership mask and signed or ranked score.

    Both arrays have shape ``(n_samples,)``.  ``is_inside`` is authoritative;
    implemented region scores use nonpositive values for inside points.

    Attributes
    ----------
    is_inside : BoolArray
        Row-aligned inclusive region-membership mask.
    score : FloatArray
        Scalar or row-aligned ranking score.
    """

    is_inside: BoolArray
    score: FloatArray


@dataclass(frozen=True, slots=True)
class MeasureEstimate:
    """Bounded Monte Carlo measure and reproducible estimation provenance.

    ``standard_error`` is the binomial plug-in sampling error scaled by the
    proposal volume, not a certificate. ``evaluations`` is zero on a cache hit;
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
    """Estimate one immutable region without changing caller RNG state."""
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
    points = np.random.default_rng(seed).uniform(box.lower, box.upper, (count, box.dimension))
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
    """Generate sample-major points from a box with scoped keyword options."""

    def __call__(
        self,
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: object,
    ) -> object:
        """Generate the requested number of sample-major points inside a box."""
        ...


@runtime_checkable
class CandidateRegion(Protocol):
    """Portable geometry protocol shared by component candidate regions.

    ``bounds`` is the immutable outer design domain, while ``sampling_box`` is
    a possibly tighter proposal box.  ``measure`` may be ``None`` when no
    candidate geometry has yet been generated. ``definition`` exposes retained
    evidence semantically without requiring an ``active_design`` convenience
    property or a particular internal storage layout.
    """

    @property
    def bounds(self) -> Box:
        """Return the immutable outer design-space box.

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
            Sample-major values; the leading dimension indexes samples.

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
            New immutable region expanded within its design bounds.
        """
        ...


@runtime_checkable
class TrimmableCandidateRegion(CandidateRegion, Protocol):
    """Candidate geometry with object-owned initialization and trimming.

    Payloads are opaque to the component coordinator. Proposal masks have one
    row per supplied sample and one column per payload. Each lifecycle method
    returns a separate immutable region while retaining object configuration.
    """

    def initialize_from_box(self, initial_box: Box) -> Self:
        """Return a region initialized from a local box inside its design bounds."""
        ...

    def propose_trimming(
        self, samples: object, remove_index: int, is_keep: object
    ) -> tuple[BoolArray, Sequence[object]]:
        """Return removal masks and owned payloads for one rejected sample row."""
        ...

    def apply_trimming(
        self, samples: object, is_inside: object, information: Sequence[object]
    ) -> Self:
        """Return an updated region using labels and selected owned payloads."""
        ...


@dataclass(frozen=True, slots=True)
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
        """Validate, normalize, and defensively copy constructor fields."""
        if np.iscomplexobj(self.samples):
            raise ValueError("definition samples must be real")
        samples = np.asarray(self.samples, dtype=float)
        if not np.all(np.isfinite(samples)):
            raise ValueError("definition samples must be finite")
        if not np.all(np.isin(np.asarray(self.is_inside), [False, True])):
            raise ValueError("is_inside must contain Boolean or binary labels")
        if self.is_shape is not None and not np.all(
            np.isin(np.asarray(self.is_shape), [False, True])
        ):
            raise ValueError("is_shape must contain Boolean or binary labels")
        inside = np.asarray(self.is_inside, dtype=bool)
        if samples.ndim != 2 or inside.shape != (samples.shape[0],):
            raise ValueError("definition samples and labels have incompatible shapes")
        shape = inside.copy() if self.is_shape is None else np.asarray(self.is_shape, dtype=bool)
        if shape.shape != inside.shape:
            raise ValueError("is_shape must have one value per sample")
        object.__setattr__(self, "samples", samples.copy())
        object.__setattr__(self, "is_inside", inside.copy())
        object.__setattr__(self, "is_shape", shape.copy())
        ImmutableArrayRecord.__post_init__(self)
