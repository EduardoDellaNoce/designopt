"""Candidate-region geometry, lifecycle operations, and sampling algorithms.

Component SSO represents each component by an independent region embedded in
the full design domain.  This module provides bounding-box, convex-hull,
planar-cut, corner-removal, and combined region implementations plus uniform
and hit-and-run samplers.  Point arrays are sample major with shape
``(n_samples, dimension)``.  Region tests include their boundaries, use
zero-based indices, and return a signed/ranked score whose nonpositive values
are inside.  Geometry and distances inherit design-variable units unless a
region explicitly normalizes coordinates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Protocol, Self, runtime_checkable

import numpy as np
from designopt.core import deficit_to_label_score
from designopt.core.geometry import bounding_boxes
from designopt.core.regions import select_max_distance
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from .models import BoolArray, Box, FloatArray, IntArray


def _points(value: object, dimension: int, name: str = "samples") -> FloatArray:
    """Coerce finite sample-major points with a required column count."""
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != dimension or np.any(~np.isfinite(points)):
        raise ValueError(f"{name} must be finite with shape (n_samples, {dimension})")
    return points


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


def _definition_boxes(definition: RegionDefinition, bounds: Box) -> tuple[Box, Box]:
    """Return strict and relaxed definition boxes clipped to design bounds."""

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
class RegionClassification:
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
    candidate geometry has yet been generated.  ``active_design`` returns
    retained inside evidence with shape ``(n_active, dimension)``.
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
    def active_design(self) -> FloatArray:
        """Return retained design points classified inside the region.

        Returns
        -------
        FloatArray
            Inside evidence with shape ``(n_active, dimension)``.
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


@dataclass(frozen=True, slots=True)
class RegionDefinition:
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
        samples = np.asarray(self.samples, dtype=float)
        inside = np.asarray(self.is_inside, dtype=bool)
        if samples.ndim != 2 or inside.shape != (samples.shape[0],):
            raise ValueError("definition samples and labels have incompatible shapes")
        shape = inside.copy() if self.is_shape is None else np.asarray(self.is_shape, dtype=bool)
        if shape.shape != inside.shape:
            raise ValueError("is_shape must have one value per sample")
        object.__setattr__(self, "samples", samples.copy())
        object.__setattr__(self, "is_inside", inside.copy())
        object.__setattr__(self, "is_shape", shape.copy())


@dataclass(frozen=True, slots=True)
class BoundingBoxRegion:
    """Axis-aligned candidate region bounded by a containing design space.

    ``box=None`` denotes an uninitialized region and classifies every in-shape
    point as inside.  ``sampling_box_slack`` interpolates the strict candidate
    bounds toward relaxed evidence/design bounds: zero is tight and one is
    maximally relaxed.

    Attributes
    ----------
    bounds : Box
        Immutable outer design bounds.
    box : Box | None
        Current axis-aligned candidate bounds; ``None`` means uninitialized.
    definition : RegionDefinition | None
        Retained region evidence; ``None`` means not yet generated.
    sampling_box_slack : float
        Fraction used to relax the tight evidence box toward outer bounds.
    """

    bounds: Box
    box: Box | None = None
    definition: RegionDefinition | None = None
    sampling_box_slack: float = 0.0

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        _validate_design_bounds(self.bounds)
        if not 0 <= self.sampling_box_slack <= 1:
            raise ValueError("sampling_box_slack must lie in [0, 1]")
        if self.box is not None and self.box.dimension != self.bounds.dimension:
            raise ValueError("box and bounds dimensions differ")
        if self.box is not None and (
            np.any(self.box.lower < self.bounds.lower) or np.any(self.box.upper > self.bounds.upper)
        ):
            raise ValueError("box must lie inside candidate-region bounds")
        if (
            self.definition is not None
            and self.definition.samples.shape[1] != self.bounds.dimension
        ):
            raise ValueError("definition and bounds dimensions differ")

    @property
    def sampling_box(self) -> Box:
        """Return the proposal box interpolated by sampling-box slack.

        Returns
        -------
        Box
            Axis-aligned proposal limits in design-variable order.
        """
        if self.box is None:
            return self.bounds
        if self.definition is None:
            slack = self.sampling_box_slack
            return Box(
                self.box.lower * (1 - slack) + self.bounds.lower * slack,
                self.box.upper * (1 - slack) + self.bounds.upper * slack,
            )
        strict, relaxed = _definition_boxes(self.definition, self.bounds)
        slack = self.sampling_box_slack
        return Box(
            strict.lower * (1 - slack) + relaxed.lower * slack,
            strict.upper * (1 - slack) + relaxed.upper * slack,
        )

    @property
    def measure(self) -> float | None:
        """Return candidate hypervolume, or ``None`` before generation.

        Returns
        -------
        float | None
            Geometric measure, or ``None`` when no measure is available.
        """
        return None if self.box is None else float(np.prod(self.box.lengths))

    @property
    def active_design(self) -> FloatArray:
        """Return retained inside definition points.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    @classmethod
    def fit(
        cls,
        bounds: Box,
        samples: object,
        is_inside: object,
        *,
        sampling_box_slack: float = 0.0,
    ) -> BoundingBoxRegion:
        """Fit the tight bounding box of labeled inside samples.

        Parameters are sample-major and ``is_inside`` must align by row.  At
        least one inside sample is required.

        Parameters
        ----------
        bounds : Box
            Lower and upper design bounds.
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object
            Boolean membership label for each sample row.
        sampling_box_slack : float
            Fraction used to relax the tight evidence box toward outer bounds.

        Returns
        -------
        BoundingBoxRegion
            Region fitted to the supplied sample classifications.
        """
        points = _points(samples, bounds.dimension)
        labels = np.asarray(is_inside, dtype=bool)
        if labels.shape != (points.shape[0],):
            raise ValueError("is_inside must have one entry per sample")
        selected = points[labels]
        if selected.size == 0:
            raise ValueError("at least one definition sample must be inside")
        box = Box(
            np.maximum(np.min(selected, axis=0), bounds.lower),
            np.minimum(np.max(selected, axis=0), bounds.upper),
        )
        shape = _bounding_box_shape_definition(points, labels, box)
        return cls(
            bounds,
            box,
            RegionDefinition(points, labels, shape),
            sampling_box_slack,
        )

    def generated(
        self,
        samples: object,
        is_inside: object | None = None,
    ) -> BoundingBoxRegion:
        """Replace the definition from labeled samples, preserving options.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Boolean membership label per sample row; ``None`` labels every
            supplied sample as inside.

        Returns
        -------
        BoundingBoxRegion
            New region generated from the supplied samples and trimming cuts.
        """

        points = _points(samples, self.bounds.dimension)
        labels = (
            np.ones(points.shape[0], dtype=bool)
            if is_inside is None
            else np.asarray(is_inside, dtype=bool)
        )
        return type(self).fit(
            self.bounds,
            points,
            labels,
            sampling_box_slack=self.sampling_box_slack,
        )

    def generate_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
    ) -> BoundingBoxRegion:
        """Compatibility spelling for :meth:`generated`.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Boolean membership label per sample row; ``None`` labels every
            supplied sample as inside.

        Returns
        -------
        BoundingBoxRegion
            Candidate-space record containing the generated region and diagnostics.
        """

        return self.generated(samples, is_inside)

    def update_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
        trimming_information: object | None = None,
    ) -> BoundingBoxRegion:
        """Replace the definition, following the base-region lifecycle.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Boolean membership label per sample row; ``None`` labels every
            supplied sample as inside.
        trimming_information : object | None
            Structured trimming information consumed by ``update_candidate_space``.

        Returns
        -------
        BoundingBoxRegion
            Newly generated immutable region fitted to the supplied samples.
        """

        del trimming_information
        return self.generated(samples, is_inside)

    def classify(self, samples: object) -> RegionClassification:
        """Classify points against the fitted box, inclusively.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.

        Returns
        -------
        RegionClassification
            Box-membership mask and signed boundary score for each sample row.
        """
        points = _points(samples, self.bounds.dimension)
        if self.box is None:
            return RegionClassification(
                np.ones(points.shape[0], dtype=bool),
                np.zeros(points.shape[0], dtype=float),
            )
        inside, score = self.box.classify(points)
        return RegionClassification(inside, score)

    def expanded(self, growth_rate: float) -> BoundingBoxRegion:
        """Grow the fitted box by a fraction of full design-domain widths.

        Parameters
        ----------
        growth_rate : float
            Nonnegative expansion amount interpreted by the concrete region type.

        Returns
        -------
        BoundingBoxRegion
            New immutable region expanded within its design bounds.
        """
        from .box import grow_box

        if self.box is None:
            if not np.isfinite(growth_rate) or growth_rate < 0:
                raise ValueError("growth_rate must be nonnegative and finite")
            return self
        return replace(self, box=grow_box(self.box, self.bounds, growth_rate))


@dataclass(frozen=True, slots=True)
class ConvexHullRegion:
    """Convex candidate region represented by vertices and facet equations.

    Facet rows follow SciPy's ``normal @ point + offset <= 0`` convention.
    ``vertices/equations/volume=None`` together denote an uninitialized region.
    When ``normalize_variables`` is true, fitting occurs in unit-domain
    coordinates but stored equations are transformed back to physical space.

    Attributes
    ----------
    bounds : Box
        Immutable outer design bounds.
    vertices : FloatArray | None
        Row-aligned collection of vertices.
    equations : FloatArray | None
        Hull half-space equations with shape ``(n_facets, dimension + 1)``.
    volume : float | None
        Convex-hull volume, or ``None`` when no full-dimensional hull exists.
    definition : RegionDefinition | None
        Retained region evidence; ``None`` means not yet generated.
    sampling_box_slack : float
        Fraction used to relax the tight evidence box toward outer bounds.
    normalize_variables : bool
        If true, fit the hull in unit-domain coordinates before transforming
        its facet equations back to physical design coordinates.
    normalize_growth_direction : bool
        If true, scale vertex-to-center directions by the design-domain widths
        before normalizing hull-growth directions.
    """

    bounds: Box
    vertices: FloatArray | None = None
    equations: FloatArray | None = None
    volume: float | None = None
    definition: RegionDefinition | None = None
    sampling_box_slack: float = 0.0
    normalize_variables: bool = False
    normalize_growth_direction: bool = False

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        _validate_design_bounds(self.bounds)
        if not 0 <= self.sampling_box_slack <= 1:
            raise ValueError("sampling_box_slack must lie in [0, 1]")
        normalize_variables = _strict_logical(self.normalize_variables, "normalize_variables")
        normalize_growth = _strict_logical(
            self.normalize_growth_direction,
            "normalize_growth_direction",
        )
        object.__setattr__(self, "normalize_variables", normalize_variables)
        object.__setattr__(self, "normalize_growth_direction", normalize_growth)
        if (
            self.definition is not None
            and self.definition.samples.shape[1] != self.bounds.dimension
        ):
            raise ValueError("definition and bounds dimensions differ")
        if self.vertices is None or self.equations is None or self.volume is None:
            if not (self.vertices is None and self.equations is None and self.volume is None):
                raise ValueError("vertices, equations, and volume must be supplied together")
            return
        vertices = _points(self.vertices, self.bounds.dimension, "vertices")
        equations = np.asarray(self.equations, dtype=float)
        if equations.ndim != 2 or equations.shape[1] != self.bounds.dimension + 1:
            raise ValueError("equations must have dimension + 1 columns")
        if not np.isfinite(equations).all() or not np.isfinite(self.volume) or self.volume < 0:
            raise ValueError("equations and volume must be finite and volume nonnegative")
        if np.any(vertices < self.bounds.lower) or np.any(vertices > self.bounds.upper):
            raise ValueError("vertices must lie inside candidate-region bounds")
        object.__setattr__(self, "vertices", vertices.copy())
        object.__setattr__(self, "equations", equations.copy())

    @classmethod
    def fit(
        cls,
        bounds: Box,
        samples: object,
        is_inside: object,
        *,
        sampling_box_slack: float = 0.0,
        normalize_variables: bool = False,
        normalize_growth_direction: bool = False,
    ) -> ConvexHullRegion:
        """Fit a full-dimensional convex hull to labeled inside samples.

        Parameters
        ----------
        bounds : Box
            Lower and upper design bounds.
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object
            Boolean membership mask with exactly one entry per sample row.
        sampling_box_slack : float
            Fraction used to relax the tight evidence box toward outer bounds.
        normalize_variables : bool
            If true, fit the hull in unit-domain coordinates before transforming
            its facet equations back to physical design coordinates.
        normalize_growth_direction : bool
            If true, scale vertex-to-center directions by the design-domain
            widths before normalizing hull-growth directions.

        Returns
        -------
        ConvexHullRegion
            Fitted hull and retained labeled evidence.
        """
        points = _points(samples, bounds.dimension)
        labels = np.asarray(is_inside, dtype=bool)
        if labels.shape != (points.shape[0],):
            raise ValueError("is_inside must have one entry per sample")
        if np.any(points < bounds.lower) or np.any(points > bounds.upper):
            raise ValueError("definition samples must lie inside candidate-region bounds")
        selected = points[labels]
        if selected.shape[0] <= bounds.dimension:
            raise ValueError("a full-dimensional convex hull needs at least dimension + 1 points")
        scale = np.where(bounds.lengths > np.finfo(float).eps, bounds.lengths, 1.0)
        hull_points = (selected - bounds.lower) / scale if normalize_variables else selected
        hull = ConvexHull(hull_points)
        equations = np.asarray(hull.equations, dtype=float).copy()
        if normalize_variables:
            normal = equations[:, :-1] / scale
            equations = np.column_stack((normal, equations[:, -1] - normal @ bounds.lower))
        physical_hull = ConvexHull(selected)
        selected_indices = np.flatnonzero(labels)
        shape = np.zeros(points.shape[0], dtype=bool)
        shape[selected_indices[np.unique(physical_hull.simplices)]] = True
        return cls(
            bounds,
            selected[hull.vertices].copy(),
            equations,
            float(physical_hull.volume),
            RegionDefinition(points, labels, shape),
            sampling_box_slack,
            normalize_variables,
            normalize_growth_direction,
        )

    @property
    def sampling_box(self) -> Box:
        """Return a slack-relaxed box around the active hull evidence.

        Returns
        -------
        Box
            Axis-aligned proposal limits around the retained hull evidence.
        """
        if self.vertices is None:
            return self.bounds
        if self.definition is not None:
            active, relaxed = _definition_boxes(self.definition, self.bounds)
        else:
            active = Box(np.min(self.vertices, axis=0), np.max(self.vertices, axis=0))
            relaxed = self.bounds
        slack = self.sampling_box_slack
        return Box(
            active.lower * (1 - slack) + relaxed.lower * slack,
            active.upper * (1 - slack) + relaxed.upper * slack,
        )

    @property
    def measure(self) -> float | None:
        """Return hull volume, or ``None`` for an uninitialized region.

        Returns
        -------
        float | None
            Geometric measure, or ``None`` when no measure is available.
        """
        return self.volume

    @property
    def active_design(self) -> FloatArray:
        """Return retained inside definition points.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    def generated(
        self,
        samples: object,
        is_inside: object | None = None,
    ) -> ConvexHullRegion:
        """Replace the convex-hull definition while preserving options.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Boolean membership label per sample row; ``None`` labels every
            supplied sample as inside.

        Returns
        -------
        ConvexHullRegion
            New region generated from the supplied samples and trimming cuts.
        """

        points = _points(samples, self.bounds.dimension)
        labels = (
            np.ones(points.shape[0], dtype=bool)
            if is_inside is None
            else np.asarray(is_inside, dtype=bool)
        )
        return type(self).fit(
            self.bounds,
            points,
            labels,
            sampling_box_slack=self.sampling_box_slack,
            normalize_variables=self.normalize_variables,
            normalize_growth_direction=self.normalize_growth_direction,
        )

    def generate_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
    ) -> ConvexHullRegion:
        """Compatibility spelling for :meth:`generated`.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Boolean membership label per sample row; ``None`` labels every
            supplied sample as inside.

        Returns
        -------
        ConvexHullRegion
            Candidate-space record containing the generated region and diagnostics.
        """

        return self.generated(samples, is_inside)

    def update_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
        trimming_information: object | None = None,
    ) -> ConvexHullRegion:
        """Replace the definition, following the base-region lifecycle.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Boolean membership label per sample row; ``None`` labels every
            supplied sample as inside.
        trimming_information : object | None
            Structured trimming information consumed by ``update_candidate_space``.

        Returns
        -------
        ConvexHullRegion
            Newly generated immutable hull fitted to the supplied samples.
        """

        del trimming_information
        return self.generated(samples, is_inside)

    def classify(self, samples: object) -> RegionClassification:
        """Classify points by the maximum signed facet violation.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.

        Returns
        -------
        RegionClassification
            Hull-membership mask and maximum half-space residual per row.
        """
        points = _points(samples, self.bounds.dimension)
        if self.equations is None:
            return RegionClassification(
                np.ones(points.shape[0], dtype=bool),
                np.zeros(points.shape[0], dtype=float),
            )
        distances = points @ self.equations[:, :-1].T + self.equations[:, -1]
        score = np.max(distances, axis=1)
        return RegionClassification(score <= 10 * np.finfo(float).eps, score)

    def expanded(self, growth_rate: float) -> ConvexHullRegion:
        """Move hull vertices outward, clip to bounds, and refit the hull.

        Parameters
        ----------
        growth_rate : float
            Nonnegative expansion amount interpreted by the concrete region type.

        Returns
        -------
        ConvexHullRegion
            New immutable region expanded within its design bounds.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if self.vertices is None:
            return self
        center = np.mean(self.vertices, axis=0)
        direction = self.vertices - center
        if self.normalize_growth_direction:
            direction = direction / np.where(
                self.bounds.lengths > np.finfo(float).eps,
                self.bounds.lengths,
                1.0,
            )
        norms = np.linalg.norm(direction, axis=1)
        unit = np.divide(
            direction,
            norms[:, None],
            out=np.zeros_like(direction),
            where=norms[:, None] > np.finfo(float).eps,
        )
        growth = self.bounds.lengths * unit
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = np.where(
                growth > 0,
                (self.bounds.upper - self.vertices) / growth,
                np.where(
                    growth < 0,
                    (self.bounds.lower - self.vertices) / growth,
                    np.inf,
                ),
            )
        steps = np.minimum(growth_rate, np.min(distance, axis=1))
        expanded = np.clip(
            self.vertices + steps[:, None] * growth,
            self.bounds.lower,
            self.bounds.upper,
        )
        expanded = np.unique(np.vstack((self.vertices, expanded)), axis=0)
        return ConvexHullRegion.fit(
            self.bounds,
            expanded,
            np.ones(expanded.shape[0], dtype=bool),
            sampling_box_slack=self.sampling_box_slack,
            normalize_variables=self.normalize_variables,
            normalize_growth_direction=self.normalize_growth_direction,
        )


@dataclass(frozen=True, slots=True)
class PlanarCut:
    """One normalized inward-facing half-space cut.

    A point is inside when ``point @ direction >= threshold``, where
    ``direction = inward_normal / normalization``.  All vectors have shape
    ``(dimension,)``; near-zero normalization entries are replaced by one.

    Attributes
    ----------
    anchor : FloatArray
        Point on the cutting plane with shape ``(dimension,)``.
    inward_normal : FloatArray
        Plane normal directed toward the retained half-space.
    normalization : FloatArray
        Per-dimension scale factors used when evaluating signed distances.
    """

    anchor: FloatArray
    inward_normal: FloatArray
    normalization: FloatArray

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        anchor = np.asarray(self.anchor, dtype=float)
        normal = np.asarray(self.inward_normal, dtype=float)
        normalization = np.asarray(self.normalization, dtype=float)
        if anchor.ndim != 1 or normal.shape != anchor.shape or normalization.shape != anchor.shape:
            raise ValueError("planar cut arrays must be equal one-dimensional vectors")
        safe = np.where(np.abs(normalization) > np.finfo(float).eps, normalization, 1.0)
        object.__setattr__(self, "anchor", anchor.copy())
        object.__setattr__(self, "inward_normal", normal.copy())
        object.__setattr__(self, "normalization", safe)

    @property
    def direction(self) -> FloatArray:
        """Return the scaled inward direction used by the half-space test.

        Returns
        -------
        FloatArray
            Normalized cut direction pointing away from the removed corner.
        """

        return self.inward_normal / self.normalization

    @property
    def threshold(self) -> float:
        """Return the threshold in ``point @ direction >= threshold`` form.

        Returns
        -------
        float
            Signed threshold used by the corner-cut half-space test.
        """

        return float(self.anchor @ self.direction)


def prune_planar_cuts(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    *,
    parallel_tolerance: float = 1e-10,
    redundancy_tolerance: float = 1e-10,
    detailed: bool = True,
    digit_rounding: int | None = None,
) -> tuple[PlanarCut, ...]:
    """Remove duplicate, dominated, and geometrically redundant half-spaces.

    Parallel half-spaces are reduced analytically. When ``detailed`` is true,
    a bounded linear program checks whether each remaining half-space can be
    violated while satisfying every other one.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Candidate half-spaces in a common dimension.
    bounds : Box
        Bounded domain used by the redundancy linear programs.
    parallel_tolerance, redundancy_tolerance : float
        Nonnegative numerical tolerances.
    detailed : bool, default=True
        Enable bounded geometric redundancy checks after parallel pruning.
    digit_rounding : int, optional
        Decimal rounding applied for compatibility before comparison.

    Returns
    -------
    tuple of PlanarCut
        Nonzero, nondominated cuts in stable input-derived order.
    """

    if parallel_tolerance < 0 or redundancy_tolerance < 0:
        raise ValueError("redundancy tolerances must be nonnegative")
    selected: list[PlanarCut] = []
    normalized: list[tuple[FloatArray, float]] = []
    for cut in cuts:
        direction = cut.direction
        norm = float(np.linalg.norm(direction))
        if norm <= np.finfo(float).eps:
            continue
        unit = direction / norm
        threshold = cut.threshold / norm
        parallel_index = next(
            (
                index
                for index, (other_unit, _) in enumerate(normalized)
                if (
                    np.array_equal(
                        np.round(unit, digit_rounding),
                        np.round(other_unit, digit_rounding),
                    )
                    if digit_rounding is not None
                    else np.linalg.norm(unit - other_unit) <= parallel_tolerance
                )
            ),
            None,
        )
        if parallel_index is None:
            selected.append(cut)
            normalized.append((unit, threshold))
        elif threshold > normalized[parallel_index][1] + redundancy_tolerance:
            selected[parallel_index] = cut
            normalized[parallel_index] = (unit, threshold)
    if not detailed or len(selected) <= 1:
        return tuple(selected)

    keep = np.ones(len(selected), dtype=bool)
    for index, (unit, threshold) in enumerate(normalized):
        other_indices = [other for other in range(len(selected)) if other != index]
        if not other_indices:
            continue
        a_ub = -np.stack([normalized[other][0] for other in other_indices])
        b_ub = -np.asarray([normalized[other][1] for other in other_indices])
        result = linprog(
            unit,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=list(zip(bounds.lower, bounds.upper, strict=True)),
            method="highs",
        )
        if result.success and float(result.fun) >= threshold - redundancy_tolerance:
            keep[index] = False
    return tuple(cut for cut, retained in zip(selected, keep, strict=True) if retained)


def _classify_planar_geometry(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    points: FloatArray,
) -> BoolArray:
    """Classify points against cuts and design bounds without definition state."""

    inside = bounds.classify(points)[0]
    if cuts:
        deficits = np.column_stack([cut.threshold - points @ cut.direction for cut in cuts])
        inside &= np.all(deficits <= 10 * np.finfo(float).eps, axis=1)
    return inside


def _detailed_planar_prune(
    cuts: Sequence[PlanarCut],
    bounds: Box,
    evidence: FloatArray,
    *,
    use_only_anchors: bool,
    batch_size: int,
) -> tuple[PlanarCut, ...]:
    """Run the batched point-to-plane redundancy projection check."""

    selected = tuple(cuts)
    if len(selected) <= 1:
        return selected
    points_to_move = np.vstack([cut.anchor for cut in selected]) if use_only_anchors else evidence
    if points_to_move.size == 0:
        return selected
    redundant = np.zeros(len(selected), dtype=bool)
    for start in range(0, len(selected), batch_size):
        for index in range(start, min(start + batch_size, len(selected))):
            cut = selected[index]
            delta = (cut.anchor - points_to_move) / cut.normalization
            projection = np.sum(delta * cut.inward_normal, axis=1)
            candidates = (
                points_to_move + (cut.normalization * cut.inward_normal) * projection[:, None]
            )
            if not np.any(_classify_planar_geometry(selected, bounds, candidates)):
                redundant[index] = True
    return tuple(cut for cut, remove in zip(selected, redundant, strict=True) if not remove)


@dataclass(frozen=True, slots=True)
class PlanarRegion:
    """Candidate region formed by a design box and planar half-space cuts.

    The region is the intersection of ``bounds``, retained-definition bounds,
    and every :class:`PlanarCut`.  ``definition=None`` denotes an uninitialized
    region.  ``measure`` is a deterministic Monte Carlo estimate (local seed
    zero), not an analytic polytope volume.  Redundancy options control cheap
    parallel pruning and periodic detailed projection checks during immutable
    update/growth operations.

    Attributes
    ----------
    bounds : Box
        Immutable outer design bounds.
    cuts : tuple[PlanarCut, ...]
        Selected or accumulated planar/corner cuts in component order.
    definition : RegionDefinition | None
        Retained region evidence; ``None`` means not yet generated.
    tolerance : float | None
        Nonnegative numerical tolerance; ``None`` selects a scale-aware default.
    measure_samples : int | None
        Monte Carlo sample count for measure estimation; ``None`` disables estimation.
    sampling_bounds : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    normalize_growth_direction : bool
        If true, scale position-based growth directions by the design-domain
        widths before Euclidean normalization.
    check_redundant_trimming_growth : bool
        If true, prune parallel and geometrically redundant cuts after moving
        them during :meth:`expanded`.
    check_redundant_trimming_update : bool
        If true, honor ``prune_redundant`` during :meth:`updated`; if false,
        append cuts without update-time redundancy pruning.
    check_duplicate_points_growth : bool
        If true, remove duplicate evidence rows after generating grown points
        and cut anchors.
    check_duplicate_points_update : bool
        If true, remove duplicate evidence rows after merging an update with
        prior samples and cut anchors.
    check_redundancy_cadence : int
        Number of update-time pruning events between detailed redundancy
        checks; the counter resets after each detailed-check opportunity.
    perform_detailed_redundancy_check : bool
        If true, run geometric point-to-plane redundancy pruning after the
        cheap cut checks when growth or cadence permits it.
    use_only_other_anchors_in_redundancy_check : bool
        If true, use cut anchors rather than all retained evidence as movable
        points in the detailed redundancy check.
    measure_estimation_factor : int
        Multiplier used to derive the measure-estimation sample count.
    redundancy_digit_rounding_tolerance : int
        Numerical tolerance used for redundancy digit rounding comparisons.
    growth_direction_type : str
        Strategy identifier selecting the growth direction type behavior.
    compute_variant_score : bool
        Finite scalar or row-aligned score used for ranking candidates.
    redundancy_batch_size : int
        Nonnegative count controlling redundancy batch size.
    redundancy_check_count : int
        Nonnegative count controlling redundancy check count.
    """

    bounds: Box
    cuts: tuple[PlanarCut, ...] = ()
    definition: RegionDefinition | None = None
    tolerance: float | None = None
    measure_samples: int | None = None
    sampling_bounds: Box | None = None
    normalize_growth_direction: bool = True
    check_redundant_trimming_growth: bool = False
    check_redundant_trimming_update: bool = True
    check_duplicate_points_growth: bool = False
    check_duplicate_points_update: bool = True
    check_redundancy_cadence: int = 1
    perform_detailed_redundancy_check: bool = True
    use_only_other_anchors_in_redundancy_check: bool = False
    measure_estimation_factor: int = 10
    redundancy_digit_rounding_tolerance: int = 10
    growth_direction_type: str = "plane-direction"
    compute_variant_score: bool = False
    redundancy_batch_size: int = 64
    redundancy_check_count: int = 0

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        _validate_design_bounds(self.bounds)
        if self.tolerance is not None and (not np.isfinite(self.tolerance) or self.tolerance < 0):
            raise ValueError("tolerance must be finite and nonnegative or None")
        if self.measure_samples is not None:
            object.__setattr__(
                self,
                "measure_samples",
                _positive_integer(self.measure_samples, "measure_samples"),
            )
        for name in (
            "check_redundancy_cadence",
            "measure_estimation_factor",
            "redundancy_batch_size",
        ):
            object.__setattr__(self, name, _positive_integer(getattr(self, name), name))
        object.__setattr__(
            self,
            "redundancy_digit_rounding_tolerance",
            _integer(
                self.redundancy_digit_rounding_tolerance,
                "redundancy_digit_rounding_tolerance",
            ),
        )
        if self.redundancy_check_count < 0:
            raise ValueError("redundancy_check_count must be nonnegative")
        for name in (
            "normalize_growth_direction",
            "check_redundant_trimming_growth",
            "check_redundant_trimming_update",
            "check_duplicate_points_growth",
            "check_duplicate_points_update",
            "perform_detailed_redundancy_check",
            "use_only_other_anchors_in_redundancy_check",
            "compute_variant_score",
        ):
            object.__setattr__(self, name, _binary_logical(getattr(self, name), name))
        normalized_growth = self.growth_direction_type.casefold().replace("_", "-")
        if normalized_growth not in {"plane-direction", "away-from-center"}:
            raise ValueError("growth_direction_type must be plane-direction or away-from-center")
        object.__setattr__(self, "growth_direction_type", normalized_growth)
        if self.sampling_bounds is not None:
            if self.sampling_bounds.dimension != self.bounds.dimension:
                raise ValueError("sampling bounds and design bounds dimensions differ")
            if np.any(self.sampling_bounds.lower < self.bounds.lower) or np.any(
                self.sampling_bounds.upper > self.bounds.upper
            ):
                raise ValueError("sampling bounds must lie inside design bounds")
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("planar cut dimensions differ from the region")
        if (
            self.definition is not None
            and self.definition.samples.shape[1] != self.bounds.dimension
        ):
            raise ValueError("definition and bounds dimensions differ")

    @property
    def sampling_box(self) -> Box:
        """Return explicit sampling bounds or the tight definition box.

        Returns
        -------
        Box
            Explicit proposal limits, or bounds inferred from retained evidence.
        """
        if self.sampling_bounds is not None:
            return self.sampling_bounds
        if self.definition is None:
            return self.bounds
        return _definition_boxes(self.definition, self.bounds)[0]

    @property
    def active_design(self) -> FloatArray:
        """Return retained definition points currently classified inside.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        if self.definition is None:
            return np.empty((0, self.bounds.dimension), dtype=float)
        return self.definition.samples[self.definition.is_inside]

    @property
    def measure(self) -> float | None:
        """Estimate region volume, or return ``None`` before generation.

        Returns
        -------
        float | None
            Geometric measure, or ``None`` when no measure is available.
        """
        if self.definition is None:
            return None
        # A deterministic local generator makes querying measure side-effect free.
        rng = np.random.default_rng(0)
        definition_count = self.definition.samples.shape[0]
        number_samples = (
            self.measure_estimation_factor * definition_count
            if self.measure_samples is None
            else self.measure_samples
        )
        sampling_box = self.sampling_box
        points = rng.uniform(
            sampling_box.lower,
            sampling_box.upper,
            (number_samples, self.bounds.dimension),
        )
        return float(sampling_box.measure * np.mean(self.classify(points).is_inside))

    def classify(
        self,
        samples: object,
        include_bounding_box: bool = True,
        *,
        distance_to_plane_tolerance: float | None = None,
    ) -> RegionClassification:
        """Classify sample-major points against cuts and optional tight bounds.

        ``distance_to_plane_tolerance`` is a nonnegative additive tolerance in
        projected plane coordinates.  If omitted, the configured tolerance or
        a scale-aware floating-point tolerance is used.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        include_bounding_box : bool
            If true, also restrict membership to the tight box around retained
            definition evidence; if false, apply only outer bounds and cuts.
        distance_to_plane_tolerance : float | None
            Numerical tolerance used for distance to plane comparisons.

        Returns
        -------
        RegionClassification
            Planar-cut membership mask and worst cut residual per sample row.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        if self.definition is None and not self.cuts:
            return RegionClassification(
                np.ones(points.shape[0], dtype=bool),
                np.zeros(points.shape[0], dtype=float),
            )
        if distance_to_plane_tolerance is not None:
            tolerance = float(distance_to_plane_tolerance)
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("distance_to_plane_tolerance must be finite and nonnegative")
        elif self.tolerance is not None:
            tolerance = self.tolerance
        else:
            plane_terms = (
                np.vstack([cut.direction for cut in self.cuts])
                if self.cuts
                else np.empty((0, self.bounds.dimension))
            )
            anchor_projection = np.asarray([cut.threshold for cut in self.cuts])
            design_projection = (
                points @ plane_terms.T if self.cuts else np.empty((points.shape[0], 0))
            )
            scale_values = np.concatenate(
                (np.abs(anchor_projection), np.abs(design_projection).reshape(-1))
            )
            projection_scale = float(np.max(scale_values)) if scale_values.size else 0.0
            tolerance = 10 * float(np.spacing(projection_scale)) if projection_scale else 0.0
        definition_box = (
            self.bounds
            if self.definition is None
            else _definition_boxes(self.definition, self.bounds)[0]
        )
        if not self.cuts:
            inside, score = definition_box.classify(points)
            return RegionClassification(inside, score)
        distances = np.column_stack(
            [
                (cut.anchor @ (cut.inward_normal / cut.normalization))
                - points @ (cut.inward_normal / cut.normalization)
                - tolerance
                for cut in self.cuts
            ]
        )
        if self.compute_variant_score:
            inside, score = deficit_to_label_score(distances)
        else:
            score = np.max(distances, axis=1)
            inside = score <= 0
        bounding_box = definition_box if include_bounding_box else self.bounds
        bounds_inside, bounds_score = bounding_box.classify(points)
        inside &= bounds_inside
        score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

    def generated(
        self,
        samples: object,
        trimming_information: Sequence[PlanarCut] | None = None,
    ) -> PlanarRegion:
        """Append cuts/evidence and return a pruned immutable region.

        New evidence is combined with prior definition samples and cut anchors.
        ``redundancy_check_count`` tracks cadence for detailed checks.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        trimming_information : Sequence[PlanarCut] | None
            Structured trimming information consumed by ``generated``.

        Returns
        -------
        PlanarRegion
            New region generated from the supplied samples and trimming cuts.
        """
        points = _points(samples, self.bounds.dimension)
        cuts = () if trimming_information is None else tuple(trimming_information)
        provisional = replace(
            self,
            cuts=cuts,
            definition=RegionDefinition(points, np.ones(points.shape[0], dtype=bool)),
            sampling_bounds=None,
            redundancy_check_count=0,
        )
        labels = provisional.classify(points, include_bounding_box=False).is_inside
        shape = _shape_definition(points, labels, [cut.anchor for cut in cuts])
        return replace(provisional, definition=RegionDefinition(points, labels, shape))

    def generate_candidate_space(
        self,
        samples: object,
        trimming_information: Sequence[PlanarCut] | None = None,
    ) -> PlanarRegion:
        """Compatibility spelling for :meth:`generated`.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        trimming_information : Sequence[PlanarCut] | None
            Structured trimming information consumed by ``generate_candidate_space``.

        Returns
        -------
        PlanarRegion
            Candidate-space record containing the generated region and diagnostics.
        """

        return self.generated(samples, trimming_information)

    def update_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
        trimming_information: Sequence[PlanarCut] | None = None,
    ) -> PlanarRegion:
        """Update samples and cuts while preserving the immutable lifecycle.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Compatibility argument ignored by planar updates; all supplied
            sample rows become inside evidence.
        trimming_information : Sequence[PlanarCut] | None
            Structured trimming information consumed by ``update_candidate_space``.

        Returns
        -------
        PlanarRegion
            New immutable region containing the supplied cuts and sample evidence.
        """

        del is_inside
        points = _points(samples, self.bounds.dimension)
        supplied = () if trimming_information is None else tuple(trimming_information)
        definition = RegionDefinition(points, np.ones(points.shape[0], dtype=bool))
        return self.updated(supplied, definition)

    def updated(
        self,
        cuts: Sequence[PlanarCut],
        definition: RegionDefinition | None = None,
        *,
        prune_redundant: bool = True,
        parallel_tolerance: float = 1e-10,
        redundancy_tolerance: float = 1e-10,
        detailed_redundancy: bool = True,
    ) -> PlanarRegion:
        """Return a planar region with new cuts and refreshed evidence.

        Parameters
        ----------
        cuts : Sequence[PlanarCut]
            Selected or accumulated planar/corner cuts in component order.
        definition : RegionDefinition | None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool
            Whether to discard cuts made redundant by the combined geometry.
        parallel_tolerance : float
            Absolute tolerance used to identify parallel planar cuts.
        redundancy_tolerance : float
            Numerical feasibility tolerance used by redundancy checks.
        detailed_redundancy : bool
            Whether cadence-triggered pruning may run the detailed check.

        Returns
        -------
        PlanarRegion
            Immutable region containing the retained cuts and merged evidence.
        """
        combined = self.cuts + tuple(cuts)
        new_points = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if definition is None
            else definition.samples
        )
        if self.definition is None or not self.cuts:
            return self.generated(new_points, cuts)
        evidence = np.vstack(
            (
                self.definition.samples,
                new_points,
                *(cut.anchor[None, :] for cut in combined),
            )
        )
        if self.check_duplicate_points_update:
            evidence = np.unique(evidence, axis=0)
        check_count = self.redundancy_check_count
        should_prune = prune_redundant and self.check_redundant_trimming_update
        if should_prune:
            combined = prune_planar_cuts(
                combined,
                self.bounds,
                parallel_tolerance=parallel_tolerance,
                redundancy_tolerance=redundancy_tolerance,
                detailed=False,
                digit_rounding=self.redundancy_digit_rounding_tolerance,
            )
            check_count += 1
            run_detailed = check_count >= self.check_redundancy_cadence
            if run_detailed:
                check_count = 0
                if detailed_redundancy and self.perform_detailed_redundancy_check:
                    combined = _detailed_planar_prune(
                        combined,
                        self.bounds,
                        evidence,
                        use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                        batch_size=self.redundancy_batch_size,
                    )
        provisional = replace(
            self,
            cuts=combined,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=None,
            redundancy_check_count=check_count,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(evidence, labels, [cut.anchor for cut in combined])
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))

    def expanded(self, growth_rate: float) -> PlanarRegion:
        """Move cuts and evidence outward within the immutable design bounds.

        Parameters
        ----------
        growth_rate : float
            Nonnegative expansion amount interpreted by the concrete region type.

        Returns
        -------
        PlanarRegion
            New immutable region expanded within its design bounds.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if self.definition is None:
            return self
        active = self.active_design
        center = (
            np.mean(active, axis=0)
            if active.shape[0]
            else (self.bounds.lower + self.bounds.upper) / 2
        )
        scale = (
            np.where(self.bounds.lengths > np.finfo(float).eps, self.bounds.lengths, 1.0)
            if self.normalize_growth_direction
            else np.ones(self.bounds.dimension)
        )
        grown_all = tuple(
            PlanarCut(
                np.clip(
                    cut.anchor
                    + growth_rate
                    * self.bounds.lengths
                    * (
                        (
                            -cut.inward_normal
                            if self.growth_direction_type == "plane-direction"
                            else (cut.anchor - center) / scale
                        )
                        / max(
                            np.linalg.norm(
                                -cut.inward_normal
                                if self.growth_direction_type == "plane-direction"
                                else (cut.anchor - center) / scale
                            ),
                            np.finfo(float).eps,
                        )
                    ),
                    self.bounds.lower,
                    self.bounds.upper,
                ),
                cut.inward_normal,
                cut.normalization,
            )
            for cut in self.cuts
        )
        grown = tuple(
            cut
            for cut in grown_all
            if not np.all((cut.anchor <= self.bounds.lower) | (cut.anchor >= self.bounds.upper))
        )
        if self.check_redundant_trimming_growth:
            grown = prune_planar_cuts(
                grown,
                self.bounds,
                detailed=False,
                digit_rounding=self.redundancy_digit_rounding_tolerance,
            )
            if self.perform_detailed_redundancy_check:
                grown = _detailed_planar_prune(
                    grown,
                    self.bounds,
                    self.definition.samples,
                    use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                    batch_size=self.redundancy_batch_size,
                )
        direction = (self.definition.samples - center) / scale
        norms = np.linalg.norm(direction, axis=1)
        unit = np.divide(
            direction,
            norms[:, None],
            out=np.zeros_like(direction),
            where=norms[:, None] > np.finfo(float).eps,
        )
        moved = np.clip(
            self.definition.samples + growth_rate * self.bounds.lengths * unit,
            self.bounds.lower,
            self.bounds.upper,
        )
        evidence = np.vstack(
            (
                self.definition.samples,
                moved,
                *(cut.anchor[None, :] for cut in grown),
            )
        )
        if self.check_duplicate_points_growth:
            evidence = np.unique(evidence, axis=0)
        provisional = replace(
            self,
            cuts=grown,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=None,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(evidence, labels, [cut.anchor for cut in grown])
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))

    def convex_hull(
        self,
        tolerance: float = 1e-9,
        fixed_variables: object | None = None,
    ) -> tuple[FloatArray, IntArray, float | None]:
        """Reconstruct the clipped convex region, optionally at a fixed slice.

        Parameters
        ----------
        tolerance : float
            Nonnegative numerical tolerance; ``None`` selects a scale-aware default.
        fixed_variables : object | None
            Optional variable values used to lift a lower-dimensional hull.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Convex hull of retained evidence, or ``None`` when it is undefined.
        """

        if self.definition is None:
            return (
                np.empty((0, self.bounds.dimension), dtype=float),
                np.empty((0, self.bounds.dimension), dtype=int),
                None,
            )
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        fixed = (
            np.full(self.bounds.dimension, np.nan)
            if fixed_variables is None
            else np.asarray(fixed_variables, dtype=float).reshape(-1)
        )
        if fixed.shape != (self.bounds.dimension,):
            raise ValueError("fixed_variables must contain one value per design variable")
        fixed_mask = ~np.isnan(fixed)
        if np.any(fixed[fixed_mask] < self.bounds.lower[fixed_mask]) or np.any(
            fixed[fixed_mask] > self.bounds.upper[fixed_mask]
        ):
            raise ValueError("fixed variables must lie inside candidate-region bounds")
        free = np.flatnonzero(~fixed_mask)
        normals = [cut.direction for cut in self.cuts]
        thresholds = [cut.threshold for cut in self.cuts]
        normals.extend(np.eye(self.bounds.dimension))
        thresholds.extend(self.bounds.lower)
        normals.extend(-np.eye(self.bounds.dimension))
        thresholds.extend(-self.bounds.upper)
        matrix = np.asarray(normals, dtype=float)
        values = np.asarray(thresholds, dtype=float)
        if np.any(fixed_mask):
            values = values - matrix[:, fixed_mask] @ fixed[fixed_mask]
        reduced = matrix[:, free]
        if free.size == 0:
            feasible = np.all(values <= tolerance)
            points = np.empty((1 if feasible else 0, 0), dtype=float)
            return points, np.empty((0, 0), dtype=int), 1.0 if feasible else 0.0
        vertices: list[FloatArray] = []
        from itertools import combinations

        for selected in combinations(range(reduced.shape[0]), free.size):
            equality = reduced[np.asarray(selected)]
            if np.linalg.matrix_rank(equality, tol=tolerance) < free.size:
                continue
            point = np.linalg.solve(equality, values[np.asarray(selected)])
            if np.all(reduced @ point >= values - tolerance):
                vertices.append(np.asarray(point, dtype=float))
        if not vertices:
            return (
                np.empty((0, free.size), dtype=float),
                np.empty((0, free.size), dtype=int),
                0.0,
            )
        points = np.unique(np.round(np.vstack(vertices), 14), axis=0)
        if free.size == 1:
            points = np.sort(points, axis=0)
            index = np.arange(points.shape[0], dtype=int).reshape(-1, 1)
            return points, index, float(points[-1, 0] - points[0, 0])
        hull = ConvexHull(points)
        used = np.unique(hull.simplices)
        hull_points = points[used]
        remap = np.empty(points.shape[0], dtype=int)
        remap[used] = np.arange(used.size)
        return hull_points, remap[hull.simplices], float(hull.volume)

    def get_convex_hull(
        self,
        tolerance: float = 1e-9,
        fixed_variables: object | None = None,
    ) -> tuple[FloatArray, IntArray, float | None]:
        """Compatibility spelling for :meth:`convex_hull`.

        Parameters
        ----------
        tolerance : float
            Nonnegative numerical tolerance; ``None`` selects a scale-aware default.
        fixed_variables : object | None
            Optional variable values used to lift a lower-dimensional hull.

        Returns
        -------
        tuple[FloatArray, IntArray, float | None]
            Hull vertices, remapped simplex indices, and geometric measure;
            the measure is ``None`` when unavailable.
        """

        return self.convex_hull(tolerance, fixed_variables)


@dataclass(frozen=True, slots=True)
class CornerCut:
    """Axis-aligned corner-removal anchor and orientation.

    Attributes
    ----------
    anchor : FloatArray
        Removed-corner anchor with shape ``(dimension,)``.
    corner_direction : BoolArray
        Boolean per-axis direction mask identifying the removed orthant.
    """

    anchor: FloatArray
    corner_direction: BoolArray

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        anchor = np.asarray(self.anchor, dtype=float)
        direction = np.asarray(self.corner_direction, dtype=bool)
        if anchor.ndim != 1 or direction.shape != anchor.shape:
            raise ValueError("corner cut arrays must be equal one-dimensional vectors")
        object.__setattr__(self, "anchor", anchor.copy())
        object.__setattr__(self, "corner_direction", direction.copy())

    @property
    def signed_anchor(self) -> FloatArray:
        """Return the threshold after orienting every corner toward positive infinity.

        Returns
        -------
        FloatArray
            Anchor coordinates multiplied by the cut direction signs.
        """

        return np.where(self.corner_direction, self.anchor, -self.anchor)


def prune_corner_cuts(
    cuts: Sequence[CornerCut],
    *,
    tolerance: float = 1e-10,
) -> tuple[CornerCut, ...]:
    """Remove duplicate or dominated corner orthants while preserving order.

    Parameters
    ----------
    cuts : Sequence[CornerCut]
        Selected or accumulated planar/corner cuts in component order.
    tolerance : float
        Nonnegative numerical tolerance; ``None`` selects a scale-aware default.

    Returns
    -------
    tuple[CornerCut, ...]
        Nonredundant corner cuts in stable input order.
    """

    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    retained: list[CornerCut] = []
    for cut in cuts:
        matching = [
            index
            for index, other in enumerate(retained)
            if np.array_equal(cut.corner_direction, other.corner_direction)
        ]
        threshold = cut.signed_anchor
        dominated = any(
            np.all(retained[index].signed_anchor <= threshold + tolerance) for index in matching
        )
        if dominated:
            continue
        retained = [
            other
            for index, other in enumerate(retained)
            if index not in matching or not np.all(threshold <= other.signed_anchor + tolerance)
        ]
        retained.append(cut)
    return tuple(retained)


def _classify_corner_geometry(
    cuts: Sequence[CornerCut],
    bounds: Box,
    points: FloatArray,
) -> BoolArray:
    """Classify points against corner removals and design bounds."""

    inside = bounds.classify(points)[0]
    for cut in cuts:
        directional = np.where(
            cut.corner_direction,
            points - cut.anchor,
            cut.anchor - points,
        )
        inside &= ~np.all(directional > 0, axis=1)
    return inside


def _detailed_corner_prune(
    cuts: Sequence[CornerCut],
    bounds: Box,
    evidence: FloatArray,
    *,
    use_only_anchors: bool,
    batch_size: int,
) -> tuple[CornerCut, ...]:
    """Run the batched point-to-corner redundancy projection check."""

    selected = tuple(cuts)
    if len(selected) <= 1:
        return selected
    points_to_move = np.vstack([cut.anchor for cut in selected]) if use_only_anchors else evidence
    if points_to_move.size == 0:
        return selected
    redundant = np.zeros(len(selected), dtype=bool)
    for start in range(0, len(selected), batch_size):
        for index in range(start, min(start + batch_size, len(selected))):
            cut = selected[index]
            sign = np.where(cut.corner_direction, -1.0, 1.0)
            distance = (points_to_move - cut.anchor) * sign
            collapsing = np.all(distance < 0, axis=1) | np.all(distance > 0, axis=1)
            movable = points_to_move[~collapsing]
            if movable.shape[0] == 0:
                continue
            movable_distance = distance[~collapsing]
            candidates = movable - np.maximum(movable_distance, 0.0) * sign
            candidates = np.clip(candidates, bounds.lower, bounds.upper)
            if not np.any(_classify_corner_geometry(selected, bounds, candidates)):
                redundant[index] = True
    return tuple(cut for cut, remove in zip(selected, redundant, strict=True) if not remove)


def _detach_corner_cuts(
    cuts: Sequence[CornerCut],
    inside_samples: FloatArray,
    tolerance: float,
) -> tuple[CornerCut, ...]:
    """Collapse close, oppositely oriented anchors using relative inside slack."""

    if len(cuts) <= 1 or inside_samples.shape[0] == 0 or tolerance <= 0:
        return tuple(cuts)
    anchors = np.vstack([cut.anchor for cut in cuts]).copy()
    directions = np.vstack([cut.corner_direction for cut in cuts])
    allowed = tolerance * (np.max(inside_samples, axis=0) - np.min(inside_samples, axis=0))
    for index in range(len(cuts)):
        distance = anchors - anchors[index]
        distance[:, directions[index]] *= -1
        dimension = np.argmax(distance, axis=1)
        maximum = distance[np.arange(distance.shape[0]), dimension]
        should_collapse = np.abs(maximum) <= allowed[dimension]
        dimensions = (distance >= 0) & (distance <= allowed) & (directions != directions[index])
        for other in np.flatnonzero(should_collapse):
            anchors[other, dimensions[other]] = anchors[index, dimensions[other]]
    return tuple(
        CornerCut(anchor, direction) for anchor, direction in zip(anchors, directions, strict=True)
    )


@dataclass(frozen=True, slots=True)
class CornerRemovalRegion:
    """Candidate region formed by removing oriented corner orthants.

    Each :class:`CornerCut` anchor and Boolean direction identifies one open
    corner to remove.  The retained region also intersects the design bounds
    and, by default, the tight definition box.  ``measure`` is a deterministic
    Monte Carlo estimate.  ``definition=None`` denotes an uninitialized region.

    Attributes
    ----------
    bounds : Box
        Immutable outer design bounds.
    cuts : tuple[CornerCut, ...]
        Selected or accumulated planar/corner cuts in component order.
    definition : RegionDefinition | None
        Retained region evidence; ``None`` means not yet generated.
    measure_samples : int | None
        Monte Carlo sample count for measure estimation; ``None`` disables estimation.
    sampling_bounds : Box | None
        Axis-aligned lower and upper limits in design-variable order.
    detach_tolerance : float
        Numerical tolerance used for detach comparisons.
    include_anchors_in_shape_definition : bool
        If true, mark evidence rows equal to corner-cut anchors as boundary
        shape rows in addition to coordinate extrema.
    normalize_growth_direction : bool
        If true, scale evidence and anchor-growth calculations by the
        design-domain widths before computing directions.
    growth_direction_type : str
        Strategy identifier selecting the growth direction type behavior.
    check_redundant_trimming_growth : bool
        If true, prune dominated, duplicate, and optionally geometrically
        redundant corner cuts after moving their anchors during growth.
    check_redundant_trimming_update : bool
        If true, honor ``prune_redundant`` during :meth:`updated`; if false,
        append corner cuts without update-time redundancy pruning.
    check_duplicate_points_growth : bool
        If true, remove duplicate evidence rows after adding positively and
        negatively grown points and corner anchors.
    check_duplicate_points_update : bool
        If true, remove duplicate evidence rows after merging an update with
        prior samples and corner anchors.
    check_redundancy_cadence : int
        Number of update-time pruning events between detailed corner-cut
        checks; the counter resets after each detailed check.
    redundancy_batch_size : int
        Nonnegative count controlling redundancy batch size.
    perform_detailed_redundancy_check : bool
        If true, run geometric corner-cut redundancy pruning after the cheap
        checks when growth or cadence permits it.
    use_only_other_anchors_in_redundancy_check : bool
        If true, use corner anchors rather than all retained evidence as
        movable points in the detailed redundancy check.
    measure_estimation_factor : int
        Multiplier used to derive the measure-estimation sample count.
    use_3d_operations : bool
        Whether three-dimensional vectorized corner operations are enabled.
    compute_variant_score : bool
        Finite scalar or row-aligned score used for ranking candidates.
    redundancy_check_count : int
        Nonnegative count controlling redundancy check count.
    """

    bounds: Box
    cuts: tuple[CornerCut, ...] = ()
    definition: RegionDefinition | None = None
    measure_samples: int | None = None
    sampling_bounds: Box | None = None
    detach_tolerance: float = 0.0
    include_anchors_in_shape_definition: bool = True
    normalize_growth_direction: bool = True
    growth_direction_type: str = "proportional"
    check_redundant_trimming_growth: bool = False
    check_redundant_trimming_update: bool = True
    check_duplicate_points_growth: bool = False
    check_duplicate_points_update: bool = True
    check_redundancy_cadence: int = 10
    redundancy_batch_size: int = 64
    perform_detailed_redundancy_check: bool = True
    use_only_other_anchors_in_redundancy_check: bool = True
    measure_estimation_factor: int = 10
    use_3d_operations: bool = False
    compute_variant_score: bool = False
    redundancy_check_count: int = 0

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        _validate_design_bounds(self.bounds)
        if not np.isfinite(self.detach_tolerance) or self.detach_tolerance < 0:
            raise ValueError("detach_tolerance must be finite and nonnegative")
        if self.measure_samples is not None:
            object.__setattr__(
                self,
                "measure_samples",
                _positive_integer(self.measure_samples, "measure_samples"),
            )
        for name in (
            "check_redundancy_cadence",
            "redundancy_batch_size",
            "measure_estimation_factor",
        ):
            object.__setattr__(self, name, _positive_integer(getattr(self, name), name))
        if self.redundancy_check_count < 0:
            raise ValueError("redundancy_check_count must be nonnegative")
        for name in (
            "include_anchors_in_shape_definition",
            "normalize_growth_direction",
            "check_redundant_trimming_growth",
            "check_redundant_trimming_update",
            "check_duplicate_points_growth",
            "check_duplicate_points_update",
            "perform_detailed_redundancy_check",
            "use_only_other_anchors_in_redundancy_check",
            "use_3d_operations",
            "compute_variant_score",
        ):
            object.__setattr__(self, name, _strict_logical(getattr(self, name), name))
        growth_type = self.growth_direction_type.casefold().replace("_", "-")
        if growth_type not in {"proportional", "isotropic", "corner-direction", "diagonal"}:
            raise ValueError(
                "growth_direction_type must be proportional, isotropic, "
                "corner-direction, or diagonal"
            )
        object.__setattr__(self, "growth_direction_type", growth_type)
        if self.sampling_bounds is not None:
            if self.sampling_bounds.dimension != self.bounds.dimension:
                raise ValueError("sampling bounds and design bounds dimensions differ")
            if np.any(self.sampling_bounds.lower < self.bounds.lower) or np.any(
                self.sampling_bounds.upper > self.bounds.upper
            ):
                raise ValueError("sampling bounds must lie inside design bounds")
        if any(cut.anchor.size != self.bounds.dimension for cut in self.cuts):
            raise ValueError("corner cut dimensions differ from the region")
        if (
            self.definition is not None
            and self.definition.samples.shape[1] != self.bounds.dimension
        ):
            raise ValueError("definition and bounds dimensions differ")

    @property
    def sampling_box(self) -> Box:
        """Return explicit sampling bounds or the tight definition box.

        Returns
        -------
        Box
            Explicit proposal limits, or bounds inferred from retained evidence.
        """
        if self.sampling_bounds is not None:
            return self.sampling_bounds
        if self.definition is None:
            return self.bounds
        return _definition_boxes(self.definition, self.bounds)[0]

    @property
    def active_design(self) -> FloatArray:
        """Return retained definition points currently classified inside.

        Returns
        -------
        FloatArray
            Retained inside evidence with shape ``(n_active, dimension)``.
        """
        active = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if self.definition is None
            else self.definition.samples[self.definition.is_inside]
        )
        return active

    @property
    def measure(self) -> float | None:
        """Estimate region volume, or return ``None`` before generation.

        Returns
        -------
        float | None
            Geometric measure, or ``None`` when no measure is available.
        """
        if self.definition is None:
            return None
        rng = np.random.default_rng(0)
        definition_count = self.definition.samples.shape[0]
        number_samples = (
            self.measure_estimation_factor * definition_count
            if self.measure_samples is None
            else self.measure_samples
        )
        sampling_box = self.sampling_box
        points = rng.uniform(
            sampling_box.lower,
            sampling_box.upper,
            (number_samples, self.bounds.dimension),
        )
        return float(sampling_box.measure * np.mean(self.classify(points).is_inside))

    def classify(
        self,
        samples: object,
        include_bounding_box: bool = True,
    ) -> RegionClassification:
        """Classify points against removed corners and optional tight bounds.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        include_bounding_box : bool
            If true, also restrict membership to the tight box around retained
            definition evidence; if false, apply only outer bounds and cuts.

        Returns
        -------
        RegionClassification
            Corner-cut membership mask and worst cut residual per sample row.
        """
        points = _points(samples, self.bounds.dimension)
        include_bounding_box = _strict_logical(include_bounding_box, "include_bounding_box")
        if self.definition is None and not self.cuts:
            return RegionClassification(
                np.ones(points.shape[0], dtype=bool),
                np.zeros(points.shape[0], dtype=float),
            )
        definition_box = (
            self.bounds
            if self.definition is None
            else _definition_boxes(self.definition, self.bounds)[0]
        )
        if not self.cuts:
            inside, score = definition_box.classify(points)
            return RegionClassification(inside, score)
        if self.use_3d_operations:
            anchors = np.stack([cut.anchor for cut in self.cuts])
            directions = np.stack([cut.corner_direction for cut in self.cuts])
            directional = np.where(
                directions[None, :, :],
                points[:, None, :] - anchors[None, :, :],
                anchors[None, :, :] - points[:, None, :],
            )
            deficits = np.min(directional, axis=2)
            removed = np.any(np.all(directional > 0, axis=2), axis=1)
        else:
            removed_scores: list[FloatArray] = []
            removed = np.zeros(points.shape[0], dtype=bool)
            for cut in self.cuts:
                directional_cut = np.where(
                    cut.corner_direction,
                    points - cut.anchor,
                    cut.anchor - points,
                )
                removed |= np.all(directional_cut > 0, axis=1)
                removed_scores.append(np.min(directional_cut, axis=1))
            deficits = np.column_stack(removed_scores)
        if self.compute_variant_score:
            inside, score = deficit_to_label_score(deficits)
        else:
            score = np.max(deficits, axis=1)
            inside = ~removed
        bounding_box = definition_box if include_bounding_box else self.bounds
        bounds_inside, bounds_score = bounding_box.classify(points)
        inside &= bounds_inside
        score = np.maximum(score, bounds_score)
        return RegionClassification(inside, score)

    def generated(
        self,
        samples: object,
        trimming_information: Sequence[CornerCut] | None = None,
    ) -> CornerRemovalRegion:
        """Append corner cuts/evidence and return a pruned immutable region.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        trimming_information : Sequence[CornerCut] | None
            Structured trimming information consumed by ``generated``.

        Returns
        -------
        CornerRemovalRegion
            New region generated from the supplied samples and trimming cuts.
        """
        points = _points(samples, self.bounds.dimension)
        cuts = () if trimming_information is None else tuple(trimming_information)
        provisional = replace(
            self,
            cuts=cuts,
            definition=RegionDefinition(points, np.ones(points.shape[0], dtype=bool)),
            sampling_bounds=None,
            redundancy_check_count=0,
        )
        labels = provisional.classify(points, include_bounding_box=False).is_inside
        shape = _shape_definition(
            points,
            labels,
            [cut.anchor for cut in cuts],
            include_anchors=self.include_anchors_in_shape_definition,
        )
        return replace(provisional, definition=RegionDefinition(points, labels, shape))

    def generate_candidate_space(
        self,
        samples: object,
        trimming_information: Sequence[CornerCut] | None = None,
    ) -> CornerRemovalRegion:
        """Compatibility spelling for :meth:`generated`.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        trimming_information : Sequence[CornerCut] | None
            Structured trimming information consumed by ``generate_candidate_space``.

        Returns
        -------
        CornerRemovalRegion
            Candidate-space record containing the generated region and diagnostics.
        """

        return self.generated(samples, trimming_information)

    def update_candidate_space(
        self,
        samples: object,
        is_inside: object | None = None,
        trimming_information: Sequence[CornerCut] | None = None,
    ) -> CornerRemovalRegion:
        """Update samples and cuts while preserving the immutable lifecycle.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.
        is_inside : object | None
            Compatibility argument ignored by corner-removal updates; all
            supplied sample rows become inside evidence.
        trimming_information : Sequence[CornerCut] | None
            Structured trimming information consumed by ``update_candidate_space``.

        Returns
        -------
        CornerRemovalRegion
            New immutable region containing the supplied corner cuts and evidence.
        """

        del is_inside
        points = _points(samples, self.bounds.dimension)
        supplied = () if trimming_information is None else tuple(trimming_information)
        return self.updated(
            supplied,
            RegionDefinition(points, np.ones(points.shape[0], dtype=bool)),
        )

    def updated(
        self,
        cuts: Sequence[CornerCut],
        definition: RegionDefinition | None = None,
        *,
        prune_redundant: bool = True,
        redundancy_tolerance: float = 1e-10,
    ) -> CornerRemovalRegion:
        """Return a corner-removal region with new cuts and evidence.

        Parameters
        ----------
        cuts : Sequence[CornerCut]
            Selected or accumulated planar/corner cuts in component order.
        definition : RegionDefinition | None
            Evidence associated with the new cuts; ``None`` supplies no new points.
        prune_redundant : bool
            Whether to discard dominated or duplicate corner cuts.
        redundancy_tolerance : float
            Numerical tolerance used when comparing corner cuts.

        Returns
        -------
        CornerRemovalRegion
            Immutable region containing the retained cuts and merged evidence.
        """
        combined = self.cuts + tuple(cuts)
        new_points = (
            np.empty((0, self.bounds.dimension), dtype=float)
            if definition is None
            else definition.samples
        )
        if self.definition is None or not self.cuts:
            return self.generated(new_points, cuts)
        evidence = np.vstack(
            (
                self.definition.samples,
                new_points,
                *(cut.anchor[None, :] for cut in combined),
            )
        )
        if self.check_duplicate_points_update:
            evidence = np.unique(evidence, axis=0)
        check_count = self.redundancy_check_count
        should_prune = prune_redundant and self.check_redundant_trimming_update
        if should_prune:
            combined = prune_corner_cuts(combined, tolerance=redundancy_tolerance)
            check_count += 1
            if check_count >= self.check_redundancy_cadence:
                check_count = 0
                if self.perform_detailed_redundancy_check:
                    combined = _detailed_corner_prune(
                        combined,
                        self.bounds,
                        evidence,
                        use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                        batch_size=self.redundancy_batch_size,
                    )
        provisional = replace(
            self,
            cuts=combined,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=None,
            redundancy_check_count=check_count,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        if self.detach_tolerance > 0 and combined:
            combined = _detach_corner_cuts(
                combined,
                evidence[labels],
                self.detach_tolerance,
            )
            provisional = replace(provisional, cuts=combined)
            labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(
            evidence,
            labels,
            [cut.anchor for cut in combined],
            include_anchors=self.include_anchors_in_shape_definition,
        )
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))

    def expanded(self, growth_rate: float) -> CornerRemovalRegion:
        """Move corner anchors and definition evidence outward within bounds.

        Parameters
        ----------
        growth_rate : float
            Nonnegative expansion amount interpreted by the concrete region type.

        Returns
        -------
        CornerRemovalRegion
            New immutable region expanded within its design bounds.
        """
        if not np.isfinite(growth_rate) or growth_rate < 0:
            raise ValueError("growth_rate must be nonnegative and finite")
        if self.definition is None:
            return self
        scale = (
            np.where(self.bounds.lengths > np.finfo(float).eps, self.bounds.lengths, 1.0)
            if self.normalize_growth_direction
            else np.ones(self.bounds.dimension)
        )
        inside = self.active_design / scale
        grown: list[CornerCut] = []
        for cut in self.cuts:
            if self.growth_direction_type == "diagonal":
                direction = np.ones(self.bounds.dimension)
            elif self.growth_direction_type == "corner-direction":
                direction = np.where(
                    cut.corner_direction,
                    self.bounds.upper - cut.anchor,
                    cut.anchor - self.bounds.lower,
                )
            elif inside.shape[0] == 0:
                direction = np.ones(self.bounds.dimension)
            else:
                distance = inside - cut.anchor / scale
                distance[:, cut.corner_direction] *= -1
                if self.growth_direction_type == "proportional":
                    direction = np.bincount(
                        np.argmax(distance, axis=1),
                        minlength=self.bounds.dimension,
                    ).astype(float)
                else:
                    direction = np.any(distance < 0, axis=0).astype(float)
            direction = np.where(cut.corner_direction, direction, -direction)
            norm = max(float(np.linalg.norm(direction)), np.finfo(float).eps)
            anchor = np.clip(
                cut.anchor + growth_rate * self.bounds.lengths * direction / norm,
                self.bounds.lower,
                self.bounds.upper,
            )
            is_corner = np.all(
                (anchor <= self.bounds.lower + self.detach_tolerance)
                | (anchor >= self.bounds.upper - self.detach_tolerance)
            )
            if not is_corner:
                grown.append(CornerCut(anchor, cut.corner_direction))
        anchors = tuple(grown)
        if self.check_redundant_trimming_growth:
            anchors = prune_corner_cuts(anchors)
            if self.perform_detailed_redundancy_check:
                anchors = _detailed_corner_prune(
                    anchors,
                    self.bounds,
                    self.definition.samples,
                    use_only_anchors=self.use_only_other_anchors_in_redundancy_check,
                    batch_size=self.redundancy_batch_size,
                )
        if self.detach_tolerance > 0 and anchors:
            anchors = _detach_corner_cuts(
                anchors,
                self.active_design,
                self.detach_tolerance,
            )
        active = self.active_design
        center = (
            np.mean(active, axis=0)
            if active.shape[0]
            else (self.bounds.lower + self.bounds.upper) / 2
        )
        sample_direction = (self.definition.samples - center) / scale
        sample_norms = np.linalg.norm(sample_direction, axis=1)
        sample_unit = np.divide(
            sample_direction,
            sample_norms[:, None],
            out=np.zeros_like(sample_direction),
            where=sample_norms[:, None] > np.finfo(float).eps,
        )
        movement = growth_rate * self.bounds.lengths * sample_unit
        positive = np.clip(
            self.definition.samples + movement,
            self.bounds.lower,
            self.bounds.upper,
        )
        negative = np.clip(
            self.definition.samples - movement,
            self.bounds.lower,
            self.bounds.upper,
        )
        evidence = np.vstack(
            (
                self.definition.samples,
                positive,
                negative,
                *(cut.anchor[None, :] for cut in anchors),
            )
        )
        if self.check_duplicate_points_growth:
            evidence = np.unique(evidence, axis=0)
        provisional = replace(
            self,
            cuts=anchors,
            definition=RegionDefinition(evidence, np.ones(evidence.shape[0], dtype=bool)),
            sampling_bounds=None,
        )
        labels = provisional.classify(evidence, include_bounding_box=False).is_inside
        shape = _shape_definition(
            evidence,
            labels,
            [cut.anchor for cut in anchors],
            include_anchors=self.include_anchors_in_shape_definition,
        )
        return replace(provisional, definition=RegionDefinition(evidence, labels, shape))


@dataclass(frozen=True, slots=True)
class CombinedRegion:
    """Cartesian product of independently indexed component regions.

    Coordinates are concatenated in ``regions`` order.  Bounds, sampling boxes,
    and active design columns follow that same order; measure is the product of
    component measures and is ``None`` if any component is uninitialized.

    Attributes
    ----------
    regions : tuple[CandidateRegion, ...]
        Candidate regions in component order.
    """

    regions: tuple[CandidateRegion, ...]

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        if not self.regions:
            raise ValueError("regions must not be empty")

    @property
    def bounds(self) -> Box:
        """Return concatenated component design bounds.

        Returns
        -------
        Box
            Axis-aligned box enclosing the represented region.
        """
        return Box(
            np.concatenate([region.bounds.lower for region in self.regions]),
            np.concatenate([region.bounds.upper for region in self.regions]),
        )

    @property
    def sampling_box(self) -> Box:
        """Return concatenated component proposal bounds.

        Returns
        -------
        Box
            Cartesian-product proposal limits in component order.
        """
        return Box(
            np.concatenate([region.sampling_box.lower for region in self.regions]),
            np.concatenate([region.sampling_box.upper for region in self.regions]),
        )

    @property
    def measure(self) -> float | None:
        """Return product measure or ``None`` if any component lacks one.

        Returns
        -------
        float | None
            Geometric measure, or ``None`` when no measure is available.
        """
        measures = [region.measure for region in self.regions]
        if any(measure is None for measure in measures):
            return None
        return float(np.prod([measure for measure in measures if measure is not None]))

    @property
    def active_design(self) -> FloatArray:
        """Return an empty full-width matrix because no joint evidence exists.

        Component regions retain local evidence independently, so their rows
        cannot be assumed to describe the same full design.  The combined
        region therefore exposes no synthetic active designs.

        Returns
        -------
        FloatArray
            Empty array with shape ``(0, bounds.dimension)``.
        """
        return np.empty((0, self.bounds.dimension), dtype=float)

    def classify(self, samples: object) -> RegionClassification:
        """Classify concatenated designs by intersecting component decisions.

        Parameters
        ----------
        samples : object
            Sample-major values; the leading dimension indexes samples.

        Returns
        -------
        RegionClassification
            Conjunction of component memberships and worst component score per row.
        """
        points = _points(samples, self.bounds.dimension)
        offsets = np.cumsum([0, *(region.bounds.dimension for region in self.regions)])
        results = [
            region.classify(points[:, offsets[i] : offsets[i + 1]])
            for i, region in enumerate(self.regions)
        ]
        inside = np.logical_and.reduce([result.is_inside for result in results])
        score = np.max(np.column_stack([result.score for result in results]), axis=1)
        return RegionClassification(inside, score)

    def expanded(self, growth_rate: float) -> CombinedRegion:
        """Expand every component region by the same growth rate.

        Parameters
        ----------
        growth_rate : float
            Nonnegative expansion amount interpreted by the concrete region type.

        Returns
        -------
        CombinedRegion
            New immutable region expanded within its design bounds.
        """
        return CombinedRegion(tuple(region.expanded(growth_rate) for region in self.regions))


@dataclass(frozen=True, slots=True)
class ComponentLayout:
    """Validated disjoint zero-based indices for componentwise sampling.

    Attributes
    ----------
    indices : tuple[IntArray, ...]
        Zero-based component-to-design index arrays.
    dimension : int
        Number of full-design variables.
    require_complete : bool
        If true, require component indices to cover every full-design variable
        exactly once; if false, disjoint uncovered coordinates are allowed.
    """

    indices: tuple[IntArray, ...]
    dimension: int
    require_complete: bool = True

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        converted = tuple(np.asarray(index, dtype=int).reshape(-1).copy() for index in self.indices)
        if not converted or any(index.size == 0 for index in converted):
            raise ValueError("each component must contain at least one index")
        joined = np.concatenate(converted)
        if np.any((joined < 0) | (joined >= self.dimension)):
            raise ValueError("component indices are outside the design dimension")
        if np.unique(joined).size != joined.size:
            raise ValueError("component indices must be disjoint and unique")
        require_complete = _strict_logical(self.require_complete, "require_complete")
        if require_complete and not np.array_equal(
            np.sort(joined),
            np.arange(self.dimension),
        ):
            raise ValueError("components must form a complete zero-based partition")
        object.__setattr__(self, "indices", converted)
        object.__setattr__(self, "require_complete", require_complete)

@dataclass(frozen=True, slots=True)
class SamplingResult:
    """Generated feasible samples and padding-generation diagnostics.

    ``samples`` and ``padding_samples`` both have ``layout.dimension`` columns.
    ``attempted_count`` counts generated proposals and ``batches`` counts
    proposal batches or completed chains, depending on the sampler.

    Attributes
    ----------
    samples : FloatArray
        Sample-major values; rows index designs or observations.
    padding_samples : FloatArray
        Sample-major rejected or auxiliary padding designs.
    attempted_count : int
        Nonnegative count controlling attempted count.
    batches : int
        Ordered batches retained for downstream processing.
    """

    samples: FloatArray
    padding_samples: FloatArray
    attempted_count: int
    batches: int


def _sampling_options(
    options: Mapping[str, object] | None,
    name: str,
) -> dict[str, object]:
    """Copy and validate a sampler's scoped keyword options."""

    if options is None:
        return {}
    if not isinstance(options, Mapping) or not all(isinstance(option, str) for option in options):
        raise TypeError(f"{name} must be a string-keyed mapping or None")
    return dict(options)


def _sample_from_method(
    sampler: SamplingMethod,
    box: Box,
    number_samples: int,
    rng: np.random.Generator,
    options: Mapping[str, object],
) -> FloatArray:
    """Invoke and normalize one injected sampling method."""

    return np.asarray(sampler(box, number_samples, rng, **options), dtype=float)


def sample_all_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    maximum_padding: int | None = None,
    maximum_batches: int = 1_000,
    maximum_evaluations: int | None = None,
    sample_design_space: bool = False,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
) -> SamplingResult:
    """Rejection-sample complete designs feasible in every component region.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per component in ``layout``.
    layout : ComponentLayout
        Complete, disjoint zero-based variable partition.
    number_samples : int
        Required number of accepted complete designs.
    rng : numpy.random.Generator
        Generator used for every proposal.
    maximum_padding : int, optional
        Maximum rejected complete designs retained as padding; ``None`` keeps
        all rejected rows encountered before the last accepted row.
    maximum_batches : int, default=1000
        Hard proposal-batch limit.
    maximum_evaluations : int, optional
        Hard proposal count; batches are not partially generated.
    sample_design_space : bool, default=False
        Sample full region bounds instead of tighter sampling boxes.
    sampler : callable, optional
        Proposal sampler returning ``(batch_size, layout.dimension)``.
    sampling_method_options : mapping, optional
        Scoped keyword arguments forwarded only to ``sampler``.

    Returns
    -------
    SamplingResult
        Accepted and rejected complete designs plus attempt diagnostics.

    Raises
    ------
    RuntimeError
        If limits are reached before collecting ``number_samples`` rows.
    """

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not layout.require_complete:
        raise ValueError("all-feasible sampling requires a complete component partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    base_sampler = _sample_uniform if sampler is None else sampler
    sampler_options = _sampling_options(sampling_method_options, "sampling_method_options")
    accepted: list[FloatArray] = []
    rejected: list[FloatArray] = []
    attempted = 0
    batches = 0
    need = number_samples
    while need > 0 and batches < maximum_batches:
        batch_size = number_samples
        if maximum_evaluations is not None and attempted + batch_size > maximum_evaluations:
            break
        lower = np.empty(layout.dimension, dtype=float)
        upper = np.empty(layout.dimension, dtype=float)
        for region, indices in zip(regions, layout.indices, strict=True):
            box = region.bounds if sample_design_space else region.sampling_box
            lower[indices] = box.lower
            upper[indices] = box.upper
        points = _sample_from_method(
            base_sampler,
            Box(lower, upper),
            batch_size,
            rng,
            sampler_options,
        )
        if points.shape != (batch_size, layout.dimension) or np.any(~np.isfinite(points)):
            raise ValueError("sampler returned invalid complete-design samples")
        inside = np.ones(batch_size, dtype=bool)
        for region, indices in zip(regions, layout.indices, strict=True):
            inside &= region.classify(points[:, indices]).is_inside
        take = min(need, int(np.count_nonzero(inside)))
        if take:
            accepted.append(points[inside][:take])
        if take:
            accepted_positions = np.flatnonzero(inside)
            cutoff = int(accepted_positions[take - 1]) + 1
        else:
            cutoff = points.shape[0]
        if np.any(~inside[:cutoff]):
            rejected.append(points[:cutoff][~inside[:cutoff]])
        need -= take
        attempted += batch_size
        batches += 1
    samples = np.vstack(accepted) if accepted else np.empty((0, layout.dimension), dtype=float)
    padding = np.vstack(rejected) if rejected else np.empty((0, layout.dimension), dtype=float)
    if need:
        raise RuntimeError("candidate-region sampling limit reached before filling the sample")
    returned_padding = padding if maximum_padding is None else padding[:maximum_padding]
    return SamplingResult(samples, returned_padding, attempted, batches)


def sample_individual_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    maximum_padding: int | None = None,
    maximum_batches: int = 1_000,
    maximum_evaluations: int | None = None,
    sample_design_space: bool = False,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    require_complete_component_partition: bool = True,
) -> SamplingResult:
    """Sample every component independently, then assemble complete designs.

    Each component rejection-samples until it has ``number_samples`` rows;
    accepted component rows are combined by row.  Padding rows combine rejected
    component points, filling shorter components with fresh box proposals.

    Parameters are equivalent to :func:`sample_all_feasible`, except
    ``require_complete_component_partition`` may permit uncovered output
    columns (which consequently remain ``NaN``).

    Returns
    -------
    SamplingResult
        Sample-major complete designs and assembled padding diagnostics.

    Raises
    ------
    RuntimeError
        If a component cannot supply enough feasible points within its limits.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    layout : ComponentLayout
        Zero-based mapping from component to full-design coordinates.
    number_samples : int
        Number of feasible rows required from each component and therefore in
        the assembled full-design sample matrix.
    rng : np.random.Generator
        Random generator whose state is advanced by stochastic operations.
    maximum_padding : int | None
        Count or limit controlling maximum padding.
    maximum_batches : int
        Count or limit controlling maximum batches.
    maximum_evaluations : int | None
        Count or limit controlling maximum evaluations.
    sample_design_space : bool
        Sample data or sampling control in sample-major convention.
    sampler : SamplingMethod | None
        Sample data or sampling control in sample-major convention.
    sampling_method_options : Mapping[str, object] | None
        Keyword options forwarded only to the sampling method.
    require_complete_component_partition : bool
        Component data in layout order.
    """

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    require_complete_component_partition = _strict_logical(
        require_complete_component_partition,
        "require_complete_component_partition",
    )
    covered = np.unique(np.concatenate(layout.indices))
    complete = np.array_equal(covered, np.arange(layout.dimension))
    if require_complete_component_partition and not complete:
        raise ValueError("components must form a complete zero-based partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    _validate_sampling_limits(number_samples, maximum_padding, maximum_batches, maximum_evaluations)
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)
    base_sampler = _sample_uniform if sampler is None else sampler
    sampler_options = _sampling_options(sampling_method_options, "sampling_method_options")
    samples = np.full((number_samples, layout.dimension), np.nan, dtype=float)
    padding_components: list[FloatArray] = []
    attempted_total = 0
    batches_total = 0
    for region, indices in zip(regions, layout.indices, strict=True):
        accepted: list[FloatArray] = []
        need = number_samples
        attempted = 0
        batches = 0
        rejected: list[FloatArray] = []
        while need and batches < maximum_batches:
            batch_size = number_samples
            if maximum_evaluations is not None and attempted + batch_size > maximum_evaluations:
                break
            box = region.bounds if sample_design_space else region.sampling_box
            points = _sample_from_method(
                base_sampler,
                box,
                batch_size,
                rng,
                sampler_options,
            )
            if points.shape != (batch_size, indices.size) or np.any(~np.isfinite(points)):
                raise ValueError("sampler returned invalid component samples")
            inside = region.classify(points).is_inside
            take = min(need, int(np.count_nonzero(inside)))
            if take:
                accepted.append(points[inside][:take])
                accepted_positions = np.flatnonzero(inside)
                cutoff = int(accepted_positions[take - 1]) + 1
            else:
                cutoff = points.shape[0]
            if np.any(~inside[:cutoff]):
                rejected.append(points[:cutoff][~inside[:cutoff]])
            need -= take
            attempted += batch_size
            batches += 1
        if need:
            raise RuntimeError("candidate-region sampling limit reached before filling the sample")
        samples[:, indices] = np.vstack(accepted)
        component_padding = (
            np.vstack(rejected) if rejected else np.empty((0, indices.size), dtype=float)
        )
        if maximum_padding is not None:
            component_padding = component_padding[:maximum_padding]
        padding_components.append(component_padding)
        attempted_total += attempted
        batches_total += batches
    padding_count = max((item.shape[0] for item in padding_components), default=0)
    if maximum_padding is not None:
        padding_count = min(padding_count, maximum_padding)
    padding = np.full((padding_count, layout.dimension), np.nan, dtype=float)
    for component_padding, region, indices in zip(
        padding_components, regions, layout.indices, strict=True
    ):
        retained = min(component_padding.shape[0], padding_count)
        if retained:
            padding[:retained, indices] = component_padding[:retained]
        if retained < padding_count:
            box = region.bounds if sample_design_space else region.sampling_box
            padding[retained:, indices] = _sample_from_method(
                base_sampler,
                box,
                padding_count - retained,
                rng,
                sampler_options,
            )
    return SamplingResult(samples, padding, attempted_total, batches_total)


def _sample_uniform(
    box: Box,
    number_samples: int,
    rng: np.random.Generator,
    **options: object,
) -> FloatArray:
    """Draw uniform box samples and reject unsupported keyword options."""
    if options:
        unknown = ", ".join(sorted(options))
        raise ValueError(f"uniform sampler does not accept options: {unknown}")
    return rng.uniform(box.lower, box.upper, (number_samples, box.dimension))


def _validate_sampling_limits(
    number_samples: int,
    maximum_padding: int | None,
    maximum_batches: int,
    maximum_evaluations: int | None,
) -> None:
    """Validate rejection-sampling counts and optional hard limits."""
    for value, name, minimum in (
        (number_samples, "number_samples", 0),
        (maximum_batches, "maximum_batches", 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer not less than {minimum}")
    if maximum_padding is not None and (
        isinstance(maximum_padding, bool)
        or not isinstance(maximum_padding, int)
        or maximum_padding < 0
    ):
        raise ValueError("maximum_padding must be a nonnegative integer or None")
    if maximum_evaluations is not None and (
        isinstance(maximum_evaluations, bool)
        or not isinstance(maximum_evaluations, int)
        or maximum_evaluations <= 0
    ):
        raise ValueError("maximum_evaluations must be a positive integer or None")


def sample_set_hit_and_run(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    number_chains: int | None = None,
    number_candidate_samples: int | None = None,
    steps_per_sample: int = 3,
    maximum_direction_attempts: int = 100,
    boundary_refinement_steps: int = 8,
    sample_design_space: bool = False,
    direction_sampler: SamplingMethod | None = None,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    direction_sampler_options: Mapping[str, object] | None = None,
    boundary_locator: Callable[
        [CandidateRegion, FloatArray, FloatArray, Box, int], tuple[float, float]
    ]
    | None = None,
    selection: str = "max_distance",
    selection_strategy: Callable[[FloatArray, FloatArray, int, np.random.Generator], IntArray]
    | None = None,
    region_limit_line_search_options: int | Sequence[object] | Mapping[str, object] | None = None,
    selection_distance_options: Sequence[object] | Mapping[str, object] | None = None,
) -> SamplingResult:
    """Sample component regions with bounded set hit-and-run walks.

    Each component uses independent chains. Known active designs seed chains;
    when no definition point is available, bounded rejection sampling locates a
    seed. Proposals are uniform along the current box chord and retained only
    when they lie in the candidate region.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per complete-layout component.
    layout : ComponentLayout
        Complete, disjoint variable partition.
    number_samples : int
        Number of final full designs.
    rng : numpy.random.Generator
        Generator for seeds, directions, chord positions, and selection.
    number_chains, number_candidate_samples : int, optional
        Alias controls for the candidate chain count; the latter takes
        precedence and must be at least ``number_samples``.
    steps_per_sample : int, default=3
        Hit-and-run transitions per chain.
    maximum_direction_attempts : int, default=100
        Limit for finding each valid direction/proposal and any initial seed.
    boundary_refinement_steps : int, default=8
        Bisection iterations used by the default boundary locator.
    sample_design_space : bool, default=False
        If true, initialize and bound chains with each region's outer design
        bounds instead of its potentially tighter sampling box.
    direction_sampler : callable, optional
        Direction sampler receiving a unit box, count, and generator. This is
        the preferred name for the legacy ``sampler`` argument.
    sampler : callable, optional
        Legacy alias for ``direction_sampler``; supplying both raises an error.
    sampling_method_options : mapping, optional
        Legacy keyword options forwarded to the direction sampler.
    direction_sampler_options : mapping, optional
        Preferred keyword options forwarded to the direction sampler;
        supplying both option mappings raises an error.
    boundary_locator : callable, optional
        Returns lower and upper signed chord distances for a region, current
        point, unit direction, bounding box, and refinement-step count.
    selection : {"max_distance", "random"}, default="max_distance"
        Built-in policy for reducing candidate chains to requested samples.
    selection_strategy : callable, optional
        Custom selector returning ``number_samples`` distinct zero-based
        indices into the candidate-chain rows.
    region_limit_line_search_options : int, sequence, or mapping, optional
        Compatibility form for overriding ``boundary_refinement_steps``.
    selection_distance_options : sequence or mapping, optional
        Name-value controls for maximum-distance selection, including
        normalization, SciPy metric name, and metric keyword arguments.

    Returns
    -------
    SamplingResult
        Selected full designs, no padding rows, and proposal/chain diagnostics.

    Raises
    ------
    RuntimeError
        If no feasible seed can be found.
    ValueError
        If limits, layout, strategy options, or injected callback outputs are
        invalid.
    """

    if (
        isinstance(number_samples, bool)
        or not isinstance(number_samples, int)
        or number_samples < 0
    ):
        raise ValueError("number_samples must be a nonnegative integer")
    if region_limit_line_search_options is not None:
        if isinstance(region_limit_line_search_options, Mapping):
            normalized_options = {
                str(name).casefold().replace("_", "").replace("-", ""): value
                for name, value in region_limit_line_search_options.items()
            }
            value = normalized_options.get(
                "maxiterations",
                normalized_options.get("maximumiterations", boundary_refinement_steps),
            )
        elif isinstance(region_limit_line_search_options, Sequence) and not isinstance(
            region_limit_line_search_options,
            (str, bytes),
        ):
            line_options = tuple(region_limit_line_search_options)
            if len(line_options) != 1:
                raise ValueError(
                    "region_limit_line_search_options must contain one iteration count"
                )
            value = line_options[0]
        else:
            value = region_limit_line_search_options
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("boundary-refinement iterations must be a positive integer")
        boundary_refinement_steps = int(value)
    if (
        isinstance(steps_per_sample, bool)
        or not isinstance(steps_per_sample, int)
        or steps_per_sample <= 0
        or isinstance(maximum_direction_attempts, bool)
        or not isinstance(maximum_direction_attempts, int)
        or maximum_direction_attempts <= 0
        or isinstance(boundary_refinement_steps, bool)
        or not isinstance(boundary_refinement_steps, int)
        or boundary_refinement_steps <= 0
    ):
        raise ValueError("walk limits must be positive")
    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not layout.require_complete:
        raise ValueError("hit-and-run sampling requires a complete component partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)
    requested_candidates = (
        number_candidate_samples if number_candidate_samples is not None else number_chains
    )
    chain_count = 10 * number_samples if requested_candidates is None else requested_candidates
    if (
        isinstance(chain_count, bool)
        or not isinstance(chain_count, int)
        or chain_count < number_samples
    ):
        raise ValueError("number_candidate_samples must be an integer at least number_samples")
    if not isinstance(selection, str):
        raise TypeError("selection must be str")
    criterion = selection.casefold().replace("-", "_")
    if criterion not in ("max_distance", "random"):
        raise ValueError("selection must be 'max_distance' or 'random'")
    if sampler is not None and direction_sampler is not None:
        raise ValueError("provide sampler or direction_sampler, not both")
    sample_direction = direction_sampler or sampler or _sample_uniform
    if sampling_method_options is not None and direction_sampler_options is not None:
        raise ValueError("provide sampling_method_options or direction_sampler_options, not both")
    direction_options = _sampling_options(
        (
            direction_sampler_options
            if direction_sampler_options is not None
            else sampling_method_options
        ),
        "direction_sampler_options",
    )
    locate_boundary = _region_chord if boundary_locator is None else boundary_locator
    normalize_selection, selection_metric, distance_options = _selection_distance_config(
        selection_distance_options
    )
    samples = np.empty((number_samples, layout.dimension), dtype=float)
    attempted = 0
    batches = 0
    for region, indices in zip(regions, layout.indices, strict=True):
        box = region.bounds if sample_design_space else region.sampling_box
        active = np.asarray(region.active_design, dtype=float)
        seeds = (
            active[region.classify(active).is_inside]
            if active.size
            else np.empty((0, indices.size))
        )
        if seeds.shape[0] == 0:
            for _ in range(maximum_direction_attempts):
                candidates = rng.uniform(
                    box.lower,
                    box.upper,
                    (max(chain_count * 2, 16), indices.size),
                )
                attempted += candidates.shape[0]
                inside = candidates[region.classify(candidates).is_inside]
                if inside.shape[0]:
                    seeds = inside
                    break
            if seeds.shape[0] == 0:
                raise RuntimeError("could not find a feasible hit-and-run seed")
        seed_indices = rng.integers(0, seeds.shape[0], chain_count)
        chains = seeds[seed_indices].copy()
        for chain_index in range(chain_count):
            current = chains[chain_index]
            for _ in range(steps_per_sample):
                moved = False
                for _ in range(maximum_direction_attempts):
                    direction_sample = _sample_from_method(
                        sample_direction,
                        Box(-np.ones(indices.size), np.ones(indices.size)),
                        1,
                        rng,
                        direction_options,
                    )
                    if direction_sample.shape != (1, indices.size) or np.any(
                        ~np.isfinite(direction_sample)
                    ):
                        raise ValueError("direction_sampler returned invalid directions")
                    direction = direction_sample[0]
                    norm = np.linalg.norm(direction)
                    if norm <= np.finfo(float).eps:
                        continue
                    direction /= norm
                    chord_lower, chord_upper = locate_boundary(
                        region,
                        current,
                        direction,
                        box,
                        boundary_refinement_steps,
                    )
                    if (
                        not np.isfinite(chord_lower)
                        or not np.isfinite(chord_upper)
                        or chord_lower > chord_upper
                    ):
                        continue
                    proposal = current + rng.uniform(chord_lower, chord_upper) * direction
                    attempted += 1
                    if region.classify(proposal[None, :]).is_inside[0]:
                        current = proposal
                        moved = True
                        break
                if not moved:
                    break
            chains[chain_index] = current
            batches += 1
        if selection_strategy is not None:
            selected = np.asarray(
                selection_strategy(seeds, chains, number_samples, rng),
                dtype=int,
            ).reshape(-1)
        elif criterion == "random":
            selected = rng.choice(chain_count, number_samples, replace=False)
        else:
            selected = select_max_distance(
                seeds,
                chains,
                number_samples,
                normalize_dimensions=normalize_selection,
                metric=selection_metric,
                distance_options=distance_options,
            )
        if (
            selected.shape != (number_samples,)
            or np.any((selected < 0) | (selected >= chain_count))
            or np.unique(selected).size != selected.size
        ):
            raise ValueError("selection_strategy returned invalid candidate indices")
        samples[:, indices] = chains[selected]
    return SamplingResult(samples, np.empty((0, layout.dimension)), attempted, batches)


def _region_chord(
    region: CandidateRegion,
    current: FloatArray,
    direction: FloatArray,
    box: Box,
    refinement_steps: int,
) -> tuple[float, float]:
    """Return normalized chord data for a candidate region."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lower_t = np.where(
            direction > 0,
            (box.lower - current) / direction,
            (box.upper - current) / direction,
        )
        upper_t = np.where(
            direction > 0,
            (box.upper - current) / direction,
            (box.lower - current) / direction,
        )
    chord_lower = float(np.max(lower_t))
    chord_upper = float(np.min(upper_t))

    def inside_limit(limit: float) -> float:
        """Return the signed scalar limit used by a region chord search.

        Parameters
        ----------
        limit : float
            Signed chord distance from the current point along the unit direction.

        Returns
        -------
        float
            Signed scalar distance to the active region boundary.
        """
        endpoint = current + limit * direction
        if region.classify(endpoint[None, :]).is_inside[0]:
            return limit
        inside_t = 0.0
        outside_t = limit
        for _ in range(refinement_steps):
            midpoint = (inside_t + outside_t) / 2
            point = current + midpoint * direction
            if region.classify(point[None, :]).is_inside[0]:
                inside_t = midpoint
            else:
                outside_t = midpoint
        return inside_t

    return inside_limit(chord_lower), inside_limit(chord_upper)


def _selection_distance_config(
    options: Sequence[object] | Mapping[str, object] | None,
) -> tuple[bool, str, Mapping[str, object] | None]:
    """Parse selection-distance options into SciPy distance controls."""

    if options is None:
        return True, "euclidean", None
    if isinstance(options, Mapping):
        supplied = dict(options)
    elif isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        values = tuple(options)
        if len(values) % 2 or not all(isinstance(name, str) for name in values[::2]):
            raise ValueError("selection_distance_options must contain name-value pairs")
        supplied = {str(name): value for name, value in zip(values[::2], values[1::2], strict=True)}
    else:
        raise TypeError("selection_distance_options must be a mapping or name-value sequence")
    normalized = {
        str(name).casefold().replace("_", "").replace("-", ""): value
        for name, value in supplied.items()
    }
    normalize = normalized.pop("normalizedimensions", True)
    if not isinstance(normalize, bool):
        raise TypeError("NormalizeDimensions must be bool")
    metric = normalized.pop("distance", normalized.pop("metric", "euclidean"))
    if not isinstance(metric, str):
        raise TypeError("distance metric must be text")
    return normalize, metric, normalized or None


def all_corner_directions(dimension: int) -> tuple[BoolArray, ...]:
    """Return all Boolean corner orientations for a nonnegative dimension.

    Parameters
    ----------
    dimension : int
        Nonnegative count controlling dimension.

    Returns
    -------
    tuple[BoolArray, ...]
        All sign vectors with shape ``(2**dimension, dimension)``.
    """

    return tuple(
        np.asarray(values, dtype=bool) for values in product((False, True), repeat=dimension)
    )
