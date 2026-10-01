"""Axis-aligned bounding-box candidate regions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from designopt.core.geometry import grow_box

from ..models import Box, FloatArray
from .base import (
    RegionClassification,
    RegionDefinition,
    _bounding_box_shape_definition,
    _definition_boxes,
    _points,
    _validate_design_bounds,
)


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
        _, relaxed = _definition_boxes(self.definition, self.bounds)
        strict = self.box
        relaxed = Box(
            np.minimum(relaxed.lower, strict.lower), np.maximum(relaxed.upper, strict.upper)
        )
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
        """Incrementally fit prior and newly supplied evidence.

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
        points = _points(samples, self.bounds.dimension)
        labels = (
            np.ones(points.shape[0], dtype=bool)
            if is_inside is None
            else np.asarray(is_inside, dtype=bool)
        )
        if self.definition is not None:
            points = np.vstack((self.definition.samples, points))
            labels = np.r_[self.definition.is_inside, labels]
        return self.generated(points, labels)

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
            return RegionClassification(*self.bounds.classify(points))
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
        if self.box is None:
            if not np.isfinite(growth_rate) or growth_rate < 0:
                raise ValueError("growth_rate must be nonnegative and finite")
            return self
        return replace(self, box=grow_box(self.box, self.bounds, growth_rate))
