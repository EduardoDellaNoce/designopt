"""Composite regions and the component layout that groups them.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..models import Box, FloatArray, IntArray
from .base import CandidateRegion, RegionClassification, _points, _strict_logical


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

