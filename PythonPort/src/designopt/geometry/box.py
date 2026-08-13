"""Axis-aligned design-box geometry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core._arrays import (
    BoolArray,
    FloatArray,
    as_samples,
    as_vector,
    read_only_array,
)


@dataclass(frozen=True, slots=True)
class Box:
    """A finite axis-aligned box with inclusive boundaries."""

    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        lower = as_vector(self.lower, name="lower")
        upper = as_vector(self.upper, name="upper", size=lower.size)
        if np.any(lower > upper):
            raise ValueError("box lower bounds must not exceed upper bounds")
        object.__setattr__(self, "lower", read_only_array(lower, dtype=np.float64))
        object.__setattr__(self, "upper", read_only_array(upper, dtype=np.float64))

    @property
    def dimension(self) -> int:
        """Number of dimensions."""

        return int(self.lower.size)

    @property
    def lengths(self) -> FloatArray:
        """Side lengths."""

        return self.upper - self.lower

    @property
    def measure(self) -> float:
        """Hypervolume of the box."""

        return float(np.prod(self.lengths))

    def classify(self, samples: object) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and maximum normalized violation score."""

        return points_in_box(samples, self)

    def grown(self, design_space: Box, growth_rate: float) -> Box:
        """Grow on both sides by a fraction of the design-space length."""

        return grow_box(self, design_space, growth_rate)

    def as_array(self) -> FloatArray:
        """Return a writable ``(2, n_dimensions)`` lower/upper matrix."""

        return np.vstack((self.lower, self.upper))


def points_in_box(samples: object, box: Box) -> tuple[BoolArray, FloatArray]:
    """Classify sample-major points against an inclusive box."""

    points = as_samples(samples)
    if points.shape[1] != box.dimension:
        raise ValueError("sample width must match box dimension")
    inside = np.all(points >= box.lower, axis=1) & np.all(points <= box.upper, axis=1)
    scale = box.lengths.copy()
    scale[scale == 0.0] = 1.0
    score = np.max(
        np.concatenate((box.lower - points, points - box.upper), axis=1)
        / np.concatenate((scale, scale)),
        axis=1,
    )
    return np.asarray(inside, dtype=np.bool_), np.asarray(score, dtype=np.float64)


def bounding_boxes(samples: object, labels: object | None = None) -> tuple[Box, Box]:
    """Find strict and relaxed boxes around true-labeled samples."""

    points = as_samples(samples)
    if points.shape[0] == 0 or points.shape[1] == 0:
        raise ValueError("samples must be a nonempty matrix with at least one dimension")
    if labels is None:
        included = np.ones(points.shape[0], dtype=np.bool_)
    else:
        label_array = np.asarray(labels)
        if (
            label_array.dtype != np.bool_
            or label_array.ndim != 1
            or label_array.size != points.shape[0]
        ):
            raise ValueError("labels must be a boolean vector with one entry per sample")
        included = label_array
    if not np.any(included):
        raise ValueError("at least one sample must be included")
    strict = Box(np.min(points[included], axis=0), np.max(points[included], axis=0))
    relaxed_lower = np.empty(strict.dimension, dtype=np.float64)
    relaxed_upper = np.empty(strict.dimension, dtype=np.float64)
    data_lower = np.min(points, axis=0)
    data_upper = np.max(points, axis=0)
    dimensions = np.arange(strict.dimension)
    for dimension in range(strict.dimension):
        other = dimensions[dimensions != dimension]
        if other.size:
            projected = Box(strict.lower[other], strict.upper[other])
            in_projection = points_in_box(points[:, other], projected)[0]
        else:
            in_projection = np.ones(points.shape[0], dtype=np.bool_)
        below = in_projection & (points[:, dimension] < strict.lower[dimension])
        above = in_projection & (points[:, dimension] > strict.upper[dimension])
        relaxed_lower[dimension] = (
            np.max(points[below, dimension]) if np.any(below) else data_lower[dimension]
        )
        relaxed_upper[dimension] = (
            np.min(points[above, dimension]) if np.any(above) else data_upper[dimension]
        )
    return strict, Box(relaxed_lower, relaxed_upper)


def grow_box(box: Box, design_space: Box, growth_rate: float) -> Box:
    """Grow *box* isotropically relative to *design_space*, then clip it."""

    if box.dimension != design_space.dimension:
        raise ValueError("box and design space dimensions must match")
    if not np.isfinite(growth_rate) or growth_rate < 0.0:
        raise ValueError("growth_rate must be a nonnegative finite scalar")
    if np.any(box.lower < design_space.lower) or np.any(box.upper > design_space.upper):
        raise ValueError("box must lie within design_space")
    growth = growth_rate * design_space.lengths
    return Box(
        np.maximum(box.lower - growth, design_space.lower),
        np.minimum(box.upper + growth, design_space.upper),
    )
