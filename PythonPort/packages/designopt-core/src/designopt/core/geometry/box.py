"""Axis-aligned design-box geometry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    as_samples,
    as_vector,
    read_only_array,
)


@dataclass(frozen=True, slots=True)
class Box:
    """A finite axis-aligned box with inclusive boundaries.

    Parameters
    ----------
    lower, upper : array_like
        Equal-length finite bound vectors. Degenerate dimensions are allowed,
        but every lower bound must be less than or equal to its upper bound.

    Notes
    -----
    Bounds are copied into read-only ``float64`` arrays.
    """

    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        """Validate, copy, and freeze the bound vectors."""
        lower = as_vector(self.lower, name="lower")
        upper = as_vector(self.upper, name="upper", size=lower.size)
        if np.any(lower > upper):
            raise ValueError("box lower bounds must not exceed upper bounds")
        object.__setattr__(self, "lower", read_only_array(lower, dtype=np.float64))
        object.__setattr__(self, "upper", read_only_array(upper, dtype=np.float64))

    @property
    def dimension(self) -> int:
        """Return the number of box dimensions.

        Returns
        -------
        int
            Number of entries in each bound vector.
        """

        return int(self.lower.size)

    @property
    def lengths(self) -> FloatArray:
        """Return the nonnegative side-length vector ``upper - lower``.

        Returns
        -------
        numpy.ndarray
            One side length per dimension. The returned array is newly
            allocated and writable.
        """

        return self.upper - self.lower

    @property
    def measure(self) -> float:
        """Return the box hypervolume, or zero for a degenerate dimension.

        Returns
        -------
        float
            Product of all side lengths.
        """

        return float(np.prod(self.lengths))

    def classify(self, samples: object) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and maximum normalized violation score.

        Parameters
        ----------
        samples : array_like
            Finite sample-major points with ``dimension`` columns.

        Returns
        -------
        inside : numpy.ndarray
            Boolean membership vector including points on the boundary.
        score : numpy.ndarray
            Maximum normalized signed bound violation per sample; values are
            non-positive inside and positive outside.

        This method delegates to :func:`points_in_box`.
        """

        return points_in_box(samples, self)

    def grown(self, design_space: Box, growth_rate: float) -> Box:
        """Grow on both sides by a fraction of the containing design space.

        Parameters
        ----------
        design_space : Box
            Equal-dimensional containing box used to scale and clip growth.
        growth_rate : float
            Nonnegative finite fraction of each design-space side length.

        Returns
        -------
        Box
            Expanded box clipped to ``design_space``.
        """

        return grow_box(self, design_space, growth_rate)

    def as_array(self) -> FloatArray:
        """Return a writable ``(2, n_dimensions)`` lower/upper matrix.

        Returns
        -------
        numpy.ndarray
            Newly allocated matrix whose first row is ``lower`` and second row
            is ``upper``.
        """

        return np.vstack((self.lower, self.upper))


def points_in_box(samples: object, box: Box) -> tuple[BoolArray, FloatArray]:
    """Classify sample-major points against an inclusive box.

    Parameters
    ----------
    samples : array_like
        Finite matrix of shape ``(n_samples, box.dimension)``.
    box : Box
        Inclusive reference bounds.

    Returns
    -------
    inside : numpy.ndarray
        Boolean membership vector.
    score : numpy.ndarray
        Maximum signed bound violation per sample, normalized by side length.
        Scores are non-positive inside and positive outside. Degenerate side
        lengths use a scale of one.
    """

    points = as_samples(samples)
    if points.shape[1] != box.dimension:
        raise ValueError("sample width must match box dimension")
    if box.dimension == 0:
        return np.ones(points.shape[0], dtype=np.bool_), np.full(points.shape[0], -np.inf)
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
    """Find strict and relaxed boxes around included samples.

    Parameters
    ----------
    samples : array_like
        Nonempty sample-major point matrix.
    labels : array_like of bool, optional
        Inclusion mask. All samples are included when omitted.

    Returns
    -------
    strict : Box
        Coordinate-wise extrema of included samples.
    relaxed : Box
        Each strict face extended to the nearest excluded point whose other
        coordinates project inside the strict box; data extrema are used when
        no such point exists.
    """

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
    """Grow a box relative to a containing design space, then clip it.

    Parameters
    ----------
    box, design_space : Box
        Box to grow and equal-dimensional containing bounds.
    growth_rate : float
        Nonnegative fraction of each design-space side length.

    Returns
    -------
    Box
        Grown bounds clipped to ``design_space``.

    ``growth_rate`` is a nonnegative fraction of the design-space side length
    applied independently to both faces in every dimension.
    """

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
