"""Construct finite, axis-aligned boxes and classify design points.

Each dimension has an inclusive lower and upper bound. Equal bounds fix that dimension.
Normalized violations compare distances with side lengths.

Supported numeric domain: ordinary engineering magnitudes in double precision.
The measure, unit coordinates, and growth use the plain side length upper - lower.
They do not rescale differences or products that leave the float64 range.
Outside the domain, a local check raises ValueError that names the quantity:
a side length, a measure, or a unit coordinate that is not finite.
Box.lengths itself returns an infinite side length when upper - lower overflows.
Box.interpolate forms a convex combination of the bounds, so it stays finite for any
finite bounds.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_samples,
    as_vector,
)


@dataclass(frozen=True, slots=True, eq=False)
class Box(ImmutableArrayRecord):
    """Store a finite, axis-aligned box with inclusive lower and upper bounds.

    Each pair of bounds defines one dimension. Equal bounds create a fixed dimension.

    Parameters
    ----------
    lower, upper : array_like
        Equal-length finite bound vectors. Fixed dimensions with equal bounds are allowed,
        but every lower bound must be less than or equal to its upper bound.

    Raises
    ------
    ValueError
        If a bound vector is not real, finite, and one-dimensional, the lengths differ, or a
        lower bound exceeds its upper bound.

    Notes
    -----
    Bounds are copied into read-only ``float64`` arrays, including after saving and restoring
    with Python pickle. Equality compares exact bound shape and values.
    """

    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        """Validate bound vectors and store independent, read-only copies."""
        lower = as_vector(self.lower, name="lower")
        upper = as_vector(self.upper, name="upper", size=lower.size)
        if np.any(lower > upper):
            raise ValueError("box lower bounds must not exceed upper bounds")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def dimension(self) -> int:
        """Count the entries in the bound vectors.

        Returns
        -------
        int
            Number of entries in each bound vector.
        """

        return int(self.lower.size)

    @property
    def lengths(self) -> FloatArray:
        """Return nonnegative side lengths calculated as ``upper - lower``.

        Returns
        -------
        numpy.ndarray
            One side length per dimension, in ``[0, +inf]``. The returned array is newly
            allocated and writable. A finite pair of opposite-sign bounds wider than float64
            can represent overflows to an infinite side length. The module docstring states
            the supported numeric domain.
        """

        with np.errstate(over="ignore"):
            return self.upper - self.lower

    @property
    def measure(self) -> float:
        """Return the box hypervolume, the product of its side lengths in any dimension.

        A fixed dimension has zero side length, so its box has zero measure.

        Returns
        -------
        float
            Product of all side lengths.

        Raises
        ------
        ValueError
            If a side length or the product is not finite. The module docstring states the
            supported numeric domain.
        """

        lengths = _finite_lengths(self, "box")
        # An overflowing product gives infinity; the check reports it.
        with np.errstate(over="ignore"):
            measure = float(np.prod(lengths))
        if not np.isfinite(measure):
            raise ValueError("box measure is not finite, outside the supported domain")
        return measure

    def classify(self, samples: object) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and each point's largest normalized coordinate violation.

        Parameters
        ----------
        samples : array_like
            Finite points stored with one sample per row with ``dimension`` columns.

        Returns
        -------
        inside : numpy.ndarray
            Boolean membership vector including points on the boundary.
        score : numpy.ndarray
            Maximum normalized signed bound violation per sample; values are non-positive
            inside and positive outside.

        Raises
        ------
        ValueError
            As for :func:`points_in_box`.

        See Also
        --------
        points_in_box : Function form of this test, which this method calls.
        """

        return points_in_box(samples, self)

    def interpolate(self, unit_samples: object) -> FloatArray:
        """Map unit coordinates to points between the finite bounds.

        Each coordinate is scaled from the unit interval and shifted to its lower bound. This
        scale-and-translation rule is an affine transformation. Bound vectors apply to all
        sample rows through NumPy broadcasting: compatible shapes expand during arithmetic.

        A convex combination weights the lower and upper bounds by nonnegative values that sum
        to one. For bounds of opposite sign, it avoids explicitly forming a side length that
        can overflow.

        Parameters
        ----------
        unit_samples : array_like
            Coordinates stored with one sample per row in the inclusive interval [0, 1].

        Returns
        -------
        numpy.ndarray
            In-box samples. Fixed dimensions equal their declared bound. A unit coordinate of
            zero gives the lower bound exactly, and one gives the upper bound exactly.

        Raises
        ------
        ValueError
            If the samples are not finite, their width differs from :attr:`dimension`, or a
            coordinate lies outside ``[0, 1]``.

        Notes
        -----
        Dimensions whose bounds have the same sign use ``lower + u * (upper - lower)``, whose
        side length cannot overflow. Opposite-sign dimensions use the convex combination
        ``(1 - u) * lower + u * upper``.
        """

        unit = as_samples(unit_samples, name="unit_samples")
        if unit.shape[1] != self.dimension or np.any(unit < 0.0) or np.any(unit > 1.0):
            raise ValueError("unit_samples must have box width and lie in [0, 1]")
        result = (1.0 - unit) * self.lower + unit * self.upper
        same_sign = ((self.lower >= 0.0) & (self.upper >= 0.0)) | (
            (self.lower <= 0.0) & (self.upper <= 0.0)
        )
        result[:, same_sign] = self.lower[same_sign] + unit[:, same_sign] * (
            self.upper[same_sign] - self.lower[same_sign]
        )
        result[unit == 0.0] = np.broadcast_to(self.lower, unit.shape)[unit == 0.0]
        result[unit == 1.0] = np.broadcast_to(self.upper, unit.shape)[unit == 1.0]
        result[:, self.lower == self.upper] = self.lower[self.lower == self.upper]
        return np.asarray(result, dtype=np.float64)

    def unit_coordinates(self, samples: object) -> FloatArray:
        """Map physical coordinates to normalized box coordinates.

        A nonfixed coordinate maps to ``(x - lower) / (upper - lower)``. A matching fixed
        coordinate maps to zero; a mismatching coordinate maps to infinity.

        For nonfixed dimensions, subtracting the lower bound and dividing by the width reverses
        the scale-and-translation map, an inverse affine transformation. Fixed dimensions have
        no invertible scale, so they use the separate zero-or-infinity rule.

        Parameters
        ----------
        samples : array_like
            Finite coordinates stored with one sample per row with the box width. Points
            outside the box may be transformed for validation by a caller.

        Returns
        -------
        numpy.ndarray
            Dimensionless coordinates. Fixed dimensions are zero only when the sample equals
            the fixed bound, and infinite otherwise.

        Raises
        ------
        ValueError
            If the sample width does not match, or if a side length or a coordinate of a
            nonfixed dimension is not finite. The module docstring states the supported
            numeric domain.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match box dimension")
        lengths = _finite_lengths(self, "box")
        fixed = self.upper == self.lower
        # Fixed dimensions divide by zero and are replaced below. In nonfixed dimensions, an
        # overflowing difference or quotient gives infinity; the check reports it.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            result = (points - self.lower) / lengths
        result[:, fixed] = np.where(points[:, fixed] == self.lower[fixed], 0.0, np.inf)
        nonfinite = np.argwhere(~np.isfinite(result) & ~fixed)
        if nonfinite.size:
            sample, dimension = (int(index) for index in nonfinite[0])
            raise ValueError(
                f"unit coordinate {dimension} of sample {sample} is not finite, outside the "
                "supported domain"
            )
        return np.asarray(result, dtype=np.float64)

    def grown(self, design_space: Box, growth_rate: float) -> Box:
        """Expand both sides by a fraction of the design-space widths, then clip the bounds.

        Parameters
        ----------
        design_space : Box
            Equal-dimensional containing box that scales and clips the growth.
        growth_rate : float
            Nonnegative finite fraction of each design-space side length.

        Returns
        -------
        Box
            Expanded box clipped to ``design_space``.

        Raises
        ------
        ValueError
            As for :func:`grow_box`.
        """

        return grow_box(self, design_space, growth_rate)

    def as_array(self) -> FloatArray:
        """Return a writable matrix with the lower bounds first and upper bounds second.

        Returns
        -------
        numpy.ndarray
            Newly allocated matrix whose first row is ``lower`` and second row is ``upper``.
        """

        return np.vstack((self.lower, self.upper))


def points_in_box(samples: object, box: Box) -> tuple[BoolArray, FloatArray]:
    """Return inclusive box membership and signed violation scores for input points.

    The largest normalized coordinate violation determines each score.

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
        Maximum signed bound violation per sample, normalized by side length. Scores are
        non-positive inside and positive outside. Fixed dimensions with zero side length use
        a scale of one. A box with no dimensions accepts every empty-coordinate row and
        returns negative infinity because no bound contributes a violation.

    Raises
    ------
    ValueError
        If the sample width does not match, or if :meth:`Box.unit_coordinates` raises outside
        the supported numeric domain.
    """

    points = as_samples(samples)
    if points.shape[1] != box.dimension:
        raise ValueError("sample width must match box dimension")
    if box.dimension == 0:
        return np.ones(points.shape[0], dtype=np.bool_), np.full(points.shape[0], -np.inf)
    inside = np.all(points >= box.lower, axis=1) & np.all(points <= box.upper, axis=1)
    unit = box.unit_coordinates(points)
    lower_deficit, upper_deficit = -unit, unit - 1.0
    fixed = box.lower == box.upper
    with np.errstate(over="ignore"):
        lower_deficit[:, fixed] = box.lower[fixed] - points[:, fixed]
        upper_deficit[:, fixed] = points[:, fixed] - box.upper[fixed]
    score = np.max(np.concatenate((lower_deficit, upper_deficit), axis=1), axis=1)
    return np.asarray(inside, dtype=np.bool_), np.asarray(score, dtype=np.float64)


def bounding_boxes(samples: object, labels: object | None = None) -> tuple[Box, Box]:
    """Return strict and relaxed bounding boxes for included samples.

    The strict box uses included extrema. The relaxed box uses excluded face distances when
    available.

    For each face, remove its coordinate and test the remaining coordinates against the strict
    box. Removing that axis gives a coordinate projection onto the face's coordinate plane. Only
    points inside this projected box can determine the corresponding relaxed face.

    Parameters
    ----------
    samples : array_like
        Nonempty point matrix with one sample per row.
    labels : array_like of bool, optional
        Inclusion mask. All samples are included when omitted.

    Returns
    -------
    strict : Box
        Coordinate-wise extrema of included samples.
    relaxed : Box
        Each strict face extended to the nearest excluded point whose other coordinates
        project inside the strict box; data extrema are used when no such point exists.

    Raises
    ------
    ValueError
        If the samples are not a finite nonempty matrix with at least one column, the labels
        are not one Boolean per row, or no sample is included.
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
    """Expand a box by a fraction of the containing design-space widths.

    Each face moves outward by ``growth_rate`` times the design-space side length of its
    dimension, independently for both faces. Replace any proposed bound outside the containing
    interval with that interval's nearest endpoint. This operation is clipping. It keeps the
    expanded box inside the design space.

    Parameters
    ----------
    box, design_space : Box
        Box to grow and equal-dimensional containing bounds. ``box`` must lie inside
        ``design_space``.
    growth_rate : float
        Nonnegative finite fraction of each design-space side length.

    Returns
    -------
    Box
        Grown bounds clipped to ``design_space``. A rate of zero returns a copy of ``box``. A
        rate of one or more returns ``design_space``: a growth of one full side length moves
        every face inside the design space at least to its design-space bound.

    Raises
    ------
    ValueError
        If the dimensions differ, ``growth_rate`` is invalid, ``box`` leaves
        ``design_space``, or a growth rate strictly between zero and one meets a
        ``design_space`` side length that is not finite. The module docstring states the
        supported numeric domain.
    """

    if box.dimension != design_space.dimension:
        raise ValueError("box and design space dimensions must match")
    if not np.isfinite(growth_rate) or growth_rate < 0.0:
        raise ValueError("growth_rate must be a nonnegative finite scalar")
    if np.any(box.lower < design_space.lower) or np.any(box.upper > design_space.upper):
        raise ValueError("box must lie within design_space")
    if growth_rate == 0.0:
        return Box(box.lower, box.upper)
    if growth_rate >= 1.0:
        return Box(design_space.lower, design_space.upper)
    growth = growth_rate * _finite_lengths(design_space, "design_space")
    lower = np.maximum(box.lower - growth, design_space.lower)
    upper = np.minimum(box.upper + growth, design_space.upper)
    return Box(lower, upper)


def _finite_lengths(box: Box, name: str) -> FloatArray:
    """Return the side lengths ``upper - lower`` of a box, or raise if one is not finite.

    Finite opposite-sign bounds farther apart than the float64 maximum, about 1.8e308, give an
    infinite side length. The plain formulas that divide by or multiply side lengths then
    return wrong finite values, such as a unit coordinate of zero, or NaN.

    Parameters
    ----------
    box : Box
        Box whose side lengths the caller uses.
    name : str
        Argument name for the error message, such as ``"box"`` or ``"design_space"``.

    Returns
    -------
    numpy.ndarray
        Finite, nonnegative side lengths, one per dimension.

    Raises
    ------
    ValueError
        If a side length is not finite. The message names the first such dimension.
    """

    lengths = box.lengths
    overflowing = np.flatnonzero(~np.isfinite(lengths))
    if overflowing.size:
        raise ValueError(
            f"{name} side length {int(overflowing[0])} is not finite, outside the supported domain"
        )
    return lengths
