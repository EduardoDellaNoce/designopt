# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct finite, axis-aligned boxes and classify design points.

Each dimension of a box has an inclusive lower and upper bound. Equal bounds fix that
dimension. Unit coordinates map each nonfixed dimension of a box to ``[0, 1]``. A point
violates a bound by a distance; the normalized violation divides that distance by the side
length, so that violations in dimensions of different scale compare.

Supported numeric domain: every finite box. A side length ``upper - lower`` of opposite-sign
bounds can overflow, so the maps, the growth, and the measure avoid forming it:

- :meth:`Box.interpolate` forms the convex combination ``(1 - u) * lower + u * upper`` for
  opposite-sign bounds. A convex combination weights the bounds by nonnegative values that sum
  to one.
- :meth:`Box.unit_coordinates` divides opposite-sign bounds and the point by
  ``s = max(|lower|, |upper|)`` before the subtraction:
  ``(x / s - lower / s) / (upper / s - lower / s)``. The scaled width lies in ``(0, 2]``. This
  is the exact counterpart of the convex combination.
- :func:`grow_box` moves the faces in unit coordinates of the design space and maps back.
- :func:`box_measure` and :func:`box_volumes` split each side length into a binary fraction
  ``f`` in ``[0.5, 1)`` and an integer exponent ``e``, with ``length = f * 2**e``
  (:func:`math.frexp`). An overflowing side length of opposite-sign bounds is formed as
  ``(upper / s - lower / s) * s``, and the exponent of ``s`` joins the split. They multiply the
  fractions, split the running product again, and add the exponents. Wide and thin sides then
  compensate each other without an intermediate overflow or underflow. The final
  :func:`math.ldexp` is exact unless the result is subnormal or out of range.

A query point far outside a box can still give a unit coordinate that is not finite. This
raises ValueError that names the sample and the dimension. :attr:`Box.measure` raises
ValueError when the final measure exceeds the float64 range. :attr:`Box.lengths` returns an
infinite side length when ``upper - lower`` overflows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_samples,
    as_vector,
)


@dataclass(frozen=True, slots=True, eq=False)
class Box(ImmutableArrayRecord):
    """Finite, axis-aligned box with inclusive lower and upper bounds.

    The bounds are independent, read-only float64 copies, also after a pickle round trip. Empty
    bound vectors define a zero-dimensional box. Equality compares the exact bound shapes and
    values.

    Parameters
    ----------
    lower, upper : array_like
        Equal-length finite bound vectors with ``lower <= upper``. Equal bounds fix a dimension.

    Raises
    ------
    ValueError
        A bound vector is not real, finite, and one-dimensional, the lengths differ, or a lower
        bound exceeds its upper bound.
    """

    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        """Validate the bounds and store read-only copies; the class states the domains."""
        lower = as_vector(self.lower, name="lower")
        upper = as_vector(self.upper, name="upper", size=lower.size)
        if np.any(lower > upper):
            raise ValueError("box lower bounds must not exceed upper bounds")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def dimension(self) -> int:
        """Number of dimensions, at least 0."""

        return int(self.lower.size)

    @property
    def lengths(self) -> FloatArray:
        """Side lengths ``upper - lower``, in ``[0, +inf]``, as a new writable array.

        The length is infinite when opposite-sign finite bounds are farther apart than the float64
        range.
        """

        with np.errstate(over="ignore"):
            return self.upper - self.lower

    @property
    def measure(self) -> float:
        """Hypervolume: the product of the side lengths, from :func:`box_measure`.

        A fixed dimension gives zero. A zero-dimensional box gives the empty product, one.
        Compensating side lengths, such as 1e-200 and 1e200, give their finite product. A product
        below the float64 range gives zero.

        Raises
        ------
        ValueError
            The product exceeds the float64 range, about 1.8e308.
        """

        measure = box_measure(self)
        if not math.isfinite(measure):
            raise ValueError("box measure is not finite, outside the float64 range")
        return measure

    def contains(self, samples: ArrayLike) -> BoolArray:
        """Return the inclusive membership of each point, without violation scores.

        This is the membership part of :meth:`classify`. It computes no normalized violation, so a
        point far outside the box cannot raise the unit-coordinate error of :meth:`classify`.

        Parameters
        ----------
        samples : array_like
            Finite points with one sample per row and ``dimension`` columns.

        Returns
        -------
        numpy.ndarray
            One bool per row. A zero-dimensional box contains every row.

        Raises
        ------
        ValueError
            The samples are not a finite real matrix, or their width differs from :attr:`dimension`.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match box dimension")
        return np.all((points >= self.lower) & (points <= self.upper), axis=1)

    def classify(self, samples: ArrayLike) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and the largest normalized violation of each point.

        The method form of :func:`points_in_box`, which documents the parameters and results.
        """

        return points_in_box(samples, self)

    def interpolate(self, unit_samples: ArrayLike) -> FloatArray:
        """Map unit coordinates to points inside the box.

        Parameters
        ----------
        unit_samples : array_like
            Finite coordinates with one sample per row and ``dimension`` columns, in ``[0, 1]``.

        Returns
        -------
        numpy.ndarray
            Points inside the box. A unit coordinate of 0 gives the lower bound exactly, and 1 gives
            the upper bound exactly. A fixed dimension gives its bound.

        Raises
        ------
        ValueError
            The samples are not finite, their width differs from :attr:`dimension`, or a coordinate
            lies outside ``[0, 1]``.

        Notes
        -----
        Dimensions with same-sign bounds use ``lower + u * (upper - lower)``, whose side length
        cannot overflow; opposite-sign dimensions use the convex combination. The end points are
        assigned exactly afterward, because ``lower + 0 * length`` gives ``+0.0`` for a lower
        bound of ``-0.0``, and ``lower + length`` can differ from ``upper`` by rounding.
        """

        unit = as_samples(unit_samples, name="unit_samples")
        if unit.shape[1] != self.dimension or np.any(unit < 0.0) or np.any(unit > 1.0):
            raise ValueError("unit_samples must have box width and lie in [0, 1]")
        same_sign = ((self.lower >= 0.0) & (self.upper >= 0.0)) | (
            (self.lower <= 0.0) & (self.upper <= 0.0)
        )
        if np.all(same_sign):
            result = self.lower + unit * (self.upper - self.lower)
        else:
            result = (1.0 - unit) * self.lower + unit * self.upper
            if np.any(same_sign):
                result[:, same_sign] = self.lower[same_sign] + unit[:, same_sign] * (
                    self.upper[same_sign] - self.lower[same_sign]
                )
        np.copyto(result, self.lower, where=unit == 0.0)
        np.copyto(result, self.upper, where=unit == 1.0)
        fixed = self.lower == self.upper
        if np.any(fixed):
            result[:, fixed] = self.lower[fixed]
        return np.asarray(result, dtype=np.float64)

    def unit_coordinates(self, samples: ArrayLike) -> FloatArray:
        """Map points to unit coordinates of the box.

        A nonfixed dimension maps to ``(x - lower) / (upper - lower)``, the inverse of
        :meth:`interpolate`. A fixed dimension has no scale to invert, so it maps to 0 when the
        coordinate equals the bound and to ``+inf`` otherwise.

        Parameters
        ----------
        samples : array_like
            Finite points with one sample per row and ``dimension`` columns. Points outside the box
            are valid and give coordinates outside ``[0, 1]``.

        Returns
        -------
        numpy.ndarray
            Unit coordinates with the shape of ``samples``.

        Raises
        ------
        ValueError
            The sample width does not match, or a coordinate of a nonfixed dimension is not finite.
            This happens only for a point far outside the box.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match box dimension")
        return _unit_coordinates(self, points)

    def grown(self, design_space: Box, growth_rate: float) -> Box:
        """Return the box grown inside ``design_space``; the method form of :func:`grow_box`."""

        return grow_box(self, design_space, growth_rate)

    def as_array(self) -> FloatArray:
        """Return a new writable ``(2, dimension)`` matrix: ``lower`` row, then ``upper`` row."""

        return np.vstack((self.lower, self.upper))


def points_in_box(samples: ArrayLike, box: Box) -> tuple[BoolArray, FloatArray]:
    """Return inclusive box membership and the signed violation score of each point.

    Parameters
    ----------
    samples : array_like
        Finite matrix with shape ``(n_samples, box.dimension)``.
    box : Box
        Inclusive bounds.

    Returns
    -------
    inside : numpy.ndarray
        One bool per row; points on the boundary are inside.
    score : numpy.ndarray
        Largest signed bound violation of each row, normalized by the side length: at most 0
        inside and positive outside. A fixed dimension uses the plain distance (a scale of one). A
        zero-dimensional box contains every row and gives ``-inf``, because no bound can be
        violated.

    Raises
    ------
    ValueError
        The sample width does not match, or a point lies so far outside the box that its unit
        coordinate is not finite.
    """

    points = as_samples(samples)
    if points.shape[1] != box.dimension:
        raise ValueError("sample width must match box dimension")
    if box.dimension == 0:
        return np.ones(points.shape[0], dtype=np.bool_), np.full(points.shape[0], -np.inf)
    inside = np.all((points >= box.lower) & (points <= box.upper), axis=1)
    unit = _unit_coordinates(box, points)
    lower_deficit, upper_deficit = -unit, unit - 1.0
    fixed = box.lower == box.upper
    if np.any(fixed):
        with np.errstate(over="ignore"):
            lower_deficit[:, fixed] = box.lower[fixed] - points[:, fixed]
            upper_deficit[:, fixed] = points[:, fixed] - box.upper[fixed]
    # One reduction over all deficits of a row keeps the sign of a zero score.
    score = np.max(np.concatenate((lower_deficit, upper_deficit), axis=1), axis=1)
    return np.asarray(inside, dtype=np.bool_), np.asarray(score, dtype=np.float64)


def _unit_coordinates(box: Box, points: FloatArray) -> FloatArray:
    """Map validated points to unit coordinates, as :meth:`Box.unit_coordinates` states.

    Parameters
    ----------
    box : Box
        Reference bounds.
    points : numpy.ndarray
        Finite float64 matrix with shape ``(n_samples, box.dimension)``.

    Returns
    -------
    numpy.ndarray
        New array of unit coordinates.

    Raises
    ------
    ValueError
        A coordinate of a nonfixed dimension is not finite. The message names the first such
        sample and dimension in row-major order.

    Notes
    -----
    When no dimension is fixed or has opposite-sign bounds, one whole-array expression computes
    the same values as the masked form, without the column selection.
    """
    fixed = box.upper == box.lower
    opposite = (box.lower < 0.0) & (box.upper > 0.0)
    # In nonfixed dimensions, an overflowing difference or quotient gives infinity; the
    # check below reports it.
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.any(fixed | opposite):
            result = (points - box.lower) / (box.upper - box.lower)
        else:
            ordinary = ~fixed & ~opposite
            result = np.empty(points.shape, dtype=np.float64)
            result[:, ordinary] = (points[:, ordinary] - box.lower[ordinary]) / (
                box.upper[ordinary] - box.lower[ordinary]
            )
            if np.any(opposite):
                # Divide by the largest bound magnitude before subtracting, so the width
                # stays finite for opposite-sign bounds near the float64 limit.
                scale = np.maximum(np.abs(box.lower[opposite]), np.abs(box.upper[opposite]))
                scaled_lower = box.lower[opposite] / scale
                result[:, opposite] = (points[:, opposite] / scale - scaled_lower) / (
                    box.upper[opposite] / scale - scaled_lower
                )
            if np.any(fixed):
                result[:, fixed] = np.where(points[:, fixed] == box.lower[fixed], 0.0, np.inf)
    finite = np.isfinite(result) | fixed
    if not np.all(finite):
        sample, dimension = (int(index) for index in np.argwhere(~finite)[0])
        raise ValueError(
            f"unit coordinate {dimension} of sample {sample} is not finite, outside the "
            "supported domain"
        )
    return np.asarray(result, dtype=np.float64)


def bounding_boxes(samples: ArrayLike, labels: ArrayLike | None = None) -> tuple[Box, Box]:
    """Return the strict and the relaxed bounding box of the included samples.

    The strict box spans the included samples. The relaxed box moves each face of the strict box
    outward to the nearest excluded sample that could block it. A sample can block a face only
    when its other coordinates lie inside the strict box, that is, when its projection onto the
    plane of the face lies inside the face.

    Parameters
    ----------
    samples : array_like
        Finite matrix with at least one row and one column, one sample per row.
    labels : array_like of bool, optional
        Inclusion mask, one bool per row. None includes all samples.

    Returns
    -------
    strict : Box
        Coordinate-wise extrema of the included samples.
    relaxed : Box
        Each strict face moved to the nearest excluded sample beyond it whose projection lies
        inside the face. Without such a sample, the face moves to the extremum of all samples.

    Raises
    ------
    ValueError
        The samples are not a finite matrix with at least one row and one column, the labels are
        not a bool vector with one entry per row, or no sample is included.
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
    included_points = points[included]
    strict = Box(np.min(included_points, axis=0), np.max(included_points, axis=0))
    relaxed_lower = np.empty(strict.dimension, dtype=np.float64)
    relaxed_upper = np.empty(strict.dimension, dtype=np.float64)
    data_lower = np.min(points, axis=0)
    data_upper = np.max(points, axis=0)
    # The projection test needs membership only.
    outside = (points < strict.lower) | (points > strict.upper)
    # A row lies in the projection onto a face when no other coordinate leaves the strict
    # box. Its count of outside coordinates then equals 1 if this coordinate is outside and
    # 0 if it is not. One count per row replaces a column selection per dimension.
    outside_counts = np.count_nonzero(outside, axis=1)
    for dimension in range(strict.dimension):
        in_projection = outside_counts == outside[:, dimension]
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
    """Grow a box by a fraction of the design-space side lengths, inside the design space.

    Each face moves outward by ``growth_rate`` times the design-space side length of its
    dimension. Bounds outside the design space are clipped to it. Every dimension therefore grows
    by the same fraction of its design-space range.

    Parameters
    ----------
    box, design_space : Box
        Box to grow and the containing box, with equal dimensions. ``box`` must lie inside
        ``design_space``.
    growth_rate : float
        Nonnegative, finite fraction of each design-space side length.

    Returns
    -------
    Box
        New grown box. A rate of 0 returns a copy of ``box``. A rate of 1 or more returns a copy of
        ``design_space``. Fixed dimensions of ``design_space`` stay fixed.

    Raises
    ------
    ValueError
        The dimensions differ, ``growth_rate`` is negative or not finite, or ``box`` is not inside
        ``design_space``.

    Notes
    -----
    The faces move in unit coordinates of ``design_space``, where every side length is one, and
    then map back with :meth:`Box.interpolate`. Both maps accept any finite bounds, so a design
    space whose side length overflows is valid.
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
    # Move the faces in unit coordinates, where each design-space side length is one.
    unit_bounds = design_space.unit_coordinates(box.as_array())
    unit_bounds[0] -= growth_rate
    unit_bounds[1] += growth_rate
    grown = design_space.interpolate(np.clip(unit_bounds, 0.0, 1.0))
    lower = np.maximum(grown[0], design_space.lower)
    upper = np.minimum(grown[1], design_space.upper)
    return Box(lower, upper)


def box_measure(
    box: Box,
    *,
    factor: float = 1.0,
    weights: float | ArrayLike = 1.0,
    reference_box: Box | None = None,
) -> float:
    """Return a scaled, weighted product of box side lengths without intermediate overflow.

    The measure is ``factor * prod((length_i / reference_length_i) ** weight_i)``. The module
    docstring explains the binary split that avoids intermediate overflow and underflow.

    Parameters
    ----------
    box : Box
        Box to measure. Every finite box is valid.
    factor : float, default=1.0
        Nonnegative, finite scale, such as a useful sample fraction.
    weights : float or array_like, default=1.0
        Positive, finite exponent of each side length: one scalar for all dimensions or one value
        per dimension.
    reference_box : Box, optional
        Box of equal dimension with positive side lengths. Each side length of ``box`` is divided
        by the matching reference side length, which gives a dimensionless relative measure. None
        keeps physical units.

    Returns
    -------
    float
        Measure in ``[0, +inf]``. A zero factor or a zero side length gives 0. A final measure
        above the float64 range gives ``+inf``, and a positive measure below it gives 0. A
        zero-dimensional box gives ``factor``. For ordinary boxes with unit weights and no
        reference box, the result equals the plain product ``factor * length_0 * length_1 * ...``
        bit for bit. A weight other than one changes the result by about 1e-15 relative to the
        plain power.

    Raises
    ------
    TypeError
        ``box`` or ``reference_box`` is not a :class:`Box`.
    ValueError
        ``factor`` is negative or not finite, a weight is not positive and finite, the weights do
        not broadcast to one value per dimension, ``reference_box`` has another dimension or a
        zero side length, or a weighted binary exponent is not finite.

    Notes
    -----
    A weight acts on the exponent: ``w * (log2(f) + e)`` splits into an integer part and a
    fraction ``2**(fractional part)``. A reference length divides the fraction and subtracts its
    exponent. A fixed reference box changes the units; it keeps the order of measures where both
    are representable.
    """

    if not isinstance(box, Box):
        raise TypeError("box must be a Box")
    factor_value = float(factor)
    if not math.isfinite(factor_value) or factor_value < 0.0:
        raise ValueError("factor must be nonnegative and finite")
    try:
        weight_values = np.broadcast_to(np.asarray(weights, dtype=np.float64), (box.dimension,))
    except ValueError as error:
        raise ValueError("weights must be a scalar or have one value per dimension") from error
    if np.any(~np.isfinite(weight_values)) or np.any(weight_values <= 0.0):
        raise ValueError("weights must be positive and finite")
    if reference_box is not None:
        if not isinstance(reference_box, Box):
            raise TypeError("reference_box must be a Box or None")
        if reference_box.dimension != box.dimension:
            raise ValueError("reference_box dimension must match box dimension")
        if np.any(reference_box.upper <= reference_box.lower):
            raise ValueError("reference_box side lengths must be positive")
    if factor_value == 0.0 or np.any(box.lower == box.upper):
        return 0.0
    fraction, exponent = math.frexp(factor_value)
    for dimension in range(box.dimension):
        width_fraction, width_exponent = _binary_side_length(
            float(box.lower[dimension]), float(box.upper[dimension])
        )
        if reference_box is not None:
            reference_fraction, reference_exponent = _binary_side_length(
                float(reference_box.lower[dimension]), float(reference_box.upper[dimension])
            )
            width_fraction, correction = math.frexp(width_fraction / reference_fraction)
            width_exponent += correction - reference_exponent
        weight = float(weight_values[dimension])
        if weight != 1.0:
            # Keep the exponent separate before the fractional power.
            weighted_exponent = weight * (math.log2(width_fraction) + width_exponent)
            if not math.isfinite(weighted_exponent):
                raise ValueError("a weighted side-length exponent is outside the float64 range")
            integer_exponent = math.floor(weighted_exponent)
            width_fraction = 2.0 ** (weighted_exponent - integer_exponent)
            width_exponent = integer_exponent
        # Renormalize the running fraction into [0.5, 1) and collect its exponent.
        fraction, correction = math.frexp(fraction * width_fraction)
        exponent += width_exponent + correction
    try:
        # A measure below the float64 range returns a subnormal number or zero.
        return math.ldexp(fraction, exponent)
    except OverflowError:
        return math.inf


def box_volumes(lower: ArrayLike, upper: ArrayLike, factors: ArrayLike = 1.0) -> FloatArray:
    """Return the scaled volumes of many boxes at once, each equal to :func:`box_measure`.

    Row ``i`` of ``lower`` and ``upper`` holds the bounds of box ``i``. Entry ``i`` equals
    ``box_measure(Box(lower[i], upper[i]), factor=factors[i])`` bit for bit, also for compensating
    wide and thin sides and for results outside the float64 range.

    Parameters
    ----------
    lower, upper : array_like
        Finite matrices with shape ``(n_boxes, dimension)`` and ``lower <= upper``.
    factors : float or array_like, default=1.0
        Nonnegative, finite real factors: one scalar for all boxes or one value per box. They are
        validated even when ``n_boxes`` is zero.

    Returns
    -------
    numpy.ndarray
        Volumes with shape ``(n_boxes,)``, in ``[0, +inf]``. A zero factor or a zero side length
        gives 0. A volume above the float64 range gives ``+inf``.

    Raises
    ------
    ValueError
        The bounds are not finite matrices of equal shape with ``lower <= upper``, or a factor is
        complex, negative, not finite, or does not broadcast to one value per box.

    Notes
    -----
    When every partial product ``factor * length_0 * ... * length_k`` of every box with a nonzero
    volume is a finite normal float64 number, the function returns the plain products. A product
    of normal numbers rounds the same significand at every power-of-two scale, so these products
    equal the binary-split results bit for bit. Otherwise every box takes the binary-split steps
    of :func:`box_measure`, on all boxes at once and in the same dimension order. Results below
    the normal range use :func:`math.ldexp`, because NumPy ``ldexp`` can round them differently.
    """

    lows = as_samples(lower, name="lower")
    highs = as_samples(upper, name="upper")
    if lows.shape != highs.shape or np.any(lows > highs):
        raise ValueError("lower and upper must have equal shapes with lower <= upper")
    raw_factors = as_float_array(factors, name="factors")
    # Check supplied values before an empty broadcast can erase an invalid scalar.
    if np.any(~np.isfinite(raw_factors)) or np.any(raw_factors < 0.0):
        raise ValueError("factors must be nonnegative and finite")
    scale = np.broadcast_to(raw_factors, (lows.shape[0],))
    zero = (scale == 0.0) | np.any(lows == highs, axis=1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # Column 0 holds the factor; the accumulation multiplies in dimension order.
        partial = np.multiply.accumulate(np.column_stack((scale, highs - lows)), axis=1)
    smallest_normal = np.finfo(np.float64).tiny
    largest = np.finfo(np.float64).max
    in_normal_range = np.all((partial >= smallest_normal) & (partial <= largest), axis=1)
    if np.all(zero | in_normal_range):
        volumes = partial[:, -1].copy()
        volumes[zero] = 0.0
        return volumes
    fraction, exponent = np.frexp(scale)
    exponent = exponent.astype(np.int64)
    with np.errstate(over="ignore", invalid="ignore"):
        # Split every side length into a binary fraction and an exponent.
        widths = highs - lows
        width_fractions, width_exponents = np.frexp(widths)
        width_exponents = width_exponents.astype(np.int64)
        overflow = ~np.isfinite(widths)
        if np.any(overflow):
            # Opposite-sign bounds farther apart than the float64 range: scale first.
            bound = np.maximum(np.abs(lows[overflow]), np.abs(highs[overflow]))
            scaled = highs[overflow] / bound - lows[overflow] / bound
            bound_fraction, bound_exponent = np.frexp(bound)
            scaled_fraction, scaled_exponent = np.frexp(scaled * bound_fraction)
            width_fractions[overflow] = scaled_fraction
            width_exponents[overflow] = scaled_exponent.astype(np.int64) + bound_exponent
        # Multiply the fractions in dimension order. A product of at most 512 fractions in
        # [0.5, 1) stays in the normal range, where a power-of-two scale leaves every rounding
        # unchanged, so one split per block of 512 dimensions gives the same fraction as a
        # split after every product.
        exponent += np.sum(width_exponents, axis=1)
        columns = width_fractions.T
        for start in range(0, columns.shape[0], 512):
            for column in columns[start : start + 512]:
                fraction = fraction * column
            fraction, correction = np.frexp(fraction)
            exponent += correction
        # A fraction in [0.5, 1) with an exponent above 1024 overflows to inf either way.
        normal = exponent > -1021
        volumes = np.empty_like(fraction)
        volumes[normal] = np.ldexp(
            fraction[normal], np.minimum(exponent[normal], 2048).astype(np.int32)
        )
    # NumPy can round a subnormal result differently from math.ldexp and can signal its
    # underflow, so math.ldexp, as in box_measure, forms the results below the normal range.
    for row in np.flatnonzero(~normal):
        volumes[row] = math.ldexp(float(fraction[row]), int(exponent[row]))
    volumes[zero] = 0.0
    return np.asarray(volumes, dtype=np.float64)


def _binary_side_length(lower: float, upper: float) -> tuple[float, int]:
    """Split the positive side length ``upper - lower`` into a binary fraction and an exponent.

    Parameters
    ----------
    lower, upper : float
        Finite bounds with ``lower < upper``.

    Returns
    -------
    fraction : float
        Binary fraction in ``[0.5, 1)``.
    exponent : int
        Integer exponent, so that ``upper - lower == fraction * 2**exponent`` up to one rounding of
        the side length. An overflowing side length of opposite-sign bounds uses the scaled width
        of the module docstring, and the exponent of the scale is added.
    """
    width = upper - lower
    if math.isfinite(width):
        return math.frexp(width)
    scale = max(abs(lower), abs(upper))
    scaled_width = upper / scale - lower / scale
    scale_fraction, scale_exponent = math.frexp(scale)
    width_fraction, width_exponent = math.frexp(scaled_width * scale_fraction)
    return width_fraction, width_exponent + scale_exponent
