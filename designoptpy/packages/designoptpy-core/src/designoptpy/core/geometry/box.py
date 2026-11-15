# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct finite, axis-aligned boxes and classify design points.

Each dimension has an inclusive lower and upper bound. Equal bounds fix that dimension.
Normalized violations compare distances with side lengths.

Supported numeric domain: every finite box. The maps between physical and unit
coordinates, the growth, and the measure act on any finite bounds. This holds also when the
side length upper - lower of opposite-sign bounds overflows. The forms are:

- Box.interpolate forms the convex combination (1 - u) * lower + u * upper for opposite-sign
  bounds.
- Box.unit_coordinates divides opposite-sign bounds and points by s = max(|lower|, |upper|)
  before the subtraction: (x/s - lower/s) / (upper/s - lower/s).
- grow_box moves the faces in unit coordinates of the design space and interpolates back.
- box_measure splits each side length into a binary fraction and an exponent, multiplies the
  fractions, and adds the exponents. Wide and thin sides then compensate without an
  intermediate overflow or underflow.

A query point far outside a box can still give a unit coordinate that is not finite. This
raises ValueError that names the sample and the dimension. Box.measure raises ValueError
when the final measure exceeds the float64 range. Box.lengths returns an infinite side
length when upper - lower overflows.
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
        """Validate bound vectors and store independent, read-only copies.

        No input arguments. The method reads ``lower`` and ``upper`` supplied to this box.

        Returns
        -------
        None
            The method stores finite real ``float64`` vectors of equal length. Invalid vectors
            or any ``lower > upper`` pair raise ``ValueError``.

        Notes
        -----
        Each pair bounds one coordinate. Equal bounds fix that coordinate, and empty vectors
        define a zero-dimensional box. Independent copies prevent later input writes from
        changing the geometry.
        """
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

        No input arguments.

        Returns
        -------
        int
            Nonnegative number of entries in each bound vector. Empty vectors give zero.
        """

        return int(self.lower.size)

    @property
    def lengths(self) -> FloatArray:
        """Return nonnegative side lengths calculated as ``upper - lower``.

        No input arguments.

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

        No input arguments.

        A fixed dimension has zero side length, so its box has zero measure. A box without
        dimensions has the empty product one.

        Returns
        -------
        float
            Product of all side lengths, from :func:`box_measure`. Side lengths that
            compensate, such as 1e-200 and 1e200, give their finite product. A product below
            the float64 range returns zero.

        Raises
        ------
        ValueError
            If the final product exceeds the float64 range, about 1.8e308.
        """

        measure = box_measure(self)
        if not math.isfinite(measure):
            raise ValueError("box measure is not finite, outside the float64 range")
        return measure

    def contains(self, samples: ArrayLike) -> BoolArray:
        """Return inclusive membership of each point, without violation scores.

        A point is inside when every coordinate lies between its lower and upper bound, bounds
        included. This is the membership part of :meth:`classify`. It computes no normalized
        violation, so a point far outside the box cannot raise the score-range error of
        :meth:`classify`.

        Parameters
        ----------
        samples : array_like
            Finite points stored with one sample per row with ``dimension`` columns.

        Returns
        -------
        numpy.ndarray
            Boolean membership vector with one entry per row. A box without dimensions
            contains every row.

        Raises
        ------
        ValueError
            If the samples are not a finite real matrix or their width differs from
            :attr:`dimension`.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match box dimension")
        return np.all((points >= self.lower) & (points <= self.upper), axis=1)

    def classify(self, samples: ArrayLike) -> tuple[BoolArray, FloatArray]:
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

    def interpolate(self, unit_samples: ArrayLike) -> FloatArray:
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
        ``(1 - u) * lower + u * upper``. Each form is computed only when a dimension uses it.
        The end points are then assigned exactly: ``lower + 0 * length`` gives ``+0.0`` for a
        lower bound of ``-0.0``, and ``lower + length`` can differ from ``upper`` by rounding.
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
            If the sample width does not match, or if a coordinate of a nonfixed dimension is
            not finite. This happens only for a point far outside the box.

        Notes
        -----
        Dimensions whose bounds have the same sign use ``(x - lower) / (upper - lower)``; their
        side length cannot overflow. Opposite-sign dimensions first divide the bounds and the
        point by ``s = max(|lower|, |upper|)``. The map is then
        ``(x / s - lower / s) / (upper / s - lower / s)``. The scaled width lies in ``(0, 2]``,
        so finite bounds such as ``-1e308`` and ``1e308`` do not give an infinite width. This
        form is the exact counterpart of the convex combination in :meth:`interpolate`.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match box dimension")
        return _unit_coordinates(self, points)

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

        No input arguments.

        Returns
        -------
        numpy.ndarray
            Newly allocated ``(2, dimension)`` matrix whose first row is ``lower`` and
            second row is ``upper``. Values remain finite, including fixed coordinates.
        """

        return np.vstack((self.lower, self.upper))


def points_in_box(samples: ArrayLike, box: Box) -> tuple[BoolArray, FloatArray]:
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
        If the sample width does not match. Also if :meth:`Box.unit_coordinates` raises for a
        point so far outside the box that its unit coordinate is not finite.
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
    # One reduction over all deficits of a row keeps the sign of a zero score as before.
    score = np.max(np.concatenate((lower_deficit, upper_deficit), axis=1), axis=1)
    return np.asarray(inside, dtype=np.bool_), np.asarray(score, dtype=np.float64)


def _unit_coordinates(box: Box, points: FloatArray) -> FloatArray:
    """Map validated physical coordinates to normalized box coordinates.

    :meth:`Box.unit_coordinates` and :func:`points_in_box` validate the points once and
    then call this function.

    Parameters
    ----------
    box : Box
        Reference bounds.
    points : numpy.ndarray
        Finite ``float64`` matrix of shape ``(n_samples, box.dimension)``.

    Returns
    -------
    numpy.ndarray
        Newly allocated unit coordinates, as :meth:`Box.unit_coordinates` states.

    Raises
    ------
    ValueError
        If a coordinate of a nonfixed dimension is not finite. The message names the first
        such sample and dimension in row-major order.

    Notes
    -----
    Each dimension uses one of three forms: the ordinary quotient
    ``(x - lower) / (upper - lower)``, the scaled quotient of opposite-sign bounds, or the
    zero-or-infinity rule of a fixed dimension. When every dimension is ordinary, one
    whole-array expression computes the same values as the masked form, without the
    column selection.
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
        project inside the strict box. Data extrema are used when no such point exists.

    Raises
    ------
    ValueError
        If the samples are not a finite nonempty matrix with at least one column. Also if the
        labels are not one Boolean per row, or no sample is included.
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
    """Expand a box by a fraction of the containing design-space widths.

    Each face moves outward by ``growth_rate`` times the design-space side length of its
    dimension, independently for both faces. The function replaces any proposed bound outside
    the containing interval with that interval's nearest endpoint. This operation is clipping.
    It keeps the expanded box inside the design space.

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
        every face inside the design space at least to its design-space bound. Fixed
        dimensions of ``design_space`` stay fixed.

    Raises
    ------
    ValueError
        If the dimensions differ, ``growth_rate`` is invalid, or ``box`` leaves
        ``design_space``.

    Notes
    -----
    The growth runs in unit coordinates of ``design_space``, where every side length is one:

    1. The function maps the box bounds to unit coordinates with :meth:`Box.unit_coordinates`.
    2. It subtracts ``growth_rate`` from the lower bounds and adds it to the upper bounds.
    3. It clips the unit bounds to ``[0, 1]``.
    4. It maps back with :meth:`Box.interpolate` and clips to the physical design-space bounds.

    A face that moves by ``growth_rate`` in unit coordinates moves by ``growth_rate`` times
    the design-space side length in physical coordinates. Every variable therefore grows by
    the same relative amount. Both maps act on any finite bounds, so a design space whose
    side length ``upper - lower`` overflows is valid.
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

    The measure is ``factor * prod((length_i / reference_length_i) ** weight_i)``. Each side
    length is ``upper_i - lower_i``. Without ``reference_box``, every reference length is one,
    so the measure has physical units. The result is zero for a zero factor or a zero side
    length. It is infinite only when the final measure exceeds the float64 range, and zero
    when a positive final measure falls below that range. Intermediate products never
    overflow or underflow.

    Parameters
    ----------
    box : Box
        Box to measure. Every finite box is valid.
    factor : float, default=1.0
        Nonnegative finite scale, such as a useful sample fraction.
    weights : float or array_like, default=1.0
        Positive finite exponent of each side length: one scalar for every dimension or one
        value per dimension.
    reference_box : Box, optional
        Box of equal dimension with positive side lengths. Each side length of ``box`` is
        divided by the matching reference side length, which gives a dimensionless relative
        measure. ``None`` keeps physical units.

    Returns
    -------
    float
        Nonnegative measure in ``[0, +inf]``. A box without dimensions returns ``factor``,
        the factor times the empty product one.

    Raises
    ------
    TypeError
        If ``box`` or ``reference_box`` is not a :class:`Box`.
    ValueError
        If ``factor`` is negative or not finite, or a weight is not positive and finite. Also
        if the weights do not broadcast to one value per dimension. Also if ``reference_box``
        has another dimension or a zero side length, or a weighted binary exponent is not
        finite.

    Notes
    -----
    Each positive side length splits into a binary fraction ``f`` in ``[0.5, 1)`` and an
    integer exponent ``e``, so that ``length = f * 2**e`` (:func:`math.frexp`). The function
    multiplies the fractions and adds the exponents. After each product it splits the
    fraction again, so the running fraction stays in ``[0.5, 1)``. Wide and thin side lengths,
    such as 1e-200 and 1e200, therefore compensate each other without an intermediate
    overflow or underflow. The final :func:`math.ldexp` is exact unless the result is
    subnormal or out of range. For ordinary boxes and unit weights, every step is exact except
    the fraction product, which rounds as the plain product does. The result then equals the
    sequential plain product ``factor * length_0 * length_1 * ...`` bit for bit.

    A side length of opposite-sign bounds can overflow. Its bounds are then first divided by
    ``s = max(|lower|, |upper|)``. The length is ``(upper / s - lower / s) * s``, and the
    factor ``s`` joins the binary split. A weight other than one acts on the exponent:
    ``w * (log2(f) + e)`` splits into an integer part and a fraction ``2**(fractional part)``.
    This step changes the result at about 1e-15 relative to the plain power. A reference
    length divides the fraction and subtracts its exponent. Fixed reference scaling changes
    units; it preserves the order of measures where both remain representable.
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

    Row ``i`` of ``lower`` and ``upper`` holds the bounds of box ``i``. The result is
    ``factors[i] * prod(upper[i] - lower[i])``, computed with the binary fraction and exponent
    steps of :func:`box_measure` with unit weights and no reference box. Each entry therefore
    equals ``box_measure(Box(lower[i], upper[i]), factor=factors[i])`` bit for bit, also for
    compensating wide and thin sides and for results outside the float64 range.

    Parameters
    ----------
    lower, upper : array_like
        Finite matrices of shape ``(n_boxes, dimension)`` with ``lower <= upper``.
    factors : float or array_like, default=1.0
        Real, nonnegative finite factors: one scalar for every box or one value per box.
        Factors must be valid even when ``n_boxes`` is zero.

    Returns
    -------
    numpy.ndarray
        Volumes with shape ``(n_boxes,)`` in ``[0, +inf]``. A zero factor or a zero side length
        gives zero. A volume above the float64 range gives ``+inf``.

    Raises
    ------
    ValueError
        If the bounds are not finite matrices of equal shape with ``lower <= upper``, or a
        factor is complex, negative, not finite, or cannot broadcast to one value per box.

    Notes
    -----
    Box trimming measures every boundary move of one removal sample with this function. The
    loop runs over the dimensions in the order of :func:`box_measure`. Every operation acts
    on all boxes at once, so the arithmetic and its rounding are the same as box by box. A
    result below the normal float64 range uses :func:`math.ldexp`, as :func:`box_measure` does,
    because NumPy ``ldexp`` can round such a result differently.

    Ordinary boxes take a shorter path. The function first forms the plain sequential product
    ``factor * length_0 * length_1 * ...``, one partial product per dimension. When every
    partial product of every box with a nonzero volume is a finite normal float64 number, it
    returns these products. A product of two normal numbers rounds the same significand at
    every power-of-two scale, so each partial product is the running binary fraction times an
    exact power of two. The plain products therefore equal the binary split results bit for
    bit. Any infinite side length, overflow, or partial product below the normal range sends
    every box through the binary split steps above.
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
    """Split the positive side length ``upper - lower`` into a binary fraction and exponent.

    Parameters
    ----------
    lower, upper : float
        Finite bounds with ``lower < upper``.

    Returns
    -------
    fraction : float
        Binary fraction in ``[0.5, 1)``.
    exponent : int
        Integer exponent, so that ``upper - lower == fraction * 2**exponent`` up to one
        rounding of the side length.

    Notes
    -----
    Opposite-sign bounds farther apart than about 1.8e308 give an infinite difference. Then
    both bounds are divided by ``s = max(|lower|, |upper|)`` first. The scaled width
    ``upper / s - lower / s`` lies in ``(0, 2]``, and the exponent of ``s`` is added.
    """
    width = upper - lower
    if math.isfinite(width):
        return math.frexp(width)
    scale = max(abs(lower), abs(upper))
    scaled_width = upper / scale - lower / scale
    scale_fraction, scale_exponent = math.frexp(scale)
    width_fraction, width_exponent = math.frexp(scaled_width * scale_fraction)
    return width_fraction, width_exponent + scale_exponent
