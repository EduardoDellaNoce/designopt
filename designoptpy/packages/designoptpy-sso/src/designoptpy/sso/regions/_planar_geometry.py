# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Planar projections, unit-box half-spaces, and face-limited growth steps.

A planar cut with anchor ``a`` and scaled inward direction ``w`` keeps the half-space
``x @ w >= a @ w``. The projection of a point ``x`` is ``(a - x) @ w``. It is positive on the
excluded side. The deficit is the projection minus a tolerance, so a positive deficit excludes
the point. The automatic tolerance is the rounding allowance ``K * eps * (|a - x| @ |w|)`` of
each point-plane pair, with the float64 machine epsilon ``eps`` and ``K = max(10, d + 2)`` for
``d`` coordinates.

The allowance covers the rounding error of the projection. Each of its ``d`` terms rounds once
in the difference and once in the product, and the sum adds ``d - 1`` roundings. The forward
error bound of such a sum is ``gamma_(d+1) * |a - x| @ |w|``, with
``gamma_n = n * u / (1 - n * u)`` and the unit roundoff ``u = eps / 2`` (Higham, *Accuracy and
Stability of Numerical Algorithms*, section 3.1). ``(d + 2) * eps`` exceeds ``gamma_(d+1)`` for
every ``d`` below ``2**50``. So a point on the plane, such as the anchor, or on its retained
side always has a nonpositive deficit. The threshold form ``a @ w - x @ w`` rounds two dot
products separately. Its error follows ``|a|`` and ``|x|`` instead of their difference, so it
could exclude the anchor.

A label must depend only on its own row and cut, in every batch. Exact proposal masks need this
property: the mask of a proposed cut must equal the later membership of that cut. A matrix
product can choose its summation order from the array shape, so one row could round differently
in two batches and change sign near zero. The projections therefore add their coordinate terms
one coordinate at a time, in coordinate order.

Reconstruction maps a box to the unit box ``[0, 1]^d`` with ``x = origin + width * u``. A cut
then reads ``(width * w) @ u >= (a - origin) @ w``. The cut is redundant when its smallest
projection over the unit box, the sum of its negative coefficients, reaches its threshold. This
proof uses no tolerance, so a removed cut cannot exclude any box point.

Growth moves each row along a ray in unit-box coordinates and stops the whole step at the first
face of the unit box. Per-coordinate clipping would stop the clipped coordinate while the others
continue, which bends the motion. Convex-hull, planar, and corner evidence share this ray rule.

The supported numeric domain is that of :mod:`designoptpy.sso.regions`. A projection or a
unit-box coefficient that is not finite raises :class:`GeometryUnavailableError` with status
``arithmetic-unavailable`` instead of giving a label.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.geometry import Box

from ..geometry_policy import GeometryUnavailableError

if TYPE_CHECKING:
    from .planar import PlanarCut

# A block of query rows holds one projection per row and cut. The block size bounds the
# temporary memory; it does not change any computed value.
_DEFICIT_BLOCK_ENTRIES = 1 << 16


def planar_rounding_factor(dimension: int) -> float:
    """Return the factor ``K = max(10, dimension + 2)`` of the rounding allowance.

    The module docstring derives the factor. ``dimension`` is the nonnegative coordinate count.
    """
    return float(max(10, dimension + 2))


def planar_deficits(
    cuts: Sequence[PlanarCut], points: FloatArray, tolerance: float | None
) -> FloatArray:
    """Return the deficits of every point-cut pair; a positive deficit excludes the point.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Half-spaces in the point coordinate order.
    points : FloatArray
        Finite matrix with shape ``(n_samples, dimension)``.
    tolerance : float | None
        Nonnegative tolerance subtracted from every projection. None subtracts the rounding
        allowance of each pair (see the module docstring).

    Returns
    -------
    FloatArray
        Finite matrix with shape ``(n_samples, n_cuts)``. Each entry depends only on its own
        row and cut, not on the other rows of the batch.

    Raises
    ------
    GeometryUnavailableError
        A projection or allowance is not finite (status ``arithmetic-unavailable``).
    """
    if not cuts:
        return np.empty((points.shape[0], 0), dtype=float)
    anchors = np.stack([cut.anchor for cut in cuts])
    directions = np.stack([cut.direction for cut in cuts])
    return stacked_planar_deficits(anchors, directions, points, tolerance)


def stacked_planar_deficits(
    anchors: FloatArray, directions: FloatArray, points: FloatArray, tolerance: float | None
) -> FloatArray:
    """Return the deficits of :func:`planar_deficits` for cuts given as stacked rows.

    A caller that holds the stacked cut matrices passes them directly, so a query does no
    per-cut work. The arithmetic and the summation order are those of :func:`planar_deficits`,
    so each deficit has the same bits.

    Parameters
    ----------
    anchors, directions : FloatArray, shape (n_cuts, dimension)
        Anchor and scaled inward direction of each cut, one cut per row.
    points : FloatArray
        Finite matrix with shape ``(n_samples, dimension)``.
    tolerance : float | None
        As in :func:`planar_deficits`.

    Returns
    -------
    FloatArray
        Finite matrix with shape ``(n_samples, n_cuts)``.

    Raises
    ------
    GeometryUnavailableError
        A projection or allowance is not finite (status ``arithmetic-unavailable``).
    """
    count, dimension = points.shape
    cut_count = anchors.shape[0]
    result = np.empty((count, cut_count), dtype=float)
    if not cut_count or not count:
        return result
    factor = planar_rounding_factor(dimension) * np.finfo(float).eps
    block_rows = max(1, _DEFICIT_BLOCK_ENTRIES // cut_count)
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, count, block_rows):
            rows = points[start : start + block_rows]
            projection = np.zeros((rows.shape[0], cut_count))
            magnitude = None if tolerance is not None else np.zeros_like(projection)
            # One work array holds the term of the current coordinate for every row and cut.
            term = np.empty_like(projection)
            # Add the coordinate terms in coordinate order, one coordinate at a time.
            for coordinate in range(dimension):
                # term = (a - x) * w for this coordinate.
                np.subtract(anchors[None, :, coordinate], rows[:, coordinate, None], out=term)
                term *= directions[:, coordinate]
                projection += term
                if magnitude is not None:
                    # |(a - x) * w| has the bits of |a - x| * |w|, because rounding to nearest
                    # is symmetric in the sign. So the magnitude reuses the rounded term.
                    np.abs(term, out=term)
                    magnitude += term
            if magnitude is None:
                assert tolerance is not None
                result[start : start + rows.shape[0]] = projection - tolerance
            else:
                result[start : start + rows.shape[0]] = projection - factor * magnitude
    if not np.all(np.isfinite(result)):
        raise GeometryUnavailableError(
            "planar projection is outside the floating-point range",
            status="arithmetic-unavailable",
        )
    return result


def unit_directions(vectors: FloatArray) -> FloatArray:
    """Scale each finite row vector to Euclidean length one; zero rows stay zero.

    Each row is divided by its largest magnitude before its Euclidean norm, so tiny and large
    finite rows keep their direction. No absolute cutoff treats a small row as zero.

    Parameters
    ----------
    vectors : FloatArray
        Finite matrix with one vector per row and at least one coordinate.

    Returns
    -------
    FloatArray
        Matrix of the same shape.

    Notes
    -----
    The prescaling also fixes the rounding of every growth and trimming direction. Removing it
    would change results inside the supported numeric domain too.
    """
    maximum = np.max(np.abs(vectors), axis=1, keepdims=True)
    scaled = np.divide(vectors, maximum, out=np.zeros_like(vectors), where=maximum > 0.0)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    return np.divide(scaled, norm, out=np.zeros_like(scaled), where=norm > 0.0)


def face_limited_steps(
    unit_points: FloatArray, directions: FloatArray, growth_rate: float
) -> FloatArray:
    """Return each growth step, limited by the first unit-box face along its ray.

    The step of row ``i`` is ``min(growth_rate, t_i)``, where ``t_i`` is the distance along
    ``directions[i]`` from ``unit_points[i]`` to the first face of ``[0, 1]^d``. A zero direction
    has no face and keeps the full step, which moves the row nowhere.

    Parameters
    ----------
    unit_points : FloatArray, shape (n_rows, dimension)
        Start points in unit-box coordinates, inside ``[0, 1]^d``.
    directions : FloatArray, shape (n_rows, dimension)
        Finite growth directions in unit-box coordinates, one per row.
    growth_rate : float
        Nonnegative requested step.

    Returns
    -------
    FloatArray, shape (n_rows,)
        Nonnegative steps. ``unit_points + steps[:, None] * directions`` stays in the unit box
        up to rounding, which the caller clips.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        distance: FloatArray = np.where(
            directions > 0,
            (1.0 - unit_points) / directions,
            np.where(directions < 0, -unit_points / directions, np.inf),
        )
    return np.minimum(growth_rate, np.min(distance, axis=1))


def normalized_halfspaces(
    cuts: Sequence[PlanarCut],
    box: Box,
    origin: FloatArray,
    active: np.ndarray,
    tolerance: float,
    reference_box: Box,
) -> tuple[FloatArray, FloatArray, bool]:
    """Return the nonredundant cuts as unit-box inequalities, or a certified-empty flag.

    Free coordinates map to ``[0, 1]`` over ``box``; fixed coordinates take their ``origin``
    value. The module docstring gives the mapping and the redundancy proof.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Physical half-spaces to reduce.
    box : Box
        Proposal bounds that map the free coordinates to ``[0, 1]``.
    origin : FloatArray
        Lower bounds of the free coordinates and values of the fixed coordinates.
    active : numpy.ndarray
        Integer indices of the free coordinates with positive width.
    tolerance : float
        Nonnegative relative allowance of a cut that is constant on the free coordinates.
        Such a cut excludes everything when its threshold exceeds ``tolerance`` times its
        projection scale over ``reference_box``.
    reference_box : Box
        Outer domain that gives the projection scale of a constant cut.

    Returns
    -------
    tuple[FloatArray, FloatArray, bool]
        Coefficient matrix, thresholds, and the empty flag. Each row states
        ``matrix @ u >= threshold`` and is divided, with its threshold, by their largest
        magnitude. A constant cut that excludes everything gives empty arrays and True.

    Raises
    ------
    GeometryUnavailableError
        A unit-box coefficient, threshold, or reference projection is not finite (status
        ``arithmetic-unavailable``).
    """
    widths = box.upper - box.lower
    reference_widths = reference_box.upper - reference_box.lower
    rows: list[FloatArray] = []
    thresholds: list[float] = []
    for cut in cuts:
        direction = cut.direction
        with np.errstate(over="ignore", invalid="ignore"):
            coefficients = (widths * direction)[active]
            threshold = float(np.sum((cut.anchor - origin) * direction))
            reference = float(np.sum(np.abs(reference_widths * direction)))
        if not (
            np.all(np.isfinite(coefficients)) and np.isfinite(threshold) and np.isfinite(reference)
        ):
            raise GeometryUnavailableError(
                "planar normalization is outside the floating-point range",
                status="arithmetic-unavailable",
            )
        if not np.any(coefficients):
            if threshold > tolerance * reference:
                return np.empty((0, active.size)), np.empty(0), True
            continue
        # The smallest projection over [0, 1] is the sum of negative coefficients.
        # This proof has no tolerance: a removed cut cannot exclude any box point.
        if float(np.sum(np.minimum(coefficients, 0.0))) >= threshold:
            continue
        scale = max(float(np.max(np.abs(coefficients))), abs(threshold))
        rows.append(coefficients / scale)
        thresholds.append(threshold / scale)
    return (
        np.asarray(rows, dtype=float).reshape(len(rows), active.size),
        np.asarray(thresholds),
        False,
    )


def cuts_restrict_box(anchors: FloatArray, directions: FloatArray, box: Box) -> BoolArray:
    """Return which cuts exclude at least one point of the closed box.

    A cut that the box satisfies everywhere is redundant and gets False. The test is that of
    :func:`normalized_halfspaces` with origin ``box.lower`` and zero tolerance. A cut constant on
    the box excludes every point when its threshold is positive, and no point otherwise.

    Parameters
    ----------
    anchors, directions : FloatArray, shape (n_cuts, dimension)
        Anchor and scaled inward direction of each half-space
        ``x @ direction >= anchor @ direction``, in the box coordinate order.
    box : Box
        Closed box in the same coordinate order.

    Returns
    -------
    BoolArray, shape (n_cuts,)
        True for each cut that excludes a box point.

    Raises
    ------
    GeometryUnavailableError
        The unit-box arithmetic is not finite (status ``arithmetic-unavailable``).

    Notes
    -----
    Each coefficient row is contiguous in memory before its sum, so NumPy adds its entries in
    the order of a one-row sum, and each answer equals the one-cut answer bit for bit. The row
    sums of a column-major matrix would use another order and could change a tie between the
    projection and the threshold.
    """
    active = np.flatnonzero(box.lower < box.upper)
    widths = box.upper - box.lower
    anchors = np.ascontiguousarray(anchors)
    directions = np.ascontiguousarray(directions)
    with np.errstate(over="ignore", invalid="ignore"):
        coefficients = np.ascontiguousarray((widths * directions)[:, active])
        thresholds = np.sum((anchors - box.lower) * directions, axis=1)
        reference = np.sum(np.abs(widths * directions), axis=1)
    if not (
        np.all(np.isfinite(coefficients))
        and np.all(np.isfinite(thresholds))
        and np.all(np.isfinite(reference))
    ):
        raise GeometryUnavailableError(
            "planar normalization is outside the floating-point range",
            status="arithmetic-unavailable",
        )
    constant = ~np.any(coefficients, axis=1)
    smallest = np.sum(np.minimum(coefficients, 0.0), axis=1)
    return np.asarray(np.where(constant, thresholds > 0.0, smallest < thresholds), dtype=bool)
