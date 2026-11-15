# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate planar projections, normalize bounded half-space geometry, and limit growth steps.

Membership tolerances use the products for each point and each plane. Each projection adds its
coordinate products in coordinate order, so a label depends only on its own row and plane, in
every batch. Reconstruction uses unit-box coordinates and removes cuts satisfied throughout the
box. Growth steps of hull, planar, and corner evidence stop at the first unit-box face along their
rays.

Supported numeric domain: ordinary engineering magnitudes in double precision. The formulas use
their plain form. A projection or normalized coefficient that is not finite raises
:class:`GeometryUnavailableError` with status ``arithmetic-unavailable`` instead of a label.
This finite check cannot detect precision loss in a finite result.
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
    """Return the factor ``K = max(10, dimension + 2)`` of the automatic planar allowance.

    The automatic membership allowance of a point and a plane is ``K * eps`` times the magnitude
    ``|a - x| @ |w|`` of the projection terms (see :func:`planar_deficits`).

    Parameters
    ----------
    dimension : int
        Nonnegative number of coordinates ``d`` of the projection.

    Returns
    -------
    float
        ``max(10, d + 2)``.

    Notes
    -----
    The projection ``sum((a_i - x_i) * w_i)`` rounds each of its ``d`` terms once in the
    difference and once in the product, and the sum adds ``d - 1`` roundings. The standard
    forward error bound of such a sum is ``gamma_(d+1) * |a - x| @ |w|``, with
    ``gamma_n = n * u / (1 - n * u)`` and the unit roundoff ``u = eps / 2`` (Higham, *Accuracy
    and Stability of Numerical Algorithms*, section 3.1). ``(d + 2) * eps = 2 * (d + 2) * u``
    exceeds ``gamma_(d+1)`` for every ``d`` below ``2**50``. So a point exactly on the plane, or
    on its retained side, always gets a nonpositive deficit. The floor 10 keeps the earlier
    allowance, and so the earlier labels, for ``d <= 8``.
    """
    return float(max(10, dimension + 2))


def planar_deficits(
    cuts: Sequence[PlanarCut], points: FloatArray, tolerance: float | None
) -> FloatArray:
    """Return signed, tolerance-adjusted deficits for all point-plane pairs.

    For a cut with anchor ``a`` and direction ``w``, the projection of a point ``x`` is
    ``(a - x) @ w``. It is positive on the excluded side of the plane. An explicit tolerance
    is subtracted from every projection. ``None`` subtracts the pair's own rounding allowance
    ``K * eps * (|a - x| @ |w|)``, where ``eps`` is the float64 machine epsilon and
    ``K = max(10, d + 2)`` for ``d`` coordinates (:func:`planar_rounding_factor`).

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Half-spaces in the point coordinate order.
    points : FloatArray
        Finite matrix with shape ``(n_samples, dimension)``.
    tolerance : float or None
        Nonnegative additive projection tolerance. ``None`` selects pairwise rounding allowances.

    Returns
    -------
    FloatArray
        Finite matrix with shape ``(n_samples, n_cuts)``. Positive entries indicate exclusion.

    Raises
    ------
    GeometryUnavailableError
        A projection or allowance is not finite. Its status is ``arithmetic-unavailable``.

    Notes
    -----
    The allowance covers the rounding error of the pair's differences, products, and sum, for
    every coordinate count (see :func:`planar_rounding_factor`). An on-plane point, such as the
    cut anchor itself, then stays inside. The equivalent threshold form ``a @ w - x @ w`` rounds
    two dot products separately. Its error follows ``|a|`` and ``|x|`` instead of their
    difference, so it can exclude the anchor. Other query rows and domain widths cannot change
    a pair's allowance.

    The projection and the allowance add their coordinate terms one coordinate at a time, in
    coordinate order. A matrix product can choose its summation order from the array shape, so
    one row could round differently in two calls with other rows and flip a sign near zero.
    The fixed order makes each deficit a property of its own row and cut, so a label does not
    depend on the batch. Exact proposal masks need this property: each mask of a proposed cut
    must equal the membership of that cut later, in any batch. Each pass over a coordinate
    updates every row and cut of a block at once (vectorization). The function processes rows
    in blocks of about 65,536 row-cut pairs, so the temporary memory stays bounded.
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

    A caller that holds the cut matrices, such as a region that stacks its cuts once, passes
    them directly, so a query does no per-cut work before the coordinate loop. The arithmetic
    and the summation order are those of :func:`planar_deficits`, so each deficit has the same
    bits.

    Parameters
    ----------
    anchors, directions : FloatArray, shape (n_cuts, dimension)
        Anchor and scaled inward direction of each cut, one cut per row.
    points : FloatArray
        Finite matrix with shape ``(n_samples, dimension)``.
    tolerance : float or None
        Nonnegative additive projection tolerance. ``None`` selects pairwise rounding allowances.

    Returns
    -------
    FloatArray
        Finite matrix with shape ``(n_samples, n_cuts)``. Positive entries indicate exclusion.

    Raises
    ------
    GeometryUnavailableError
        A projection or allowance is not finite. Its status is ``arithmetic-unavailable``.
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
    """Normalize finite row vectors without an absolute small-vector cutoff.

    Zero rows remain zero. Each row is divided by its largest magnitude before its
    Euclidean norm. This step keeps tiny and large finite rows from losing their
    direction. It also fixes the rounding of every growth and trimming direction,
    so removing it would change in-domain results.

    Parameters
    ----------
    vectors : FloatArray
        Finite matrix with one vector per row and at least one coordinate.

    Returns
    -------
    FloatArray
        Equal-shaped matrix. Nonzero rows have Euclidean length one.
    """
    maximum = np.max(np.abs(vectors), axis=1, keepdims=True)
    scaled = np.divide(vectors, maximum, out=np.zeros_like(vectors), where=maximum > 0.0)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    return np.divide(scaled, norm, out=np.zeros_like(scaled), where=norm > 0.0)


def face_limited_steps(
    unit_points: FloatArray, directions: FloatArray, growth_rate: float
) -> FloatArray:
    """Return each growth step, limited by the first unit-box face along its ray.

    A row starts at ``unit_points[i]`` and moves along ``directions[i]`` in unit-domain
    coordinates. Its step is ``min(growth_rate, t_i)``, where ``t_i`` is the distance along the
    ray to the first face of the unit box ``[0, 1]^d``. A zero direction has no face and keeps
    the full step, which moves the row nowhere.

    Parameters
    ----------
    unit_points : FloatArray, shape (n_rows, dimension)
        Start points in unit-domain coordinates, inside ``[0, 1]^d``.
    directions : FloatArray, shape (n_rows, dimension)
        Finite growth directions in unit-domain coordinates, one per row.
    growth_rate : float
        Nonnegative requested step.

    Returns
    -------
    FloatArray, shape (n_rows,)
        Nonnegative steps. ``unit_points + steps[:, None] * directions`` stays in the unit box
        up to rounding, which the caller clips.

    Notes
    -----
    Per-coordinate clipping of a full step would bend the motion of a row that reaches a face:
    the clipped coordinate stops and the others continue. Stopping the whole step at the first
    face keeps the moved row on its own ray. Convex-hull vertices, planar evidence, and corner
    evidence share this ray rule.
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
    """Return nonredundant unit-box inequalities and a certified-empty flag.

    ``origin`` supplies lower bounds for free coordinates and values for fixed
    coordinates. ``active`` selects free coordinates with nonzero width. Rows
    encode ``matrix @ unit_point >= threshold``. Constant rows use the reference
    box's projection scale when checking the requested plane tolerance. Bounds
    receive a separate machine-precision tolerance in reconstruction.

    Parameters
    ----------
    cuts : sequence of PlanarCut
        Physical half-spaces to reduce.
    box : Box
        Proposal bounds used to map free coordinates into ``[0, 1]``.
    origin : FloatArray
        Lower endpoints for free coordinates and prescribed values for fixed coordinates.
    active : numpy.ndarray
        Integer indices of free coordinates with positive proposal width.
    tolerance : float
        Nonnegative relative allowance for constant-plane contradictions.
    reference_box : Box
        Outer domain supplying the constant-plane projection scale.

    Returns
    -------
    tuple of numpy.ndarray, numpy.ndarray, and bool
        Coefficient matrix, thresholds, and completed-empty flag. Each matrix row defines
        ``matrix @ unit_point >= threshold``. A constant contradiction returns empty arrays
        and true.

    Raises
    ------
    GeometryUnavailableError
        A unit-box coefficient, threshold, or reference projection is not finite.
        Its status is ``arithmetic-unavailable``.

    Notes
    -----
    Substitute ``x = origin + width * u`` into ``x @ w >= anchor @ w``. The unit point
    ``u`` then satisfies ``(width * w) @ u >= (anchor - origin) @ w``.
    A cut is redundant only if its smallest box projection satisfies its threshold.
    This removal proof uses no tolerance. Remaining inequalities use a positive common scale.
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
    """Return which cuts can exclude a point from the closed box.

    Both partial exclusion and complete exclusion retain the cut. A cut proved satisfied
    throughout the box is redundant and gets false.

    Parameters
    ----------
    anchors, directions : FloatArray, shape (n_cuts, dimension)
        Anchor and scaled inward direction of each physical half-space
        ``x @ direction >= anchor @ direction``, in the box coordinate order.
    box : Box
        Closed box in the same coordinate order.

    Returns
    -------
    BoolArray, shape (n_cuts,)
        Whether each cut excludes any box point.

    Raises
    ------
    GeometryUnavailableError
        Bounded half-space arithmetic is outside the floating-point range.

    Notes
    -----
    Each row repeats the arithmetic of :func:`normalized_halfspaces` for one cut with origin
    ``box.lower`` and zero tolerance. With ``x = lower + width * u``, the cut reads
    ``(width * w) @ u >= (anchor - lower) @ w`` on the unit box. A cut constant on the box
    excludes every point when its threshold is positive and no point otherwise. Any other cut
    excludes no point exactly when its smallest box projection, the sum of its negative
    coefficients, reaches its threshold. Each row is contiguous in memory before its sum, so
    NumPy adds its entries in the order of a one-row sum, and each answer is the one-cut
    answer bit for bit. A column-indexed matrix is column-major; its row sums would add the
    entries in another order and could change a tie between the projection and the threshold.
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
