"""Evaluate planar projections and normalize bounded half-space geometry.

Membership tolerances use the products for each point and each plane. Reconstruction
uses unit-box coordinates and removes cuts satisfied throughout the box. Positive powers of
two preserve inequality signs while avoiding intermediate overflow. Unreliable projections remain
explicitly unavailable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box

from .._geometry_policy import GeometryUnavailableError

if TYPE_CHECKING:
    from .planar import PlanarCut


def _weighted_terms(
    left: FloatArray,
    right: FloatArray,
    direction: FloatArray,
    divisors: FloatArray | None = None,
) -> tuple[FloatArray, np.ndarray]:
    """Return scaled weighted differences and one binary exponent per row.

    Inputs are finite coordinates and a finite direction. The returned products
    equal ``(left - right) * direction / divisors / 2**exponent`` when divisors are supplied.
    Without divisors, omit that division. Splitting operands into
    binary mantissas avoids overflowing a difference or an intermediate product.
    A mantissa is the fractional factor in a number's power-of-two representation.
    Optional positive divisors scale each coordinate without first forming an
    overflowing reciprocal. Trimming uses these ratios before normalizing directions.

    Parameters
    ----------
    left, right : FloatArray
        Equal-shaped finite matrices with one vector per row.
    direction : FloatArray
        Finite weight vector with one entry per coordinate.
    divisors : FloatArray or None
        Optional positive coordinate scales.

    Returns
    -------
    tuple of numpy.ndarray and numpy.ndarray
        Scaled terms and aligned integer row exponents. Multiply each row by ``2**exponent``
        to recover its weighted differences within floating-point range.

    Raises
    ------
    GeometryUnavailableError
        Scaled products cannot be represented as finite values.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        difference = left - right
    extreme = ~np.isfinite(difference)
    difference = np.where(extreme, left / 2.0 - right / 2.0, difference)
    mantissa, exponent = np.frexp(difference)
    coefficient, coefficient_exponent = np.frexp(direction)
    exponent = exponent + coefficient_exponent + extreme.astype(int)
    products = mantissa * coefficient
    if divisors is not None:
        divisor_mantissa, divisor_exponent = np.frexp(divisors)
        products = products / divisor_mantissa
        exponent = exponent - divisor_exponent
    exponent = np.where(products != 0.0, exponent, -10_000)
    row_exponent = np.max(exponent, axis=1)
    row_exponent = np.where(row_exponent == -10_000, 0, row_exponent)
    with np.errstate(under="ignore"):
        scaled = np.ldexp(products, exponent - row_exponent[:, None])
    if np.any(~np.isfinite(scaled)):
        raise GeometryUnavailableError(
            "planar projection arithmetic is unavailable", status="arithmetic-unavailable"
        )
    return scaled, row_exponent


def _require_reliable_projection(left: FloatArray, right: FloatArray, terms: FloatArray) -> None:
    """Reject cancellation when a coordinate subtraction lost a nonzero operand.

    Large, unbalanced differences can round away an operand. If their weighted
    sum also cancels, its sign cannot certify membership or reconstructed geometry.
    Decisive projections remain valid. Ordinary on-plane cancellation with exact
    coordinate differences remains valid too.

    Parameters
    ----------
    left, right : FloatArray
        Equal-shaped coordinate matrices used in the subtraction.
    terms : FloatArray
        Aligned scaled weighted differences returned by :func:`_weighted_terms`.

    Raises
    ------
    GeometryUnavailableError
        A lost nonzero operand and cancellation prevent a reliable projection sign.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        difference = left - right
    lost = ((difference == left) & (right != 0.0)) | ((difference == -right) & (left != 0.0))
    cancellation = np.abs(np.sum(terms, axis=1)) <= (
        10.0 * np.finfo(float).eps * np.sum(np.abs(terms), axis=1)
    )
    if np.any(np.any(lost & (terms != 0.0), axis=1) & cancellation):
        raise GeometryUnavailableError(
            "planar projection loses coordinate information", status="arithmetic-unavailable"
        )


def planar_deficits(
    cuts: Sequence[PlanarCut], points: FloatArray, tolerance: float | None
) -> FloatArray:
    """Return signed, tolerance-adjusted deficits for all point-plane pairs.

    Positive deficits identify excluded rows. An explicit tolerance uses projected
    plane coordinates. Otherwise each pair uses ten machine epsilons times its
    product magnitudes. Other rows and domain widths cannot change this tolerance.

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
        Matrix with shape ``(n_samples, n_cuts)``. Positive entries indicate exclusion.
        Infinite entries can retain a decisive sign; undefined projections raise an error.

    Raises
    ------
    GeometryUnavailableError
        Arithmetic cannot establish a reliable point-plane projection.
    """
    result = np.empty((points.shape[0], len(cuts)), dtype=float)
    for column, cut in enumerate(cuts):
        if points.shape[0] == 0:
            continue
        terms, exponent = _weighted_terms(
            np.broadcast_to(cut.anchor, points.shape), points, cut.direction
        )
        _require_reliable_projection(np.broadcast_to(cut.anchor, points.shape), points, terms)
        with np.errstate(over="ignore", under="ignore"):
            allowance = (
                10.0 * np.finfo(float).eps * np.sum(np.abs(terms), axis=1)
                if tolerance is None
                else np.ldexp(np.full(points.shape[0], tolerance), -exponent)
            )
            result[:, column] = np.ldexp(np.sum(terms, axis=1) - allowance, exponent)
    if np.any(np.isnan(result)):
        raise GeometryUnavailableError(
            "planar projection arithmetic is unavailable", status="arithmetic-unavailable"
        )
    return result


def unit_directions(vectors: FloatArray) -> FloatArray:
    """Normalize finite row vectors without an absolute small-vector cutoff.

    Zero rows remain zero. Scaling by each row's largest magnitude prevents
    norm overflow and prevents a change of physical units from stopping growth.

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


def displacement_directions(points: FloatArray, center: FloatArray) -> FloatArray:
    """Return unit physical directions from a center toward sample rows.

    Parameters
    ----------
    points : FloatArray
        Finite matrix with shape ``(n_samples, dimension)``.
    center : FloatArray
        Finite center vector with shape ``(dimension,)``.

    Returns
    -------
    FloatArray
        Equal-shaped unit directions. Rows at the center remain zero.

    Notes
    -----
    Binary scaling forms differences before Euclidean normalization.
    This avoids an overflowing physical displacement from stopping growth.
    """
    if not points.shape[0]:
        return points.copy()
    terms, _ = _weighted_terms(points, np.broadcast_to(center, points.shape), np.ones(center.size))
    return unit_directions(terms)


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
        Projection or exponent alignment loses information needed by the proof.

    Notes
    -----
    A cut is redundant only if its smallest box projection satisfies its threshold.
    This removal proof uses no tolerance. Remaining inequalities use a positive common scale.
    """
    rows: list[FloatArray] = []
    thresholds: list[float] = []
    for cut in cuts:
        left = np.vstack((box.upper, cut.anchor, reference_box.upper))
        right = np.vstack((box.lower, origin, reference_box.lower))
        terms, exponents = _weighted_terms(left, right, cut.direction)
        _require_reliable_projection(left[1:2], right[1:2], terms[1:2])
        common = int(np.max(exponents))
        with np.errstate(under="ignore"):
            aligned = np.ldexp(terms, exponents[:, None] - common)
        if np.any((terms != 0.0) & (aligned == 0.0)):
            raise GeometryUnavailableError(
                "planar normalization loses coordinate information", status="arithmetic-unavailable"
            )
        terms = aligned
        coefficients = terms[0, active]
        threshold = float(np.sum(terms[1]))
        reference = float(np.sum(np.abs(terms[2])))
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


def cut_restricts_box(cut: PlanarCut, box: Box) -> bool:
    """Return whether a cut can exclude a point from the closed box.

    Both partial exclusion and complete exclusion retain the cut. A cut proved
    satisfied throughout the box is redundant and returns false.

    Parameters
    ----------
    cut : PlanarCut
        Physical half-space to test.
    box : Box
        Closed box in the cut's coordinate order.

    Returns
    -------
    bool
        Whether the cut excludes any box point.

    Raises
    ------
    GeometryUnavailableError
        Bounded half-space arithmetic cannot certify the result.
    """
    matrix, _, empty = normalized_halfspaces(
        (cut,), box, box.lower, np.flatnonzero(box.lower < box.upper), 0.0, box
    )
    return empty or bool(matrix.shape[0])
