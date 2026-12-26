# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Cubic radial basis interpolation for a scalar response.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The interpolant adds an affine tail to a sum of cubed distances from
the sample points. Its weights w and tail coefficients b solve

    K w + P b = y,    P.T w = 0,

where K[i, j] = ||x_i - x_j||**3 and P has rows [1, x_i]. The second
condition removes affine trends from the radial weights. Distinct points
that span the design space give a unique solution. Nearly coincident
points can make the saddle-point system numerically singular.

A leave-one-out error is the observation minus the prediction after
removing that row. Changing observation i changes w[i] by the same
amount times diagonal entry i of the inverse system. Setting w[i] to
zero gives the fit without that point. Thus w[i] divided by the inverse
diagonal gives the error without a separate solve for every subset.
Near rank loss, this division amplifies roundoff. A direct refit then
checks whether the remaining points still determine a reliable model.

Examples
--------
>>> import numpy as np
>>> model = fit_radial_basis(np.array([[0.], [0.5], [1.]]), np.array([0., 1., 2.]))
>>> model.predict(np.array([[0.25]])).round(8)
array([0.5])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from designoptpy.core.arrays import FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class RadialBasis:
    """Fitted interpolant and signed leave-one-out errors, +inf for unavailable folds."""

    centers: FloatArray
    weights: FloatArray
    tail: FloatArray
    loo_errors: FloatArray

    def predict(self, points: FloatArray) -> FloatArray:
        """Return one prediction per row in the training coordinate system."""
        radial: FloatArray = cdist(points, self.centers) ** 3
        prediction: FloatArray = radial @ self.weights + points @ self.tail[1:] + self.tail[0]
        return prediction


def _solve_system(
    system: FloatArray, values: FloatArray
) -> tuple[FloatArray, FloatArray, float] | None:
    """Return centered coefficients, the observation inverse diagonal and the offset."""
    count = len(values)
    size = len(system)
    # Solve for the coefficients directly. The other columns give the inverse
    # for the condition estimate and the leave-one-out calculation.
    rhs = np.zeros((size, size + 1))
    # The intercept absorbs a common offset. Remove it before the solve to
    # keep roundoff on large constant values out of the leave-one-out errors.
    offset = float(np.clip(0.0, np.min(values), np.max(values)))
    rhs[:count, 0] = values - offset
    rhs[:, 1:] = np.eye(size)
    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(solution).all():
        return None
    inverse = solution[:, 1:]
    tolerance = size * np.finfo(float).eps
    with np.errstate(over="ignore"):
        condition = np.linalg.norm(system, 1) * np.linalg.norm(inverse, 1)
    if condition * tolerance >= 1:
        return None
    return solution[:, 0].copy(), inverse.diagonal()[:count].copy(), offset


def fit_radial_basis(points: FloatArray, values: FloatArray) -> RadialBasis | None:
    """Fit the interpolant and compute signed leave-one-out errors.

    Parameters
    ----------
    points : FloatArray, shape (m, d)
        Scaled finite designs in the free coordinates.
    values : FloatArray, shape (m,)
        Finite scalar observations.

    Returns
    -------
    RadialBasis or None
        None if the system is numerically singular or the coefficients overflow.
    """
    count, dimension = points.shape
    if count < dimension + 1 or not np.isfinite(values).all():
        return None

    size = count + dimension + 1
    system = np.zeros((size, size))
    affine = np.column_stack((np.ones(count), points))
    system[:count, :count] = cdist(points, points) ** 3
    system[:count, count:] = affine
    system[count:, :count] = affine.T
    solution = _solve_system(system, values)
    if solution is None:
        return None
    coefficients, diagonal, offset = solution
    weights, tail = coefficients[:count], coefficients[count:]
    with np.errstate(over="ignore"):
        tail[0] += offset
    if not np.isfinite(tail[0]):
        return None
    errors = np.full(count, np.inf)
    if count == dimension + 1:
        return RadialBasis(points.copy(), weights, tail, errors)

    # A row with leverage near one nearly determines an affine direction.
    # Switch to a refit before the ratio loses half its significant digits.
    basis, _ = np.linalg.qr(affine)
    leverage = np.sum(basis**2, axis=1)
    threshold = np.sqrt(size * np.finfo(float).eps)
    stable = (1 - leverage > threshold) & (diagonal > threshold)
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(weights, diagonal, out=errors, where=stable)
        for i in np.flatnonzero(~stable):
            keep = np.arange(size) != i
            refit = _solve_system(system[np.ix_(keep, keep)], values[keep[:count]])
            if refit is not None:
                # Restoring a large intercept before subtraction can erase the error.
                centered, _, fold_offset = refit
                errors[i] = (values[i] - fold_offset) - system[i, keep] @ centered
    errors[~np.isfinite(errors)] = np.inf
    return RadialBasis(points.copy(), weights, tail, errors)
