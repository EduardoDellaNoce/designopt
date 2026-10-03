"""Explore ellipse requirements and distances defining spherical regions.

These dimensionless geometric models illustrate how numerical requirements
classify designs, without attaching a mechanical interpretation to them.
Run this file to print ellipse scores and distances for small sample sets.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import cast

import numpy as np

from designopt.core.arrays import (
    FloatArray,
    as_samples,
)
from designopt.core.geometry import Ellipsoid, ellipse_2d


def two_ellipses_requirement_space(
    designs: object,
    system_parameters: object | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate overlapping performance and physical-feasibility ellipses.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        Two-dimensional design coordinates.
    system_parameters : array_like of shape (2, 5), optional
        One ellipse per row, encoded as ``[center_x, center_y, semi_axis_x,
        semi_axis_y, rotation_angle]``. The first row defines performance and
        the second physical feasibility. Angles are in radians. Defaults are
        ``[11, 5, 7, 2, 1.8]`` and ``[5, 6, 7, 2, 0.2]``.

    Returns
    -------
    performance : ndarray of shape (n_samples,)
        Normalized performance ellipse score.
    physical_feasibility : ndarray of shape (n_samples,)
        Normalized catalogue/physical ellipse score.

    Raises
    ------
    ValueError
        If designs or parameters have invalid dimensions or contain non-finite
        values.

    Notes
    -----
    A score no greater than one denotes membership in the corresponding
    ellipse. Keeping the two scores separate supports Omega requirement-space
    studies of performance goodness versus physical feasibility.
    """

    samples = as_samples(designs, name="designs")
    if samples.shape[1] != 2:
        raise ValueError("designs must have two columns")
    parameters = (
        np.array([[11.0, 5.0, 7.0, 2.0, 1.8], [5.0, 6.0, 7.0, 2.0, 0.2]])
        if system_parameters is None
        else as_samples(system_parameters, name="system_parameters")
    )
    if parameters.shape != (2, 5) or np.any(~np.isfinite(parameters)):
        raise ValueError("system_parameters must be a finite 2-by-5 matrix")
    performance = cast(
        Ellipsoid, ellipse_2d(parameters[0, :2], parameters[0, 2:4], float(parameters[0, 4]))
    ).normalized_radius_squared(samples)
    feasibility = cast(
        Ellipsoid, ellipse_2d(parameters[1, :2], parameters[1, 2:4], float(parameters[1, 4]))
    ).normalized_radius_squared(samples)
    return np.asarray(performance, dtype=np.float64), np.asarray(feasibility, dtype=np.float64)


def distance_to_centers(designs: object, centers: object | None = None) -> FloatArray:
    """Compute the Euclidean distance from every design to every center.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_variables)
        Sample-major design coordinates.
    centers : array_like of shape (n_centers, n_variables), optional
        Reference centers. If omitted, the origin is used as a single center.

    Returns
    -------
    ndarray of shape (n_samples, n_centers)
        L2 distance from design row ``i`` to center row ``j`` at ``[i, j]``.

    Raises
    ------
    ValueError
        If designs/centers are not finite matrices with matching widths.

    Notes
    -----
    Applying lower and upper limits to a distance column creates spherical or
    hollow-spherical requirement regions.
    """

    samples = as_samples(designs, name="designs")
    reference = (
        np.zeros((1, samples.shape[1]), dtype=np.float64)
        if centers is None
        else as_samples(centers, name="centers")
    )
    if reference.shape[1] != samples.shape[1]:
        raise ValueError("centers must have the same number of columns as designs")
    return np.linalg.norm(samples[:, None, :] - reference[None, :, :], axis=2)


if __name__ == "__main__":
    performance, feasibility = two_ellipses_requirement_space([[11.0, 5.0], [5.0, 6.0]])
    print("ellipse performance scores:", performance)
    print("ellipse feasibility scores:", feasibility)
    print("distances to the origin:", distance_to_centers([[0.0, 0.0], [3.0, 4.0]]))
