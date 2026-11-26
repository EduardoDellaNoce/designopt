# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate ellipse scores and distances that define spherical requirement regions.

These dimensionless models show how numerical limits classify designs.
:func:`dimension_scaled_sphere` is a sphere benchmark whose largest box is the unit-width
cube ``[-0.5, 0.5]^n`` in every dimension ``n``, an analytical reference for box SSO.
A call of :func:`run`, and also direct execution, prints ellipse scores and distances for small
sample sets and evaluates the dimension-scaled sphere at three designs. It records this console
output in a new ``RESULTS/geometric_models/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The example draws
no figure.
"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    FloatArray,
    as_samples,
)
from designoptpy.core.geometry import ellipse_2d
from designoptpy.core.io import RunArchive


def two_ellipses_requirement_space(
    designs: ArrayLike,
    system_parameters: ArrayLike | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return performance and physical-feasibility scores from two overlapping ellipses.

    Translate and rotate each point into the ellipse's
    coordinates, then compute its squared normalized radius.
    A value no greater than one lies inside or on that ellipse.
    Separate scores permit different Omega rules for combining performance and physical feasibility.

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
        Squared normalized radius in the physical-feasibility ellipse.

    Raises
    ------
    ValueError
        If designs or parameters have invalid dimensions
        or contain NaN (not a number) or infinite values.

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
    performance = ellipse_2d(
        parameters[0, :2], parameters[0, 2:4], float(parameters[0, 4])
    ).normalized_radius_squared(samples)
    feasibility = ellipse_2d(
        parameters[1, :2], parameters[1, 2:4], float(parameters[1, 4])
    ).normalized_radius_squared(samples)
    return np.asarray(performance, dtype=np.float64), np.asarray(feasibility, dtype=np.float64)


def distance_to_centers(designs: ArrayLike, centers: ArrayLike | None = None) -> FloatArray:
    """Return every design's Euclidean distance to every reference center.

    Subtract each center from each design and take the vector norm.
    Distance limits define spherical or hollow-spherical requirement regions.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_variables)
        Design coordinates with one sample per row.
    centers : array_like of shape (n_centers, n_variables), optional
        Reference centers. If omitted, the origin is used as a single center.

    Returns
    -------
    ndarray of shape (n_samples, n_centers)
        Euclidean distance (L2 norm) from design row ``i`` to center row ``j`` at ``[i, j]``.

    Raises
    ------
    ValueError
        If designs/centers are not finite matrices with matching widths.

    Notes
    -----
    Insert a length-one axis, called a singleton dimension, in each input matrix.
    NumPy expands these compatible axes to pair every design with every center.
    This array-shape rule is broadcasting. The differences have shape
    ``(n_samples, n_centers, n_variables)`` before taking each coordinate-vector norm.
    Computing these pairs through array operations is vectorization.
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


def dimension_scaled_sphere(designs: ArrayLike) -> FloatArray:
    """Return the signed radial distance of each design to the sphere of radius ``sqrt(n) / 2``.

    The sphere is centered at the origin, and its radius grows with the number of variables
    ``n``, so that its largest axis-aligned box is the cube ``[-0.5, 0.5]^n`` in every
    dimension.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_variables)
        Design coordinates with one design per row; finite, with at least one column. The
        magnitudes must stay below about ``1e150``; larger magnitudes can overflow the squared
        norm to ``+inf``.

    Returns
    -------
    ndarray of shape (n_samples,)
        ``|x| - sqrt(n) / 2`` for each design ``x``, in ``[-sqrt(n) / 2, +inf)`` and in the
        units of the coordinates. A nonpositive value is inside or on the sphere. Zero rows
        give shape ``(0,)``.

    Raises
    ------
    ValueError
        If ``designs`` is not a finite matrix, or it has no column. With zero columns, the
        radius would be zero and every value a meaningless zero.

    Notes
    -----
    The largest axis-aligned box inside a centered sphere of radius ``R`` is a centered cube.
    Its corner lies on the sphere: for the side ``a``, ``n * (a / 2)^2 = R^2``, so
    ``a = 2R / sqrt(n)``. For example, ``n = 1`` gives ``a = 2R``, ``n = 2`` gives
    ``a = sqrt(2) R``, and ``n = 3`` gives ``a = sqrt(4 / 3) R``. The radius ``R = sqrt(n) / 2``
    gives ``a = 1``: the largest box is ``[-0.5, 0.5]^n``, with volume 1, in every dimension.
    The function is therefore an analytical reference for box SSO: with a deficit of
    ``dimension_scaled_sphere(x)`` and the limit zero, a box search such as
    :func:`designoptpy.sso.optimize_box` should approach a box of unit width in every
    variable.

    Examples
    --------
    The first design is inside the sphere of radius ``sqrt(3) / 2``, the second outside:

    >>> values = dimension_scaled_sphere([[0.5, 0.3, 0.1], [2.0, 3.0, 1.0]])
    >>> [round(float(value), 6) for value in values]
    [-0.274417, 2.875632]
    """
    samples = as_samples(designs, name="designs")
    if samples.shape[1] == 0:
        raise ValueError("designs must have at least one column")
    return np.linalg.norm(samples, axis=1) - math.sqrt(samples.shape[1]) / 2.0


def run(
    *, results_folder: str | Path | None = "RESULTS"
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Print and return ellipse scores, origin distances, and dimension-scaled sphere values.

    The two designs ``[11, 5]`` and ``[5, 6]`` are the centers of the default performance and
    physical-feasibility ellipses. The two designs ``[0, 0]`` and ``[3, 4]`` give the distances
    zero and five to the origin. The three designs ``[0.5, 0.3, 0.1]``, ``[2, 3, 1]``, and
    ``[0.5, 0.5, 0.5]`` lie inside the dimension-scaled sphere, outside it, and on it, at a
    corner of its largest box.

    Parameters
    ----------
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/geometric_models/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    performance : ndarray of shape (2,)
        Performance-ellipse scores of the two ellipse centers. The first value is zero.
    physical_feasibility : ndarray of shape (2,)
        Physical-feasibility-ellipse scores of the two ellipse centers. The second value is
        zero.
    distances : ndarray of shape (2, 1)
        Euclidean distances of ``[0, 0]`` and ``[3, 4]`` to the origin: zero and five.
    sphere_values : ndarray of shape (3,)
        :func:`dimension_scaled_sphere` of the three designs: ``sqrt(0.35) - sqrt(3) / 2``
        (inside), ``sqrt(14) - sqrt(3) / 2`` (outside), and zero up to rounding (on the
        sphere).

    Notes
    -----
    Each ellipse accepts its own center with the score zero. A score no greater than one marks
    membership in an ellipse. The corner ``[0.5, 0.5, 0.5]`` of the unit-width cube lies on the
    dimension-scaled sphere, because the cube is the largest box inside it.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("geometric_models", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        performance, feasibility = two_ellipses_requirement_space([[11.0, 5.0], [5.0, 6.0]])
        distances = distance_to_centers([[0.0, 0.0], [3.0, 4.0]])
        sphere_values = dimension_scaled_sphere([[0.5, 0.3, 0.1], [2.0, 3.0, 1.0], [0.5, 0.5, 0.5]])
        print("ellipse performance scores:", performance)
        print("ellipse feasibility scores:", feasibility)
        print("distances to the origin:", distances)
        print("dimension-scaled sphere values:", sphere_values)
    return performance, feasibility, distances, sphere_values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Print ellipse scores and distances and record the run below RESULTS in the "
            "current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    run(results_folder=None if parser.parse_args().no_save else "RESULTS")
