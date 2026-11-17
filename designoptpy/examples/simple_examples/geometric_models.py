# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate ellipse scores and distances that define spherical requirement regions.

These dimensionless models show how numerical limits classify designs.
A call of :func:`run`, and also direct execution, prints ellipse scores and distances for small
sample sets. It records this console output in a new ``RESULTS/geometric_models/<timestamp>``
folder below the current folder. ``results_folder=None``, or the script option ``--no-save``,
writes no file. The example draws no figure.
"""

from __future__ import annotations

import argparse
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


def run(
    *, results_folder: str | Path | None = "RESULTS"
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Print and return ellipse scores and origin distances for two small sample sets.

    The two designs ``[11, 5]`` and ``[5, 6]`` are the centers of the default performance and
    physical-feasibility ellipses. The two designs ``[0, 0]`` and ``[3, 4]`` give the distances
    zero and five to the origin.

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

    Notes
    -----
    Each ellipse accepts its own center with the score zero. A score no greater than one marks
    membership in an ellipse.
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
        print("ellipse performance scores:", performance)
        print("ellipse feasibility scores:", feasibility)
        print("distances to the origin:", distances)
    return performance, feasibility, distances


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Print ellipse scores and distances and record the run below RESULTS in the "
            "current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    run(results_folder=None if parser.parse_args().no_save else "RESULTS")
