"""Vectorized optimization benchmark functions used by the examples.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0

All functions accept a sample-major array and return one value per row. The
small input validators are intentional: silent transposes make benchmark
comparisons surprisingly difficult to trust.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _samples(value: FloatArray, dimensions: int | None = None) -> FloatArray:
    """Validate a finite sample-major benchmark input and optional width."""
    points = np.asarray(value, dtype=np.float64)
    if points.ndim == 1:
        points = points[None, :]
    if points.ndim != 2 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite sample-major array")
    if dimensions is not None and points.shape[1] != dimensions:
        raise ValueError(f"this function requires {dimensions} dimensions")
    return points


def sphere(points: FloatArray) -> FloatArray:
    """Evaluate the sphere benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Sum of squared coordinates for each sample.
    """

    x = _samples(points)
    return np.sum(x**2, axis=1)


def rosenbrock(points: FloatArray) -> FloatArray:
    """Evaluate the Rosenbrock benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates; at least two dimensions are required.

    Returns
    -------
    ndarray of shape (n_samples,)
        Rosenbrock objective for every row.
    """

    x = _samples(points)
    if x.shape[1] < 2:
        raise ValueError("rosenbrock requires at least two dimensions")
    return np.sum(100 * (x[:, :-1] ** 2 - x[:, 1:]) ** 2 + (x[:, :-1] - 1) ** 2, axis=1)


def rastrigin(points: FloatArray) -> FloatArray:
    """Evaluate the Rastrigin benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Rastrigin objective for every row.
    """

    x = _samples(points)
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10, axis=1)


def ackley(points: FloatArray) -> FloatArray:
    """Evaluate the Ackley benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Ackley objective for every row.
    """

    x = _samples(points)
    return (
        -20 * np.exp(-0.2 * np.sqrt(np.mean(x**2, axis=1)))
        - np.exp(np.mean(np.cos(2 * np.pi * x), axis=1))
        + 20
        + np.e
    )


def griewank(points: FloatArray) -> FloatArray:
    """Evaluate the Griewank benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Griewank objective for every row.
    """

    x = _samples(points)
    indices = np.arange(1, x.shape[1] + 1)
    return 1 + np.sum(x**2, axis=1) / 4000 - np.prod(np.cos(x / np.sqrt(indices)), axis=1)


def schwefel(points: FloatArray) -> FloatArray:
    """Evaluate the Schwefel benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Schwefel objective for every row.
    """

    x = _samples(points)
    return 418.9829 * x.shape[1] - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=1)


def levy(points: FloatArray) -> FloatArray:
    """Evaluate the Levy benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates; at least two dimensions are required.

    Returns
    -------
    ndarray of shape (n_samples,)
        Levy objective for every row.
    """

    x = _samples(points)
    w = 1 + (x - 1) / 4
    return (
        np.sin(np.pi * w[:, 0]) ** 2
        + np.sum((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2), axis=1)
        + (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2)
    )


def michalewicz(points: FloatArray, *, steepness: float = 10.0) -> FloatArray:
    """Evaluate the Michalewicz benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.
    steepness : float, default=10.0
        Positive exponent controlling valley sharpness.

    Returns
    -------
    ndarray of shape (n_samples,)
        Michalewicz objective for every row.
    """

    x = _samples(points)
    indices = np.arange(1, x.shape[1] + 1)
    return -np.sum(np.sin(x) * np.sin(indices * x**2 / np.pi) ** (2 * steepness), axis=1)


def styblinski_tang(points: FloatArray) -> FloatArray:
    """Evaluate the Styblinski--Tang benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Styblinski--Tang objective for every row.
    """

    x = _samples(points)
    return 0.5 * np.sum(x**4 - 16 * x**2 + 5 * x, axis=1)


def sum_squares(points: FloatArray) -> FloatArray:
    """Evaluate the dimension-weighted sum-squares benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Weighted squared-coordinate sum for every row.
    """

    x = _samples(points)
    return np.sum(np.arange(1, x.shape[1] + 1) * x**2, axis=1)


def sum_of_different_powers(points: FloatArray) -> FloatArray:
    """Evaluate the sum-of-different-powers benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Dimension-dependent absolute-power sum for every row.
    """

    x = _samples(points)
    return np.sum(np.abs(x) ** np.arange(2, x.shape[1] + 2), axis=1)


def rotated_hyper_ellipsoid(points: FloatArray) -> FloatArray:
    """Evaluate the rotated hyper-ellipsoid benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Sum of cumulative squared-coordinate sums for every row.
    """

    x = _samples(points)
    return np.sum(np.arange(x.shape[1], 0, -1) * x**2, axis=1)


def dixon_price(points: FloatArray) -> FloatArray:
    """Evaluate the Dixon--Price benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates; at least two dimensions are required.

    Returns
    -------
    ndarray of shape (n_samples,)
        Dixon--Price objective for every row.
    """

    x = _samples(points)
    indices = np.arange(2, x.shape[1] + 1)
    return (x[:, 0] - 1) ** 2 + np.sum(indices * (2 * x[:, 1:] ** 2 - x[:, :-1]) ** 2, axis=1)


def zakharov(points: FloatArray) -> FloatArray:
    """Evaluate the Zakharov benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Zakharov objective for every row.
    """

    x = _samples(points)
    weighted = np.sum(0.5 * np.arange(1, x.shape[1] + 1) * x, axis=1)
    return np.sum(x**2, axis=1) + weighted**2 + weighted**4


def trid(points: FloatArray) -> FloatArray:
    """Evaluate the Trid benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates; at least two dimensions are required.

    Returns
    -------
    ndarray of shape (n_samples,)
        Trid objective for every row.
    """

    x = _samples(points)
    return np.sum((x - 1) ** 2, axis=1) - np.sum(x[:, 1:] * x[:, :-1], axis=1)


def powell(points: FloatArray) -> FloatArray:
    """Evaluate the Powell singular benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with a positive dimension divisible by four.

    Returns
    -------
    ndarray of shape (n_samples,)
        Powell objective for every row.
    """

    x = _samples(points)
    if x.shape[1] % 4:
        raise ValueError("powell requires a dimension divisible by four")
    x1, x2, x3, x4 = x[:, 0::4], x[:, 1::4], x[:, 2::4], x[:, 3::4]
    return np.sum(
        (x1 + 10 * x2) ** 2 + 5 * (x3 - x4) ** 2 + (x2 - 2 * x3) ** 4 + 10 * (x1 - x4) ** 4,
        axis=1,
    )


def beale(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Beale benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Beale objective values.
    """

    x = _samples(points, 2)
    x1, x2 = x.T
    return (
        (1.5 - x1 + x1 * x2) ** 2 + (2.25 - x1 + x1 * x2**2) ** 2 + (2.625 - x1 + x1 * x2**3) ** 2
    )


def booth(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Booth benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Booth objective values.
    """

    x1, x2 = _samples(points, 2).T
    return (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2


def matyas(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Matyas benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Matyas objective values.
    """

    x1, x2 = _samples(points, 2).T
    return 0.26 * (x1**2 + x2**2) - 0.48 * x1 * x2


def three_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional three-hump camel benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Three-hump camel objective values.
    """

    x1, x2 = _samples(points, 2).T
    return 2 * x1**2 - 1.05 * x1**4 + x1**6 / 6 + x1 * x2 + x2**2


def six_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional six-hump camel benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Six-hump camel objective values.
    """

    x1, x2 = _samples(points, 2).T
    return (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2


def goldstein_price(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Goldstein--Price benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Goldstein--Price objective values.
    """

    x1, x2 = _samples(points, 2).T
    first = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2)
    second = 30 + (2 * x1 - 3 * x2) ** 2 * (
        18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2
    )
    return first * second


def branin(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Branin benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Branin objective values.
    """

    x1, x2 = _samples(points, 2).T
    return (
        (x2 - 5.1 * x1**2 / (4 * np.pi**2) + 5 * x1 / np.pi - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1)
        + 10
    )


def mccormick(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional McCormick benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        McCormick objective values.
    """

    x1, x2 = _samples(points, 2).T
    return np.sin(x1 + x2) + (x1 - x2) ** 2 - 1.5 * x1 + 2.5 * x2 + 1


def easom(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Easom benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Easom objective values.
    """

    x1, x2 = _samples(points, 2).T
    return -np.cos(x1) * np.cos(x2) * np.exp(-((x1 - np.pi) ** 2 + (x2 - np.pi) ** 2))


def drop_wave(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional drop-wave benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Drop-wave objective values.
    """

    x1, x2 = _samples(points, 2).T
    radius = np.sqrt(x1**2 + x2**2)
    return -(1 + np.cos(12 * radius)) / (0.5 * radius**2 + 2)


def holder_table(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Holder-table benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Holder-table objective values.
    """

    x1, x2 = _samples(points, 2).T
    return -np.abs(np.sin(x1) * np.cos(x2) * np.exp(np.abs(1 - np.sqrt(x1**2 + x2**2) / np.pi)))


def cross_in_tray(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional cross-in-tray benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Cross-in-tray objective values.
    """

    x1, x2 = _samples(points, 2).T
    exponential = np.exp(np.abs(100 - np.sqrt(x1**2 + x2**2) / np.pi))
    return -1e-4 * (np.abs(np.sin(x1) * np.sin(x2) * exponential) + 1) ** 0.1


def schaffer_2(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Schaffer N.2 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Schaffer N.2 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return 0.5 + (np.sin(x1**2 - x2**2) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2


def schaffer_4(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Schaffer N.4 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Schaffer N.4 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return (
        0.5
        + (np.cos(np.sin(np.abs(x1**2 - x2**2))) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2
    )


def bukin_6(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bukin N.6 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bukin N.6 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return 100 * np.sqrt(np.abs(x2 - 0.01 * x1**2)) + 0.01 * np.abs(x1 + 10)


def eggholder(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Eggholder benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Eggholder objective values.
    """

    x1, x2 = _samples(points, 2).T
    return -(x2 + 47) * np.sin(np.sqrt(np.abs(x2 + x1 / 2 + 47))) - x1 * np.sin(
        np.sqrt(np.abs(x1 - x2 - 47))
    )


def shubert(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Shubert benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Shubert objective values.
    """

    x1, x2 = _samples(points, 2).T
    indices = np.arange(1, 6)
    first = np.sum(indices * np.cos((indices + 1) * x1[:, None] + indices), axis=1)
    second = np.sum(indices * np.cos((indices + 1) * x2[:, None] + indices), axis=1)
    return first * second


def bohachevsky_1(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.1 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bohachevsky N.1 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1) - 0.4 * np.cos(4 * np.pi * x2) + 0.7


def bohachevsky_2(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.2 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bohachevsky N.2 objective values.
    """

    x1, x2 = _samples(points, 2).T
    cosine_product = np.cos(3 * np.pi * x1) * np.cos(4 * np.pi * x2)
    return x1**2 + 2 * x2**2 - 0.3 * cosine_product + 0.3


def bohachevsky_3(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.3 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bohachevsky N.3 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1 + 4 * np.pi * x2) + 0.3


def levy_13(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Levy N.13 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Levy N.13 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return (
        np.sin(3 * np.pi * x1) ** 2
        + (x1 - 1) ** 2 * (1 + np.sin(3 * np.pi * x2) ** 2)
        + (x2 - 1) ** 2 * (1 + np.sin(2 * np.pi * x2) ** 2)
    )


def forrester_2008(points: FloatArray) -> FloatArray:
    """Evaluate the one-dimensional Forrester 2008 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 1)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Forrester objective values.
    """

    x = _samples(points, 1)[:, 0]
    return (6 * x - 2) ** 2 * np.sin(12 * x - 4)


def gramacy_lee_2012(points: FloatArray) -> FloatArray:
    """Evaluate the one-dimensional Gramacy--Lee 2012 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 1)
        Finite nonzero coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Gramacy--Lee objective values.
    """

    x = _samples(points, 1)[:, 0]
    if np.any(x == 0):
        raise ValueError("gramacy_lee_2012 is undefined at zero")
    return np.sin(10 * np.pi * x) / (2 * x) + (x - 1) ** 4


def colville(points: FloatArray) -> FloatArray:
    """Evaluate the four-dimensional Colville benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Colville objective values.
    """

    x1, x2, x3, x4 = _samples(points, 4).T
    return (
        100 * (x1**2 - x2) ** 2
        + (x1 - 1) ** 2
        + (x3 - 1) ** 2
        + 90 * (x3**2 - x4) ** 2
        + 10.1 * ((x2 - 1) ** 2 + (x4 - 1) ** 2)
        + 19.8 * (x2 - 1) * (x4 - 1)
    )


def dejong5(points: FloatArray) -> FloatArray:
    """Evaluate De Jong's fifth function over its canonical 25 centers.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        De Jong N.5 objective values.
    """

    x = _samples(points, 2)
    coordinates = np.array([-32.0, -16.0, 0.0, 16.0, 32.0])
    centers = np.column_stack((np.tile(coordinates, 5), np.repeat(coordinates, 5)))
    squared_distance_power = np.sum(
        (x[:, None, :] - centers[None, :, :]) ** 6,
        axis=2,
    )
    indices = np.arange(1.0, 26.0)
    return 1.0 / (0.002 + np.sum(1.0 / (indices + squared_distance_power), axis=1))


def _hartman_terms(
    points: FloatArray,
    weights: FloatArray,
    centers: FloatArray,
    coefficients: FloatArray,
) -> FloatArray:
    """Return the weighted exponential terms shared by Hartman functions."""

    distances = points[:, None, :] - centers[None, :, :]
    exponents = np.sum(weights[None, :, :] * distances**2, axis=2)
    return np.sum(coefficients[None, :] * np.exp(-exponents), axis=1)


def hartman3(points: FloatArray) -> FloatArray:
    """Evaluate the canonical three-dimensional Hartman benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Hartman-3 objective values.
    """

    x = _samples(points, 3)
    weights = np.array([[3.0, 10.0, 30.0], [0.1, 10.0, 35.0], [3.0, 10.0, 30.0], [0.1, 10.0, 36.0]])
    centers = np.array(
        [
            [0.3689, 0.1170, 0.2673],
            [0.4699, 0.4387, 0.7470],
            [0.1091, 0.8732, 0.5547],
            [0.0381, 0.5743, 0.8828],
        ]
    )
    return -_hartman_terms(x, weights, centers, np.array([1.0, 1.2, 3.0, 3.2]))


_HARTMAN_SIX_WEIGHTS = np.array(
    [
        [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
        [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
        [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
        [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
    ]
)
_HARTMAN_SIX_CENTERS = np.array(
    [
        [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
        [0.2329, 0.4139, 0.8307, 0.3736, 0.1004, 0.9991],
        [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6550],
        [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
    ]
)
_HARTMAN_COEFFICIENTS = np.array([1.0, 1.2, 3.0, 3.2])


def hartman4(points: FloatArray) -> FloatArray:
    """Evaluate the normalized four-dimensional Hartman benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Normalized Hartman-4 objective values.
    """

    x = _samples(points, 4)
    centers = _HARTMAN_SIX_CENTERS[:, :4].copy()
    centers[1, 1] = 0.4135
    terms = _hartman_terms(
        x,
        _HARTMAN_SIX_WEIGHTS[:, :4],
        centers,
        _HARTMAN_COEFFICIENTS,
    )
    return (1.1 - terms) / 0.839


def hartman6(points: FloatArray) -> FloatArray:
    """Evaluate the canonical six-dimensional Hartman benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 6)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Hartman-6 objective values.
    """

    x = _samples(points, 6)
    return -_hartman_terms(
        x,
        _HARTMAN_SIX_WEIGHTS,
        _HARTMAN_SIX_CENTERS,
        _HARTMAN_COEFFICIENTS,
    )


def langermann(
    points: FloatArray,
    *,
    number_peaks: int = 5,
    coefficients: FloatArray | None = None,
    centers: FloatArray | None = None,
) -> FloatArray:
    """Evaluate a configurable Langermann benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.
    number_peaks : int, default=5
        Positive number of coefficient/center terms. Values other than five
        require both explicit ``coefficients`` and ``centers``.
    coefficients : array_like, optional
        One coefficient per center; defaults to the canonical five values.
    centers : array_like, optional
        Center matrix with one column per point dimension.

    Returns
    -------
    ndarray of shape (n_samples,)
        Langermann objective values.
    """

    x = _samples(points)
    if isinstance(number_peaks, bool) or not isinstance(number_peaks, int) or number_peaks <= 0:
        raise ValueError("number_peaks must be a positive integer")
    if coefficients is None:
        if number_peaks != 5:
            raise ValueError("coefficients are required unless number_peaks is five")
        coefficient_values = np.array([1.0, 2.0, 5.0, 2.0, 3.0])
    else:
        coefficient_values = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if centers is None:
        if number_peaks != 5 or x.shape[1] != 2:
            raise ValueError("centers are required unless using the canonical five-by-two case")
        center_values = np.array([[3.0, 5.0], [5.0, 2.0], [2.0, 1.0], [1.0, 4.0], [7.0, 9.0]])
    else:
        center_values = np.asarray(centers, dtype=np.float64)
    if coefficient_values.shape != (number_peaks,):
        raise ValueError("coefficients must contain one value per peak")
    if center_values.shape != (number_peaks, x.shape[1]):
        raise ValueError("centers must have shape (number_peaks, number_dimensions)")
    if np.any(~np.isfinite(coefficient_values)) or np.any(~np.isfinite(center_values)):
        raise ValueError("coefficients and centers must be finite")
    squared_distance = np.sum(
        (x[:, None, :] - center_values[None, :, :]) ** 2,
        axis=2,
    )
    terms = (
        np.exp(-squared_distance / np.pi)
        * np.cos(np.pi * squared_distance)
        * coefficient_values[None, :]
    )
    return np.sum(terms, axis=1)


def peaks(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional ``peaks`` surface.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Peaks surface values.
    """

    x1, x2 = _samples(points, 2).T
    return (
        3 * (1 - x1) ** 2 * np.exp(-(x1**2) - (x2 + 1) ** 2)
        - 10 * (x1 / 5 - x1**3 - x2**5) * np.exp(-(x1**2) - x2**2)
        - np.exp(-((x1 + 1) ** 2) - x2**2) / 3
    )


def perm0db(points: FloatArray, *, beta: float = 10.0) -> FloatArray:
    """Evaluate the Perm 0, d, beta benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates.
    beta : float, default=10.0
        Finite coupling coefficient.

    Returns
    -------
    ndarray of shape (n_samples,)
        Perm 0,d,beta objective values.
    """

    x = _samples(points)
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    dimensions = x.shape[1]
    indices = np.arange(1.0, dimensions + 1.0)
    powers = np.arange(1.0, dimensions + 1.0)
    powered = x[:, :, None] ** powers[None, None, :]
    target = (1.0 / indices[:, None]) ** powers[None, :]
    weighted = (powered - target[None, :, :]) * (indices + beta)[None, :, None]
    return np.sum(np.sum(weighted, axis=1) ** 2, axis=1)


def permdb(points: FloatArray, *, beta: float = 0.5) -> FloatArray:
    """Evaluate the Perm d, beta benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates.
    beta : float, default=0.5
        Finite coupling coefficient.

    Returns
    -------
    ndarray of shape (n_samples,)
        Perm d,beta objective values.
    """

    x = _samples(points)
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    dimensions = x.shape[1]
    indices = np.arange(1.0, dimensions + 1.0)
    powers = np.arange(1.0, dimensions + 1.0)
    scaled_powers = (x / indices[None, :])[:, :, None] ** powers[None, None, :]
    coefficients = indices[:, None] ** powers[None, :] + beta
    inner = np.sum((scaled_powers - 1.0) * coefficients[None, :, :], axis=1)
    return np.sum(inner**2, axis=1)


def power_sum(points: FloatArray, *, targets: FloatArray | None = None) -> FloatArray:
    """Evaluate the dimension-dependent power-sum benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates.
    targets : array_like, optional
        One target power sum per dimension; canonical targets are available for
        dimensions one through four.

    Returns
    -------
    ndarray of shape (n_samples,)
        Sum of squared power-sum residuals.
    """

    x = _samples(points)
    dimensions = x.shape[1]
    if targets is None:
        if dimensions != 4:
            raise ValueError("targets are required unless the input has four dimensions")
        target_values = np.array([8.0, 18.0, 44.0, 114.0])
    else:
        target_values = np.asarray(targets, dtype=np.float64).reshape(-1)
    if target_values.shape != (dimensions,) or np.any(~np.isfinite(target_values)):
        raise ValueError("targets must be finite with one value per dimension")
    powers = np.arange(1.0, dimensions + 1.0)
    moments = np.sum(x[:, :, None] ** powers[None, None, :], axis=1)
    return np.sum((moments - target_values[None, :]) ** 2, axis=1)


def shekel(points: FloatArray) -> FloatArray:
    """Evaluate the five-well, four-dimensional Shekel benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Shekel objective values using five canonical wells.
    """

    x = _samples(points, 4)
    centers = np.array(
        [
            [4.0, 4.0, 4.0, 4.0],
            [1.0, 1.0, 1.0, 1.0],
            [8.0, 8.0, 8.0, 8.0],
            [6.0, 6.0, 6.0, 6.0],
            [3.0, 7.0, 3.0, 7.0],
        ]
    )
    offsets = np.array([0.1, 0.2, 0.2, 0.4, 0.6])
    squared_distance = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.sum(1.0 / (squared_distance + offsets[None, :]), axis=1)
