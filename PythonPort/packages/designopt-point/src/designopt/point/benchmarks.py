"""Vectorized optimization benchmark functions used by the examples.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0

All functions accept a sample-major array and return one value per row. The
small input validators are intentional: silent transposes make benchmark
comparisons surprisingly difficult to trust.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array


def _samples(value: FloatArray, dimensions: int | None = None) -> FloatArray:
    """Validate a finite sample-major benchmark input and optional width."""
    points = as_float_array(value, name="points")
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

    samples = _samples(points)
    return np.sum(samples**2, axis=1)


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

    samples = _samples(points)
    if samples.shape[1] < 2:
        raise ValueError("rosenbrock requires at least two dimensions")
    return np.sum(
        100 * (samples[:, :-1] ** 2 - samples[:, 1:]) ** 2 + (samples[:, :-1] - 1) ** 2, axis=1
    )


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

    samples = _samples(points)
    return np.sum(samples**2 - 10 * np.cos(2 * np.pi * samples) + 10, axis=1)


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

    samples = _samples(points)
    return (
        -20 * np.exp(-0.2 * np.sqrt(np.mean(samples**2, axis=1)))
        - np.exp(np.mean(np.cos(2 * np.pi * samples), axis=1))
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

    samples = _samples(points)
    indices = np.arange(1, samples.shape[1] + 1)
    return (
        1 + np.sum(samples**2, axis=1) / 4000 - np.prod(np.cos(samples / np.sqrt(indices)), axis=1)
    )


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

    samples = _samples(points)
    return 418.9829 * samples.shape[1] - np.sum(samples * np.sin(np.sqrt(np.abs(samples))), axis=1)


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

    samples = _samples(points)
    w = 1 + (samples - 1) / 4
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

    samples = _samples(points)
    indices = np.arange(1, samples.shape[1] + 1)
    return -np.sum(
        np.sin(samples) * np.sin(indices * samples**2 / np.pi) ** (2 * steepness), axis=1
    )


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

    samples = _samples(points)
    return 0.5 * np.sum(samples**4 - 16 * samples**2 + 5 * samples, axis=1)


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

    samples = _samples(points)
    return np.sum(np.arange(1, samples.shape[1] + 1) * samples**2, axis=1)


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

    samples = _samples(points)
    return np.sum(np.abs(samples) ** np.arange(2, samples.shape[1] + 2), axis=1)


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

    samples = _samples(points)
    return np.sum(np.arange(samples.shape[1], 0, -1) * samples**2, axis=1)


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

    samples = _samples(points)
    indices = np.arange(2, samples.shape[1] + 1)
    return (samples[:, 0] - 1) ** 2 + np.sum(
        indices * (2 * samples[:, 1:] ** 2 - samples[:, :-1]) ** 2, axis=1
    )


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

    samples = _samples(points)
    weighted = np.sum(0.5 * np.arange(1, samples.shape[1] + 1) * samples, axis=1)
    return np.sum(samples**2, axis=1) + weighted**2 + weighted**4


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

    samples = _samples(points)
    return np.sum((samples - 1) ** 2, axis=1) - np.sum(samples[:, 1:] * samples[:, :-1], axis=1)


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

    samples = _samples(points)
    if samples.shape[1] % 4:
        raise ValueError("powell requires a dimension divisible by four")
    x1, x2, x3, x4 = samples[:, 0::4], samples[:, 1::4], samples[:, 2::4], samples[:, 3::4]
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

    samples = _samples(points, 2)
    x1, x2 = samples.T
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

    samples = _samples(points, 1)[:, 0]
    return (6 * samples - 2) ** 2 * np.sin(12 * samples - 4)


def gramacy_lee_2012(points: FloatArray) -> FloatArray:
    """Evaluate the one-dimensional Gramacy--Lee 2012 benchmark.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 1)
        Finite coordinates. At zero, the removable singularity is evaluated by
        its continuous extension.

    Returns
    -------
    ndarray of shape (n_samples,)
        Gramacy--Lee objective values.
    """

    samples = _samples(points, 1)[:, 0]
    return 5 * np.pi * np.sinc(10 * samples) + (samples - 1) ** 4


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

    samples = _samples(points, 2)
    coordinates = np.array([-32.0, -16.0, 0.0, 16.0, 32.0])
    centers = np.column_stack((np.tile(coordinates, 5), np.repeat(coordinates, 5)))
    squared_distance_power = np.sum(
        (samples[:, None, :] - centers[None, :, :]) ** 6,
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

    samples = _samples(points, 3)
    weights = np.array([[3.0, 10.0, 30.0], [0.1, 10.0, 35.0], [3.0, 10.0, 30.0], [0.1, 10.0, 36.0]])
    centers = np.array(
        [
            [0.3689, 0.1170, 0.2673],
            [0.4699, 0.4387, 0.7470],
            [0.1091, 0.8732, 0.5547],
            [0.0381, 0.5743, 0.8828],
        ]
    )
    return -_hartman_terms(samples, weights, centers, np.array([1.0, 1.2, 3.0, 3.2]))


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
        [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
        [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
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

    samples = _samples(points, 4)
    centers = _HARTMAN_SIX_CENTERS[:, :4]
    terms = _hartman_terms(
        samples,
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

    samples = _samples(points, 6)
    return -_hartman_terms(
        samples,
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

    samples = _samples(points)
    if isinstance(number_peaks, bool) or not isinstance(number_peaks, int) or number_peaks <= 0:
        raise ValueError("number_peaks must be a positive integer")
    if coefficients is None:
        if number_peaks != 5:
            raise ValueError("coefficients are required unless number_peaks is five")
        coefficient_values = np.array([1.0, 2.0, 5.0, 2.0, 3.0])
    else:
        coefficient_values = as_float_array(coefficients, name="coefficients").reshape(-1)
    if centers is None:
        if number_peaks != 5 or samples.shape[1] != 2:
            raise ValueError("centers are required unless using the canonical five-by-two case")
        center_values = np.array([[3.0, 5.0], [5.0, 2.0], [2.0, 1.0], [1.0, 4.0], [7.0, 9.0]])
    else:
        center_values = as_float_array(centers, name="centers")
    if coefficient_values.shape != (number_peaks,):
        raise ValueError("coefficients must contain one value per peak")
    if center_values.shape != (number_peaks, samples.shape[1]):
        raise ValueError("centers must have shape (number_peaks, number_dimensions)")
    if np.any(~np.isfinite(coefficient_values)) or np.any(~np.isfinite(center_values)):
        raise ValueError("coefficients and centers must be finite")
    squared_distance = np.sum(
        (samples[:, None, :] - center_values[None, :, :]) ** 2,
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

    samples = _samples(points)
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    dimensions = samples.shape[1]
    indices = np.arange(1.0, dimensions + 1.0)
    powers = np.arange(1.0, dimensions + 1.0)
    powered = samples[:, :, None] ** powers[None, None, :]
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

    samples = _samples(points)
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    dimensions = samples.shape[1]
    indices = np.arange(1.0, dimensions + 1.0)
    powers = np.arange(1.0, dimensions + 1.0)
    scaled_powers = (samples / indices[None, :])[:, :, None] ** powers[None, None, :]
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
        One target power sum per dimension; the default targets are available
        only for four dimensions.

    Returns
    -------
    ndarray of shape (n_samples,)
        Sum of squared power-sum residuals.
    """

    samples = _samples(points)
    dimensions = samples.shape[1]
    if targets is None:
        if dimensions != 4:
            raise ValueError("targets are required unless the input has four dimensions")
        target_values = np.array([8.0, 18.0, 44.0, 114.0])
    else:
        target_values = as_float_array(targets, name="targets").reshape(-1)
    if target_values.shape != (dimensions,) or np.any(~np.isfinite(target_values)):
        raise ValueError("targets must be finite with one value per dimension")
    powers = np.arange(1.0, dimensions + 1.0)
    moments = np.sum(samples[:, :, None] ** powers[None, None, :], axis=1)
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

    samples = _samples(points, 4)
    centers = np.array(
        [
            [4.0, 4.0, 4.0, 4.0],
            [1.0, 1.0, 1.0, 1.0],
            [8.0, 8.0, 8.0, 8.0],
            [6.0, 6.0, 6.0, 6.0],
            [3.0, 7.0, 3.0, 7.0],
        ]
    )
    offsets = np.array([0.1, 0.2, 0.2, 0.4, 0.4])
    squared_distance = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return -np.sum(1.0 / (squared_distance + offsets[None, :]), axis=1)


# ---------------------------------------------------------------------------
# Engineering benchmark: electrostatic parallel-plate micro-actuator.
# ---------------------------------------------------------------------------

_VACUUM_PERMITTIVITY = 8.8541878128e-12  # F/m


def electrostatic_parallel_plate_micro_actuator_model(points: FloatArray) -> FloatArray:
    """Evaluate the electrostatic parallel-plate micro-actuator model.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3) or (n_samples, 4)
        Column 0 is the rest electrode gap in micrometers, column 1 is the
        electrode area in square micrometers, column 2 is the spring
        stiffness in N/m, and the optional column 3 is the dielectric
        permittivity in pF/m (defaults to the vacuum permittivity when
        omitted). All supplied physical values must be strictly positive.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is the pull-in gap in micrometers, column 1 is the pull-in
        voltage in volts.
    """

    samples = as_float_array(points, name="points")
    if samples.ndim == 1:
        samples = samples[None, :]
    if samples.ndim != 2 or not np.all(np.isfinite(samples)):
        raise ValueError("points must be a finite sample-major array")
    if samples.shape[1] not in (3, 4):
        raise ValueError("this function requires 3 or 4 dimensions")
    if np.any(samples <= 0):
        raise ValueError("points must contain strictly positive physical inputs")

    gap_rest = samples[:, 0] * 1e-6  # micrometer to meter
    electrode_area = samples[:, 1] * 1e-12  # square micrometer to square meter
    spring_stiffness = samples[:, 2]

    # Picofarad per meter to farad per meter, or the vacuum default.
    permittivity = (
        samples[:, 3] * 1e-12
        if samples.shape[1] >= 4
        else np.full(samples.shape[0], _VACUUM_PERMITTIVITY)
    )

    # Gap at pull-in: maximum displacement of the actuator (meter to micrometer).
    gap_pull_in = 1e6 * gap_rest / 3
    # Voltage required to reach pull-in.
    voltage_pull_in = np.sqrt(
        8.0 / 27.0 * spring_stiffness * gap_rest**3 / (permittivity * electrode_area)
    )
    return np.column_stack((gap_pull_in, voltage_pull_in))


# ---------------------------------------------------------------------------
# Mixed (composite) benchmarks
# ---------------------------------------------------------------------------


def trid_zakharov(points: FloatArray) -> FloatArray:
    """Evaluate the Trid and Zakharov benchmarks side by side.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is Trid, column 1 is Zakharov.
    """

    return np.column_stack((trid(points), zakharov(points)))


def goldstein_price_three_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the Goldstein-Price and Three-Hump Camel benchmarks side by side.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite sample-major coordinates.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is Goldstein-Price, column 1 is Three-Hump Camel.
    """

    return np.column_stack((goldstein_price(points), three_hump_camel(points)))


def colville_dixon_price(points: FloatArray) -> FloatArray:
    """Evaluate the Colville and Dixon-Price benchmarks side by side.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite sample-major coordinates; Colville requires exactly four.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is Colville, column 1 is Dixon-Price.
    """

    return np.column_stack((colville(points), dixon_price(points)))


# ---------------------------------------------------------------------------
# Benchmark registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BenchmarkDefinition(ImmutableArrayRecord):
    """Metadata describing one entry of the benchmark registry.

    Each entry holds a display name, the vectorized benchmark function, the
    design-space bounds, the desired output limits, and the A-space mask.

    Attributes
    ----------
    display_name : str
        Human-readable name for display purposes.
    function : callable
        Vectorized benchmark function accepting a sample-major array.
    design_space_lower_bound : ndarray of shape (n_dimensions,)
        Lower bounds of the design space.
    design_space_upper_bound : ndarray of shape (n_dimensions,)
        Upper bounds of the design space.
    desired_output_lower_limit : ndarray of shape (n_outputs,)
        Lower limit(s) for the desired output; ``-inf`` entries mean
        unbounded below.
    desired_output_upper_limit : ndarray of shape (n_outputs,)
        Upper limit(s) for the desired output; ``+inf`` entries mean
        unbounded above.
    compensation_is_a_space : tuple of bool
        Per-dimension A-space mask for solution-compensation spaces. True marks
        an A-space (early-decision) variable; false marks a B-space variable.
    """

    display_name: str
    function: Callable[[FloatArray], FloatArray]
    design_space_lower_bound: FloatArray
    design_space_upper_bound: FloatArray
    desired_output_lower_limit: FloatArray
    desired_output_upper_limit: FloatArray
    compensation_is_a_space: tuple[bool, ...]

    def __post_init__(self) -> None:
        lower = np.atleast_1d(
            as_float_array(self.design_space_lower_bound, name="design_space_lower_bound")
        )
        upper = np.atleast_1d(
            as_float_array(self.design_space_upper_bound, name="design_space_upper_bound")
        )
        if lower.shape != upper.shape:
            raise ValueError("design space lower/upper bounds must share a shape")
        if len(self.compensation_is_a_space) != lower.shape[0]:
            raise ValueError("compensation_is_a_space must have one entry per design variable")
        object.__setattr__(self, "design_space_lower_bound", lower)
        object.__setattr__(self, "design_space_upper_bound", upper)
        object.__setattr__(
            self,
            "desired_output_lower_limit",
            np.atleast_1d(
                as_float_array(self.desired_output_lower_limit, name="desired_output_lower_limit")
            ),
        )
        object.__setattr__(
            self,
            "desired_output_upper_limit",
            np.atleast_1d(
                as_float_array(self.desired_output_upper_limit, name="desired_output_upper_limit")
            ),
        )

        ImmutableArrayRecord.__post_init__(self)


def _def(
    display_name: str,
    function: Callable[[FloatArray], FloatArray],
    lower: ArrayLike,
    upper: ArrayLike,
    output_lower: ArrayLike,
    output_upper: ArrayLike,
    compensation_is_a_space: tuple[bool, ...],
) -> BenchmarkDefinition:
    """Build a :class:`BenchmarkDefinition` from loosely typed registry literals."""

    return BenchmarkDefinition(
        display_name=display_name,
        function=function,
        design_space_lower_bound=as_float_array(lower, name="lower"),
        design_space_upper_bound=as_float_array(upper, name="upper"),
        desired_output_lower_limit=as_float_array(output_lower, name="output_lower"),
        desired_output_upper_limit=as_float_array(output_upper, name="output_upper"),
        compensation_is_a_space=compensation_is_a_space,
    )


def _uniform(bound: float, dimensions: int) -> FloatArray:
    """Return a constant bound vector repeated across ``dimensions`` variables."""

    return np.full(dimensions, bound, dtype=np.float64)


_BENCHMARKS: dict[str, BenchmarkDefinition] = {
    # -- Math benchmarks --------------------------------------------------
    "Ackley-2": _def("Ackley (2D)", ackley, -_uniform(5, 2), _uniform(5, 2), 3, 6, (True, False)),
    "Ackley-10-RegularLimits": _def(
        "Ackley (10D)",
        ackley,
        -_uniform(5, 10),
        _uniform(5, 10),
        4,
        8,
        (True,) * 5 + (False,) * 5,
    ),
    "Ackley-10-WavyLimits": _def(
        "Ackley (10D)",
        ackley,
        -_uniform(5, 10),
        _uniform(5, 10),
        8,
        11,
        (True,) * 5 + (False,) * 5,
    ),
    "Beale": _def(
        "Beale (2D)",
        beale,
        [-4.5, -4.5],
        [4.5, 4.5],
        -np.inf,
        20,
        (True, False),
    ),
    "Bohachevsky1": _def(
        "Bohachevsky1 (2D)",
        bohachevsky_1,
        -_uniform(100, 2),
        _uniform(100, 2),
        -np.inf,
        500,
        (True, False),
    ),
    "Bohachevsky2": _def(
        "Bohachevsky2 (2D)",
        bohachevsky_2,
        -_uniform(100, 2),
        _uniform(100, 2),
        1000,
        np.inf,
        (True, False),
    ),
    "Bohachevsky3": _def(
        "Bohachevsky3 (2D)",
        bohachevsky_3,
        -_uniform(100, 2),
        _uniform(100, 2),
        500,
        1000,
        (True, False),
    ),
    "Booth": _def(
        "Booth (2D)",
        booth,
        -_uniform(10, 2),
        _uniform(10, 2),
        -np.inf,
        100,
        (False, True),
    ),
    "Branin": _def("Branin (2D)", branin, [-5, 0], [10, 15], 10, 20, (True, False)),
    "Bukin6": _def(
        "Bukin Function N. 6 (2D)",
        bukin_6,
        [-15, -3],
        [-5, 3],
        10,
        40,
        (False, True),
    ),
    "Colville": _def(
        "Colville (4D)",
        colville,
        -_uniform(10, 4),
        _uniform(10, 4),
        1e5,
        2e5,
        (True, False, True, False),
    ),
    "CrossInTray": _def(
        "Cross-in-Tray (2D)",
        cross_in_tray,
        -_uniform(10, 2),
        _uniform(10, 2),
        -np.inf,
        -1.6,
        (True, False),
    ),
    "Dejong5": _def(
        "Dejong Function N. 5 (2D)",
        dejong5,
        -_uniform(65.536, 2),
        _uniform(65.536, 2),
        100,
        400,
        (True, False),
    ),
    "DixonPrice-2": _def(
        "Dixon-Price (2D)",
        dixon_price,
        -_uniform(10, 2),
        _uniform(10, 2),
        -np.inf,
        20,
        (True, False),
    ),
    "DixonPrice-10": _def(
        "Dixon-Price (10D)",
        dixon_price,
        -_uniform(10, 10),
        _uniform(10, 10),
        -np.inf,
        2e3,
        (True,) * 5 + (False,) * 5,
    ),
    "DropWave": _def(
        "Drop-Wave (2D)",
        drop_wave,
        -_uniform(5.12, 2),
        _uniform(5.12, 2),
        -np.inf,
        -0.5,
        (True, False),
    ),
    "Easom": _def(
        "Easom (2D)",
        easom,
        _uniform(0, 2),
        _uniform(7, 2),
        -0.6,
        -0.4,
        (True, False),
    ),
    "Eggholder": _def(
        "Eggholder (2D)",
        eggholder,
        -_uniform(512, 2),
        _uniform(512, 2),
        0,
        np.inf,
        (True, False),
    ),
    "ForresterEtAl2008": _def(
        "Forrester et al. (2008) (1D)",
        forrester_2008,
        [0],
        [1],
        0,
        5,
        (True,),
    ),
    "GoldsteinPrice": _def(
        "Goldstein-Price (2D)",
        goldstein_price,
        -_uniform(2, 2),
        _uniform(2, 2),
        -np.inf,
        500,
        (True, False),
    ),
    "GramacyLee2012": _def(
        "Gramacy and Lee (2012) (1D)",
        gramacy_lee_2012,
        [0],
        [1],
        -2,
        2,
        (True,),
    ),
    "Griewank-2": _def(
        "Griewank (2D)",
        griewank,
        -_uniform(5, 2),
        _uniform(5, 2),
        1.5,
        np.inf,
        (True, False),
    ),
    "Hartman3": _def(
        "Hartman (3D)",
        hartman3,
        _uniform(0, 3),
        _uniform(1, 3),
        -0.7,
        -0.3,
        (True, True, False),
    ),
    "Hartman4": _def(
        "Hartman (4D)",
        hartman4,
        _uniform(0, 4),
        _uniform(1, 4),
        -0.7,
        -0.3,
        (True, True, False, False),
    ),
    "Hartman6": _def(
        "Hartman (6D)",
        hartman6,
        _uniform(0, 6),
        _uniform(1, 6),
        -0.3,
        -0.1,
        (True, True, True, False, False, False),
    ),
    "HolderTable": _def(
        "Holder Table (2D)",
        holder_table,
        -_uniform(10, 2),
        _uniform(10, 2),
        -10,
        -5,
        (True, False),
    ),
    "Langermann-2": _def(
        "Langermann (2D)",
        langermann,
        -_uniform(10, 2),
        _uniform(10, 2),
        -1,
        np.inf,
        (True, False),
    ),
    "Levy-2": _def(
        "Levy (2D)",
        levy,
        -_uniform(10, 2),
        _uniform(10, 2),
        -np.inf,
        1.34822e5,
        (False, True),
    ),
    "Levy13": _def(
        "Levy13 (2D)",
        levy_13,
        -_uniform(10, 2),
        _uniform(10, 2),
        50,
        110,
        (False, True),
    ),
    "Matyas": _def(
        "Matyas (2D)",
        matyas,
        -_uniform(10, 2),
        _uniform(10, 2),
        5,
        10,
        (True, False),
    ),
    "McCormick": _def(
        "McCormick (2D)",
        mccormick,
        [-1.5, -3],
        [4, 4],
        3,
        10,
        (True, False),
    ),
    "Michalewicz-2": _def(
        "Michalewicz (2D)",
        michalewicz,
        _uniform(0, 2),
        _uniform(np.pi, 2),
        -0.6,
        np.inf,
        (True, False),
    ),
    "Peaks": _def(
        "Peaks (2D)",
        peaks,
        -_uniform(5, 2),
        _uniform(5, 2),
        -2,
        2,
        (True, False),
    ),
    "Perm0DB-2": _def(
        "Perm Function 0, d, Beta (2D)",
        perm0db,
        -_uniform(2, 2),
        _uniform(2, 2),
        -np.inf,
        500,
        (True, False),
    ),
    "PermDB-2": _def(
        "Perm Function d, Beta (2D)",
        permdb,
        -_uniform(2, 2),
        _uniform(2, 2),
        40,
        60,
        (True, False),
    ),
    "Powell-4": _def(
        "Powell (4D)",
        powell,
        -_uniform(4, 4),
        _uniform(5, 4),
        -np.inf,
        np.inf,
        (True, True, False, False),
    ),
    "PowerSum-4": _def(
        "Power Sum (4D)",
        power_sum,
        _uniform(0, 4),
        _uniform(4, 4),
        -np.inf,
        np.inf,
        (True, False, True, False),
    ),
    "Rastrigin-2": _def(
        "Rastrigin (2D)",
        rastrigin,
        -_uniform(5, 2),
        _uniform(5, 2),
        40,
        50,
        (True, False),
    ),
    "Rosenbrock-2": _def(
        "Rosenbrock (2D)",
        rosenbrock,
        -_uniform(5, 2),
        _uniform(10, 2),
        1e3,
        2e4,
        (True, False),
    ),
    "RotatedHyperEllipsoid-2": _def(
        "Rotated Hyper-Ellipsoid (2D)",
        rotated_hyper_ellipsoid,
        -_uniform(65.536, 2),
        _uniform(65.536, 2),
        2000,
        4000,
        (True, False),
    ),
    "Schaffer2": _def(
        "Schaffer2 (2D)",
        schaffer_2,
        -_uniform(100, 2),
        _uniform(100, 2),
        0.3,
        0.6,
        (True, False),
    ),
    "Schaffer4": _def(
        "Schaffer4 (2D)",
        schaffer_4,
        -_uniform(100, 2),
        _uniform(100, 2),
        -np.inf,
        np.inf,
        (True, False),
    ),
    "Schwefel-2": _def(
        "Schwefel (2D)",
        schwefel,
        -_uniform(10, 2),
        _uniform(10, 2),
        -np.inf,
        836,
        (True, False),
    ),
    "Shekel": _def(
        "Shekel (4D)",
        shekel,
        _uniform(0, 4),
        _uniform(10, 4),
        -8,
        -5,
        (True, True, False, False),
    ),
    "Shubert": _def(
        "Shubert (2D)",
        shubert,
        -_uniform(10, 2),
        _uniform(10, 2),
        -6,
        -2,
        (True, False),
    ),
    "SixHumpCamel": _def(
        "Six-Hump Camel (2D)",
        six_hump_camel,
        [-3, -2],
        [3, 2],
        -np.inf,
        5,
        (True, False),
    ),
    "Sphere-2": _def(
        "Sphere (2D)",
        sphere,
        -_uniform(10, 2),
        _uniform(10, 2),
        50,
        100,
        (True, False),
    ),
    "StyblinskiTang-2": _def(
        "Styblinski-Tang (2D)",
        styblinski_tang,
        -_uniform(5, 2),
        _uniform(5, 2),
        -np.inf,
        -50,
        (True, False),
    ),
    "SumOfDifferentPowers-2": _def(
        "Sum of Different Powers (2D)",
        sum_of_different_powers,
        -_uniform(10, 2),
        _uniform(10, 2),
        200,
        400,
        (False, True),
    ),
    "SumSquares-2": _def(
        "Sum Squares (2D)",
        sum_squares,
        -_uniform(10, 2),
        _uniform(10, 2),
        150,
        np.inf,
        (False, True),
    ),
    "ThreeHumpCamel": _def(
        "Three-Hump Camel (2D)",
        three_hump_camel,
        -_uniform(2, 2),
        _uniform(2, 2),
        0.5,
        1,
        (True, False),
    ),
    "Trid-2": _def(
        "Trid (2D)",
        trid,
        -_uniform(4, 2),
        _uniform(4, 2),
        10,
        np.inf,
        (True, False),
    ),
    "Zakharov-2": _def(
        "Zakharov (2D)",
        zakharov,
        -_uniform(5, 2),
        _uniform(10, 2),
        -np.inf,
        100,
        (False, True),
    ),
    # -- Mixed (composite) benchmarks --------------------------------------
    "TridZakharov": _def(
        "Trid + Zakharov (2D)",
        trid_zakharov,
        -_uniform(4, 2),
        _uniform(4, 2),
        [10, -np.inf],
        [np.inf, 100],
        (True, False),
    ),
    "GoldsteinPriceThreeHumpCamel": _def(
        "Goldstein-Price + Three-Hump Camel (2D)",
        goldstein_price_three_hump_camel,
        -_uniform(2, 2),
        _uniform(2, 2),
        [-np.inf, 0.5],
        [500, 1],
        (True, False),
    ),
    "ColvilleDixonPrice": _def(
        "Colville + Dixon-Price (4D)",
        colville_dixon_price,
        -_uniform(10, 4),
        _uniform(10, 4),
        [1e5, -np.inf],
        [2e5, 2e3],
        (True, True, False, False),
    ),
    # -- Engineering benchmarks ---------------------------------------------
    "MicroActuator3D": _def(
        "Electrostatic Parallel-Plate Micro Actuator (3D)",
        electrostatic_parallel_plate_micro_actuator_model,
        [0.5, 400, 0.1],
        [10, 250000, 100],
        [1, -np.inf],
        [np.inf, 100],
        (True, True, False),
    ),
    "MicroActuator4D": _def(
        "Electrostatic Parallel-Plate Micro Actuator (4D)",
        electrostatic_parallel_plate_micro_actuator_model,
        [0.5, 400, 0.1, 9],
        [10, 250000, 100, 38],
        [1, -np.inf],
        [np.inf, 100],
        (True, True, False, False),
    ),
}
BENCHMARK_REGISTRY: Mapping[str, BenchmarkDefinition] = MappingProxyType(_BENCHMARKS)
del _BENCHMARKS


def get_benchmark(name: str) -> BenchmarkDefinition:
    """Look up one benchmark registry entry by its registry key.

    Parameters
    ----------
    name : str
        Registry key, e.g. ``"Ackley-2"`` or ``"MicroActuator3D"``.

    Returns
    -------
    BenchmarkDefinition
        The matching registry entry.

    Raises
    ------
    KeyError
        If ``name`` is not a registered benchmark.
    """

    try:
        return BENCHMARK_REGISTRY[name]
    except KeyError as error:
        raise KeyError(f"unknown benchmark {name!r}") from error
