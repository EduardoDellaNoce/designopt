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
    points = np.asarray(value, dtype=np.float64)
    if points.ndim == 1:
        points = points[None, :]
    if points.ndim != 2 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite sample-major array")
    if dimensions is not None and points.shape[1] != dimensions:
        raise ValueError(f"this function requires {dimensions} dimensions")
    return points


def sphere(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return np.sum(x**2, axis=1)


def rosenbrock(points: FloatArray) -> FloatArray:
    x = _samples(points)
    if x.shape[1] < 2:
        raise ValueError("rosenbrock requires at least two dimensions")
    return np.sum(100 * (x[:, :-1] ** 2 - x[:, 1:]) ** 2 + (x[:, :-1] - 1) ** 2, axis=1)


def rastrigin(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10, axis=1)


def ackley(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return (
        -20 * np.exp(-0.2 * np.sqrt(np.mean(x**2, axis=1)))
        - np.exp(np.mean(np.cos(2 * np.pi * x), axis=1))
        + 20
        + np.e
    )


def griewank(points: FloatArray) -> FloatArray:
    x = _samples(points)
    indices = np.arange(1, x.shape[1] + 1)
    return 1 + np.sum(x**2, axis=1) / 4000 - np.prod(np.cos(x / np.sqrt(indices)), axis=1)


def schwefel(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return 418.9829 * x.shape[1] - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=1)


def levy(points: FloatArray) -> FloatArray:
    x = _samples(points)
    w = 1 + (x - 1) / 4
    return (
        np.sin(np.pi * w[:, 0]) ** 2
        + np.sum((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2), axis=1)
        + (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2)
    )


def michalewicz(points: FloatArray, *, steepness: float = 10.0) -> FloatArray:
    x = _samples(points)
    indices = np.arange(1, x.shape[1] + 1)
    return -np.sum(np.sin(x) * np.sin(indices * x**2 / np.pi) ** (2 * steepness), axis=1)


def styblinski_tang(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return 0.5 * np.sum(x**4 - 16 * x**2 + 5 * x, axis=1)


def sum_squares(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return np.sum(np.arange(1, x.shape[1] + 1) * x**2, axis=1)


def sum_of_different_powers(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return np.sum(np.abs(x) ** np.arange(2, x.shape[1] + 2), axis=1)


def rotated_hyper_ellipsoid(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return np.sum(np.arange(x.shape[1], 0, -1) * x**2, axis=1)


def dixon_price(points: FloatArray) -> FloatArray:
    x = _samples(points)
    indices = np.arange(2, x.shape[1] + 1)
    return (x[:, 0] - 1) ** 2 + np.sum(indices * (2 * x[:, 1:] ** 2 - x[:, :-1]) ** 2, axis=1)


def zakharov(points: FloatArray) -> FloatArray:
    x = _samples(points)
    weighted = np.sum(0.5 * np.arange(1, x.shape[1] + 1) * x, axis=1)
    return np.sum(x**2, axis=1) + weighted**2 + weighted**4


def trid(points: FloatArray) -> FloatArray:
    x = _samples(points)
    return np.sum((x - 1) ** 2, axis=1) - np.sum(x[:, 1:] * x[:, :-1], axis=1)


def powell(points: FloatArray) -> FloatArray:
    x = _samples(points)
    if x.shape[1] % 4:
        raise ValueError("powell requires a dimension divisible by four")
    x1, x2, x3, x4 = x[:, 0::4], x[:, 1::4], x[:, 2::4], x[:, 3::4]
    return np.sum(
        (x1 + 10 * x2) ** 2 + 5 * (x3 - x4) ** 2 + (x2 - 2 * x3) ** 4 + 10 * (x1 - x4) ** 4,
        axis=1,
    )


def beale(points: FloatArray) -> FloatArray:
    x = _samples(points, 2)
    x1, x2 = x.T
    return (
        (1.5 - x1 + x1 * x2) ** 2
        + (2.25 - x1 + x1 * x2**2) ** 2
        + (2.625 - x1 + x1 * x2**3) ** 2
    )


def booth(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2


def matyas(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return 0.26 * (x1**2 + x2**2) - 0.48 * x1 * x2


def three_hump_camel(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return 2 * x1**2 - 1.05 * x1**4 + x1**6 / 6 + x1 * x2 + x2**2


def six_hump_camel(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2


def goldstein_price(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    first = 1 + (x1 + x2 + 1) ** 2 * (
        19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2
    )
    second = 30 + (2 * x1 - 3 * x2) ** 2 * (
        18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2
    )
    return first * second


def branin(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return (
        (x2 - 5.1 * x1**2 / (4 * np.pi**2) + 5 * x1 / np.pi - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1)
        + 10
    )


def mccormick(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return np.sin(x1 + x2) + (x1 - x2) ** 2 - 1.5 * x1 + 2.5 * x2 + 1


def easom(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return -np.cos(x1) * np.cos(x2) * np.exp(-((x1 - np.pi) ** 2 + (x2 - np.pi) ** 2))


def drop_wave(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    radius = np.sqrt(x1**2 + x2**2)
    return -(1 + np.cos(12 * radius)) / (0.5 * radius**2 + 2)


def holder_table(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return -np.abs(np.sin(x1) * np.cos(x2) * np.exp(np.abs(1 - np.sqrt(x1**2 + x2**2) / np.pi)))


def cross_in_tray(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    exponential = np.exp(np.abs(100 - np.sqrt(x1**2 + x2**2) / np.pi))
    return (
        -1e-4
        * (np.abs(np.sin(x1) * np.sin(x2) * exponential) + 1)
        ** 0.1
    )


def schaffer_2(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return 0.5 + (np.sin(x1**2 - x2**2) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2


def schaffer_4(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return (
        0.5
        + (np.cos(np.sin(np.abs(x1**2 - x2**2))) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2
    )


def bukin_6(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return 100 * np.sqrt(np.abs(x2 - 0.01 * x1**2)) + 0.01 * np.abs(x1 + 10)


def eggholder(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return -(x2 + 47) * np.sin(np.sqrt(np.abs(x2 + x1 / 2 + 47))) - x1 * np.sin(
        np.sqrt(np.abs(x1 - x2 - 47))
    )


def shubert(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    indices = np.arange(1, 6)
    first = np.sum(indices * np.cos((indices + 1) * x1[:, None] + indices), axis=1)
    second = np.sum(indices * np.cos((indices + 1) * x2[:, None] + indices), axis=1)
    return first * second


def bohachevsky_1(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return (
        x1**2
        + 2 * x2**2
        - 0.3 * np.cos(3 * np.pi * x1)
        - 0.4 * np.cos(4 * np.pi * x2)
        + 0.7
    )


def bohachevsky_2(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    cosine_product = np.cos(3 * np.pi * x1) * np.cos(4 * np.pi * x2)
    return x1**2 + 2 * x2**2 - 0.3 * cosine_product + 0.3


def bohachevsky_3(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1 + 4 * np.pi * x2) + 0.3


def levy_13(points: FloatArray) -> FloatArray:
    x1, x2 = _samples(points, 2).T
    return (
        np.sin(3 * np.pi * x1) ** 2
        + (x1 - 1) ** 2 * (1 + np.sin(3 * np.pi * x2) ** 2)
        + (x2 - 1) ** 2 * (1 + np.sin(2 * np.pi * x2) ** 2)
    )


def forrester_2008(points: FloatArray) -> FloatArray:
    x = _samples(points, 1)[:, 0]
    return (6 * x - 2) ** 2 * np.sin(12 * x - 4)


def gramacy_lee_2012(points: FloatArray) -> FloatArray:
    x = _samples(points, 1)[:, 0]
    if np.any(x == 0):
        raise ValueError("gramacy_lee_2012 is undefined at zero")
    return np.sin(10 * np.pi * x) / (2 * x) + (x - 1) ** 4
