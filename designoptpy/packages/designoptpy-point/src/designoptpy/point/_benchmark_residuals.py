# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Moré, Garbow and Hillstrom residuals for checking optimization algorithms.

The same definition supports three studies. A square system with a zero minimum
provides a root problem through its residual callback. A least-squares method can
use the rectangular system directly. A scalar optimizer can use the problem's
``to_optimization_problem()`` adapter.
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._benchmark_problems import ReferenceMinimum
from designoptpy.point.least_squares import LeastSquaresProblem
from designoptpy.point.problem import as_points


def _residuals(number: int, x: FloatArray) -> FloatArray:
    """Evaluate the numbered residual on validated rows."""
    n = x.shape[1]
    first, second = x[:, 0], x[:, 1]
    if number in (1, 21):
        odd = x[:, ::2]
        even = x[:, 1::2]
        return np.stack((10 * (even - odd**2), 1 - odd), axis=2).reshape(len(x), n)
    if number == 2:
        return np.column_stack(
            (
                first - 13 + ((5 - second) * second - 2) * second,
                first - 29 + ((second + 1) * second - 14) * second,
            )
        )
    if number == 3:
        return np.column_stack(
            (1e4 * first * second - 1, np.exp(-first) + np.exp(-second) - 1.0001)
        )
    if number == 4:
        return np.column_stack((first - 1e6, second - 2e-6, first * second - 2))
    if number == 5:
        return np.array([1.5, 2.25, 2.625]) - first[:, None] * (
            1 - second[:, None] ** np.arange(1, 4)
        )
    if number == 6:
        times = np.arange(1, 11, dtype=float)
        return 2 + 2 * times - np.exp(first[:, None] * times) - np.exp(second[:, None] * times)
    if number == 7:
        turns = np.arctan2(second, first) / (2 * np.pi)
        turns = np.where((first < 0) & (turns < 0), turns + 1, turns)
        return np.column_stack(
            (10 * (x[:, 2] - 10 * turns), 10 * (np.hypot(first, second) - 1), x[:, 2])
        )
    if number == 8:
        y = np.array(
            [
                0.14,
                0.18,
                0.22,
                0.25,
                0.29,
                0.32,
                0.35,
                0.39,
                0.37,
                0.58,
                0.73,
                0.96,
                1.34,
                2.10,
                4.39,
            ]
        )
        i = np.arange(1, 16)
        denominator = (16 - i) * x[:, 1, None] + np.minimum(i, 16 - i) * x[:, 2, None]
        return y - x[:, 0, None] - i / denominator
    if number == 9:
        i = np.arange(-7, 8)
        y = np.array([0.3989, 0.3521, 0.2420, 0.1295, 0.0540, 0.0175, 0.0044, 0.0009])[np.abs(i)]
        return np.asarray(
            x[:, 0, None] * np.exp(-0.5 * x[:, 1, None] * (-i / 2 - x[:, 2, None]) ** 2) - y
        )
    if number == 10:
        y = np.array(
            [
                34780,
                28610,
                23650,
                19630,
                16370,
                13720,
                11540,
                9744,
                8261,
                7030,
                6005,
                5147,
                4427,
                3820,
                3307,
                2872,
            ]
        )
        t: FloatArray = 45 + 5 * np.arange(1, 17, dtype=float)
        return np.asarray(x[:, 0, None] * np.exp(x[:, 1, None] / (t + x[:, 2, None])) - y)
    if number == 11:
        t = np.arange(1, 100) / 100
        y = 25 + (-50 * np.log(t)) ** (2 / 3)
        return np.exp(-(np.abs(y - x[:, 1, None]) ** x[:, 2, None]) / x[:, 0, None]) - t
    if number == 12:
        t = np.arange(1, 11) / 10
        return np.asarray(
            np.exp(-t * x[:, 0, None])
            - np.exp(-t * x[:, 1, None])
            - x[:, 2, None] * (np.exp(-t) - np.exp(-10 * t))
        )
    if number in (13, 22):
        a, b, c, d = (x[:, j::4] for j in range(4))
        return np.stack(
            (a + 10 * b, sqrt(5) * (c - d), (b - 2 * c) ** 2, sqrt(10) * (a - d) ** 2), axis=2
        ).reshape(len(x), n)
    if number == 14:
        a, b, c, d = x.T
        return np.column_stack(
            (
                10 * (b - a**2),
                1 - a,
                sqrt(90) * (d - c**2),
                1 - c,
                sqrt(10) * (b + d - 2),
                (b - d) / sqrt(10),
            )
        )
    if number == 15:
        y = np.array(
            [0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246]
        )
        u = np.array([4, 2, 1, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625])
        return y - x[:, 0, None] * (u**2 + u * x[:, 1, None]) / (
            u**2 + u * x[:, 2, None] + x[:, 3, None]
        )
    if number == 16:
        t = np.arange(1, 21) / 5
        return (x[:, 0, None] + t * x[:, 1, None] - np.exp(t)) ** 2 + (
            x[:, 2, None] + x[:, 3, None] * np.sin(t) - np.cos(t)
        ) ** 2
    if number == 17:
        t = 10 * np.arange(33, dtype=float)
        y = np.array(
            [
                0.844,
                0.908,
                0.932,
                0.936,
                0.925,
                0.908,
                0.881,
                0.85,
                0.818,
                0.784,
                0.751,
                0.718,
                0.685,
                0.658,
                0.628,
                0.603,
                0.58,
                0.558,
                0.538,
                0.522,
                0.506,
                0.49,
                0.478,
                0.467,
                0.457,
                0.448,
                0.438,
                0.431,
                0.424,
                0.42,
                0.414,
                0.411,
                0.406,
            ]
        )
        return (
            y
            - x[:, 0, None]
            - x[:, 1, None] * np.exp(-t * x[:, 3, None])
            - x[:, 2, None] * np.exp(-t * x[:, 4, None])
        )
    if number == 18:
        t = np.arange(1, 14) / 10
        y = np.exp(-t) - 5 * np.exp(-10 * t) + 3 * np.exp(-4 * t)
        return np.asarray(
            x[:, 2, None] * np.exp(-t * x[:, 0, None])
            - x[:, 3, None] * np.exp(-t * x[:, 1, None])
            + x[:, 5, None] * np.exp(-t * x[:, 4, None])
            - y
        )
    if number == 19:
        t = np.arange(65) / 10
        y = np.array(
            [
                1.366,
                1.191,
                1.112,
                1.013,
                0.991,
                0.885,
                0.831,
                0.847,
                0.786,
                0.725,
                0.746,
                0.679,
                0.608,
                0.655,
                0.616,
                0.606,
                0.602,
                0.626,
                0.651,
                0.724,
                0.649,
                0.649,
                0.694,
                0.644,
                0.624,
                0.661,
                0.612,
                0.558,
                0.533,
                0.495,
                0.5,
                0.423,
                0.395,
                0.375,
                0.372,
                0.391,
                0.396,
                0.405,
                0.428,
                0.429,
                0.523,
                0.562,
                0.607,
                0.653,
                0.672,
                0.708,
                0.633,
                0.668,
                0.645,
                0.632,
                0.591,
                0.559,
                0.597,
                0.625,
                0.739,
                0.71,
                0.729,
                0.72,
                0.636,
                0.581,
                0.428,
                0.292,
                0.162,
                0.098,
                0.054,
            ]
        )
        fit = x[:, 0, None] * np.exp(-t * x[:, 4, None])
        for j in range(1, 4):
            fit += x[:, j, None] * np.exp(-x[:, 4 + j, None] * (t - x[:, 7 + j, None]) ** 2)
        return y - fit
    if number == 20:
        t = np.arange(1, 30)[:, None] / 29
        coefficients = np.arange(n)
        polynomial = x @ (t**coefficients).T
        derivative = (x[:, 1:] * coefficients[1:]) @ (t ** coefficients[:-1]).T
        return np.column_stack((derivative - polynomial**2 - 1, first, second - first**2 - 1))
    if number == 23:
        return np.column_stack((sqrt(1e-5) * (x - 1), np.sum(x**2, axis=1) - 0.25))
    if number == 24:
        scaled = np.exp(x / 10)
        target = np.exp(np.arange(1, n + 1) / 10)
        return np.column_stack(
            (
                first - 0.2,
                sqrt(1e-5) * (scaled[:, :-1] + scaled[:, 1:] - target[:-1] - target[1:]),
                sqrt(1e-5) * (scaled[:, 1:] - np.exp(-0.1)),
                x**2 @ np.arange(n, 0, -1) - 1,
            )
        )
    if number == 25:
        weighted = (x - 1) @ np.arange(1, n + 1)
        return np.column_stack((x - 1, weighted, weighted**2))
    if number == 26:
        defect: FloatArray = 1 - np.cos(x)
        return defect.sum(axis=1, keepdims=True) + np.arange(1, n + 1) * defect - np.sin(x)
    if number == 27:
        return np.column_stack(
            (x[:, :-1] + x.sum(axis=1, keepdims=True) - (n + 1), np.prod(x, axis=1) - 1)
        )
    if number in (28, 29):
        h = 1 / (n + 1)
        t = h * np.arange(1, n + 1)
        cubic: FloatArray = (x + t + 1) ** 3
        if number == 28:
            return np.asarray(-np.diff(np.pad(x, ((0, 0), (1, 1))), n=2, axis=1) + h**2 * cubic / 2)
        kernel = np.minimum.outer(t, t) - np.outer(t, t)
        return np.asarray(x + (h / 2) * (cubic @ kernel))
    if number == 30:
        extended = np.pad(x, ((0, 0), (1, 1)))
        return (3 - 2 * x) * x - extended[:, :-2] - 2 * extended[:, 2:] + 1
    if number == 31:
        offset = np.arange(n)[None, :] - np.arange(n)[:, None]
        neighbors = (offset >= -5) & (offset <= 1) & (offset != 0)
        return np.asarray(x * (2 + 5 * x**2) + 1 - (x * (1 + x)) @ neighbors.T)
    if number == 32:
        residuals = np.zeros((len(x), 10))
        residuals[:, :n] = x
        return residuals - 2 * x.sum(axis=1, keepdims=True) / 10 - 1
    if number == 33:
        return (x @ np.arange(1, n + 1))[:, None] * np.arange(1, 11) - 1
    if number == 34:
        residuals = -np.ones((len(x), 10))
        residuals[:, 1:-1] += (x[:, 1:-1] @ np.arange(2, n))[:, None] * np.arange(1, 9)
        return residuals
    # Chebyquad uses the mean of each shifted Chebyshev polynomial minus its integral.
    order = np.arange(1, n + 1)
    integrals = np.zeros(n)
    integrals[1::2] = 1 / (1 - order[1::2] ** 2)
    values = np.polynomial.chebyshev.chebvander(2 * x - 1, n)
    return values[:, :, 1:].mean(axis=1) - integrals


def more_garbow_hillstrom(number: int) -> ReferenceMinimum[LeastSquaresProblem]:
    """Return one of the 35 Moré-Garbow-Hillstrom problems at a fixed size.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Each start, residual and target sum of squares follows the corresponding number in
    Moré, Garbow and Hillstrom (1981), section 3, doi:10.1145/355934.355936.
    DesignOptPy uses half the paper's sum of squares. A numerical design approximates
    the reported minimum when the paper gives no closed form. Nonzero fit costs
    retain the paper's precision. Compare them with relative tolerance 1e-5.

    Parameters
    ----------
    number : int
        Problem number from 1 to 35.

    Returns
    -------
    ReferenceMinimum[LeastSquaresProblem]
        Residual problem and one reference design with its half sum of squares.
        The residual callback requires finite design rows of the starting width.
        Singular denominators or overflow in a trial raise ValueError.

    Raises
    ------
    TypeError
        The number is not an integer.
    ValueError
        The number is outside the collection.
    """
    number = validate_integer(number, "number", minimum=1)
    if number > len(_CASES):
        raise ValueError("number must be in [1, 35]")
    name, start, solution, squared_norm = _CASES[number - 1]

    def residual(points: FloatArray) -> FloatArray:
        x = as_points(points, dimension=len(start))
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                result = _residuals(number, x)
        except FloatingPointError as exc:
            raise ValueError(f"{name} residual is undefined or out of range") from exc
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} residual is out of range")
        return result

    problem = LeastSquaresProblem(residual, np.array(start), name=name)
    return ReferenceMinimum(problem, solution, squared_norm / 2)


type _Vector = tuple[float, ...]
_CASES: tuple[tuple[str, _Vector, _Vector, float], ...] = (
    ("Rosenbrock", (-1.2, 1), (1, 1), 0),
    ("Freudenstein and Roth", (0.5, -2), (5, 4), 0),
    ("Powell badly scaled", (0, 1), (1.0981593296998988e-05, 9.10614673986585), 0),
    ("Brown badly scaled", (1, 1), (1e6, 2e-6), 0),
    ("Beale", (1, 1), (3, 0.5), 0),
    ("Jennrich and Sampson", (0.3, 0.4), (0.257825213670364,) * 2, 124.362),
    ("Helical valley", (-1, 0, 0), (1, 0, 0), 0),
    ("Bard", (1, 1, 1), (0.08241055974978899, 1.1330360920297227, 2.343695178642536), 8.21487e-3),
    ("Gaussian", (0.4, 1, 0), (0.39895613783875666, 1.0000190844878056, 0), 1.12793e-8),
    (
        "Meyer",
        (0.02, 4000, 250),
        (0.005609636470904182, 6181.346346304789, 345.2236346247567),
        87.9458,
    ),
    ("Gulf research and development", (5, 2.5, 0.15), (50, 25, 1.5), 0),
    ("Box three-dimensional", (0, 10, 20), (1, 10, 1), 0),
    ("Powell singular", (3, -1, 0, 1), (0,) * 4, 0),
    ("Wood", (-3, -1, -3, -1), (1,) * 4, 0),
    (
        "Kowalik and Osborne",
        (0.25, 0.39, 0.415, 0.39),
        (0.1928069345790379, 0.19128232873436715, 0.12305650692632093, 0.13606233068379492),
        3.07505e-4,
    ),
    (
        "Brown and Dennis",
        (25, 5, -5, -1),
        (-11.594439904762163, 13.203630051207204, -0.40343948817685954, 0.23677877445573628),
        85822.2,
    ),
    (
        "Osborne 1",
        (0.5, 1.5, -1, 0.01, 0.02),
        (
            0.37541005210695205,
            1.935846912712368,
            -1.464687136613424,
            0.012867534640057292,
            0.02212269966167262,
        ),
        5.46489e-5,
    ),
    ("Biggs EXP6", (1, 2, 1, 1, 1, 1), (1, 10, 1, 5, 4, 3), 0),
    (
        "Osborne 2",
        (1.3, 0.65, 0.65, 0.7, 0.6, 3, 5, 7, 2, 4.5, 5.5),
        (
            1.3099771546273007,
            0.4315537946029889,
            0.6336616989607241,
            0.5994305347859162,
            0.7541832263280114,
            0.9042885798596338,
            1.3658118352370279,
            4.823698817227157,
            2.3986848661317546,
            4.568874597667672,
            5.6753414705806415,
        ),
        4.01377e-2,
    ),
    (
        "Watson",
        (0,) * 6,
        (
            -0.01572508640145847,
            1.0124348693691099,
            -0.23299162595673792,
            1.2604300877996093,
            -1.513728922722281,
            0.9929964324311352,
        ),
        2.28767e-3,
    ),
    ("Extended Rosenbrock", (-1.2, 1) * 4, (1,) * 8, 0),
    ("Extended Powell singular", (3, -1, 0, 1) * 2, (0,) * 8, 0),
    ("Penalty I", (1, 2, 3, 4), (0.2500074995875379,) * 4, 2.24997e-5),
    (
        "Penalty II",
        (0.5,) * 4,
        (0.1999993333503804, 0.1913167009927683, 0.48010148533261826, 0.5188454043902142),
        9.37629e-6,
    ),
    ("Variably dimensioned", (0.75, 0.5, 0.25, 0), (1,) * 4, 0),
    ("Trigonometric", (0.25,) * 4, (0,) * 4, 0),
    ("Brown almost-linear", (0.5,) * 4, (1,) * 4, 0),
    (
        "Discrete boundary value",
        (-0.16, -0.24, -0.24, -0.16),
        (-0.0876485785313045, -0.1477703373755027, -0.16862019227230718, -0.13081644963523906),
        0,
    ),
    (
        "Discrete integral equation",
        (-0.16, -0.24, -0.24, -0.16),
        (-0.0876485785313045, -0.1477703373755027, -0.16862019227230718, -0.13081644963523906),
        0,
    ),
    (
        "Broyden tridiagonal",
        (-1,) * 4,
        (-0.5545767268878384, -0.6394204363373857, -0.5907007854680518, -0.41526837798595817),
        0,
    ),
    (
        "Broyden banded",
        (-1,) * 4,
        (-0.4283028280151308, -0.4765928135144501, -0.5201429526416614, -0.5201429526416614),
        0,
    ),
    ("Linear full rank", (1,) * 4, (-1,) * 4, 6),
    ("Linear rank one", (1,) * 4, (1 / 7, 0, 0, 0), 15 / 7),
    ("Linear rank one with zero columns and rows", (1,) * 4, (0, 3 / 34, 0, 0), 62 / 17),
    (
        "Chebyquad",
        (0.2, 0.4, 0.6, 0.8),
        (0.1026727638541169, 0.40620376295746, 0.5937962370425399, 0.8973272361458831),
        0,
    ),
)
