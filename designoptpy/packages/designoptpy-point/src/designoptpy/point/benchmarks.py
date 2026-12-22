# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Vectorized optimization benchmarks and their named collection.

Each benchmark evaluates many designs in one call (vectorization). A design is one row of the
input; a one-dimensional input is one design. A scalar benchmark returns one value per row,
and a composite benchmark returns one column per objective. In the formulas, ``x_i`` is
coordinate i of one design, i runs from 1 to n, and n is the number of coordinates. Every
benchmark raises ValueError for an input with NaN or infinity, with more than two dimensions,
or with a coordinate count that its formula does not accept. The engineering model also
requires positive physical inputs.

The named collection :data:`BENCHMARK_REGISTRY` is a registry: it maps a key to a
:class:`BenchmarkDefinition`, which :func:`get_benchmark` returns. The definition adds metadata
to a benchmark: design bounds, requirement limits on the outputs, and the split of the
variables into the A-space and the B-space of solution-compensation spaces. The functions do
not read this metadata. Each function states its own input domain.

The solver suites pair a problem with a reference minimum. Use :func:`more_garbow_hillstrom`
for residuals, :func:`hock_schittkowski` for constrained problems and :func:`maros_meszaros`
for quadratic programs. For multiple objectives, :func:`pareto_reference_front` supplies
reference points for :func:`zdt`, :func:`dtlz` and :func:`wfg`.

Examples
--------
>>> from designoptpy.point.benchmarks import get_benchmark, sphere
>>> sphere([[1.0, 2.0], [0.0, 0.0]]).tolist()
[5.0, 0.0]
>>> get_benchmark("Ackley-2").design_space_upper_bound.tolist()
[5.0, 5.0]
>>> from designoptpy.point.benchmarks import more_garbow_hillstrom
>>> import numpy as np
>>> case = more_garbow_hillstrom(1)
>>> case.problem.residual(np.array(case.design)).tolist()
[[0.0, 0.0]]
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    read_only_array,
)
from designoptpy.core.choices import parse_choice
from designoptpy.point._benchmark_fronts import (
    dtlz as dtlz,
)
from designoptpy.point._benchmark_fronts import (
    pareto_reference_front as pareto_reference_front,
)
from designoptpy.point._benchmark_fronts import (
    wfg as wfg,
)
from designoptpy.point._benchmark_fronts import (
    zdt as zdt,
)
from designoptpy.point._benchmark_problems import (
    ReferenceMinimum as ReferenceMinimum,
)
from designoptpy.point._benchmark_problems import (
    hock_schittkowski as hock_schittkowski,
)
from designoptpy.point._benchmark_problems import (
    lovasz_theta_cycle as lovasz_theta_cycle,
)
from designoptpy.point._benchmark_problems import (
    maros_meszaros as maros_meszaros,
)
from designoptpy.point._benchmark_problems import (
    minimum_enclosing_ball as minimum_enclosing_ball,
)
from designoptpy.point._benchmark_problems import (
    mixed_integer_linear as mixed_integer_linear,
)
from designoptpy.point._benchmark_problems import (
    mixed_integer_nonlinear as mixed_integer_nonlinear,
)
from designoptpy.point._benchmark_residuals import more_garbow_hillstrom as more_garbow_hillstrom


def _samples(value: FloatArray, dimensions: int | None = None) -> FloatArray:
    """Return finite design rows with an optional required width.

    A one-dimensional design becomes one row. Rows keep the samples apart from the coordinates,
    so a transposed input cannot pass unnoticed.

    Parameters
    ----------
    value : FloatArray
        One design, shape (n_variables,), or designs, shape (n_samples, n_variables).
    dimensions : int | None
        Required number of coordinates per row, or None for any width.

    Returns
    -------
    FloatArray
        Finite design rows, shape (n_samples, n_variables).

    Raises
    ------
    ValueError
        The input has more than two dimensions, holds NaN or infinity, or has another width.
    """
    points = as_float_array(value, name="points")
    if points.ndim == 1:
        points = points[None, :]
    if points.ndim != 2 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite sample-major array")
    if dimensions is not None and points.shape[1] != dimensions:
        raise ValueError(f"this function requires {dimensions} dimensions")
    return points


def _finite_coefficient(value: float, name: str) -> float:
    """Return one benchmark coefficient as a finite Python float.

    Parameters
    ----------
    value : float
        Coefficient supplied by the caller.
    name : str
        Coefficient letter for the error message.

    Returns
    -------
    float
        The coefficient.

    Raises
    ------
    ValueError
        The value is complex, not a scalar, NaN, or infinite.
    """
    coefficient = as_float_array(value, name=name)
    if coefficient.ndim != 0 or not np.isfinite(coefficient):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(coefficient)


def sphere(points: FloatArray) -> FloatArray:
    """Evaluate the sphere benchmark.

    ``f(x) = sum(x_i**2)``. A separable quadratic with minimum 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return np.sum(samples**2, axis=1)


def rosenbrock(points: FloatArray) -> FloatArray:
    """Evaluate the Rosenbrock benchmark.

    ``f(x) = sum_{i<n} (100 * (x_i**2 - x_{i+1})**2 + (x_i - 1)**2)``. The coupling of
    neighboring coordinates gives a curved valley. Minimum 0 at ``x = (1, ..., 1)``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row, with at least two coordinates.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    if samples.shape[1] < 2:
        raise ValueError("rosenbrock requires at least two dimensions")
    return np.sum(
        100 * (samples[:, :-1] ** 2 - samples[:, 1:]) ** 2 + (samples[:, :-1] - 1) ** 2, axis=1
    )


def rastrigin(points: FloatArray) -> FloatArray:
    """Evaluate the Rastrigin benchmark.

    ``f(x) = sum(x_i**2 - 10 * cos(2 * pi * x_i) + 10)``. The quadratic part sets the
    overall growth, and the cosine terms add a regular grid of local minima. Minimum 0 at
    the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return np.sum(samples**2 - 10 * np.cos(2 * np.pi * samples) + 10, axis=1)


def ackley(
    points: FloatArray,
    *,
    a: float = 20.0,
    b: float = 0.2,
    c: float = 2 * np.pi,
) -> FloatArray:
    """Evaluate the Ackley benchmark.

    ``f(x) = -a * exp(-b * sqrt(mean(x**2))) - exp(mean(cos(c * x))) + a + e``. A radial funnel
    with many surrounding local minima.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.
    a : float, default=20.0
        Finite radial amplitude: the depth of the radial funnel.
    b : float, default=0.2
        Finite radial decay rate: how fast the funnel flattens away from the origin.
    c : float, default=2*pi
        Finite cosine frequency: it sets the spacing of the local minima.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.

    Raises
    ------
    ValueError
        The points are invalid, or a coefficient is not a finite real scalar.

    Notes
    -----
    The coefficients use the letters of the Surjanovic and Bingham benchmark library, so the
    formula is easy to compare with that reference. The defaults are the published values; with
    them the global minimum is 0 at the origin. Other values change the landscape scale and the
    locations of the local minima. The registered entries use the defaults, so their output limits
    apply only to the defaults.
    """

    samples = _samples(points)
    a = _finite_coefficient(a, "a")
    b = _finite_coefficient(b, "b")
    c = _finite_coefficient(c, "c")
    return (
        -a * np.exp(-b * np.sqrt(np.mean(samples**2, axis=1)))
        - np.exp(np.mean(np.cos(c * samples), axis=1))
        + a
        + np.e
    )


def griewank(points: FloatArray) -> FloatArray:
    """Evaluate the Griewank benchmark.

    ``f(x) = 1 + sum(x_i**2) / 4000 - prod(cos(x_i / sqrt(i)))``. The product couples the
    coordinates and adds oscillations to the quadratic growth. Minimum 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    indices = np.arange(1, samples.shape[1] + 1)
    return cast(
        FloatArray,
        1 + np.sum(samples**2, axis=1) / 4000 - np.prod(np.cos(samples / np.sqrt(indices)), axis=1),
    )


def schwefel(points: FloatArray) -> FloatArray:
    """Evaluate the Schwefel benchmark.

    ``f(x) = 418.9829 * n - sum(x_i * sin(sqrt(|x_i|)))``. The oscillations are irregularly
    spaced. Minimum near 0 at ``x_i = 420.9687``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return cast(
        FloatArray,
        418.9829 * samples.shape[1] - np.sum(samples * np.sin(np.sqrt(np.abs(samples))), axis=1),
    )


def levy(points: FloatArray) -> FloatArray:
    """Evaluate the Levy benchmark.

    With ``w_i = 1 + (x_i - 1) / 4``, ``f(x) = sin(pi * w_1)**2 + sum_{i<n} (w_i - 1)**2 *
    (1 + 10 * sin(pi * w_i + 1)**2) + (w_n - 1)**2 * (1 + sin(2 * pi * w_n)**2)``. Minimum 0
    at ``x = (1, ..., 1)``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    w = 1 + (samples - 1) / 4
    return cast(
        FloatArray,
        np.sin(np.pi * w[:, 0]) ** 2
        + np.sum((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2), axis=1)
        + (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2),
    )


def michalewicz(points: FloatArray, *, steepness: float = 10.0) -> FloatArray:
    """Evaluate the Michalewicz benchmark.

    ``f(x) = -sum(sin(x_i) * sin(i * x_i**2 / pi)**(2 * m))`` with ``m = steepness``. A larger m
    gives narrower valleys.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.
    steepness : float, default=10.0
        Finite real exponent m, conventionally positive, whose double ``2 * m`` is also finite.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.

    Raises
    ------
    ValueError
        The points are invalid, or ``steepness`` or ``2 * steepness`` is not a finite real scalar.
    """

    samples = _samples(points)
    exponent = 2.0 * _finite_coefficient(steepness, "steepness")
    if not np.isfinite(exponent):
        raise ValueError("2 * steepness must be finite")
    indices = np.arange(1, samples.shape[1] + 1)
    return -np.sum(np.sin(samples) * np.sin(indices * samples**2 / np.pi) ** exponent, axis=1)


def styblinski_tang(points: FloatArray) -> FloatArray:
    """Evaluate the Styblinski-Tang benchmark.

    ``f(x) = 0.5 * sum(x_i**4 - 16 * x_i**2 + 5 * x_i)``. Each coordinate has two wells of
    different depth. Minimum about ``-39.16617 * n`` at ``x_i = -2.903534``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return 0.5 * np.sum(samples**4 - 16 * samples**2 + 5 * samples, axis=1)


def sum_squares(points: FloatArray) -> FloatArray:
    """Evaluate the sum-squares benchmark.

    ``f(x) = sum(i * x_i**2)``. A separable quadratic with positive weights; minimum 0 at
    the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return np.sum(np.arange(1, samples.shape[1] + 1) * samples**2, axis=1)


def sum_of_different_powers(points: FloatArray) -> FloatArray:
    """Evaluate the sum-of-different-powers benchmark.

    ``f(x) = sum(|x_i|**(i + 1))``. The growth rate differs per coordinate. Minimum 0 at the
    origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return np.sum(np.abs(samples) ** np.arange(2, samples.shape[1] + 2), axis=1)


def rotated_hyper_ellipsoid(points: FloatArray) -> FloatArray:
    """Evaluate the rotated hyper-ellipsoid benchmark.

    ``f(x) = sum_i sum_{j<=i} x_j**2``, evaluated as the equivalent quadratic
    ``sum((n - i + 1) * x_i**2)``. Minimum 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return np.sum(np.arange(samples.shape[1], 0, -1) * samples**2, axis=1)


def dixon_price(points: FloatArray) -> FloatArray:
    """Evaluate the Dixon-Price benchmark.

    ``f(x) = (x_1 - 1)**2 + sum_{i>=2} i * (2 * x_i**2 - x_{i-1})**2``. The terms couple
    neighboring coordinates. Minimum 0 at ``x_i = 2**(-(2**i - 2) / 2**i)``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    indices = np.arange(2, samples.shape[1] + 1)
    return (samples[:, 0] - 1) ** 2 + np.sum(
        indices * (2 * samples[:, 1:] ** 2 - samples[:, :-1]) ** 2, axis=1
    )


def zakharov(points: FloatArray) -> FloatArray:
    """Evaluate the Zakharov benchmark.

    With ``s = sum(0.5 * i * x_i)``, ``f(x) = sum(x_i**2) + s**2 + s**4``. Minimum 0 at the
    origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    weighted = np.sum(0.5 * np.arange(1, samples.shape[1] + 1) * samples, axis=1)
    return np.sum(samples**2, axis=1) + weighted**2 + weighted**4


def trid(points: FloatArray) -> FloatArray:
    """Evaluate the Trid benchmark.

    ``f(x) = sum((x_i - 1)**2) - sum_{i>=2} x_i * x_{i-1}``. A convex quadratic whose product
    terms couple neighboring coordinates. Minimum ``-n * (n + 4) * (n - 1) / 6``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points)
    return np.sum((samples - 1) ** 2, axis=1) - np.sum(samples[:, 1:] * samples[:, :-1], axis=1)


def powell(points: FloatArray) -> FloatArray:
    """Evaluate the Powell singular benchmark.

    Each group of four coordinates (a, b, c, d) adds ``(a + 10 * b)**2 + 5 * (c - d)**2 +
    (b - 2 * c)**4 + 10 * (a - d)**4``. The Hessian is singular at the minimum 0 at the
    origin, which slows the convergence of Newton-type methods.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row, with a coordinate count divisible by four.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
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

    ``f(x) = (1.5 - x_1 + x_1 * x_2)**2 + (2.25 - x_1 + x_1 * x_2**2)**2 +
    (2.625 - x_1 + x_1 * x_2**3)**2``. Minimum 0 at (3, 0.5).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points, 2)
    x1, x2 = samples.T
    return cast(
        FloatArray,
        (1.5 - x1 + x1 * x2) ** 2 + (2.25 - x1 + x1 * x2**2) ** 2 + (2.625 - x1 + x1 * x2**3) ** 2,
    )


def booth(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Booth benchmark.

    ``f(x) = (x_1 + 2 * x_2 - 7)**2 + (2 * x_1 + x_2 - 5)**2``. Minimum 0 at (1, 3).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2)


def matyas(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Matyas benchmark.

    ``f(x) = 0.26 * (x_1**2 + x_2**2) - 0.48 * x_1 * x_2``. The cross term rotates the
    principal axes of a flat quadratic. Minimum 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, 0.26 * (x1**2 + x2**2) - 0.48 * x1 * x2)


def three_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional three-hump camel benchmark.

    ``f(x) = 2 * x_1**2 - 1.05 * x_1**4 + x_1**6 / 6 + x_1 * x_2 + x_2**2``. Three local
    minima; the global minimum is 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, 2 * x1**2 - 1.05 * x1**4 + x1**6 / 6 + x1 * x2 + x2**2)


def six_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional six-hump camel benchmark.

    ``f(x) = (4 - 2.1 * x_1**2 + x_1**4 / 3) * x_1**2 + x_1 * x_2 + (-4 + 4 * x_2**2) *
    x_2**2``. Six local minima; the two global minima are about -1.0316 at
    ``(0.0898, -0.7126)`` and ``(-0.0898, 0.7126)``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray, (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2
    )


def goldstein_price(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Goldstein-Price benchmark.

    ``f(x) = [1 + (x_1 + x_2 + 1)**2 * (19 - 14 * x_1 + 3 * x_1**2 - 14 * x_2 + 6 * x_1 * x_2
    + 3 * x_2**2)] * [30 + (2 * x_1 - 3 * x_2)**2 * (18 - 32 * x_1 + 12 * x_1**2 + 48 * x_2 -
    36 * x_1 * x_2 + 27 * x_2**2)]``. The values span several orders of magnitude. Minimum 3
    at (0, -1).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    first = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2)
    second = 30 + (2 * x1 - 3 * x2) ** 2 * (
        18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2
    )
    return cast(FloatArray, first * second)


def branin(
    points: FloatArray,
    *,
    a: float = 1.0,
    b: float = 5.1 / (4 * np.pi**2),
    c: float = 5 / np.pi,
    r: float = 6.0,
    s: float = 10.0,
    t: float = 1 / (8 * np.pi),
) -> FloatArray:
    """Evaluate the two-dimensional Branin benchmark.

    ``f(x) = a * (x_2 - b * x_1**2 + c * x_1 - r)**2 + s * (1 - t) * cos(x_1) + s``. A parabolic
    valley with a periodic modulation gives separated low-value regions.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.
    a : float, default=1.0
        Finite valley scale: the weight of the squared residual.
    b : float, default=5.1/(4*pi**2)
        Finite valley curvature: the coefficient of ``x_1**2``.
    c : float, default=5/pi
        Finite valley slope: the coefficient of ``x_1``.
    r : float, default=6.0
        Finite valley shift: the constant subtracted inside the residual.
    s : float, default=10.0
        Finite cosine weight: it scales the cosine term and adds a constant.
    t : float, default=1/(8*pi)
        Finite cosine offset: the cosine term has the factor ``1 - t``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.

    Raises
    ------
    ValueError
        The points are invalid, or a coefficient is not a finite real scalar.

    Notes
    -----
    The coefficients use the letters of the Surjanovic and Bingham benchmark library, so the
    formula is easy to compare with that reference. With the published defaults, the function has
    three global minima of about 0.397887. Other values change the function scale and the minimum
    locations. The registered entry uses the defaults, so its output limits apply only to the
    defaults.
    """

    x1, x2 = _samples(points, 2).T
    a = _finite_coefficient(a, "a")
    b = _finite_coefficient(b, "b")
    c = _finite_coefficient(c, "c")
    r = _finite_coefficient(r, "r")
    s = _finite_coefficient(s, "s")
    t = _finite_coefficient(t, "t")
    return cast(
        FloatArray,
        a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s,
    )


def mccormick(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional McCormick benchmark.

    ``f(x) = sin(x_1 + x_2) + (x_1 - x_2)**2 - 1.5 * x_1 + 2.5 * x_2 + 1``. Minimum about
    -1.9132 at (-0.54720, -1.54720).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, np.sin(x1 + x2) + (x1 - x2) ** 2 - 1.5 * x1 + 2.5 * x2 + 1)


def easom(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Easom benchmark.

    ``f(x) = -cos(x_1) * cos(x_2) * exp(-((x_1 - pi)**2 + (x_2 - pi)**2))``. A narrow well
    on an almost flat surface. Minimum -1 at (pi, pi).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray, -np.cos(x1) * np.cos(x2) * np.exp(-((x1 - np.pi) ** 2 + (x2 - np.pi) ** 2))
    )


def drop_wave(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional drop-wave benchmark.

    With the radius ``r = sqrt(x_1**2 + x_2**2)``, ``f(x) = -(1 + cos(12 * r)) /
    (0.5 * r**2 + 2)``. Concentric rings whose amplitude decreases away from the origin.
    Minimum -1 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    radius = np.sqrt(x1**2 + x2**2)
    return cast(FloatArray, -(1 + np.cos(12 * radius)) / (0.5 * radius**2 + 2))


def holder_table(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Holder-table benchmark.

    With ``r = sqrt(x_1**2 + x_2**2)``, ``f(x) = -|sin(x_1) * cos(x_2) * exp(|1 - r / pi|)|``.
    Four global minima of about -19.2085 at ``(+-8.05502, +-9.66459)``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        -np.abs(np.sin(x1) * np.cos(x2) * np.exp(np.abs(1 - np.sqrt(x1**2 + x2**2) / np.pi))),
    )


def cross_in_tray(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional cross-in-tray benchmark.

    With ``r = sqrt(x_1**2 + x_2**2)``, ``f(x) = -1e-4 * (|sin(x_1) * sin(x_2) *
    exp(|100 - r / pi|)| + 1)**0.1``. Four global minima of about -2.06261 at
    ``(+-1.3491, +-1.3491)``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    exponential = np.exp(np.abs(100 - np.sqrt(x1**2 + x2**2) / np.pi))
    return cast(FloatArray, -1e-4 * (np.abs(np.sin(x1) * np.sin(x2) * exponential) + 1) ** 0.1)


def schaffer_2(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Schaffer N.2 benchmark.

    ``f(x) = 0.5 + (sin(x_1**2 - x_2**2)**2 - 0.5) / (1 + 0.001 * (x_1**2 + x_2**2))**2``.
    The denominator damps the oscillations at a large radius. Minimum 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray, 0.5 + (np.sin(x1**2 - x2**2) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2
    )


def schaffer_4(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Schaffer N.4 benchmark.

    ``f(x) = 0.5 + (cos(sin(|x_1**2 - x_2**2|))**2 - 0.5) / (1 + 0.001 * (x_1**2 +
    x_2**2))**2``. Minimum about 0.292579 at ``(0, +-1.25313)``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        0.5
        + (np.cos(np.sin(np.abs(x1**2 - x2**2))) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2,
    )


def bukin_6(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bukin N.6 benchmark.

    ``f(x) = 100 * sqrt(|x_2 - 0.01 * x_1**2|) + 0.01 * |x_1 + 10|``. The minima lie along a
    nonsmooth curved valley. Minimum 0 at (-10, 1).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, 100 * np.sqrt(np.abs(x2 - 0.01 * x1**2)) + 0.01 * np.abs(x1 + 10))


def eggholder(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Eggholder benchmark.

    ``f(x) = -(x_2 + 47) * sin(sqrt(|x_2 + x_1 / 2 + 47|)) - x_1 * sin(sqrt(|x_1 - x_2 -
    47|))``. Many irregular local minima. Minimum about -959.6407 at (512, 404.2319).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        -(x2 + 47) * np.sin(np.sqrt(np.abs(x2 + x1 / 2 + 47)))
        - x1 * np.sin(np.sqrt(np.abs(x1 - x2 - 47))),
    )


def shubert(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Shubert benchmark.

    With ``g(t) = sum_{i=1..5} i * cos((i + 1) * t + i)``, ``f(x) = g(x_1) * g(x_2)``. A
    regular pattern of wells, with 18 global minima of about -186.7309.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    indices = np.arange(1, 6)
    first = np.sum(indices * np.cos((indices + 1) * x1[:, None] + indices), axis=1)
    second = np.sum(indices * np.cos((indices + 1) * x2[:, None] + indices), axis=1)
    return first * second


def bohachevsky_1(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.1 benchmark.

    ``f(x) = x_1**2 + 2 * x_2**2 - 0.3 * cos(3 * pi * x_1) - 0.4 * cos(4 * pi * x_2) + 0.7``.
    Minimum 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1) - 0.4 * np.cos(4 * np.pi * x2) + 0.7,
    )


def bohachevsky_2(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.2 benchmark.

    ``f(x) = x_1**2 + 2 * x_2**2 - 0.3 * cos(3 * pi * x_1) * cos(4 * pi * x_2) + 0.3``. The
    product couples the oscillations of the two coordinates. Minimum 0 at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    cosine_product = np.cos(3 * np.pi * x1) * np.cos(4 * np.pi * x2)
    return cast(FloatArray, x1**2 + 2 * x2**2 - 0.3 * cosine_product + 0.3)


def bohachevsky_3(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.3 benchmark.

    ``f(x) = x_1**2 + 2 * x_2**2 - 0.3 * cos(3 * pi * x_1 + 4 * pi * x_2) + 0.3``. Minimum 0
    at the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1 + 4 * np.pi * x2) + 0.3)


def levy_13(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Levy N.13 benchmark.

    ``f(x) = sin(3 * pi * x_1)**2 + (x_1 - 1)**2 * (1 + sin(3 * pi * x_2)**2) + (x_2 - 1)**2 *
    (1 + sin(2 * pi * x_2)**2)``. Minimum 0 at (1, 1).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        np.sin(3 * np.pi * x1) ** 2
        + (x1 - 1) ** 2 * (1 + np.sin(3 * np.pi * x2) ** 2)
        + (x2 - 1) ** 2 * (1 + np.sin(2 * np.pi * x2) ** 2),
    )


def forrester_2008(points: FloatArray) -> FloatArray:
    """Evaluate the one-dimensional Forrester 2008 benchmark.

    ``f(x) = (6 * x - 2)**2 * sin(12 * x - 4)``. On [0, 1], the minimum is about -6.02074
    at x = 0.75725.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 1)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points, 1)[:, 0]
    return (6 * samples - 2) ** 2 * np.sin(12 * samples - 4)


def gramacy_lee_2012(points: FloatArray) -> FloatArray:
    """Evaluate the one-dimensional Gramacy-Lee 2012 benchmark.

    ``f(x) = sin(10 * pi * x) / (2 * x) + (x - 1)**4``, evaluated as
    ``5 * pi * sinc(10 * x) + (x - 1)**4`` with ``sinc(t) = sin(pi * t) / (pi * t)``. The
    sinc form defines the removable singularity at x = 0 by its limit, ``5 * pi + 1``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 1)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points, 1)[:, 0]
    return 5 * np.pi * np.sinc(10 * samples) + (samples - 1) ** 4


def colville(points: FloatArray) -> FloatArray:
    """Evaluate the four-dimensional Colville benchmark.

    ``f(x) = 100 * (x_1**2 - x_2)**2 + (x_1 - 1)**2 + (x_3 - 1)**2 + 90 * (x_3**2 - x_4)**2 +
    10.1 * ((x_2 - 1)**2 + (x_4 - 1)**2) + 19.8 * (x_2 - 1) * (x_4 - 1)``. Two
    Rosenbrock-type valleys, coupled. Minimum 0 at (1, 1, 1, 1).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2, x3, x4 = _samples(points, 4).T
    return cast(
        FloatArray,
        100 * (x1**2 - x2) ** 2
        + (x1 - 1) ** 2
        + (x3 - 1) ** 2
        + 90 * (x3**2 - x4) ** 2
        + 10.1 * ((x2 - 1) ** 2 + (x4 - 1) ** 2)
        + 19.8 * (x2 - 1) * (x4 - 1),
    )


# The 25 centers of De Jong's fifth function: every pair of the grid values -32, -16, 0, 16, 32,
# with the first coordinate varying fastest. The tables are read-only constants.
_DEJONG5_GRID = read_only_array(np.array([-32.0, -16.0, 0.0, 16.0, 32.0]))
_DEJONG5_CENTERS = read_only_array(
    np.column_stack((np.tile(_DEJONG5_GRID, 5), np.repeat(_DEJONG5_GRID, 5)))
)
_DEJONG5_OFFSETS = read_only_array(np.arange(1.0, 26.0))


def dejong5(points: FloatArray) -> FloatArray:
    """Evaluate De Jong's fifth function.

    With the 25 centers ``a_k`` of the grid ``{-32, -16, 0, 16, 32}**2``, ``f(x) = 1 / (0.002
    + sum_{k=1..25} 1 / (k + (x_1 - a_k1)**6 + (x_2 - a_k2)**6))``. Each center gives a
    steep well on a flat plateau, and the wells have different depths. Minimum about 0.998
    at (-32, -32).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points, 2)
    squared_distance_power = np.sum(
        (samples[:, None, :] - _DEJONG5_CENTERS[None, :, :]) ** 6,
        axis=2,
    )
    return 1.0 / (0.002 + np.sum(1.0 / (_DEJONG5_OFFSETS + squared_distance_power), axis=1))


def _hartman_terms(
    points: FloatArray,
    weights: FloatArray,
    centers: FloatArray,
    coefficients: FloatArray,
) -> FloatArray:
    """Return the sum of weighted exponential terms of the Hartman functions.

    For a row x the value is ``sum_i c_i * exp(-sum_j a_ij * (x_j - p_ij)**2)``.

    Parameters
    ----------
    points : FloatArray
        Finite design rows, shape (n_samples, n_variables).
    weights : FloatArray
        Nonnegative distance weights ``a``, shape (n_centers, n_variables).
    centers : FloatArray
        Center coordinates ``p``, shape (n_centers, n_variables).
    coefficients : FloatArray
        Term coefficients ``c``, shape (n_centers,).

    Returns
    -------
    FloatArray
        Sum of the terms of each row, shape (n_samples,). With nonnegative weights and positive
        coefficients, each value lies in ``[0, sum(c)]``; distant rows underflow to zero.
    """

    distances = points[:, None, :] - centers[None, :, :]
    exponents = np.sum(weights[None, :, :] * distances**2, axis=2)
    return np.sum(coefficients[None, :] * np.exp(-exponents), axis=1)


# Hartman tables: distance weights a, centers p, and term coefficients c. The tables are
# read-only constants. The three-dimensional and six-dimensional functions share c.
# The three-dimensional tables are those of Surjanovic and Bingham, Virtual Library of
# Simulation Experiments (https://www.sfu.ca/~ssurjano/hart3.html), centers to four decimals.
_HARTMAN_COEFFICIENTS = read_only_array(np.array([1.0, 1.2, 3.0, 3.2]))
_HARTMAN_THREE_WEIGHTS = read_only_array(
    np.array([[3.0, 10.0, 30.0], [0.1, 10.0, 35.0], [3.0, 10.0, 30.0], [0.1, 10.0, 35.0]])
)
_HARTMAN_THREE_CENTERS = read_only_array(
    np.array(
        [
            [0.3689, 0.1170, 0.2673],
            [0.4699, 0.4387, 0.7470],
            [0.1091, 0.8732, 0.5547],
            [0.0381, 0.5743, 0.8828],
        ]
    )
)


def hartman3(points: FloatArray) -> FloatArray:
    """Evaluate the canonical three-dimensional Hartman benchmark.

    ``f(x) = -sum_{i=1..4} c_i * exp(-sum_j a_ij * (x_j - p_ij)**2)``, with fixed tables a,
    p, and c. Four overlapping Gaussian wells. On ``[0, 1]**3`` the global minimum is about
    -3.86278 at (0.114614, 0.555649, 0.852547).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points, 3)
    return -_hartman_terms(
        samples, _HARTMAN_THREE_WEIGHTS, _HARTMAN_THREE_CENTERS, _HARTMAN_COEFFICIENTS
    )


_HARTMAN_SIX_WEIGHTS = read_only_array(
    np.array(
        [
            [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
            [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
            [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
            [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
        ]
    )
)
_HARTMAN_SIX_CENTERS = read_only_array(
    np.array(
        [
            [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
            [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
            [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
            [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
        ]
    )
)


def hartman4(points: FloatArray) -> FloatArray:
    """Evaluate the normalized four-dimensional Hartman benchmark.

    ``f(x) = (1.1 - sum_{i=1..4} c_i * exp(-sum_j a_ij * (x_j - p_ij)**2)) / 0.839``, with
    the first four columns of the six-dimensional tables a and p.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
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

    ``f(x) = -sum_{i=1..4} c_i * exp(-sum_j a_ij * (x_j - p_ij)**2)``, with fixed tables a,
    p, and c. Minimum about -3.32237 at (0.20169, 0.150011, 0.476874, 0.275332, 0.311652,
    0.6573).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 6)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points, 6)
    return -_hartman_terms(
        samples,
        _HARTMAN_SIX_WEIGHTS,
        _HARTMAN_SIX_CENTERS,
        _HARTMAN_COEFFICIENTS,
    )


# Canonical two-dimensional Langermann coefficients and centers (read-only constants).
_LANGERMANN_COEFFICIENTS = read_only_array(np.array([1.0, 2.0, 5.0, 2.0, 3.0]))
_LANGERMANN_CENTERS = read_only_array(
    np.array([[3.0, 5.0], [5.0, 2.0], [2.0, 1.0], [1.0, 4.0], [7.0, 9.0]])
)


def langermann(
    points: FloatArray,
    *,
    number_peaks: int = 5,
    coefficients: FloatArray | None = None,
    centers: FloatArray | None = None,
) -> FloatArray:
    """Evaluate a configurable Langermann benchmark.

    With the squared distance ``d_i = sum_j (x_j - A_ij)**2`` to center i,
    ``f(x) = sum_i c_i * exp(-d_i / pi) * cos(pi * d_i)``. The default case is the canonical one
    with five centers in two dimensions.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.
    number_peaks : int, default=5
        Positive number of centers m. A value other than 5 requires both ``coefficients`` and
        ``centers``.
    coefficients : array_like, optional
        Finite coefficients c, one per center. None uses the five canonical values.
    centers : array_like, optional
        Finite centers A, shape (m, n_dimensions). None uses the canonical centers, which require
        m = 5 and two dimensions.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.

    Raises
    ------
    ValueError
        The points are invalid, ``number_peaks`` is not a positive integer, or the coefficients
        or centers are missing, have another shape, or are not finite.
    """

    samples = _samples(points)
    if isinstance(number_peaks, bool) or not isinstance(number_peaks, int) or number_peaks <= 0:
        raise ValueError("number_peaks must be a positive integer")
    if coefficients is None:
        if number_peaks != 5:
            raise ValueError("coefficients are required unless number_peaks is five")
        coefficient_values = _LANGERMANN_COEFFICIENTS
    else:
        coefficient_values = as_float_array(coefficients, name="coefficients").reshape(-1)
    if centers is None:
        if number_peaks != 5 or samples.shape[1] != 2:
            raise ValueError("centers are required unless using the canonical five-by-two case")
        center_values = _LANGERMANN_CENTERS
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

    ``f(x) = 3 * (1 - x_1)**2 * exp(-x_1**2 - (x_2 + 1)**2) - 10 * (x_1 / 5 - x_1**3 -
    x_2**5) * exp(-x_1**2 - x_2**2) - exp(-(x_1 + 1)**2 - x_2**2) / 3``. Shifted Gaussian
    terms give separate peaks and valleys.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        3 * (1 - x1) ** 2 * np.exp(-(x1**2) - (x2 + 1) ** 2)
        - 10 * (x1 / 5 - x1**3 - x2**5) * np.exp(-(x1**2) - x2**2)
        - np.exp(-((x1 + 1) ** 2) - x2**2) / 3,
    )


def perm0db(points: FloatArray, *, beta: float = 10.0) -> FloatArray:
    """Evaluate the Perm 0, d, beta benchmark.

    ``f(x) = sum_{k=1..n} (sum_i (i + beta) * (x_i**k - (1 / i)**k))**2``. Minimum 0 at
    ``x_i = 1 / i``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.
    beta : float, default=10.0
        Finite real coupling coefficient.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.

    Raises
    ------
    ValueError
        The points are invalid, or ``beta`` is not a finite real scalar.
    """

    samples = _samples(points)
    beta = _finite_coefficient(beta, "beta")
    dimensions = samples.shape[1]
    indices = np.arange(1.0, dimensions + 1.0)
    powers = np.arange(1.0, dimensions + 1.0)
    powered = samples[:, :, None] ** powers[None, None, :]
    target = (1.0 / indices[:, None]) ** powers[None, :]
    weighted = (powered - target[None, :, :]) * (indices + beta)[None, :, None]
    return np.sum(np.sum(weighted, axis=1) ** 2, axis=1)


def permdb(points: FloatArray, *, beta: float = 0.5) -> FloatArray:
    """Evaluate the Perm d, beta benchmark.

    ``f(x) = sum_{k=1..n} (sum_i (i**k + beta) * ((x_i / i)**k - 1))**2``. Minimum 0 at
    ``x_i = i``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.
    beta : float, default=0.5
        Finite real coupling coefficient.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.

    Raises
    ------
    ValueError
        The points are invalid, or ``beta`` is not a finite real scalar.
    """

    samples = _samples(points)
    beta = _finite_coefficient(beta, "beta")
    dimensions = samples.shape[1]
    indices = np.arange(1.0, dimensions + 1.0)
    powers = np.arange(1.0, dimensions + 1.0)
    scaled_powers = (samples / indices[None, :])[:, :, None] ** powers[None, None, :]
    coefficients = indices[:, None] ** powers[None, :] + beta
    inner = np.sum((scaled_powers - 1.0) * coefficients[None, :, :], axis=1)
    return np.sum(inner**2, axis=1)


def power_sum(points: FloatArray, *, targets: FloatArray | None = None) -> FloatArray:
    """Evaluate the power-sum benchmark.

    ``f(x) = sum_{k=1..n} (sum_i x_i**k - b_k)**2`` with one target ``b_k`` per power. The default
    targets ``(8, 18, 44, 114)`` apply to four dimensions; then the minimum is 0 at the
    permutations of (1, 2, 2, 3).

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.
    targets : array_like, optional
        Finite targets b, one per dimension. None uses the default targets, which require four
        dimensions.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.

    Raises
    ------
    ValueError
        The points are invalid, or the targets are missing, have another length, or are not
        finite.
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


# Shekel well centers and offsets of the five-well, four-dimensional case (read-only constants).
_SHEKEL_CENTERS = read_only_array(
    np.array(
        [
            [4.0, 4.0, 4.0, 4.0],
            [1.0, 1.0, 1.0, 1.0],
            [8.0, 8.0, 8.0, 8.0],
            [6.0, 6.0, 6.0, 6.0],
            [3.0, 7.0, 3.0, 7.0],
        ]
    )
)
_SHEKEL_OFFSETS = read_only_array(np.array([0.1, 0.2, 0.2, 0.4, 0.4]))


def shekel(points: FloatArray) -> FloatArray:
    """Evaluate the four-dimensional Shekel benchmark with five wells.

    ``f(x) = -sum_{i=1..5} 1 / (sum_j (x_j - C_ij)**2 + beta_i)``, with fixed centers C and
    positive offsets beta that set the well depths. Minimum about -10.1532 at (4, 4, 4, 4).

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Objective value of each row.
    """

    samples = _samples(points, 4)
    squared_distance = np.sum((samples[:, None, :] - _SHEKEL_CENTERS[None, :, :]) ** 2, axis=2)
    return -np.sum(1.0 / (squared_distance + _SHEKEL_OFFSETS[None, :]), axis=1)


# ---------------------------------------------------------------------------
# Engineering benchmark.
# ---------------------------------------------------------------------------

_VACUUM_PERMITTIVITY = 8.8541878128e-12  # Vacuum permittivity in farads per meter.


def electrostatic_parallel_plate_micro_actuator_model(points: FloatArray) -> FloatArray:
    """Evaluate the electrostatic parallel-plate micro-actuator model.

    A spring holds one plate of a capacitor; a voltage pulls it toward the other plate. Pull-in is
    the loss of stable force equilibrium as the electrostatic attraction grows. For a uniform field,
    a constant permittivity, and a linear spring, pull-in happens at one third of the rest gap
    ``g``, at the voltage ``sqrt(8 * k * g**3 / (27 * eps * A))``. The function converts the inputs
    to International System of Units (SI) values before it computes the voltage.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3) or (n_samples, 4)
        Column 0 is the rest gap g in micrometers. Column 1 is the electrode area A in square
        micrometers. Column 2 is the spring stiffness k in newtons per meter (N/m). The optional
        column 3 is the permittivity eps in picofarads per meter (pF/m); without it, the model
        uses the vacuum permittivity. All values must be finite and strictly positive.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is the pull-in displacement in micrometers, one third of the rest gap. Column 1
        is the pull-in voltage in volts.

    Raises
    ------
    ValueError
        ``points`` is not a finite sample-major array with three or four strictly positive columns.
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

    gap_rest = samples[:, 0] * 1e-6  # Convert micrometers to meters.
    electrode_area = samples[:, 1] * 1e-12  # Convert square micrometers to square meters.
    spring_stiffness = samples[:, 2]

    # Convert picofarads per meter to farads per meter, or use vacuum permittivity.
    permittivity = (
        samples[:, 3] * 1e-12
        if samples.shape[1] >= 4
        else np.full(samples.shape[0], _VACUUM_PERMITTIVITY)
    )

    # Pull-in displacement is one third of the rest gap. Convert meters to micrometers.
    gap_pull_in = 1e6 * gap_rest / 3
    # Calculate the voltage at which stable spring-force equilibrium is lost.
    voltage_pull_in = np.sqrt(
        8.0 / 27.0 * spring_stiffness * gap_rest**3 / (permittivity * electrode_area)
    )
    return np.column_stack((gap_pull_in, voltage_pull_in))


def electrostatic_parallel_plate_micro_actuator_log10_voltage_model(
    points: FloatArray,
) -> FloatArray:
    """Evaluate the micro-actuator model with the pull-in voltage on a base-10 log scale.

    The function returns the pull-in displacement of
    :func:`electrostatic_parallel_plate_micro_actuator_model` and ``log10(v)`` in place of the
    pull-in voltage v. The inputs, units, and checks are the same.

    Over the registered domain the voltage spans several decades. A regression surrogate, such as
    a Gaussian process, then fits a target whose scale varies strongly across the domain. The
    logarithm maps the same responses to a range of a few units. It is strictly increasing on
    positive voltages, so ``v <= 100`` holds exactly when ``log10(v) <= 2``. The good designs and
    the classification boundary therefore stay the same, and a classifier that sees only good or
    bad labels, such as a support vector machine, gives the same result on both scales.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3) or (n_samples, 4)
        Rest gap in micrometers, electrode area in square micrometers, spring stiffness in N/m,
        and the optional permittivity in pF/m. All values must be finite and strictly positive.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is the pull-in displacement in micrometers. Column 1 is the base-10 logarithm of
        the pull-in voltage in volts.

    Raises
    ------
    ValueError
        ``points`` is not a finite sample-major array with three or four strictly positive columns.

    Notes
    -----
    The logarithm is rounded. A voltage that exceeds a limit by only a few rounding units can round
    to the logarithm of that limit, so the labels of the two scales can differ only for responses
    within a few rounding units of a limit.
    """

    responses = electrostatic_parallel_plate_micro_actuator_model(points)
    return np.column_stack((responses[:, 0], np.log10(responses[:, 1])))


# ---------------------------------------------------------------------------
# Composite benchmarks.
# ---------------------------------------------------------------------------


def trid_zakharov(points: FloatArray) -> FloatArray:
    """Evaluate the Trid and Zakharov benchmarks side by side.

    The two objectives keep their own scales; no scalarization combines them.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is :func:`trid`, column 1 is :func:`zakharov`.
    """

    return np.column_stack((trid(points), zakharov(points)))


def goldstein_price_three_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the Goldstein-Price and three-hump camel benchmarks side by side.

    The two objectives keep their own scales; no scalarization combines them.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite designs, one per row.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is :func:`goldstein_price`, column 1 is :func:`three_hump_camel`.
    """

    return np.column_stack((goldstein_price(points), three_hump_camel(points)))


def colville_dixon_price(points: FloatArray) -> FloatArray:
    """Evaluate the Colville and Dixon-Price benchmarks side by side.

    The two objectives keep their own scales; no scalarization combines them.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite designs, one per row. Colville requires four coordinates.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is :func:`colville`, column 1 is :func:`dixon_price`.
    """

    return np.column_stack((colville(points), dixon_price(points)))


# ---------------------------------------------------------------------------
# Named benchmark collection.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BenchmarkDefinition(ImmutableArrayRecord):
    """Metadata of one entry of the named benchmark collection.

    The benchmark function does not read the metadata, so the bounds do not restrict its input.
    Arrays are stored as read-only copies, so registered entries stay unchanged when callers share
    them.

    Attributes
    ----------
    display_name : str
        Name for display.
    function : Callable[[FloatArray], FloatArray]
        Vectorized benchmark function; it takes design rows.
    design_space_lower_bound, design_space_upper_bound : FloatArray
        Lower and upper design bounds, shape (n_dimensions,).
    desired_output_lower_limit : FloatArray
        Lower requirement limit of each output, shape (n_outputs,). ``-inf`` means no lower limit.
    desired_output_upper_limit : FloatArray
        Upper requirement limit of each output, shape (n_outputs,). ``+inf`` means no upper limit.
    a_space_mask : tuple[bool, ...]
        One flag per design variable. True marks an early-decision variable in the A-space. False
        marks a late-decision (compensation) variable in the B-space.
    regime : {"requirement-classification", "all-good-shape-only"} | None
        Whether the requirements separate good and bad designs in the domain. None derives it from
        the limits: all limits infinite gives ``"all-good-shape-only"``. An entry states it
        explicitly when a finite requirement also accepts the entire domain, as Levy-2 does.
    output_names, output_units : tuple[str, ...]
        One label and one unit per output. Empty tuples give ``Output 1``, ``Output 2``, and so on,
        with ``dimensionless`` units.

    Raises
    ------
    ValueError
        The bound shapes differ, the A-space flags do not match the design variables, ``regime``
        is not a listed name, or a nonempty label or unit tuple does not have one string per
        output.

    Notes
    -----
    A design is good when every output meets its inclusive requirement limits. These benchmarks
    have no physical feasibility requirements. An all-good case shows the response shape, but it
    cannot assess the good-versus-bad classification.
    """

    display_name: str
    function: Callable[[FloatArray], FloatArray]
    design_space_lower_bound: FloatArray
    design_space_upper_bound: FloatArray
    desired_output_lower_limit: FloatArray
    desired_output_upper_limit: FloatArray
    a_space_mask: tuple[bool, ...]
    regime: Literal["requirement-classification", "all-good-shape-only"] | None = None
    output_names: tuple[str, ...] = ()
    output_units: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the fields and fill the derived defaults; the class docstring states them."""
        lower = np.atleast_1d(
            as_float_array(self.design_space_lower_bound, name="design_space_lower_bound")
        )
        upper = np.atleast_1d(
            as_float_array(self.design_space_upper_bound, name="design_space_upper_bound")
        )
        if lower.shape != upper.shape:
            raise ValueError("design space lower/upper bounds must share a shape")
        if len(self.a_space_mask) != lower.shape[0]:
            raise ValueError("a_space_mask must have one entry per design variable")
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

        output_count = max(
            self.desired_output_lower_limit.size, self.desired_output_upper_limit.size
        )
        if self.regime is None:
            unlimited = np.all(np.isneginf(self.desired_output_lower_limit)) and np.all(
                np.isposinf(self.desired_output_upper_limit)
            )
            object.__setattr__(
                self,
                "regime",
                "all-good-shape-only" if unlimited else "requirement-classification",
            )
        else:
            object.__setattr__(
                self,
                "regime",
                parse_choice(
                    self.regime,
                    ("requirement-classification", "all-good-shape-only"),
                    name="regime",
                ),
            )
        for field_name, values, default in (
            (
                "output_names",
                self.output_names,
                tuple(f"Output {index + 1}" for index in range(output_count)),
            ),
            ("output_units", self.output_units, ("dimensionless",) * output_count),
        ):
            if not values:
                object.__setattr__(self, field_name, default)
            elif len(values) != output_count or any(not isinstance(value, str) for value in values):
                raise ValueError(f"{field_name} must contain one string per output")

        ImmutableArrayRecord.__post_init__(self)


def _def(
    display_name: str,
    function: Callable[[FloatArray], FloatArray],
    lower: ArrayLike,
    upper: ArrayLike,
    output_lower: ArrayLike,
    output_upper: ArrayLike,
    a_space_mask: tuple[bool, ...],
    *,
    regime: Literal["requirement-classification", "all-good-shape-only"] | None = None,
    output_names: tuple[str, ...] = (),
    output_units: tuple[str, ...] = (),
) -> BenchmarkDefinition:
    """Build a :class:`BenchmarkDefinition` from the literal values of a registry entry.

    Parameters
    ----------
    display_name : str
        Benchmark name for display.
    function : Callable[[FloatArray], FloatArray]
        Benchmark function.
    lower, upper : ArrayLike
        Design bounds, one entry per variable.
    output_lower, output_upper : ArrayLike
        Requirement limits, one entry per output.
    a_space_mask : tuple[bool, ...]
        One A-space flag per design variable.
    regime : {"requirement-classification", "all-good-shape-only"} | None
        Explicit regime, or None to derive it from the limits.
    output_names, output_units : tuple[str, ...]
        Output labels and units. Empty tuples use the defaults of BenchmarkDefinition.

    Returns
    -------
    BenchmarkDefinition
        The registry entry.
    """

    return BenchmarkDefinition(
        display_name=display_name,
        function=function,
        design_space_lower_bound=as_float_array(lower, name="lower"),
        design_space_upper_bound=as_float_array(upper, name="upper"),
        desired_output_lower_limit=as_float_array(output_lower, name="output_lower"),
        desired_output_upper_limit=as_float_array(output_upper, name="output_upper"),
        a_space_mask=a_space_mask,
        regime=regime,
        output_names=output_names,
        output_units=output_units,
    )


def _uniform(bound: float, dimensions: int) -> FloatArray:
    """Return a vector that repeats one bound value for ``dimensions`` variables.

    Parameters
    ----------
    bound : float
        Bound value.
    dimensions : int
        Nonnegative number of design variables.

    Returns
    -------
    FloatArray
        Vector of shape (dimensions,).
    """

    return np.full(dimensions, bound, dtype=np.float64)


_BENCHMARKS: dict[str, BenchmarkDefinition] = {
    # -- Mathematical benchmarks --------------------------------------------------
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
        regime="all-good-shape-only",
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
    # -- Composite benchmarks --------------------------------------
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
        output_names=("Pull-in displacement", "Pull-in voltage"),
        output_units=("micrometer", "V"),
    ),
    "MicroActuator3D-Log10Voltage": _def(
        "Electrostatic Parallel-Plate Micro Actuator, Log10 Voltage (3D)",
        electrostatic_parallel_plate_micro_actuator_log10_voltage_model,
        [0.5, 400, 0.1],
        [10, 250000, 100],
        [1, -np.inf],
        [np.inf, 2.0],
        (True, True, False),
        output_names=("Pull-in displacement", "Log10 of pull-in voltage"),
        output_units=("micrometer", "log10(V)"),
    ),
    "MicroActuator4D": _def(
        "Electrostatic Parallel-Plate Micro Actuator (4D)",
        electrostatic_parallel_plate_micro_actuator_model,
        [0.5, 400, 0.1, 9],
        [10, 250000, 100, 38],
        [1, -np.inf],
        [np.inf, 100],
        (True, True, False, False),
        output_names=("Pull-in displacement", "Pull-in voltage"),
        output_units=("micrometer", "V"),
    ),
}
BENCHMARK_REGISTRY: Mapping[str, BenchmarkDefinition] = MappingProxyType(_BENCHMARKS)
del _BENCHMARKS


def get_benchmark(name: str) -> BenchmarkDefinition:
    """Return the registered benchmark definition for a registry key.

    Parameters
    ----------
    name : str
        Registry key, for example ``"Ackley-2"`` or ``"MicroActuator3D"``.

    Returns
    -------
    BenchmarkDefinition
        The registered, read-only definition.

    Raises
    ------
    KeyError
        ``name`` is not a registered key.
    """

    try:
        return BENCHMARK_REGISTRY[name]
    except KeyError as error:
        raise KeyError(f"unknown benchmark {name!r}") from error
