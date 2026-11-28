# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate vectorized optimization benchmarks and expose their named benchmark collection.

Each scalar benchmark returns one value per input row. Composite benchmarks return one column for
each objective. A one-dimensional input represents one design. Mathematical benchmarks validate
finite inputs and required coordinate counts. Their formulas evaluate the supplied coordinates
directly; registered design bounds are separate metadata. Metadata describe the benchmark rather
than its evaluated response. The named collection of benchmarks is a registry. Evaluating several
design rows in one call is vectorization. The engineering model also validates positive physical
inputs. Selected NumPy expressions need local casts to state their known float-array output types. A
cast tells a static type checker the result type. It does not change the returned value.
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


def _samples(value: FloatArray, dimensions: int | None = None) -> FloatArray:
    """Validate a finite benchmark input with one sample per row and optional width.

    The function converts a one-dimensional design to one row. It rejects NaN or infinite values,
    arrays with more
    than two dimensions, or a required-width mismatch. Keeping samples in rows prevents accidental
    coordinate transposes.

    Parameters
    ----------
    value : FloatArray
        One design vector, shape (n_variables,), or design rows, shape (n_samples, n_variables).
    dimensions : int | None
        Required number of coordinates per row, or None to accept any width.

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
    """Validate one benchmark coefficient as a finite real scalar.

    Parameters
    ----------
    value : float
        Coefficient supplied by the caller.
    name : str
        Coefficient letter used in the error message.

    Returns
    -------
    float
        The coefficient as a Python float.

    Raises
    ------
    ValueError
        If the value is complex, not a scalar, NaN, or infinite.
    """
    coefficient = as_float_array(value, name=name)
    if coefficient.ndim != 0 or not np.isfinite(coefficient):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(coefficient)


def sphere(points: FloatArray) -> FloatArray:
    """Evaluate the sphere benchmark.

    The benchmark sums squared coordinates independently for each row. This separable quadratic has
    its minimum at the origin because every squared term is nonnegative.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Sum of squared coordinates for each sample.
    """

    samples = _samples(points)
    return np.sum(samples**2, axis=1)


def rosenbrock(points: FloatArray) -> FloatArray:
    """Evaluate the Rosenbrock benchmark.

    The benchmark sums squared residuals between adjacent coordinates and their squared
    predecessors, with a penalty for deviation from one. Coupling neighboring coordinates produces a
    curved valley. At least two coordinates are required.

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

    The benchmark adds a cosine modulation to each squared coordinate and sums the terms. The
    quadratic part sets overall growth, while periodic cosine terms create repeated local minima.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Rastrigin objective for every row.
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

    The benchmark combines an exponential of the root-mean-square coordinate radius with an
    exponential of the mean cosine modulation. The radial term and periodic term produce a central
    minimum with surrounding oscillations. The formula is ``-a*exp(-b*sqrt(mean(x**2))) -
    exp(mean(cos(c*x))) + a + e``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.
    a : float, default=20.0
        Finite radial amplitude: the depth of the radial funnel.
    b : float, default=0.2
        Finite radial decay rate: how fast the funnel flattens away from the origin.
    c : float, default=2*pi
        Finite cosine frequency: it sets the spacing of the local minima.

    Returns
    -------
    ndarray of shape (n_samples,)
        Ackley objective for every row.

    Raises
    ------
    ValueError
        If the points are invalid or a coefficient is not a finite real scalar.

    Notes
    -----
    The coefficients use the letters of the Surjanovic and Bingham benchmark library, so the
    formula is easy to compare with that reference. The defaults are the published values; with
    them the global minimum is zero at the origin. Other values change the landscape scale and
    the locations of the local minima. The registered benchmark entries use the defaults, so
    their output limits apply only to the defaults.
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

    The benchmark subtracts a product of dimension-scaled cosines from a scaled sum of squares, then
    adds one. The product couples coordinates and introduces oscillations into the quadratic growth.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Griewank objective for every row.
    """

    samples = _samples(points)
    indices = np.arange(1, samples.shape[1] + 1)
    return cast(
        FloatArray,
        1 + np.sum(samples**2, axis=1) / 4000 - np.prod(np.cos(samples / np.sqrt(indices)), axis=1),
    )


def schwefel(points: FloatArray) -> FloatArray:
    """Evaluate the Schwefel benchmark.

    The benchmark subtracts the sum of coordinate-weighted sine terms from a constant proportional
    to dimension. Each sine uses the square root of the absolute coordinate, which creates
    irregularly spaced oscillations.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Schwefel objective for every row.
    """

    samples = _samples(points)
    return cast(
        FloatArray,
        418.9829 * samples.shape[1] - np.sum(samples * np.sin(np.sqrt(np.abs(samples))), axis=1),
    )


def levy(points: FloatArray) -> FloatArray:
    """Evaluate the Levy benchmark.

    The benchmark transforms coordinates with w = 1 + (x - 1)/4 before combining squared
    displacement and sine terms. The first and last coordinates have separate endpoint terms.
    Oscillatory weights modulate the interior-coordinate penalties.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with at least one coordinate.

    Returns
    -------
    ndarray of shape (n_samples,)
        Levy objective for every row.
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

    The benchmark sums the negative product of each coordinate sine and a powered dimension-weighted
    sine. steepness controls the exponent and therefore the width of the oscillatory valleys. The
    calculation uses the supplied exponent directly.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.
    steepness : float, default=10.0
        Exponent controlling valley sharpness; conventionally positive.
        The function does not validate this parameter separately.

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

    The benchmark sums half of a quartic polynomial in each coordinate. Negative quadratic terms
    create competing wells, and the linear term makes the wells asymmetric.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Styblinski--Tang objective for every row.
    """

    samples = _samples(points)
    return 0.5 * np.sum(samples**4 - 16 * samples**2 + 5 * samples, axis=1)


def sum_squares(points: FloatArray) -> FloatArray:
    """Evaluate the dimension-weighted sum-squares benchmark.

    The benchmark multiplies each squared coordinate by its one-based (first index is 1)
    coordinate index, then sums. All weights are positive, so the origin minimizes this separable
    quadratic.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Weighted squared-coordinate sum for every row.
    """

    samples = _samples(points)
    return np.sum(np.arange(1, samples.shape[1] + 1) * samples**2, axis=1)


def sum_of_different_powers(points: FloatArray) -> FloatArray:
    """Evaluate the sum-of-different-powers benchmark.

    The benchmark sums absolute coordinate powers with exponents increasing from two onward. Each
    term is nonnegative and vanishes at the origin. Increasing powers changes the growth rate by
    coordinate.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Dimension-dependent absolute-power sum for every row.
    """

    samples = _samples(points)
    return np.sum(np.abs(samples) ** np.arange(2, samples.shape[1] + 2), axis=1)


def rotated_hyper_ellipsoid(points: FloatArray) -> FloatArray:
    """Evaluate the rotated hyper-ellipsoid benchmark.

    The benchmark sums squared coordinates with weights descending from the number of dimensions to
    one. These weights equal the number of cumulative coordinate sums containing each coordinate.
    The implementation evaluates that equivalent quadratic directly.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Sum of cumulative squared-coordinate sums for every row.
    """

    samples = _samples(points)
    return np.sum(np.arange(samples.shape[1], 0, -1) * samples**2, axis=1)


def dixon_price(points: FloatArray) -> FloatArray:
    """Evaluate the Dixon--Price benchmark.

    The benchmark penalizes the first coordinate relative to one, then sums dimension-weighted
    squared residuals between neighboring coordinates. The nonlinear adjacent-coordinate terms
    couple the design variables.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with at least one coordinate.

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

    The benchmark adds squared and fourth-power terms of a dimension-weighted coordinate sum to the
    coordinate sum of squares. The extra powers couple coordinates while remaining nonnegative.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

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

    The benchmark subtracts neighboring coordinate products from the sum of squared distances from
    one. The product terms couple adjacent coordinates in an otherwise quadratic objective.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with at least one coordinate.

    Returns
    -------
    ndarray of shape (n_samples,)
        Trid objective for every row.
    """

    samples = _samples(points)
    return np.sum((samples - 1) ** 2, axis=1) - np.sum(samples[:, 1:] * samples[:, :-1], axis=1)


def powell(points: FloatArray) -> FloatArray:
    """Evaluate the Powell singular benchmark.

    The benchmark processes each group of four coordinates with two squared terms and two
    fourth-power terms. The squared terms couple coordinate pairs, while the fourth powers produce
    flatter curvature near zero residuals. The coordinate count must be divisible by four.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with a coordinate count divisible by four.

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

    The benchmark sums three squared polynomial residuals in two coordinates. The powers of the
    second coordinate couple it nonlinearly to the first coordinate.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Beale objective values.
    """

    samples = _samples(points, 2)
    x1, x2 = samples.T
    return cast(
        FloatArray,
        (1.5 - x1 + x1 * x2) ** 2 + (2.25 - x1 + x1 * x2**2) ** 2 + (2.625 - x1 + x1 * x2**3) ** 2,
    )


def booth(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Booth benchmark.

    The benchmark sums two squared linear residuals in two coordinates. Their intersecting
    zero-residual lines define the quadratic minimum.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Booth objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2)


def matyas(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Matyas benchmark.

    The benchmark combines equal squared-coordinate terms with a negative cross product. The cross
    term rotates the principal axes of the quadratic surface.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Matyas objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, 0.26 * (x1**2 + x2**2) - 0.48 * x1 * x2)


def three_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional three-hump camel benchmark.

    The benchmark combines even powers through degree six in the first coordinate with a cross
    product and a squared second coordinate. Higher powers bound the surface growth, while lower
    powers create its local shape.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Three-hump camel objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, 2 * x1**2 - 1.05 * x1**4 + x1**6 / 6 + x1 * x2 + x2**2)


def six_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional six-hump camel benchmark.

    The benchmark combines even powers through degree six in the first coordinate and degree four in
    the second coordinate. A cross product couples the two directions and creates an asymmetric
    arrangement of stationary points.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Six-hump camel objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray, (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2
    )


def goldstein_price(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Goldstein--Price benchmark.

    The benchmark multiplies two shifted polynomial factors built from different linear combinations
    of two coordinates. The product couples the factors and creates a strongly varying objective
    surface.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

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

    The benchmark adds a squared residual from a parabolic relation to a cosine term in the first
    coordinate. The parabolic valley and periodic modulation produce separated low-value regions.
    The formula is ``a*(x2 - b*x1**2 + c*x1 - r)**2 + s*(1 - t)*cos(x1) + s``.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.
    a : float, default=1.0
        Finite valley scale: the weight of the squared residual.
    b : float, default=5.1/(4*pi**2)
        Finite valley curvature: the coefficient of ``x1**2``.
    c : float, default=5/pi
        Finite valley slope: the coefficient of ``x1``.
    r : float, default=6.0
        Finite valley shift: the constant subtracted inside the residual.
    s : float, default=10.0
        Finite cosine weight: it scales the cosine term and adds a constant.
    t : float, default=1/(8*pi)
        Finite cosine offset: the cosine term has the factor ``1 - t``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Branin objective values.

    Raises
    ------
    ValueError
        If the points are invalid or a coefficient is not a finite real scalar.

    Notes
    -----
    The coefficients use the letters of the Surjanovic and Bingham benchmark library, so the
    formula is easy to compare with that reference. With the published defaults, the function
    has three equivalent global minima of about 0.397887. Other values change the function scale
    and the minimum locations. The registered benchmark entry uses the defaults, so its output
    limits apply only to the defaults.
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

    The benchmark combines a sine of the coordinate sum with a squared coordinate difference and
    unequal linear terms. The quadratic difference penalizes separation, while the sine adds
    oscillation.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        McCormick objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, np.sin(x1 + x2) + (x1 - x2) ** 2 - 1.5 * x1 + 2.5 * x2 + 1)


def easom(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Easom benchmark.

    The benchmark multiplies two cosine terms by a negative Gaussian centered at (pi, pi). The
    exponential localizes the negative well around that center.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Easom objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray, -np.cos(x1) * np.cos(x2) * np.exp(-((x1 - np.pi) ** 2 + (x2 - np.pi) ** 2))
    )


def drop_wave(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional drop-wave benchmark.

    The benchmark computes the coordinate radius and applies a negative cosine ratio that depends
    only on that radius. The radial cosine creates rings, while the denominator reduces their
    amplitude away from the origin.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Drop-wave objective values.
    """

    x1, x2 = _samples(points, 2).T
    radius = np.sqrt(x1**2 + x2**2)
    return cast(FloatArray, -(1 + np.cos(12 * radius)) / (0.5 * radius**2 + 2))


def holder_table(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Holder-table benchmark.

    The benchmark takes the negative absolute product of two trigonometric terms and an exponential
    depending on coordinate radius. The absolute value makes the oscillatory product nonpositive.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Holder-table objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        -np.abs(np.sin(x1) * np.cos(x2) * np.exp(np.abs(1 - np.sqrt(x1**2 + x2**2) / np.pi))),
    )


def cross_in_tray(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional cross-in-tray benchmark.

    The benchmark combines the absolute sine product with a radial exponential, then applies a
    fractional power and negative scale. The radial exponential changes the amplitude of the
    repeated trigonometric wells.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Cross-in-tray objective values.
    """

    x1, x2 = _samples(points, 2).T
    exponential = np.exp(np.abs(100 - np.sqrt(x1**2 + x2**2) / np.pi))
    return cast(FloatArray, -1e-4 * (np.abs(np.sin(x1) * np.sin(x2) * exponential) + 1) ** 0.1)


def schaffer_2(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Schaffer N.2 benchmark.

    The benchmark uses a squared sine of the difference between squared coordinates, divided by a
    radial damping factor. The numerator creates oscillations, and the denominator reduces their
    amplitude at large radius.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Schaffer N.2 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray, 0.5 + (np.sin(x1**2 - x2**2) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2
    )


def schaffer_4(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Schaffer N.4 benchmark.

    The benchmark uses a squared cosine of a sine of the absolute squared-coordinate difference.
    It divides its
    centered value by a radial damping factor. Nested trigonometric terms create oscillations.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Schaffer N.4 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        0.5
        + (np.cos(np.sin(np.abs(x1**2 - x2**2))) ** 2 - 0.5) / (1 + 0.001 * (x1**2 + x2**2)) ** 2,
    )


def bukin_6(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bukin N.6 benchmark.

    The benchmark combines a square root of the absolute deviation from a parabola with an absolute
    first-coordinate penalty. Absolute values produce sharp changes along the zero-residual curves.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bukin N.6 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, 100 * np.sqrt(np.abs(x2 - 0.01 * x1**2)) + 0.01 * np.abs(x1 + 10))


def eggholder(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Eggholder benchmark.

    The benchmark sums two negative coordinate-weighted sine terms. Their square-root absolute
    arguments couple coordinates and create many oscillatory regions.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Eggholder objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        -(x2 + 47) * np.sin(np.sqrt(np.abs(x2 + x1 / 2 + 47)))
        - x1 * np.sin(np.sqrt(np.abs(x1 - x2 - 47))),
    )


def shubert(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Shubert benchmark.

    The benchmark multiplies two separate sums of five weighted cosine terms. The product combines
    the one-coordinate oscillations into a surface with repeated wells.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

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

    The benchmark adds separate cosine modulations to a weighted coordinate quadratic. The cosine
    terms shift the local surface while the quadratic controls large-coordinate growth.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bohachevsky N.1 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(
        FloatArray,
        x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1) - 0.4 * np.cos(4 * np.pi * x2) + 0.7,
    )


def bohachevsky_2(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.2 benchmark.

    The benchmark modulates a weighted coordinate quadratic with a product of two cosine terms. The
    product couples oscillations in the two coordinate directions.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bohachevsky N.2 objective values.
    """

    x1, x2 = _samples(points, 2).T
    cosine_product = np.cos(3 * np.pi * x1) * np.cos(4 * np.pi * x2)
    return cast(FloatArray, x1**2 + 2 * x2**2 - 0.3 * cosine_product + 0.3)


def bohachevsky_3(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Bohachevsky N.3 benchmark.

    The benchmark modulates a weighted coordinate quadratic with a cosine of a linear coordinate
    combination. This combination couples the periodic variation across both coordinates.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Bohachevsky N.3 objective values.
    """

    x1, x2 = _samples(points, 2).T
    return cast(FloatArray, x1**2 + 2 * x2**2 - 0.3 * np.cos(3 * np.pi * x1 + 4 * np.pi * x2) + 0.3)


def levy_13(points: FloatArray) -> FloatArray:
    """Evaluate the two-dimensional Levy N.13 benchmark.

    The benchmark combines a squared sine in the first coordinate with oscillatory
    squared-displacement terms around one. The second-coordinate sine terms modulate both
    displacement penalties.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Levy N.13 objective values.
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

    The benchmark multiplies a squared affine (linear terms plus a constant) coordinate term by a
    sine of another affine term. The squared factor changes the amplitude of the one-dimensional
    oscillation.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 1)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Forrester objective values.
    """

    samples = _samples(points, 1)[:, 0]
    return (6 * samples - 2) ** 2 * np.sin(12 * samples - 4)


def gramacy_lee_2012(points: FloatArray) -> FloatArray:
    """Evaluate the one-dimensional Gramacy--Lee 2012 benchmark.

    The benchmark adds a quartic displacement term to a scaled normalized sinc term. NumPy sinc
    evaluates sin(pi*t)/(pi*t) and defines its limiting value at zero. This gives the continuous
    extension of the removable singularity.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 1)
        Finite coordinates with one design per row. At zero, the removable singularity is evaluated
        by its continuous extension.

    Returns
    -------
    ndarray of shape (n_samples,)
        Gramacy--Lee objective values.
    """

    samples = _samples(points, 1)[:, 0]
    return 5 * np.pi * np.sinc(10 * samples) + (samples - 1) ** 4


def colville(points: FloatArray) -> FloatArray:
    """Evaluate the four-dimensional Colville benchmark.

    The benchmark combines two Rosenbrock-style adjacent-coordinate residuals with squared and
    cross-coordinate penalties around one. The residuals couple four coordinates into a quartic
    objective.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Colville objective values.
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
    """Evaluate De Jong's fifth function over its canonical 25 centers.

    The benchmark computes sixth-power coordinate distances from 25 fixed grid centers. It sums
    reciprocal distance terms with center-index offsets, then inverts the shifted sum. Each center
    contributes a localized low-value region.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        De Jong N.5 objective values.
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
    """Return the weighted exponential terms shared by Hartman functions.

    The function calculates weighted squared distances from every center, exponentiates their
    negatives, and sums with center coefficients. This evaluates Gaussian-shaped contributions for
    each sample without a loop over samples. For row x the result is ``sum_i c_i * exp(-sum_j a_ij *
    (x_j - p_ij)**2)``.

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
        Sum of the weighted terms for each row, shape (n_samples,). With nonnegative weights and
        positive coefficients, each value lies in ``[0, sum(c)]``; far rows underflow to zero.
    """

    distances = points[:, None, :] - centers[None, :, :]
    exponents = np.sum(weights[None, :, :] * distances**2, axis=2)
    return np.sum(coefficients[None, :] * np.exp(-exponents), axis=1)


# Hartman tables: distance weights a, centers p, and term coefficients c. The tables are
# read-only constants. The three-dimensional and six-dimensional functions share c.
_HARTMAN_COEFFICIENTS = read_only_array(np.array([1.0, 1.2, 3.0, 3.2]))
_HARTMAN_THREE_WEIGHTS = read_only_array(
    np.array([[3.0, 10.0, 30.0], [0.1, 10.0, 35.0], [3.0, 10.0, 30.0], [0.1, 10.0, 36.0]])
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

    The benchmark returns the negative sum of four weighted exponential terms at fixed
    three-dimensional centers. Each term decays with weighted squared distance, creating overlapping
    localized wells.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Hartman-3 objective values.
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

    The benchmark uses the first four coordinates of the six-dimensional Hartman center and
    weight tables. It shifts the exponential sum by 1.1 and divides by 0.839 to obtain the
    normalized four-dimensional convention.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite coordinates with one design per row.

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

    The benchmark returns the negative sum of four weighted exponential terms at fixed
    six-dimensional centers. Weighted squared distances control the shape and scale of each
    localized well.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 6)
        Finite coordinates with one design per row.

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

    The benchmark sums coefficient-weighted cosines of squared distances from the selected
    centers, with exponential radial decay. If default centers are used, it requires the
    canonical five-center, two-dimensional case. It validates supplied center and coefficient
    shapes before evaluation.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.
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

    The benchmark combines three polynomial factors with Gaussian exponential terms in two
    coordinates. The shifted exponential centers produce separate positive and negative surface
    features.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Peaks surface values.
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

    For each power from one through dimension, the benchmark sums weighted deviations from
    reciprocal-index coordinate powers. It then sums the squares of those totals. Squaring the
    coupled power residuals makes each contribution nonnegative.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.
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

    The benchmark scales coordinates by their one-based (first index is 1) indices, then forms
    coefficient-weighted power residuals relative to one. It sums squared residual totals across
    powers. The index scaling
    places the zero-residual design at the coordinate-index vector.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.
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

    The benchmark compares sums of coordinate powers with one target for each power from one
    through dimension. It sums squared differences. If targets are omitted, it uses the
    four-dimensional default target vector.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.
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
    """Evaluate the five-well, four-dimensional Shekel benchmark.

    The benchmark returns the negative sum of five reciprocal terms based on squared distances from
    fixed four-dimensional centers. Positive offsets keep each denominator nonzero and set each well
    depth.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 4)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples,)
        Shekel objective values using five canonical wells.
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

    The function returns one third of the rest gap and the voltage at pull-in for a linear-spring
    parallel-plate model. Pull-in is the loss of stable force equilibrium as electrostatic
    attraction increases. The displacement follows the force-balance and stability conditions. The
    calculation assumes a uniform electric field, constant permittivity, and a linear spring. The
    function converts input micrometers, square micrometers, and picofarads per meter to
    International System of Units (SI) values before calculating voltage.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3) or (n_samples, 4)
        Column 0 is the rest electrode gap in micrometers.
        Column 1 is the electrode area in square micrometers.
        Column 2 is the spring stiffness in newtons per meter (N/m).
        Optional column 3 is the dielectric permittivity in picofarads per meter (pF/m).
        If column 3 is omitted, the model uses vacuum permittivity.
        All supplied physical values must be strictly positive.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is the pull-in displacement in micrometers, equal to one
        third of the rest gap. Column 1 is the pull-in voltage in volts.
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

    The function returns the same pull-in displacement as
    :func:`electrostatic_parallel_plate_micro_actuator_model` and replaces the pull-in voltage
    ``v`` in volts by ``log10(v)``. The input columns, units, and checks are the same.

    Output scaling: over the registered domain, the voltage spans several decades. A regression
    surrogate, such as a Gaussian process, then fits a target whose scale varies strongly across
    the domain. The base-10 logarithm maps the same responses to a range of a few units. The
    logarithm is strictly increasing on positive voltages, so ``v <= 100`` holds exactly when
    ``log10(v) <= 2``. The good designs and the classification boundary therefore stay the same.
    A classifier that sees only good or bad labels, such as a support vector machine, gives the same
    result on both scales.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 3) or (n_samples, 4)
        Rest gap in micrometers, electrode area in square micrometers, spring stiffness in N/m, and
        optional permittivity in pF/m, as for the voltage model. All values must be finite and
        strictly positive.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is the pull-in displacement in micrometers. Column 1 is the base-10 logarithm of
        the pull-in voltage in volts.

    Raises
    ------
    ValueError
        If ``points`` is not a finite sample-major array with three or four strictly positive
        columns.

    Notes
    -----
    Limit: the logarithm is rounded. A voltage that exceeds a limit by only a few rounding units
    can round to the logarithm of that limit. Labels of the two scales can therefore differ only
    for responses within a few rounding units of a limit.
    """

    responses = electrostatic_parallel_plate_micro_actuator_model(points)
    return np.column_stack((responses[:, 0], np.log10(responses[:, 1])))


# ---------------------------------------------------------------------------
# Composite benchmarks.
# ---------------------------------------------------------------------------


def trid_zakharov(points: FloatArray) -> FloatArray:
    """Evaluate the Trid and Zakharov benchmarks side by side.

    The function evaluates Trid and Zakharov independently at the same input designs, then
    stacks their outputs as columns. This preserves both objective scales and produces a
    two-objective result without scalarization.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is Trid, column 1 is Zakharov.
    """

    return np.column_stack((trid(points), zakharov(points)))


def goldstein_price_three_hump_camel(points: FloatArray) -> FloatArray:
    """Evaluate the Goldstein-Price and Three-Hump Camel benchmarks side by side.

    The function evaluates Goldstein-Price and three-hump camel independently at the same input
    designs, then stacks their outputs as columns. This preserves both objective scales and produces
    a two-objective result without scalarization.

    Parameters
    ----------
    points : ndarray of shape (n_samples, 2)
        Finite coordinates with one design per row.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is Goldstein-Price, column 1 is Three-Hump Camel.
    """

    return np.column_stack((goldstein_price(points), three_hump_camel(points)))


def colville_dixon_price(points: FloatArray) -> FloatArray:
    """Evaluate the Colville and Dixon-Price benchmarks side by side.

    The function evaluates Colville and Dixon-Price independently at the same input designs, then
    stacks their outputs as columns. This preserves both objective scales and produces a
    two-objective result without scalarization.

    Parameters
    ----------
    points : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates with one sample per row; Colville requires exactly four.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Column 0 is Colville, column 1 is Dixon-Price.
    """

    return np.column_stack((colville(points), dixon_price(points)))


# ---------------------------------------------------------------------------
# Named benchmark collection.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BenchmarkDefinition(ImmutableArrayRecord):
    """Metadata describing one entry of the named benchmark collection.

    The record stores a benchmark callback, design bounds, desired output limits, and
    compensation-coordinate flags. Array fields are normalized and made read-only so registered
    benchmark entries remain stable when shared by callers. The callback evaluates the objective;
    the metadata does not constrain its input automatically.

    Attributes
    ----------
    display_name : str
        Human-readable name for display purposes.
    function : callable
        Vectorized benchmark function accepting a array with one sample per row.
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
        True marks an early-decision variable in the A-space. False marks a
        late-decision variable in the B-space, where compensation searches.
    regime : {"requirement-classification", "all-good-shape-only"} or None
        Whether the requirements distinguish good and bad designs in the domain.
        None derives the regime from the limits: all infinite limits select
        ``all-good-shape-only``. An entry can state this regime explicitly when a
        finite requirement also accepts its entire domain, as Levy-2 does.
    output_names, output_units : tuple of str, default=()
        One label and unit per output. Empty tuples select ``Output 1``, ``Output 2``,
        and so on, with ``dimensionless`` units.

    Notes
    -----
    A design is good when every output meets its inclusive requirement limits.
    These benchmarks have no physical feasibility requirements. An all-good case
    shows the response shape, but cannot assess good-versus-bad classification.
    """

    display_name: str
    function: Callable[[FloatArray], FloatArray]
    design_space_lower_bound: FloatArray
    design_space_upper_bound: FloatArray
    desired_output_lower_limit: FloatArray
    desired_output_upper_limit: FloatArray
    compensation_is_a_space: tuple[bool, ...]
    regime: Literal["requirement-classification", "all-good-shape-only"] | None = None
    output_names: tuple[str, ...] = ()
    output_units: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Normalize benchmark metadata and protect independent numerical array copies.

        The method requires matching bound shapes and one compensation flag per design
        coordinate. It completes the optional regime and output labels from their documented
        defaults.
        Explicit labels and units must have one string per output.
        Read-only metadata keeps shared registry entries stable without restricting callback inputs.

        No explicit inputs. The initialized fields are documented on :class:`BenchmarkDefinition`.

        Returns
        -------
        None
            The method validates and initializes this BenchmarkDefinition instance in place. It
            returns no value.
        """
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
    compensation_is_a_space: tuple[bool, ...],
    *,
    regime: Literal["requirement-classification", "all-good-shape-only"] | None = None,
    output_names: tuple[str, ...] = (),
    output_units: tuple[str, ...] = (),
) -> BenchmarkDefinition:
    """Build a :class:`BenchmarkDefinition` from loosely typed registered benchmark values.

    The function converts registered benchmark values to floating-point arrays, then constructs a
    read-only BenchmarkDefinition. Centralizing this conversion gives each registered benchmark
    entry the same array representation.

    Parameters
    ----------
    display_name : str
        Human-readable benchmark name.
    function : Callable[[FloatArray], FloatArray]
        Benchmark callback accepting design rows and returning output columns per row.
    lower, upper : ArrayLike
        Lower and upper design-bound vectors with the same length, one entry per variable.
    output_lower, output_upper : ArrayLike
        Desired lower and upper output-limit vectors, one entry per output.
    compensation_is_a_space : tuple[bool, ...]
        One flag per design variable that records the benchmark compensation convention.
    regime : {"requirement-classification", "all-good-shape-only"} or None
        Explicit experiment type, or None to derive it from infinite limits.
    output_names, output_units : tuple of str, default=()
        Output labels and units. Empty tuples use the defaults of BenchmarkDefinition.

    Returns
    -------
    BenchmarkDefinition
        Benchmark metadata with real array copies and the supplied callback.
    """

    return BenchmarkDefinition(
        display_name=display_name,
        function=function,
        design_space_lower_bound=as_float_array(lower, name="lower"),
        design_space_upper_bound=as_float_array(upper, name="upper"),
        desired_output_lower_limit=as_float_array(output_lower, name="output_lower"),
        desired_output_upper_limit=as_float_array(output_upper, name="output_upper"),
        compensation_is_a_space=compensation_is_a_space,
        regime=regime,
        output_names=output_names,
        output_units=output_units,
    )


def _uniform(bound: float, dimensions: int) -> FloatArray:
    """Return a constant bound vector repeated across ``dimensions`` variables.

    The function fills a floating-point vector with one bound value per coordinate. Registered
    benchmark entries use this representation when all coordinates have the same bound.

    Parameters
    ----------
    bound : float
        Repeated real endpoint value.
    dimensions : int
        Nonnegative number of design variables.

    Returns
    -------
    FloatArray
        Real vector with shape (dimensions,), filled with bound.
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
    """Look up one named benchmark collection entry by its registry key.

    The function returns the registered read-only definition for the exact key. It raises
    KeyError if the key is absent. Dictionary lookup preserves the registered benchmark naming
    convention without modifying the selected benchmark.

    Parameters
    ----------
    name : str
        Registered benchmark key, e.g. ``"Ackley-2"`` or ``"MicroActuator3D"``.

    Returns
    -------
    BenchmarkDefinition
        The matching registered benchmark entry.

    Raises
    ------
    KeyError
        If ``name`` is not a registered benchmark.
    """

    try:
        return BENCHMARK_REGISTRY[name]
    except KeyError as error:
        raise KeyError(f"unknown benchmark {name!r}") from error
