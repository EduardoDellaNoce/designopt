# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded Gaussian mixtures for the tree-structured Parzen estimator (TPE).

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Each observation contributes a product of Gaussian kernels. One broad
kernel at the box center gives every region some probability, even with
few observations. All components have equal weight. Each coordinate uses
the larger gap to a neighboring center as its bandwidth. Tied centers
share a bandwidth. A lower limit on bandwidth prevents isolated spikes
as observations accumulate.

The joint mixture selects one component for the entire design. It keeps
associations between coordinates. The independent model selects a
component for each coordinate. It can therefore combine coordinates
from unrelated observations.

Each kernel is conditioned on its bounds. For integers, these bounds
extend half a unit past the first and last admissible integer. Rounding
a draw gives an integer whose probability is the integral over its unit
bin. Fixed coordinates have unit probability at their only value.

Examples
--------
>>> import numpy as np
>>> grid = np.array([[0.], [1.], [2.]])
>>> model = fit_parzen(grid[:1], grid[0], grid[-1], integer_variables=np.array([0]))
>>> round(float(np.exp(model.log_probability(grid)).sum()), 10)
1.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from designoptpy.core.arrays import BoolArray, FloatArray, IntArray


def _log_bin_mass(distance: FloatArray, step: FloatArray) -> FloatArray:
    """Integrate a standard Gaussian over bins with the given centers and widths."""
    # Reflection avoids subtracting two cumulative probabilities close to one.
    center = -np.abs(distance)
    # Subtract in log space. Individual tail probabilities can underflow
    # even when the kernel dominates the mixture across many coordinates.
    high = log_ndtr(center + 0.5 * step)
    low = log_ndtr(center - 0.5 * step)
    # On a very wide integer range the two endpoints can round to the same
    # value. The midpoint rule then avoids cancellation with error O(step**2).
    narrow = np.log(step) - 0.5 * (np.log(2 * np.pi) + distance**2)
    with np.errstate(divide="ignore"):
        log_mass: FloatArray = high + np.log(-np.expm1(low - high))
    return np.where(step < 1e-7, narrow, log_mass)


@dataclass(frozen=True, slots=True, eq=False)
class Parzen:
    """Mixture centers in design units and bandwidths as fractions of the domain width."""

    lower: FloatArray
    upper: FloatArray
    integer: BoolArray
    centers: FloatArray
    width: FloatArray
    bandwidth: FloatArray
    lower_probability: FloatArray
    mass: FloatArray
    multivariate: bool

    def sample(self, count: int, *, rng: Generator) -> FloatArray:
        """Draw count designs using inverse Gaussian probabilities within each kernel."""
        dimension = self.centers.shape[1]
        components = rng.integers(
            len(self.centers), size=(count, 1 if self.multivariate else dimension)
        )
        indices = (components, np.arange(dimension))
        probability = (
            self.lower_probability[indices] + rng.random((count, dimension)) * self.mass[indices]
        )
        # A rounded endpoint would give an infinite normal quantile.
        probability = np.clip(probability, np.finfo(float).tiny, np.nextafter(1.0, 0.0))
        centers = self.centers[indices]
        shifts: FloatArray = self.bandwidth[indices] * ndtri(probability)
        with np.errstate(over="ignore"):
            shifts *= self.width
            points = centers + shifts
        # Round before adding a large integer offset. Adding it first can
        # round a whole interval of draws to the same half-integer.
        fraction, whole = np.modf(centers[:, self.integer])
        points[:, self.integer] = whole + np.rint(fraction + shifts[:, self.integer])
        return np.clip(points, self.lower, self.upper)

    def log_probability(self, points: FloatArray) -> FloatArray:
        """Return log densities with integer masses, or -inf outside the domain."""
        inside = np.all((points >= self.lower) & (points <= self.upper), axis=1)
        integers = points[:, self.integer]
        inside &= np.all(integers == np.rint(integers), axis=1)
        samples = points[inside]
        log_count = np.log(len(self.centers))
        joint = np.zeros((len(samples), len(self.centers)))
        independent = np.zeros(len(samples))
        for column in np.flatnonzero(self.upper > self.lower):
            width = self.width[column]
            bandwidth = self.bandwidth[:, column]
            distance = (samples[:, column, None] - self.centers[:, column]) / width / bandwidth
            if self.integer[column]:
                log_kernel = _log_bin_mass(distance, 1.0 / width / bandwidth)
            else:
                log_kernel = -0.5 * (np.log(2 * np.pi) + distance**2)
                log_kernel -= np.log(width) + np.log(bandwidth)
            log_kernel -= np.log(self.mass[:, column])
            if self.multivariate:
                joint += log_kernel
            else:
                independent += logsumexp(log_kernel, axis=1) - log_count

        result = np.full(len(points), -np.inf)
        result[inside] = logsumexp(joint, axis=1) - log_count if self.multivariate else independent
        return result


def validate_parzen_bounds(
    lower: FloatArray, upper: FloatArray, integer_variables: IntArray | None
) -> tuple[FloatArray, FloatArray, BoolArray, FloatArray]:
    """Return admissible limits, the integer mask, and widths including integer end bins.

    The bounds are vectors of equal length. Integer indices select coordinates
    whose admissible magnitudes must stay below 2**52 for exact half-unit edges.

    Raises
    ------
    ValueError
        A width is nonfinite, the domain is empty, or integer bin edges lack precision.
    """
    integer = np.zeros(len(lower), dtype=bool)
    if integer_variables is not None:
        integer[integer_variables] = True
    lower = np.where(integer, np.ceil(lower), lower)
    upper = np.where(integer, np.floor(upper), upper)
    if np.any(np.maximum(np.abs(lower[integer]), np.abs(upper[integer])) >= 2**52):
        raise ValueError("Integer bin edges require integer magnitudes below 2**52.")
    with np.errstate(over="ignore", invalid="ignore"):
        width = (upper - lower) + integer
    if np.any(upper < lower) or not np.isfinite(width).all():
        raise ValueError("Parzen kernels require nonempty bounds with finite widths.")
    return lower, upper, integer, width


def fit_parzen(
    points: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    *,
    integer_variables: IntArray | None = None,
    multivariate: bool = True,
) -> Parzen:
    """Fit bounded adaptive kernels in the original coordinates.

    Parameters
    ----------
    points : FloatArray, shape (m, d)
        Admissible designs. An empty set gives the broad prior alone.
    lower, upper : FloatArray, shape (d,)
        Finite coordinate bounds with finite widths.
    integer_variables : IntArray or None, default None
        Integer coordinate indices. Admissible integers must have magnitude below 2**52.
    multivariate : bool, default True
        Use one mixture component per design. False selects one per coordinate.

    Returns
    -------
    Parzen
        Mixture for drawing and scoring candidate designs.

    Raises
    ------
    ValueError
        A width is nonfinite, the domain is empty, or integer bin edges lack precision.
    """
    lower, upper, integer, width = validate_parzen_bounds(lower, upper, integer_variables)
    centers = np.vstack((points, lower + (upper - lower) / 2))
    bandwidth = np.ones_like(centers)
    lower_probability = np.zeros_like(centers)
    mass = np.ones_like(centers)
    # The TPE bandwidth floor shrinks with the sample count down to 1% of the range.
    minimum = 1 / min(100, len(centers) + 1)
    for column in np.flatnonzero(upper > lower):
        locations = centers[:, column]
        unique, index = np.unique(locations, return_inverse=True)
        gaps = np.diff(unique) / width[column]
        larger_gap = np.maximum(np.r_[0.0, gaps], np.r_[gaps, 0.0])
        bandwidth[:-1, column] = np.maximum(minimum, larger_gap[index[:-1]])

        # Normalize each component separately, so a boundary kernel retains its full weight.
        half = 0.5 if integer[column] else 0.0
        left = (lower[column] - locations - half) / width[column]
        right = (upper[column] - locations + half) / width[column]
        lower_probability[:, column] = ndtr(left / bandwidth[:, column])
        mass[:, column] = ndtr(right / bandwidth[:, column]) - lower_probability[:, column]
    return Parzen(
        lower, upper, integer, centers, width, bandwidth, lower_probability, mass, multivariate
    )
