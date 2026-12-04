# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Gaussian-process surrogate with one independent model per output.

A Gaussian process (GP) models an unknown response as a random function with the prior
``f ~ GP(h(x) @ beta, k(x, x'))``:

- The mean basis ``h`` supplies trend functions. The coefficients ``beta`` weight them.
- The covariance kernel ``k`` gives the covariance of two responses from their design
  coordinates. Its length scales set how fast the correlation decreases along each
  coordinate. One scale per coordinate is called automatic relevance determination (ARD).
- Each observation adds independent noise of variance ``sigma**2``.

The hyperparameters are the continuous settings of the covariance model: the length
scales, the signal standard deviation, the rational-quadratic shape, and the noise
standard deviation.

Fit. Integration over the unknown function values gives the Gaussian density of the
observations: the marginal likelihood. For a fixed covariance, the generalized
least-squares coefficients ``beta`` maximize it, so the fit inserts them (a profile
likelihood). The optimizer then maximizes the profiled log marginal likelihood over the
hyperparameters (type-II maximum likelihood). This calibrates the predictive variance that
uncertainty-based acquisitions use. The fit is exact: it factors the full covariance with a
Cholesky factorization, ``K + sigma**2 * I = L @ L.T``, and uses no sparse approximation.

Native kernels give the optimizer an analytic gradient. Near the maximum, a
finite-difference gradient can be wrong by as much as the gradient itself, because it
divides the rounding error of the likelihood by a small step. Callable kernels use finite
differences.

The noise standard deviation is ``sigma = lower_bound + exp(gamma)`` with an unconstrained
``gamma``. The lower bound keeps ``K + sigma**2 * I`` positive definite and well
conditioned. The bound is in response units, so the fit changes with the response units.

An optimizer start converges when the optimizer reports success. It also converges when
L-BFGS-B stops in the line search (``ABNORMAL``) below its start value, because that
iterate cannot be improved at the available precision. An iteration or evaluation limit is
nonconvergence: the hyperparameters are then not the maximum-likelihood estimate.

Family selection. The kernel and basis families are discrete choices. Cross-validation in
original response units selects them, because a likelihood comparison across bases with
different coefficient counts favors larger bases. A validation fold is a group of rows that
one fit does not use; the predictions on these rows score the choice.

Independence. Each output has its own families, hyperparameters, and Cholesky factor.
Design measures are different physical quantities with different smoothness and noise.
Separate settings keep one rough output from shortening the length scales of a smooth
output, and give each output its own uncertainty. Outputs share only the training rows and
the design standardization. The cost grows linearly with the output count.

Prediction. For a query ``x`` with the cross-covariance ``k(x)`` to the training designs:

- ``mean(x) = h(x) @ beta + k(x) @ w`` with ``w = (K + sigma**2 * I)^-1 (y - H @ beta)``;
- ``latent_variance(x) = k(x, x) - v.T @ v`` with ``v = L^-1 k(x).T``.

One forward triangular solve gives ``v``, so the subtracted term is a sum of squares. A
variance that rounding makes negative is clipped to 0. The response variance adds
``sigma**2``. The latent variance describes the modeled function. A new evaluation reduces
the latent variance but not the observation noise, so acquisitions use the latent variance.

Limits:

- The returned deviations are conditional on the fitted coefficients, hyperparameters, and
  families. They include no uncertainty from the estimation or selection of these.
- The deviations are marginal. They describe each output and query separately, not their
  joint correlations.
- A covariance must be positive semidefinite: every weighted combination of responses has
  a nonnegative variance. Finite, symmetric entries with a nonnegative diagonal do not
  establish this property. Noise can make a valid covariance positive definite, but it does
  not generally repair an invalid one.
- A fit with ``n`` rows and ``m`` outputs stores ``m`` dense ``n``-by-``n`` factors, about
  ``8 * m * n**2`` bytes. Each factorization costs on the order of ``n**3`` operations,
  and each likelihood evaluation repeats it. The library does not limit ``n``.
- Prediction processes query rows in blocks of bounded temporary memory. The block size
  depends only on the training-row count and the kernel type.

Examples
--------
>>> import numpy as np
>>> from designoptpy.surrogate import GaussianProcessSurrogate
>>> x = np.linspace(0.0, 1.0, 8).reshape(-1, 1)
>>> model = GaussianProcessSurrogate(kernel_candidates=None, basis_candidates=None)
>>> prediction = model.fit(x, np.sin(6.0 * x)).predict(np.array([[0.5]]))
>>> prediction.mean.shape, prediction.standard_deviation.shape
((1, 1), (1, 1))
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, fields, replace
from itertools import product
from math import isqrt
from typing import Any, Literal, NamedTuple, Self, cast

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from designoptpy.core.arrays import FloatArray, IntArray, read_only_array
from designoptpy.core.choices import check_choice_names, choice_key, parse_choice
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.acquisition import _SCIPY_MINIMIZE_METHOD_NAMES
from designoptpy.surrogate.model_protocols import (
    FitFailureKind,
    MeasureSelection,
    Prediction,
    _appended_training_matrices,
    _finite_training_rows,
    _matrix,
    _measure_selection_indices,
    _OptimizerConvergenceError,
    _real_numeric_array,
    _training_row_record,
)
from designoptpy.surrogate.model_selection import ModelSelectionPolicy

GaussianKernelFunction = Callable[[FloatArray, FloatArray, FloatArray], FloatArray]
GaussianBasisFunction = Callable[[FloatArray], FloatArray]
GaussianKernelName = Literal[
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
]
GaussianBasisName = Literal["zero", "constant", "linear", "quadratic"]

# The documented native names, in the order of GaussianKernelName and GaussianBasisName.
_NATIVE_KERNEL_NAMES: tuple[GaussianKernelName, ...] = (
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
)
_NATIVE_BASIS_NAMES: tuple[GaussianBasisName, ...] = ("zero", "constant", "linear", "quadratic")
# Text values of optimize_hyperparameters: the whole selections, the continuous settings, and
# the discrete choices that the resolver rejects with a specific message.
_HYPERPARAMETER_SELECTION_NAMES = ("all", "auto", "none", "off")
_HYPERPARAMETER_NAMES = ("length_scale", "signal", "noise", "shape")
_DISCRETE_CHOICE_NAMES = ("basisfunction", "kernelfunction")


def _canonical_hyperparameter_selection(
    value: bool | str | Sequence[str],
) -> bool | str | tuple[str, ...]:
    """Return ``optimize_hyperparameters`` with each known name in its canonical spelling.

    Parameters
    ----------
    value : bool, str, or sequence of str
        The option value. A text names a whole selection or one setting; a sequence names
        settings.

    Returns
    -------
    bool, str, or tuple of str
        A Boolean unchanged; a text or each sequence entry replaced by the canonical name that
        it matches under the choice-name rule of :mod:`designoptpy.core.choices`. A text that
        matches no name stays unchanged, so the resolver reports it as unknown. A sequence
        becomes a tuple.
    """
    if isinstance(value, bool):
        return value
    known = (*_HYPERPARAMETER_SELECTION_NAMES, *_HYPERPARAMETER_NAMES, *_DISCRETE_CHOICE_NAMES)
    check_choice_names(known)
    keys = {choice_key(name): name for name in known}

    def canonical(item: object) -> object:
        """Return the canonical name of one text entry, or the entry unchanged.

        Parameters
        ----------
        item : object
            One text or sequence entry.

        Returns
        -------
        object
            The canonical name, or ``item`` when it is not text or matches no name.
        """
        return keys.get(choice_key(item), item) if isinstance(item, str) else item

    if isinstance(value, str):
        return cast(str, canonical(value))
    return tuple(cast(str, canonical(item)) for item in value)


# Default discrete families of the per-output selection, in alphabetical order for the
# kernels. Every kernel fits one length scale per design coordinate.
_DEFAULT_KERNEL_CANDIDATES: tuple[GaussianKernelName, ...] = (
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
    "squared_exponential",
)
_DEFAULT_BASIS_CANDIDATES: tuple[GaussianBasisName, ...] = (
    "zero",
    "constant",
    "linear",
    "quadratic",
)

# Default overrides of the reduced recovery fit: a squared-exponential kernel with a
# constant basis, no family search, and one marginal-likelihood fit from the data-based
# initial values. The recovery uses one optimizer start.
_DEFAULT_FALLBACK_OPTIONS: dict[str, object] = {
    "kernel": "squared_exponential",
    "basis": "constant",
    "kernel_candidates": None,
    "basis_candidates": None,
    "length_scale": None,
    "signal_standard_deviation": None,
    "noise_standard_deviation": None,
    "noise_standard_deviation_lower_bound": None,
    "optimize_hyperparameters": True,
    "optimizer_starts": 1,
}
# Options that a recovery fit cannot change: the shared design standardization and the
# recovery policy itself.
_FIXED_FALLBACK_OPTIONS = frozenset({"standardize", "fit_failure_action", "fallback_options"})

# Floor of the data-based initial values and of the noise lower bound. A zero spread, for
# example of a constant coordinate or response, then still gives a positive scale.
_MINIMUM_SCALE = 1e-3
# Smallest offset of the first optimization start above the noise lower bound. The fit
# optimizes the logarithm of the distance above the bound, so that distance must be positive.
_INITIAL_NOISE_OFFSET = 1e-3
# Ranges of the additional starts: length scales in [1e-3, 1e3] and noise standard
# deviations in [1e-4, max(1e-3, 10 * std(y))], both log-uniform. The length-scale range
# spans six orders of magnitude around the unit spread of standardized designs.
_START_LENGTH_SCALE_RANGE = (1e-3, 1e3)
_START_NOISE_MINIMUM = 1e-4
# A fitted noise standard deviation within this relative distance of its lower bound
# counts as a fit at the bound.
_NOISE_BOUND_RELATIVE_TOLERANCE = 1e-3

# SciPy methods that use no gradient. They receive no gradient callable, because SciPy
# warns when a gradient is passed to them.
_GRADIENT_FREE_METHODS = frozenset({"nelder-mead", "powell", "cobyla", "cobyqa"})

# Prediction splits query rows into blocks whose pairwise temporaries use about 32 MiB.
# The block size is fixed, so it is not a limit and never refuses a query.
_PREDICTION_BLOCK_BYTES = 32 * 1024**2
# A single-output fit keeps the raw coordinate differences of its training designs for the
# likelihood gradient when they use at most 32 MiB (8 * n_dimensions * n_samples**2 bytes).
# Larger fits form them again in every evaluation, with the same bits.
_GRADIENT_DIFFERENCE_BYTES = 32 * 1024**2
# The covariance and the likelihood gradient share one scaled squared distance only when
# the cancellation ratio of every coordinate is at most 2**21. The shared r**2 then agrees
# with the subtract-before-scale sum to about eps * 2**21, about 4.7e-10 relative; see
# _scaled_distances_keep_separation.
_SHARED_DISTANCE_CANCELLATION_LIMIT = 2.0**21


class _OptimizerConfigurationError(ValueError):
    """Identify optimizer configuration defects that must never trigger fallback."""


class _OptimizedSettings(NamedTuple):
    """Name the continuous settings that marginal-likelihood optimization changes.

    Parameters
    ----------
    length_scale : bool
        Optimize the length scales.
    signal : bool
        Optimize the signal standard deviation of a native kernel.
    noise : bool
        Optimize the noise standard deviation.
    shape : bool
        Optimize the rational-quadratic shape.
    """

    length_scale: bool
    signal: bool
    noise: bool
    shape: bool


class _GaussianProcessFittingError(RuntimeError):
    """Identify a recognized fitting failure when numerical recovery is disabled."""


def _log_scaled_squared_distances(
    left: FloatArray,
    right: FloatArray,
    length_scale: FloatArray,
    *,
    out: FloatArray,
) -> FloatArray:
    """Write logarithmic scaled squared distances without overflowing coordinates.

    Parameters
    ----------
    left, right : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates paired across the two sample sets.
    length_scale : ndarray of shape (n_dimensions,)
        Positive finite correlation scales.
    out : ndarray of shape (n_left, n_right)
        Owned writable destination. Its previous values are replaced.

    Returns
    -------
    ndarray of shape (n_left, n_right)
        Natural logarithms of scaled squared distances. Coincident rows give
        negative infinity, which represents the logarithm of zero distance.

    Notes
    -----
    The function subtracts coordinates before it divides by tiny scales. If subtraction
    itself overflows, the finite coordinates have opposite signs. Their absolute
    difference is then their absolute-value sum, evaluated in logarithmic space.
    The function adds coordinate contributions with log-sum-exp. This computes the
    logarithm of a sum without storing distances outside the floating-point range.
    It reuses the destination and one pairwise coordinate buffer. One Boolean mask
    identifies overflowed differences. Coordinate log buffers have one sample axis.
    """
    out.fill(-np.inf)
    for coordinate, scale in enumerate(length_scale):
        with np.errstate(over="ignore", divide="ignore"):
            differences = np.subtract(left[:, None, coordinate], right[None, :, coordinate])
            overflowed = np.isinf(differences)
            np.abs(differences, out=differences)
            np.log(differences, out=differences)
            if np.any(overflowed):
                np.logaddexp(
                    np.log(np.abs(left[:, coordinate]))[:, None],
                    np.log(np.abs(right[:, coordinate]))[None, :],
                    out=differences,
                    where=overflowed,
                )
        differences -= np.log(scale)
        differences *= 2.0
        np.logaddexp(out, differences, out=out)
        del differences, overflowed
    return out


def _sample_standard_deviation(values: FloatArray) -> FloatArray:
    """Return column sample standard deviations.

    Parameters
    ----------
    values : ndarray of shape (n_rows, n_columns)
        Finite real matrix.

    Returns
    -------
    ndarray of shape (n_columns,)
        Nonnegative standard deviations with the divisor ``n_rows - 1``. One row gives
        zeros.

    Notes
    -----
    The data-based initial values use this sample standard deviation. The plain formula
    applies; values far outside ordinary engineering magnitudes can overflow.
    """
    if values.shape[0] < 2:
        return np.zeros(values.shape[1], dtype=np.float64)
    return np.std(values, axis=0, ddof=1)


def _design_standardization(designs: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the design center and scale of the standardization rule.

    Parameters
    ----------
    designs : ndarray of shape (n_rows, n_dimensions)
        Finite accepted training designs, one design per row.

    Returns
    -------
    center : ndarray of shape (n_dimensions,)
        Column means. A near-constant column (see Notes) gets 0.
    scale : ndarray of shape (n_dimensions,)
        Column sample standard deviations with the divisor ``n_rows - 1``. A
        near-constant column gets 1.

    Raises
    ------
    ValueError
        If a column mean or standard deviation leaves the finite float64 range.

    Notes
    -----
    Behavior. A standardized column is ``(x_j - center_j) / scale_j``. A column whose
    sample standard deviation is below ``sqrt(eps)``, about ``1.49e-8``, is
    near-constant: center 0 and scale 1 leave it unchanged. An exactly constant column,
    including every column of a one-row fit, is also near-constant, whatever the
    rounding of its mean.

    Theory. Standardization gives every coordinate unit spread, so one length-scale range
    suits every coordinate. A fixed length scale then means a distance in sample standard
    deviations of its coordinate. A constant column carries no distance information, so
    it stays unchanged.

    The absolute threshold keeps rounding noise of a constant column from becoming a
    unit spread. The exact-constant test keeps that promise also for large constant
    values, whose mean can round by more than ``sqrt(eps)``. A test of the spread alone
    could scale such a column by the rounding spread of its mean.

    Limit: the threshold is in design units. A coordinate whose genuine spread is
    below about ``1.5e-8`` is not rescaled. Rescale such a coordinate before fitting.
    The function applies the plain formulas, with no rescue arithmetic.
    Data far outside ordinary engineering magnitudes therefore raise ``ValueError``
    instead of a wrong scale.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(designs, axis=0)
        spread = _sample_standard_deviation(designs)
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(spread)):
        raise ValueError("design_samples cannot be standardized within the finite numerical range")
    near_constant = (spread < np.sqrt(np.finfo(np.float64).eps)) | np.all(
        designs == designs[0], axis=0
    )
    return np.where(near_constant, 0.0, mean), np.where(near_constant, 1.0, spread)


def _scaled_squared_distances(
    left: FloatArray,
    right: FloatArray,
    length_scale: FloatArray,
    kernel: GaussianKernelName,
) -> tuple[FloatArray, bool]:
    """Evaluate the scaled squared distances of a native kernel between two sample sets.

    Parameters
    ----------
    left : ndarray of shape (n_left, n_dimensions)
        Finite designs in fitting coordinates.
    right : ndarray of shape (n_right, n_dimensions)
        Finite designs in fitting coordinates.
    length_scale : ndarray of shape (n_dimensions,)
        Positive finite correlation scales, one per coordinate.
    kernel : str
        Native kernel name. It selects how overflowing distances are stored.

    Returns
    -------
    distances : ndarray of shape (n_left, n_right)
        New matrix of ``r**2 = sum(((x - x') / length_scale)**2)``, or of ``log(r**2)``
        when ``logarithmic`` is True. An entry is ``inf`` where ``r**2`` overflows.
    logarithmic : bool
        True only for the rational-quadratic kernel when a direct distance is not finite.

    Notes
    -----
    Behavior. The function divides both sample sets by the length scales and calls
    ``cdist(..., metric="sqeuclidean")``. When a scaled coordinate or a distance
    overflows, it computes every distance again in logarithmic space with
    :func:`_log_scaled_squared_distances`, which subtracts the coordinates before it
    scales them. The rational-quadratic kernel keeps these logarithms, because its heavy
    tail gives a nonzero correlation also where ``r**2`` overflows. The other kernels take
    the exponential again. An overflowing distance then becomes ``inf``, and its
    correlation is 0.

    Theory. Every native correlation depends on the designs only through ``r**2``, and so
    does the length-scale gradient of the likelihood (:func:`_native_kernel_log_gradient`).
    One call can therefore serve both the covariance and its gradient.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        scaled_left = left / length_scale
        scaled_right = right / length_scale
        distances: FloatArray = cdist(scaled_left, scaled_right, metric="sqeuclidean")
    if np.all(np.isfinite(distances)):
        return distances, False
    # Subtract coordinates before scaling when scaled operands overflow.
    _log_scaled_squared_distances(left, right, length_scale, out=distances)
    if kernel == "rational_quadratic":
        # Logarithmic distances preserve rational-quadratic heavy tails.
        return distances, True
    with np.errstate(over="ignore"):
        np.exp(distances, out=distances)
    return distances, False


def _scaled_distances_keep_separation(designs: FloatArray) -> bool:
    """Tell whether scaling before subtraction keeps the separation of the designs.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, n_dimensions)
        Finite training designs in fitting coordinates.

    Returns
    -------
    bool
        True when the cancellation ratio ``kappa_j`` of every coordinate ``j`` is at most
        ``2**21``. ``kappa_j`` is the largest ``(|v| + |w|) / (w - v)`` over neighbors
        ``v < w`` of the sorted distinct values of the coordinate. A coordinate with one
        distinct value passes. A ratio that is not finite fails.

    Notes
    -----
    Behavior. The likelihood fit shares the distances of
    :func:`_scaled_squared_distances` between the covariance and its gradient only when
    this check passes. Otherwise the gradient forms ``r**2`` by subtracting before it
    scales. Unstandardized designs near ``1e15`` that differ by ``0.125`` fail the check.

    Theory. :func:`_scaled_squared_distances` rounds each quotient ``x_j / l_j`` before it
    subtracts. The difference of the two quotients therefore has an error of at most
    ``eps / 2 * (|x_j| + |x'_j|) / l_j``. Relative to the true difference
    ``|x_j - x'_j| / l_j``, the error is at most
    ``eps / 2 * (|x_j| + |x'_j|) / |x_j - x'_j|``. The length scale cancels, so one check
    per fit holds for every length scale in the normal floating-point range. For sorted
    values ``a < b < c``, the ratio ``(|a| + |c|) / (c - a)`` is at most the larger of the
    two neighbor ratios, because a ratio of two sums is at most the larger of the two
    ratios (the mediant inequality). Neighbors therefore give the largest ratio,
    ``kappa_j``. A squared difference has twice the relative error, ``eps * kappa_j``, and
    the sum ``r**2`` of nonnegative terms has at most the largest relative error of its
    terms. With ``kappa_j <= 2**21``, the shared ``r**2`` therefore agrees with the
    subtract-before-scale sum to about ``eps * 2**21``, about ``4.7e-10`` relative.
    This loss of digits in a difference of nearly equal numbers is called cancellation.
    With a large ``kappa_j``, it can round two distinct designs to one point. The
    exponential-kernel factor ``R / r`` then gives a zero length-scale gradient.

    Cost. One sort per coordinate, once per fit. The ratio grows about with the square
    of the number of random designs, so large fits can fail the check and then form
    ``r**2`` again in every gradient evaluation.
    """
    for column in designs.T:
        values = np.unique(column)
        if values.size < 2:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            # An overflowing sum or gap gives inf or NaN, which fails the comparison.
            ratio = (np.abs(values[:-1]) + np.abs(values[1:])) / np.diff(values)
        if not np.max(ratio) <= _SHARED_DISTANCE_CANCELLATION_LIMIT:
            return False
    return True


def _correlation_from_distances(
    distances: FloatArray,
    logarithmic: bool,
    kernel: GaussianKernelName,
    rational_quadratic_alpha: float,
) -> FloatArray:
    """Turn scaled squared distances into a native kernel correlation, in place.

    Parameters
    ----------
    distances : ndarray of shape (n_left, n_right)
        Owned writable result of :func:`_scaled_squared_distances`. The function replaces
        its values.
    logarithmic : bool
        True when ``distances`` holds ``log(r**2)`` instead of ``r**2``.
    kernel : str
        Native kernel name.
    rational_quadratic_alpha : float
        Positive finite shape of the rational-quadratic kernel. Other kernels ignore it.

    Returns
    -------
    ndarray of shape (n_left, n_right)
        The ``distances`` array, now holding correlations in ``[0, 1]``. Coincident designs
        give 1.

    Raises
    ------
    ValueError
        If ``kernel`` is not a native kernel name.

    Notes
    -----
    With ``r**2 = sum(((x - x') / length_scale)**2)``, the correlations are:

    - squared exponential: ``exp(-r**2 / 2)``;
    - exponential: ``exp(-r)``;
    - Matern 3/2: ``(1 + sqrt(3) r) exp(-sqrt(3) r)``;
    - Matern 5/2: ``(1 + sqrt(5) r + 5 r**2 / 3) exp(-sqrt(5) r)``;
    - rational quadratic: ``(1 + r**2 / (2 alpha))**(-alpha)``.

    Each is an ARD (automatic relevance determination) kernel, with one length scale
    per coordinate, divided by the signal variance. Matern products use their
    zero-covariance limit when distance decay vanishes. Rational-quadratic covariance
    adds its terms in logarithmic space. This avoids rounding a small increment away
    when the positive shape value is large.
    Stable addition of exponentials in logarithmic space is called log-sum-exp.
    """
    # The correlation replaces the distances in the same array.
    matrix = distances
    if kernel == "squared_exponential":
        matrix *= -0.5
        np.exp(matrix, out=matrix)
    elif kernel == "exponential":
        np.sqrt(matrix, out=matrix)
        matrix *= -1.0
        np.exp(matrix, out=matrix)
    elif kernel == "matern32":
        np.sqrt(matrix, out=matrix)
        matrix *= np.sqrt(3.0)
        decay = np.exp(-matrix)
        matrix += 1.0
        # The covariance tends to zero when the exponential underflows.
        matrix[decay == 0.0] = 0.0
        matrix *= decay
    elif kernel == "matern52":
        distance = np.sqrt(matrix)
        with np.errstate(over="ignore"):
            matrix *= 5.0 / 3.0
        distance *= np.sqrt(5.0)
        matrix += distance
        matrix += 1.0
        np.exp(-distance, out=distance)
        matrix[distance == 0.0] = 0.0
        matrix *= distance
    elif kernel == "rational_quadratic":
        # log(1 + d_squared / (2 * alpha)) retains small increments.
        # Log-space addition also avoids overflowing the division by alpha.
        if not logarithmic:
            with np.errstate(divide="ignore"):
                np.log(matrix, out=matrix)
        matrix -= np.log(2.0) + np.log(rational_quadratic_alpha)
        np.logaddexp(matrix, 0.0, out=matrix)
        with np.errstate(over="ignore"):
            matrix *= -rational_quadratic_alpha
        np.exp(matrix, out=matrix)
    else:
        raise ValueError("kernel is not supported")
    return matrix


@dataclass(frozen=True, slots=True)
class _GaussianOutputFit:
    """Fitted state of one independent single-output Gaussian process.

    Parameters
    ----------
    kernel : str or callable
        Kernel family that produced the fit.
    basis : str or callable
        Mean-basis family that produced the fit.
    length_scale : ndarray of shape (n_dimensions,)
        Fitted length scales in the fitting coordinates.
    rational_quadratic_alpha : float or None
        Fitted shape of a native rational-quadratic kernel; None for other kernels.
    signal_standard_deviation : float or None
        Fitted signal standard deviation of a native kernel, in response units. None for
        a callable kernel, which supplies its own covariance scale.
    noise_standard_deviation : float
        Fitted observation-noise standard deviation in response units.
    noise_standard_deviation_lower_bound : float
        Lower bound applied to the noise standard deviation, in response units.
    basis_coefficients : ndarray of shape (n_basis_terms,)
        Profiled (generalized least-squares) trend coefficients.
    cholesky_factor : ndarray of shape (n_samples, n_samples)
        Lower Cholesky factor ``L`` of ``K + noise_standard_deviation**2 * I``.
    representer_weights : ndarray of shape (n_samples,)
        Solution of ``(K + noise_standard_deviation**2 * I) w = y - H @ beta``.
    at_bounds : bool
        True when an optimized noise standard deviation ended at its lower bound.
    log_marginal_likelihood : float
        Profiled log marginal likelihood of the fitted settings.

    Notes
    -----
    The posterior mean is a weighted sum of covariances to the training designs. Its
    weights are the representer weights. A record is frozen after construction.
    """

    kernel: GaussianKernelName | GaussianKernelFunction
    basis: GaussianBasisName | GaussianBasisFunction
    length_scale: FloatArray
    rational_quadratic_alpha: float | None
    signal_standard_deviation: float | None
    noise_standard_deviation: float
    noise_standard_deviation_lower_bound: float
    basis_coefficients: FloatArray
    cholesky_factor: FloatArray
    representer_weights: FloatArray
    at_bounds: bool
    log_marginal_likelihood: float

    def frozen(self) -> _GaussianOutputFit:
        """Return a copy whose arrays are read-only snapshots.

        No call-time inputs.

        Returns
        -------
        _GaussianOutputFit
            Equal record with independent read-only arrays.
        """
        return replace(
            self,
            length_scale=read_only_array(self.length_scale, dtype=np.float64),
            basis_coefficients=read_only_array(self.basis_coefficients, dtype=np.float64),
            cholesky_factor=read_only_array(self.cholesky_factor, dtype=np.float64),
            representer_weights=read_only_array(self.representer_weights, dtype=np.float64),
        )


def _covariance_matrix(
    left: FloatArray,
    right: FloatArray,
    kernel: GaussianKernelName | GaussianKernelFunction,
    length_scale: FloatArray,
    rational_quadratic_alpha: float | None,
    signal_standard_deviation: float | None,
    distances: tuple[FloatArray, bool] | None = None,
) -> FloatArray:
    """Evaluate and validate the Gaussian process (GP) covariance between sample sets.

    Parameters
    ----------
    left : ndarray of shape (n_left, n_dimensions)
        Finite designs in fitting coordinates.
    right : ndarray of shape (n_right, n_dimensions)
        Finite designs in fitting coordinates. Pass the same object as ``left`` to
        request a self-covariance check.
    kernel : str or callable
        Native kernel name or covariance callable.
    length_scale : ndarray of shape (n_dimensions,)
        Positive finite correlation scales.
    rational_quadratic_alpha : float or None
        Shape of the native rational-quadratic kernel. None for other kernels.
    signal_standard_deviation : float or None
        Signal standard deviation of a native kernel, in response units. A callable
        kernel ignores it.
    distances : tuple of (ndarray, bool) or None, default=None
        Result of ``_scaled_squared_distances(left, right, length_scale, kernel)`` for a
        native kernel, which the caller shares with the likelihood gradient. The function
        copies the matrix, so the caller's distances stay unchanged. None computes them
        here, with the same bits. Pass None for a callable kernel.

    Returns
    -------
    ndarray of shape (n_left, n_right)
        New finite covariance matrix in squared response units.

    Raises
    ------
    ValueError
        If the matrix is not finite or has another shape, or the self-covariance of a
        callable kernel is not symmetric or has a negative diagonal.

    Notes
    -----
    A native kernel gives ``signal_standard_deviation**2`` times its correlation. A
    callable kernel returns the complete covariance, including its own scale. The model
    copies the callable's matrix, because fitting adds noise to it in place, and a
    callable can return a cached or read-only array that must stay unchanged.

    Only the self-covariance of a callable kernel gets the symmetry and diagonal checks.
    A native self-covariance has both properties by construction: each entry is an
    elementwise function of the pair distance, the direct and the logarithmic distance
    are exactly symmetric in IEEE arithmetic, and a coincident pair has correlation 1.
    """
    if callable(kernel):
        matrix = _real_numeric_array(kernel(left, right, length_scale), "kernel").copy()
    else:
        alpha = 1.0 if rational_quadratic_alpha is None else rational_quadratic_alpha
        if distances is None:
            squared, logarithmic = _scaled_squared_distances(left, right, length_scale, kernel)
        else:
            squared, logarithmic = distances[0].copy(), distances[1]
        matrix = _correlation_from_distances(squared, logarithmic, kernel, alpha)
        assert signal_standard_deviation is not None
        matrix *= signal_standard_deviation**2
    if matrix.shape != (left.shape[0], right.shape[0]) or np.any(~np.isfinite(matrix)):
        raise ValueError("kernel must return a finite left-sample by right-sample matrix")
    if left is right and callable(kernel):
        magnitude = float(np.max(np.abs(matrix), initial=0.0))
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12 * magnitude):
            raise ValueError("kernel self-covariance must be symmetric")
        if np.any(np.diag(matrix) < 0.0):
            raise ValueError("kernel self-covariance diagonal must be nonnegative")
    return matrix


def _prior_variance(samples: FloatArray, fit: _GaussianOutputFit) -> FloatArray:
    """Evaluate the prior variance of one fitted output at each design.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_dimensions)
        Designs in fitting coordinates.
    fit : _GaussianOutputFit
        Fitted output state.

    Returns
    -------
    ndarray of shape (n_samples,)
        Nonnegative prior variances in squared response units. A native kernel gives
        ``signal_standard_deviation**2`` for every design.

    Raises
    ------
    ValueError
        If a kernel callable returns an invalid self-covariance block.

    Notes
    -----
    Self-covariance is the covariance of a design with itself, equal to its prior
    response variance. A callable kernel is evaluated on square blocks of at most
    2048 rows, so the temporary block stays near 32 MiB.
    """
    if not callable(fit.kernel):
        assert fit.signal_standard_deviation is not None
        return np.full(samples.shape[0], fit.signal_standard_deviation**2)
    diagonal = np.empty(samples.shape[0], dtype=np.float64)
    # A square block of 2048 rows holds the fixed 32 MiB of float64 values.
    block_rows = isqrt(_PREDICTION_BLOCK_BYTES // np.dtype(np.float64).itemsize)
    for start in range(0, samples.shape[0], block_rows):
        stop = min(start + block_rows, samples.shape[0])
        block = samples[start:stop]
        covariance = _covariance_matrix(block, block, fit.kernel, fit.length_scale, None, None)
        diagonal[start:stop] = np.diag(covariance)
    return diagonal


def _basis_matrix(
    designs: FloatArray,
    basis: GaussianBasisName | GaussianBasisFunction,
) -> FloatArray:
    """Build a finite Gaussian-process mean-basis matrix.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, n_dimensions)
        Designs in fitting coordinates.
    basis : str or callable
        Native basis name or basis callable.

    Returns
    -------
    ndarray of shape (n_samples, n_basis_terms)
        Finite basis matrix. The number of columns depends on the basis:

        - ``"zero"``: no columns;
        - ``"constant"``: one intercept column;
        - ``"linear"``: ``1 + n_dimensions`` columns;
        - ``"quadratic"``: ``1 + 2 * n_dimensions`` columns.

    Raises
    ------
    ValueError
        If the basis is not supported, or a basis callable returns a matrix that is
        not finite or has another row count.

    Notes
    -----
    A mean basis supplies functions whose weighted combination describes the
    response trend. The returned matrix has one row per design and one column per
    basis function. ``"zero"`` has no columns, and ``"quadratic"`` holds the constant,
    the coordinates, and their squares, without cross products.
    """
    if callable(basis):
        matrix = _real_numeric_array(basis(designs), "basis")
        if matrix.ndim == 1:
            matrix = matrix[:, None]
    elif basis == "zero":
        matrix = np.empty((designs.shape[0], 0), dtype=np.float64)
    elif basis == "constant":
        matrix = np.ones((designs.shape[0], 1), dtype=np.float64)
    elif basis == "linear":
        matrix = np.column_stack((np.ones(designs.shape[0]), designs))
    elif basis == "quadratic":
        matrix = np.column_stack((np.ones(designs.shape[0]), designs, designs**2))
    else:
        raise ValueError("basis is not supported")
    if matrix.ndim != 2 or matrix.shape[0] != designs.shape[0] or np.any(~np.isfinite(matrix)):
        raise ValueError("basis callable must return a finite sample-major matrix")
    return matrix


def _profile_fit(
    covariance: FloatArray,
    basis: FloatArray,
    response: FloatArray,
) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    """Factor one covariance, profile the basis coefficients, and evaluate the likelihood.

    Parameters
    ----------
    covariance : ndarray of shape (n_samples, n_samples)
        Training covariance plus noise variance, ``C = K + sigma**2 * I``.
    basis : ndarray of shape (n_samples, n_basis_terms)
        Mean-basis matrix ``H`` of the training designs.
    response : ndarray of shape (n_samples,)
        Training responses ``y`` of one output, in response units.

    Returns
    -------
    negative_log_likelihood : float
        ``0.5 * r' C^-1 r + sum(log(diag(L))) + 0.5 * n * log(2 * pi)``.
    cholesky_factor : ndarray of shape (n_samples, n_samples)
        Lower factor ``L`` with ``L @ L.T = C``.
    coefficients : ndarray of shape (n_basis_terms,)
        Profiled coefficients ``beta``.
    representer_weights : ndarray of shape (n_samples,)
        ``C^-1 r`` with the residual ``r = y - H @ beta``.

    Raises
    ------
    numpy.linalg.LinAlgError
        If ``C`` is not numerically positive definite.

    Notes
    -----
    For a fixed covariance, the likelihood is largest at the generalized
    least-squares coefficients ``beta = argmin ||L^-1 (y - H beta)||``. Whitening by
    ``L^-1`` turns this into an ordinary least-squares problem. Inserting these
    coefficients removes ``beta`` from the optimization; this is a profile likelihood.
    The zero basis has no coefficients, so its prior mean is zero in response units.

    Rank-deficient basis. A whitened basis can be rank deficient, for example a linear
    or quadratic basis with a constant design column. The function then returns the
    minimum-norm coefficients of :func:`numpy.linalg.lstsq`, the rule of every other
    least-squares model of this package. Another rule, such as a basic solution with
    some coefficients zero, also solves the problem.

    Every least-squares solution gives the same fitted values at the training rows, so
    all solutions agree there. Predictions that change the unidentified direction
    differ, for example for a query that changes a constant coordinate. The data do not
    identify the trend along that direction. Remove such columns, or use the ``"zero"``
    or ``"constant"`` basis.
    """
    factor = cholesky(covariance, lower=True, check_finite=False)
    whitened_response = solve_triangular(factor, response, lower=True, check_finite=False)
    if basis.shape[1]:
        whitened_basis = solve_triangular(factor, basis, lower=True, check_finite=False)
        coefficients = np.linalg.lstsq(whitened_basis, whitened_response, rcond=None)[0]
        whitened_residual = whitened_response - whitened_basis @ coefficients
    else:
        coefficients = np.empty(0, dtype=np.float64)
        whitened_residual = whitened_response
    weights = solve_triangular(factor, whitened_residual, lower=True, trans="T", check_finite=False)
    value = (
        0.5 * float(whitened_residual @ whitened_residual)
        + float(np.sum(np.log(np.diag(factor))))
        + 0.5 * response.shape[0] * np.log(2.0 * np.pi)
    )
    return value, factor, coefficients, weights


def _native_kernel_log_gradient(
    designs: FloatArray,
    kernel: GaussianKernelName,
    length_scale: FloatArray,
    rational_quadratic_alpha: float | None,
    signal_variance: float,
    prior_covariance: FloatArray,
    weight_matrix: FloatArray,
    differences: FloatArray | None = None,
    distances: tuple[FloatArray, bool] | None = None,
) -> tuple[FloatArray, float | None]:
    """Contract the length-scale and shape derivatives of a native covariance with a weight matrix.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, n_dimensions)
        Finite training designs in fitting coordinates.
    kernel : str
        Native kernel name.
    length_scale : ndarray of shape (n_dimensions,)
        Positive finite correlation scales.
    rational_quadratic_alpha : float or None
        Positive finite shape of the rational-quadratic kernel. None for other kernels.
    signal_variance : float
        Positive finite prior variance ``sigma_f**2``, in squared response units.
    prior_covariance : ndarray of shape (n_samples, n_samples)
        Noise-free training covariance ``K = sigma_f**2 * R``, with the correlation ``R``.
    weight_matrix : ndarray of shape (n_samples, n_samples)
        Symmetric finite matrix ``W`` of the contraction.
    differences : ndarray of shape (n_dimensions, n_samples, n_samples) or None, default=None
        Raw coordinate differences ``x_j - x'_j`` of ``designs``, as the caller's cache.
        None forms them again for each coordinate. Both give the same bits.
    distances : tuple of (ndarray, bool) or None, default=None
        Result of ``_scaled_squared_distances(designs, designs, length_scale, kernel)``,
        which the caller shares with the covariance of ``prior_covariance``. The function
        only reads it. Pass it only when :func:`_scaled_distances_keep_separation` passes
        for ``designs``. None forms ``r**2`` here by subtracting before scaling, when the
        kernel reads ``r``. The squared-exponential kernel does not read it.

    Returns
    -------
    length_gradient : ndarray of shape (n_dimensions,)
        ``0.5 * sum(W * dK/dlog(length_scale_j))`` for each coordinate ``j``.
    shape_gradient : float or None
        ``0.5 * sum(W * dK/dlog(alpha))`` for the rational-quadratic kernel; None for the
        other kernels. Extreme settings can give nonfinite entries; the caller checks them.

    Notes
    -----
    Behavior. Let ``D_j = ((x_j - x'_j) / length_scale_j)**2`` and ``r**2 = sum_j D_j``.
    Every native correlation depends on the designs only through ``r**2``, so the chain
    rule gives ``dK/dlog(length_scale_j) = sigma_f**2 * g(r) * D_j`` with
    ``g = -2 dR/d(r**2)``:

    - squared exponential: ``g = R``;
    - exponential: ``g = R / r``, and 0 at ``r = 0``;
    - Matern 3/2: ``g = 3 exp(-sqrt(3) r)``;
    - Matern 5/2: ``g = (5/3) (1 + sqrt(5) r) exp(-sqrt(5) r)``;
    - rational quadratic: ``g = R / (1 + u)`` with ``u = r**2 / (2 alpha)``.

    The rational-quadratic shape derivative is
    ``dK/dlog(alpha) = alpha K (u / (1 + u) - log(1 + u))``.

    Theory. For coincident designs the exponential factor ``R / r`` is undefined, but
    ``D_j / r <= r`` tends to 0, so the derivative is 0.
    Far apart, ``g(r) * D_j`` tends to 0 for every native kernel.
    An entry whose factor underflows to 0 therefore contributes 0, also when ``D_j``
    overflows.
    The rational-quadratic terms use ``log(u)``, as :func:`_correlation_from_distances`
    does, so a large ``u`` does not overflow. Where the direct distances overflow,
    ``distances`` holds ``log(r**2)``, which these terms use directly.
    The sum of an elementwise product, ``sum(W * T)``, is the Frobenius inner product.
    ``numpy.vdot`` evaluates it without a temporary matrix.

    Cost. With ``distances``, the factor ``g(r)`` reads ``r**2`` from the scaled squared
    distances of the covariance, so the function does not form ``r**2`` again. This is
    the shared distance step. The squared-exponential factor ``g = R`` is the correlation
    itself, so that kernel reads no distance. The function forms each coordinate matrix
    ``D_j`` once for the contraction. One buffer holds the current ``D_j``. A caller that
    fits one design set many times can pass the raw ``differences`` once; the subtraction
    then does not repeat. The division by the length scale comes before the square, so a
    large or small raw difference cannot overflow or underflow before scaling.

    Rounding. ``distances`` sums ``(x_j / l_j - x'_j / l_j)**2``, the form of ``cdist``,
    while ``D_j`` uses ``((x_j - x'_j) / l_j)**2``. Where
    :func:`_scaled_distances_keep_separation` passes, the two agree to about ``4.7e-10``
    relative, and usually in the last bits. Where it fails, cancellation can round
    distinct designs to one point, so the caller passes no ``distances``. The function
    then sums the ``D_j``, in coordinate order; where that sum overflows, the
    rational-quadratic kernel uses logarithmic distances, as the covariance does.
    """
    n_samples = designs.shape[0]
    buffer = np.empty((n_samples, n_samples))

    def scaled_squared_difference(coordinate: int, scale: float) -> FloatArray:
        """Write ``D_j = ((x_j - x'_j) / length_scale_j)**2`` into the shared buffer.

        Parameters
        ----------
        coordinate : int
            Design coordinate ``j``.
        scale : float
            Positive finite length scale of the coordinate.

        Returns
        -------
        ndarray of shape (n_samples, n_samples)
            The shared buffer. The next call replaces its values.
        """
        if differences is None:
            np.subtract(designs[:, None, coordinate], designs[None, :, coordinate], out=buffer)
            np.divide(buffer, scale, out=buffer)
        else:
            np.divide(differences[coordinate], scale, out=buffer)
        return np.square(buffer, out=buffer)

    log_u = np.empty(0)
    log_one_plus_u = np.empty(0)
    if kernel == "squared_exponential":
        # g = R: the factor is the prior covariance; it is only read below.
        factor = prior_covariance
    else:
        if distances is None:
            # Subtract before scaling: r**2 keeps the separation of large coordinates.
            squared_distance = np.zeros((n_samples, n_samples))
            with np.errstate(over="ignore"):
                for coordinate, scale in enumerate(length_scale):
                    squared_distance += scaled_squared_difference(coordinate, scale)
            logarithmic = False
            if kernel == "rational_quadratic" and not np.all(np.isfinite(squared_distance)):
                # The heavy tail needs log(r**2) where r**2 overflows, as the covariance.
                _log_scaled_squared_distances(designs, designs, length_scale, out=squared_distance)
                logarithmic = True
        else:
            # The shared distance step: r**2 (or its logarithm) of the covariance.
            squared_distance, logarithmic = distances
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if kernel == "exponential":
                distance = np.sqrt(squared_distance)
                factor = prior_covariance / distance
                factor[distance == 0.0] = 0.0
            elif kernel == "matern32":
                distance = np.sqrt(squared_distance)
                factor = 3.0 * signal_variance * np.exp(-np.sqrt(3.0) * distance)
            elif kernel == "matern52":
                distance = np.sqrt(squared_distance)
                decay = np.exp(-np.sqrt(5.0) * distance)
                factor = (5.0 / 3.0) * signal_variance * (1.0 + np.sqrt(5.0) * distance) * decay
                factor[decay == 0.0] = 0.0
            elif kernel == "rational_quadratic":
                assert rational_quadratic_alpha is not None
                log_squared_distance = squared_distance if logarithmic else np.log(squared_distance)
                log_u = log_squared_distance - (np.log(2.0) + np.log(rational_quadratic_alpha))
                log_one_plus_u = np.logaddexp(log_u, 0.0)
                factor = prior_covariance * np.exp(-log_one_plus_u)
            else:
                raise ValueError("kernel is not supported")
    # The limit of g(r) * D_j is 0 where the factor underflows, also for D_j = inf.
    vanishing = factor == 0.0
    any_vanishing = bool(np.any(vanishing))
    length_gradient = np.empty(length_scale.size)
    with np.errstate(over="ignore", invalid="ignore"):
        for coordinate, scale in enumerate(length_scale):
            term = scaled_squared_difference(coordinate, scale)
            term *= factor
            if any_vanishing:
                term[vanishing] = 0.0
            length_gradient[coordinate] = 0.5 * float(np.vdot(weight_matrix, term))
    if kernel != "rational_quadratic":
        return length_gradient, None
    assert rational_quadratic_alpha is not None
    with np.errstate(over="ignore", invalid="ignore"):
        # u / (1 + u) = 1 / (1 + exp(-log(u))) stays finite when u overflows.
        ratio = 1.0 / (1.0 + np.exp(-log_u))
        shape_term = prior_covariance * (ratio - log_one_plus_u)
    shape_term[prior_covariance == 0.0] = 0.0
    shape_gradient = 0.5 * rational_quadratic_alpha * float(np.vdot(weight_matrix, shape_term))
    return length_gradient, shape_gradient


@dataclass(slots=True)
class GaussianProcessSurrogate:
    """Gaussian-process surrogate with one independent model per output.

    For each output, the fit selects a kernel and a basis family by cross-validation, fits
    the hyperparameters by maximum marginal likelihood, and factors the final covariance.
    The module docstring explains the method and its limits. The ``fitted_*`` properties
    give the fitted hyperparameters.

    Parameters
    ----------
    kernel : str or callable, default="squared_exponential"
        Covariance family when ``kernel_candidates`` is None: ``"squared_exponential"``,
        ``"exponential"``, ``"matern32"``, ``"matern52"``, or ``"rational_quadratic"``.
        Names follow the choice-name rule of :mod:`designoptpy.core.choices`. A callable
        ``kernel(left, right, length_scale)`` gets
        design matrices of shapes ``(n_left, d)`` and ``(n_right, d)`` in the fitting
        coordinates (see ``standardize``) and positive scales of shape ``(d,)``. It returns
        a finite, positive semidefinite ``(n_left, n_right)`` covariance in squared
        response units. A callable owns its covariance scale, so the fit gives it no signal
        standard deviation. The model copies the returned matrix, so a cached result stays
        unchanged.
    basis : str or callable, default="constant"
        Mean-basis family when ``basis_candidates`` is None. ``"zero"`` has no terms (prior
        mean 0). ``"constant"`` is an intercept. ``"linear"`` adds each coordinate.
        ``"quadratic"`` also adds each squared coordinate, without cross products. Names
        follow the choice-name rule of :mod:`designoptpy.core.choices`. A callable
        ``basis(designs)`` gets designs in the fitting
        coordinates. It returns a finite ``(n_samples, n_terms)`` matrix, or a
        ``(n_samples,)`` vector for one term, with the same columns at fit and prediction.
    length_scale : float, sequence of float, or None, default=None
        Positive finite initial length scales in the fitting coordinates. A scalar applies
        to every coordinate. None uses ``max(1e-3, std(x_j))`` for each coordinate
        ``x_j``: 1 after standardization, and ``1e-3`` for a near-constant coordinate.
    signal_standard_deviation : float or None, default=None
        Positive finite initial signal standard deviation ``sigma_f`` of a native kernel,
        in response units. The prior variance is ``sigma_f**2``. None uses
        ``max(1e-3, std(y) / sqrt(2))`` for each output ``y``.
    noise_standard_deviation : float or None, default=None
        Positive finite initial noise standard deviation ``sigma`` in response units. None
        uses ``max(1e-3, std(y) / sqrt(2))``. An optimized noise starts at
        ``max(sigma, lower_bound + 1e-3)``; a fixed noise is ``max(sigma, lower_bound)``.
    noise_standard_deviation_lower_bound : float or None, default=None
        Positive finite lower bound of the noise standard deviation in response units.
        None uses ``max(1e-3, 0.01 * std(y))``. For responses with a standard deviation
        below about 0.1, the ``1e-3`` part dominates, and the fit smooths variation near
        ``1e-3`` as noise. Set a smaller bound, or rescale the responses, to fit it.
    rational_quadratic_alpha : float, default=1.0
        Positive finite initial shape of the native rational-quadratic kernel.
    uncertainty_kind : {"response", "latent"}, default="response"
        Default uncertainty of :meth:`predict`. ``"response"`` includes the fitted
        observation noise; ``"latent"`` excludes it.
    standardize : bool, default=True
        True centers each design column on its training mean and divides it by its sample
        standard deviation (divisor ``n - 1``). A column whose standard deviation is below
        ``sqrt(eps)`` (about ``1.49e-8``), and every column of a one-row fit, stays
        unchanged. Each scoring and recovery fit standardizes on its own rows. Responses
        are never scaled. False keeps the original design coordinates.
    optimize_hyperparameters : bool, str, or sequence of str, default=True
        Hyperparameters that the fit optimizes; the others keep their initial values. True,
        ``"all"``, or ``"auto"`` selects all. False, ``"none"``, ``"off"``, or an empty
        sequence selects none. Otherwise, give one or more of ``"length_scale"``,
        ``"signal"`` (native kernels only), ``"noise"``, and ``"shape"``
        (rational-quadratic only). Names follow :mod:`designoptpy.core.choices`; the field
        stores the canonical names as a tuple. Select the kernel and basis with the
        candidate options instead. One accepted training row disables optimization.
    optimizer_method : str, default="L-BFGS-B"
        Method of :func:`scipy.optimize.minimize`, stored in the SciPy spelling.
    optimizer_options : mapping, optional
        Method options of :func:`scipy.optimize.minimize`. Empty keeps the SciPy defaults.
    skip_unused_gradient : bool, default=False
        True skips the analytic gradient of a native kernel when the method uses no
        gradient (``"Nelder-Mead"``, ``"Powell"``, ``"COBYLA"``, ``"COBYQA"``). Each
        likelihood evaluation is then cheaper. Tradeoff: by default, a setting with a
        nonfinite gradient is rejected. Without the gradient this rejection does not occur,
        so in extreme settings the fitted settings and the convergence result can change.
    optimizer_starts : int, default=1
        Positive number of optimizations per single-output fit. The first start uses the
        initial values. Each further start draws every optimized log length scale
        uniformly in ``[log(1e-3), log(1e3)]`` and the noise standard deviation
        log-uniformly in ``[1e-4, max(1e-3, 10 * std(y))]``. A drawn noise below
        ``lower_bound + 1e-3`` starts at ``lower_bound + 1e-3``. The signal standard deviation
        and the shape keep their initial values. Further starts run only when length scales
        or noise are optimized. The fit keeps the converged start with the
        largest log marginal likelihood. Tradeoff: each start adds one optimization; one
        start can stop in a poor local optimum.
    rng : numpy.random.Generator, int, or None, default=0
        Random source of the further starts. A nonnegative seed gives the same starts at
        every fit. A Generator advances. None uses fresh operating-system entropy. Unused
        with one start.
    fit_failure_action : {"fallback", "error"}, default="fallback"
        Action when the fit of one output fails numerically or does not converge.
        ``"fallback"`` refits that output once with ``fallback_options``; ``"error"``
        raises. The other outputs keep their fits. Invalid options and unrelated callback
        errors always propagate.
    fallback_options : mapping, optional
        Field overrides of the recovery fit, applied with :func:`dataclasses.replace`
        together with ``fit_failure_action="error"``. The default is
        ``{"kernel": "squared_exponential", "basis": "constant", "kernel_candidates": None,
        "basis_candidates": None, "length_scale": None, "signal_standard_deviation": None,
        "noise_standard_deviation": None, "noise_standard_deviation_lower_bound": None,
        "optimize_hyperparameters": True, "optimizer_starts": 1}``: one optimization from
        the data-based initial values, without family selection. An empty mapping retries
        the same configuration. Keys are constructor fields other than ``standardize``,
        ``fit_failure_action``, and ``fallback_options``.
    kernel_candidates : sequence of str or callable, or None, optional
        Nonempty kernel families that cross-validation compares for each output. The
        default is the five native kernels. None uses ``kernel``. A candidate whose scoring
        fit fails scores infinity. When every pair scores infinity, the fit uses the first
        pair. Tradeoff: the default 5 kernels, 4 bases, and 5 folds run 100 scoring fits per
        output before the final fit. None for both candidate options is about 100 times
        less work, but it compares no families.
    basis_candidates : sequence of str or callable, or None, optional
        Nonempty basis families that cross-validation compares. The default is
        ``("zero", "constant", "linear", "quadratic")``. None uses ``basis``. One kernel and
        one basis disable scoring.
    model_selection_folds : int, default=5
        Requested fold count, at least 2. The accepted row count can limit it. With fewer
        than two folds, the fit uses the first candidate pair without scoring.
    model_selection_policy : ModelSelectionPolicy, optional
        Partition, scorer, and observation weights of the family selection. The default is
        ``ModelSelectionPolicy()``. Its row metadata must match the accepted rows; see
        :class:`~designoptpy.surrogate.model_selection.ModelSelectionPolicy` for the default
        folds and loss and for appended rows.
    maximum_model_selection_fits : int, default=256
        Positive bound on the planned fits of one output: one scoring fit per candidate pair
        and fold, plus the final fit. The default search plans 101. The check runs before
        any fit.
    model_selection_workers : int, default=1
        Positive number of threads that fit candidate pairs. The results equal those of the
        serial run. The pool runs only for native kernels and bases with the SciPy
        optimizer, and not for a Generator ``rng`` with several starts, whose draws would
        follow the thread schedule. Tradeoff: a 400-row fit ran about 1.9 times faster with
        4 threads, but a 40-row fit ran slower, because Python code that holds the
        interpreter lock dominates small fits. BLAS threads multiply with these threads.
    optimizer : callable or None, default=None
        Replacement of :func:`scipy.optimize.minimize`, called as ``optimizer(objective,
        initial, method=..., jac=..., bounds=None, options=...)``. The unconstrained vector
        ``initial`` holds, in order, the logarithms of the optimized length scales, shape,
        and signal standard deviation, and ``log(sigma - lower_bound)`` of an optimized
        noise. ``jac`` is the analytic gradient of a native kernel, or None for a callable
        kernel or a gradient-free method. The result has ``success``, finite ``x`` and
        ``fun``, and ``message``.
    family_selection_interval : int or None, default=1
        Number of :meth:`update` calls per family selection. 1 selects at every update.
        ``k > 1`` selects at every ``k``-th update. None never selects in an update. An
        update without selection keeps each output's families and runs one fit per output
        instead of the full search. :meth:`fit` always selects. Tradeoff: new rows can favor
        another family, so predictions, uncertainty, and the designs that a learning loop
        selects can change. Trainers that call :meth:`update`, such as ``train_top_down``
        and ``train_bayesian_uncertainty``, use this option; ``train_active`` does not.
        Changed candidate options apply only at the next selection; call :meth:`fit` to
        select from them at once.
    update_warm_start : bool, default=False
        True starts the first optimization of each output in :meth:`update` from its
        previous fitted hyperparameters, when its kernel and basis do not change. Length
        scales keep their length in original design units. Tradeoff: a warm start can need
        fewer likelihood evaluations, but it can end in another local optimum.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted training data, one row per sample. None before fitting.
    accepted_rows : ndarray of int64 or None
        Ascending zero-based indices of the input rows whose values are all finite. After
        :meth:`fit`, they index its input rows. After :meth:`update`, they index
        ``[previous design_samples; new rows]``. Read-only. None before fitting.
    discarded_rows : int or None
        Number of input rows of the last fit or update with a NaN or infinite value. None
        before fitting.
    used_fallback : tuple of bool
        One entry per output: True when the recovery fit produced its model.
    fit_failures : tuple of str or None
        One entry per output: the message of the recovered failure, or None.
    fit_failure_kinds : tuple of {"convergence", "numerical", None}
        One entry per output. ``"convergence"``: no optimizer start converged.
        ``"numerical"``: a linear-algebra or floating-point error. None: no failure.
    hyperparameters_at_bounds : tuple of bool
        One entry per output: True when an optimized noise standard deviation ended within
        0.1 percent of its lower bound. The bound, not the data, then sets the noise, and
        the fit deserves a check.
    selected_kernel, selected_basis : tuple of str or callable
        One entry per output: the families that the selection chose. A recovered output
        keeps this entry; ``used_fallback`` shows that another family predicts. Empty
        before fitting.
    model_selection_scores : tuple of tuple of (kernel, basis, float)
        One tuple per output with the score of each candidate pair. Infinity marks a failed
        scoring fit. NaN marks an unscored pair (fewer than two folds). Empty when no
        scoring is configured. An update without selection keeps the last scores.
    model_selection_fit_count : tuple of int
        One entry per output: the scoring fits that ran, including failed fits. A failed
        candidate skips its remaining folds. 0 after an update without selection.
    model_selection_rows : int
        Accepted rows of the last family selection. A value below the row count of
        ``design_samples`` shows that the selection did not see the newest rows. 0 before
        fitting.

    Raises
    ------
    ValueError
        If an option is outside its stated domain, including an unknown kernel or basis
        name and an unknown ``fallback_options`` key.
    TypeError
        If an option has the wrong type: a non-string ``optimizer_method``, a non-mapping
        or non-string-keyed ``optimizer_options`` or ``fallback_options``, an unsupported
        ``rng``, a non-integer integer option, or a non-bool ``update_warm_start`` or
        ``skip_unused_gradient``.
    """

    kernel: GaussianKernelName | GaussianKernelFunction = "squared_exponential"
    basis: GaussianBasisName | GaussianBasisFunction = "constant"
    length_scale: float | Sequence[float] | None = None
    signal_standard_deviation: float | None = None
    noise_standard_deviation: float | None = None
    noise_standard_deviation_lower_bound: float | None = None
    rational_quadratic_alpha: float = 1.0
    uncertainty_kind: Literal["response", "latent"] = "response"
    standardize: bool = True
    optimize_hyperparameters: bool | str | Sequence[str] = True
    optimizer_method: str = "L-BFGS-B"
    optimizer_options: Mapping[str, Any] = field(default_factory=dict)
    skip_unused_gradient: bool = False
    optimizer_starts: int = 1
    rng: np.random.Generator | int | None = 0
    fit_failure_action: Literal["fallback", "error"] = "fallback"
    fallback_options: Mapping[str, object] = field(
        default_factory=lambda: dict(_DEFAULT_FALLBACK_OPTIONS)
    )
    kernel_candidates: Sequence[GaussianKernelName | GaussianKernelFunction] | None = (
        _DEFAULT_KERNEL_CANDIDATES
    )
    basis_candidates: Sequence[GaussianBasisName | GaussianBasisFunction] | None = (
        _DEFAULT_BASIS_CANDIDATES
    )
    model_selection_folds: int = 5
    model_selection_policy: ModelSelectionPolicy = field(default_factory=ModelSelectionPolicy)
    maximum_model_selection_fits: int = 256
    model_selection_workers: int = 1
    family_selection_interval: int | None = 1
    update_warm_start: bool = False
    model_selection_fit_count: tuple[int, ...] = field(default=(), init=False)
    model_selection_rows: int = field(default=0, init=False)
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    accepted_rows: IntArray | None = field(default=None, init=False)
    discarded_rows: int | None = field(default=None, init=False)
    used_fallback: tuple[bool, ...] = field(default=(), init=False)
    fit_failures: tuple[str | None, ...] = field(default=(), init=False)
    fit_failure_kinds: tuple[FitFailureKind | None, ...] = field(default=(), init=False)
    hyperparameters_at_bounds: tuple[bool, ...] = field(default=(), init=False)
    selected_kernel: tuple[GaussianKernelName | GaussianKernelFunction, ...] = field(
        default=(),
        init=False,
    )
    selected_basis: tuple[GaussianBasisName | GaussianBasisFunction, ...] = field(
        default=(),
        init=False,
    )
    model_selection_scores: tuple[tuple[tuple[object, object, float], ...], ...] = field(
        default=(),
        init=False,
    )
    _x_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _x_scale: FloatArray | None = field(default=None, init=False, repr=False)
    # Standardized training designs, (design_samples - _x_mean) / _x_scale, kept from the fit
    # so that every prediction reuses them.
    _x_standardized: FloatArray | None = field(default=None, init=False, repr=False)
    _output_fits: tuple[_GaussianOutputFit, ...] = field(default=(), init=False, repr=False)
    # Updates since the last family selection; family_selection_interval reads it.
    _updates_since_selection: int = field(default=0, init=False, repr=False)

    optimizer: Callable[..., Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains.

        The method also validates ``fallback_options``, so a configuration error is never
        mistaken for a recoverable fit failure.
        """
        self.maximum_model_selection_fits = validate_integer(
            self.maximum_model_selection_fits, "maximum_model_selection_fits", minimum=1
        )
        self.optimizer_starts = validate_integer(
            self.optimizer_starts, "optimizer_starts", minimum=1
        )
        self.model_selection_workers = validate_integer(
            self.model_selection_workers, "model_selection_workers", minimum=1
        )
        if self.family_selection_interval is not None:
            self.family_selection_interval = validate_integer(
                self.family_selection_interval, "family_selection_interval", minimum=1
            )
        if not isinstance(self.update_warm_start, bool):
            raise TypeError("update_warm_start must be a bool")
        if not isinstance(self.skip_unused_gradient, bool):
            raise TypeError("skip_unused_gradient must be a bool")
        object.__setattr__(
            self,
            "uncertainty_kind",
            parse_choice(self.uncertainty_kind, ("response", "latent"), name="uncertainty_kind"),
        )
        for name in (
            "signal_standard_deviation",
            "noise_standard_deviation",
            "noise_standard_deviation_lower_bound",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not np.isfinite(value) or value <= 0
            ):
                raise ValueError(f"{name} must be None or a positive finite scalar")
        if self.rng is not None and not isinstance(self.rng, np.random.Generator):
            if isinstance(self.rng, bool) or not isinstance(self.rng, (int, np.integer)):
                raise TypeError("rng must be a numpy.random.Generator, an integer seed, or None")
            if self.rng < 0:
                raise ValueError("rng integer seed must be nonnegative")
        object.__setattr__(
            self,
            "fit_failure_action",
            parse_choice(self.fit_failure_action, ("fallback", "error"), name="fit_failure_action"),
        )
        if not isinstance(self.optimizer_method, str):
            raise TypeError("optimizer_method must be a string")
        object.__setattr__(
            self,
            "optimizer_method",
            parse_choice(
                self.optimizer_method, _SCIPY_MINIMIZE_METHOD_NAMES, name="optimizer_method"
            ),
        )
        if not isinstance(self.optimizer_options, Mapping):
            raise TypeError("optimizer_options must be a mapping")
        if any(not isinstance(name, str) for name in self.optimizer_options):
            raise TypeError("optimizer_options keys must be strings")
        object.__setattr__(self, "optimizer_options", dict(self.optimizer_options))
        self.model_selection_folds = validate_integer(
            self.model_selection_folds, "model_selection_folds", minimum=2
        )
        if not np.isfinite(self.rational_quadratic_alpha) or self.rational_quadratic_alpha <= 0:
            raise ValueError("rational_quadratic_alpha must be positive and finite")
        # Accept only the documented names under the choice-name rule of
        # designoptpy.core.choices; no alias applies. A single-scale kernel name (such as
        # "squaredexponential") suggests one shared length scale, whereas every native kernel
        # here fits one length scale per coordinate.
        for name, family, native_names in (
            ("kernel", self.kernel, _NATIVE_KERNEL_NAMES),
            ("basis", self.basis, _NATIVE_BASIS_NAMES),
        ):
            if isinstance(family, str):
                object.__setattr__(self, name, parse_choice(family, native_names, name=name))
            elif not callable(family):
                raise ValueError(f"{name} must be a callable or one of: " + ", ".join(native_names))
        for name, candidates, native_names in (
            ("kernel_candidates", self.kernel_candidates, _NATIVE_KERNEL_NAMES),
            ("basis_candidates", self.basis_candidates, _NATIVE_BASIS_NAMES),
        ):
            if candidates is None:
                continue
            if isinstance(candidates, str) or not candidates:
                raise ValueError(f"{name} must be a nonempty sequence when supplied")
            for family in candidates:
                if not callable(family) and not isinstance(family, str):
                    raise ValueError(
                        f"{name} entries must be callables or one of: " + ", ".join(native_names)
                    )
            object.__setattr__(
                self,
                name,
                tuple(
                    parse_choice(family, native_names, name=f"{name} entry")
                    if isinstance(family, str)
                    else family
                    for family in candidates
                ),
            )
        object.__setattr__(
            self,
            "optimize_hyperparameters",
            _canonical_hyperparameter_selection(self.optimize_hyperparameters),
        )
        try:
            self._optimization_flags()
        except (TypeError, ValueError) as error:
            raise ValueError(f"optimize_hyperparameters is invalid: {error}") from error
        if not isinstance(self.fallback_options, Mapping):
            raise TypeError("fallback_options must be a mapping")
        if any(not isinstance(name, str) for name in self.fallback_options):
            raise TypeError("fallback_options keys must be strings")
        allowed = {model_field.name for model_field in fields(self) if model_field.init}
        unknown = set(self.fallback_options) - (allowed - _FIXED_FALLBACK_OPTIONS)
        if unknown:
            raise ValueError(f"fallback_options cannot set: {sorted(unknown)}")
        object.__setattr__(self, "fallback_options", dict(self.fallback_options))
        # Construct the recovery configuration once, so an invalid override value fails
        # here and not at the first numerical failure. The recovery configuration has no
        # fallback options, so its own construction stops here.
        if self.fallback_options:
            self._fallback_model()

    def _fallback_model(self) -> GaussianProcessSurrogate:
        """Return the unfitted recovery configuration of this model.

        No call-time inputs.

        Returns
        -------
        GaussianProcessSurrogate
            A :func:`dataclasses.replace` copy with ``fallback_options`` applied,
            ``fit_failure_action="error"``, and no further fallback options.

        Raises
        ------
        ValueError, TypeError
            If an override value lies outside its option domain.

        Notes
        -----
        The recovery fit cannot fall back again: a failure of the recovery fit raises.
        The empty ``fallback_options`` of the copy also stops its construction from
        building a recovery configuration of its own. An empty ``fallback_options``
        mapping on this model therefore means a recovery fit with the same
        configuration.
        """
        return replace(
            self,
            **cast(dict[str, Any], self.fallback_options),
            fit_failure_action="error",
            fallback_options={},
        )

    def __getstate__(self) -> dict[str, object]:
        """Return every configured and fitted field for serialization.

        No call-time inputs.

        Serialization converts object state into data that can be saved and restored
        later.

        Returns
        -------
        dict[str, object]
            Every dataclass field keyed by name, including configuration and fitted
            arrays. The dictionary is new; its values are the current field objects.
            Restoration reapplies fitted-array protection in __setstate__.
        """

        return {model_field.name: getattr(self, model_field.name) for model_field in fields(self)}

    def __setstate__(self, state: Mapping[str, object]) -> None:
        """Restore serialized state and reapply fitted-array protection.

        Serialization stores object state for later restoration. Restored fitted arrays
        are protected against modification.

        Returns
        -------
        None
            No return value.
        """

        for name, value in state.items():
            object.__setattr__(self, name, value)
        self._freeze_fitted_arrays()

    def _freeze_fitted_arrays(self) -> None:
        """Copy fitted arrays into read-only snapshots.

        No call-time inputs.

        The method reads the optional training designs, measures, accepted row indices,
        standardization arrays, and per-output fits. It replaces present arrays and fitted
        factors by independent
        read-only snapshots. None remains unavailable. This protects a fitted or restored
        model from alias mutation without fitting it or changing its covariance parameters.

        Returns
        -------
        None
            No return value.
        """

        for name in ("design_samples", "measures", "_x_mean", "_x_scale", "_x_standardized"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, read_only_array(value, dtype=np.float64))
        if self.accepted_rows is not None:
            object.__setattr__(
                self, "accepted_rows", read_only_array(self.accepted_rows, dtype=np.int64)
            )
        object.__setattr__(self, "_output_fits", tuple(fit.frozen() for fit in self._output_fits))

    def _select_output_family(
        self,
        x: FloatArray,
        response: FloatArray,
    ) -> tuple[
        GaussianKernelName | GaussianKernelFunction,
        GaussianBasisName | GaussianBasisFunction,
        tuple[tuple[object, object, float], ...],
        int,
    ]:
        """Choose the kernel and basis families of one output by out-of-fold validation.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_dimensions)
            Accepted finite training designs in original coordinates.
        response : ndarray of shape (n_samples,)
            Accepted finite training responses of one output.

        Returns
        -------
        kernel : str or callable
            Selected kernel family.
        basis : str or callable
            Selected mean-basis family.
        scores : tuple of (kernel, basis, float)
            Validation score of each candidate pair in kernel-then-basis order. Empty
            when one pair is configured. One NaN entry when fewer than two folds exist.
        fit_count : int
            Scoring fits that ran, including failed ones.

        Raises
        ------
        ValueError
            If the scoring fits plus the final fit exceed ``maximum_model_selection_fits``.
            If the scoring policy is invalid.
            If a held-out prediction or the selection loss is not finite (see Notes).

        Notes
        -----
        Steps. For each kernel-then-basis pair and each validation fold, the method fits
        a single-output candidate on the other folds and predicts the held-out rows. It
        scores the complete out-of-fold predictions with ``model_selection_policy``
        (:mod:`designoptpy.surrogate.model_selection` defines the folds and the loss). The
        method keeps the first pair with the smallest score.

        When every pair failed, every score is infinite, so the method keeps the first
        pair. The final fit on all rows then decides. It can succeed with more rows than
        any scoring fit had, or its failure follows ``fit_failure_action``. The infinite
        scores in ``model_selection_scores`` show that no pair was scored.
        One kernel and one basis need no scoring.

        A kernel calculates covariance; a mean basis describes the response trend.
        ``fit_count`` includes failed scoring fits, because they also did the fitting work.

        The fit budget charges one scoring fit per candidate pair and fold, plus the final
        fit. With fewer than two folds, for example with one training row, no scoring fit
        runs, so the selection needs only the final fit. A candidate that fails on one
        fold skips its remaining folds, so the count can stay below the charged number.

        Every scoring fit uses ``fit_failure_action="error"``. A fallback fit would
        replace the candidate kernel with a squared-exponential kernel, and the selection
        would store that kernel's score under the candidate's name. A candidate whose
        scoring fit fails therefore scores infinity. The final fit keeps the configured
        ``fit_failure_action``.

        Nonfinite loss. A fit failure is a failure of one candidate inside ordinary
        magnitudes, so it scores infinity. A nonfinite held-out prediction or squared
        error is different: it occurs only outside ordinary engineering magnitudes, for
        example for responses near ``1e154`` and above, whose squares overflow. Every
        candidate then overflows together, and a comparison of infinite scores would
        select nothing.

        In this case a nonfinite held-out prediction raises the owned :class:`Prediction`
        error ``"prediction mean is not finite: ..."``. An overflowing squared error
        raises the ``model_selection_policy`` error ``"model_selection loss must be
        finite"``. Both are ``ValueError`` and end the fit. The fit does not catch them as
        fit failures. Scale the responses before fitting.

        Cross-validation scores the prediction of held-out rows, so it compares bases
        with different coefficient counts fairly. The marginal likelihood of a larger
        basis can only grow, so it would always prefer the largest basis.
        """

        kernel_choices: tuple[GaussianKernelName | GaussianKernelFunction, ...] = (
            (self.kernel,) if self.kernel_candidates is None else tuple(self.kernel_candidates)
        )
        basis_choices: tuple[GaussianBasisName | GaussianBasisFunction, ...] = (
            (self.basis,) if self.basis_candidates is None else tuple(self.basis_candidates)
        )
        if len(kernel_choices) == 1 and len(basis_choices) == 1:
            return kernel_choices[0], basis_choices[0], (), 0
        column = response[:, None]
        folds = min(self.model_selection_folds, x.shape[0])
        # A policy split always has at least two folds; fewer folds mean no scoring.
        partitions = () if folds < 2 else self.model_selection_policy.splits(x, column, folds)
        if partitions:
            # Validate scoring settings before fitting a candidate model.
            self.model_selection_policy.score(column, column)
        scoring_fits = len(kernel_choices) * len(basis_choices) * len(partitions)
        if scoring_fits + 1 > self.maximum_model_selection_fits:
            raise ValueError("Gaussian-process search exceeds maximum_model_selection_fits")
        if not partitions:
            first = (kernel_choices[0], basis_choices[0], float(np.nan))
            return kernel_choices[0], basis_choices[0], (first,), 0
        pairs = list(product(kernel_choices, basis_choices))

        def predict_held_out(
            kernel: GaussianKernelName | GaussianKernelFunction,
            basis: GaussianBasisName | GaussianBasisFunction,
        ) -> tuple[FloatArray | None, int]:
            """Fit one pair on each fold and predict its held-out rows.

            Parameters
            ----------
            kernel : str or callable
                Candidate kernel family.
            basis : str or callable
                Candidate mean-basis family.

            Returns
            -------
            predicted : ndarray of shape (n_samples, 1) or None
                Out-of-fold means. None when a scoring fit failed numerically; the
                remaining folds of the pair then do not run.
            fits : int
                Scoring fits that ran, including a failed one.
            """
            predicted = np.empty_like(column)
            fits = 0
            try:
                for training, validation in partitions:
                    # Raise on numerical failure: a fallback fit would score another kernel.
                    candidate = replace(
                        self,
                        kernel=kernel,
                        basis=basis,
                        kernel_candidates=None,
                        basis_candidates=None,
                        fit_failure_action="error",
                    )
                    # Count the fit before it runs: a failed scoring fit also did the work.
                    fits += 1
                    candidate.fit(x[training], response[training])
                    # The score reads only the means, so the variance step is skipped.
                    predicted[validation] = candidate.predict_mean(x[validation]).mean
            except (
                FloatingPointError,
                OverflowError,
                np.linalg.LinAlgError,
                _GaussianProcessFittingError,
            ):
                return None, fits
            return predicted, fits

        scores: list[tuple[object, object, float]] = []
        fit_count = 0

        def record(
            kernel: GaussianKernelName | GaussianKernelFunction,
            basis: GaussianBasisName | GaussianBasisFunction,
            outcome: tuple[FloatArray | None, int],
        ) -> None:
            """Score one pair on the calling thread and record its score and fits.

            Parameters
            ----------
            kernel, basis : str or callable
                Candidate pair.
            outcome : tuple of (ndarray or None, int)
                Result of ``predict_held_out`` for the pair.

            Returns
            -------
            None
                No return value.
            """
            nonlocal fit_count
            predicted, fits = outcome
            fit_count += fits
            score = (
                float(np.inf)
                if predicted is None
                else self.model_selection_policy.score(column, predicted)
            )
            scores.append((kernel, basis, score))

        if self._parallel_selection(kernel_choices, basis_choices):
            # Optional threads fit the pairs; the scores are recorded in pair order on the
            # calling thread, so they and the first-smallest rule equal the serial run.
            with ThreadPoolExecutor(max_workers=self.model_selection_workers) as pool:
                outcomes = pool.map(lambda pair: predict_held_out(*pair), pairs)
                for (kernel, basis), outcome in zip(pairs, outcomes, strict=True):
                    record(kernel, basis, outcome)
        else:
            for kernel, basis in pairs:
                record(kernel, basis, predict_held_out(kernel, basis))
        # min keeps the first smallest score, which is the kernel-then-basis order rule.
        # When every score is infinite, min returns the first pair.
        best = min(range(len(scores)), key=lambda index: scores[index][2])
        selected_kernel, selected_basis, _ = scores[best]
        return (
            cast(GaussianKernelName | GaussianKernelFunction, selected_kernel),
            cast(GaussianBasisName | GaussianBasisFunction, selected_basis),
            tuple(scores),
            fit_count,
        )

    def _parallel_selection(
        self,
        kernel_choices: Sequence[GaussianKernelName | GaussianKernelFunction],
        basis_choices: Sequence[GaussianBasisName | GaussianBasisFunction],
    ) -> bool:
        """Decide whether the candidate pairs of the family selection run on threads.

        Parameters
        ----------
        kernel_choices, basis_choices : sequence of str or callable
            Candidate families of the selection.

        Returns
        -------
        bool
            True when ``model_selection_workers`` exceeds 1, more than one pair exists,
            every family is native, the SciPy optimizer runs, and the random source gives
            each fit independent starts.

        Notes
        -----
        A caller function (a callable kernel, basis, or optimizer) keeps its call order
        and runs on the calling thread. A shared Generator advances with every drawn start,
        so with ``optimizer_starts > 1`` the thread schedule would decide its draws; an
        integer seed gives every fit its own generator. The selection then stays serial.
        """
        return (
            self.model_selection_workers > 1
            and len(kernel_choices) * len(basis_choices) > 1
            and self.optimizer is None
            and not any(callable(family) for family in (*kernel_choices, *basis_choices))
            and not (isinstance(self.rng, np.random.Generator) and self.optimizer_starts > 1)
        )

    @property
    def fitted_length_scale(self) -> FloatArray | None:
        """Return the fitted length scales, one row per output, in the fitting coordinates.

        Returns
        -------
        ndarray of shape (n_measures, n_dimensions) or None
            A new array, or None before fitting.
        """

        if not self._output_fits:
            return None
        return np.vstack([fit.length_scale for fit in self._output_fits])

    @property
    def fitted_signal_standard_deviation(self) -> tuple[float | None, ...] | None:
        """Return the fitted signal standard deviation of each output, in response units.

        Returns
        -------
        tuple of float or None, or None
            One entry per output. An entry is None for a callable kernel. None before
            fitting.
        """

        if not self._output_fits:
            return None
        return tuple(fit.signal_standard_deviation for fit in self._output_fits)

    @property
    def fitted_noise_standard_deviation(self) -> FloatArray | None:
        """Return the fitted noise standard deviation of each output, in response units.

        Returns
        -------
        ndarray of shape (n_measures,) or None
            Positive values, or None before fitting.
        """

        if not self._output_fits:
            return None
        return np.array([fit.noise_standard_deviation for fit in self._output_fits])

    @property
    def fitted_noise_standard_deviation_lower_bound(self) -> FloatArray | None:
        """Return the noise lower bound that the fit of each output used, in response units.

        Returns
        -------
        ndarray of shape (n_measures,) or None
            Positive values, or None before fitting.
        """

        if not self._output_fits:
            return None
        return np.array([fit.noise_standard_deviation_lower_bound for fit in self._output_fits])

    @property
    def fitted_rational_quadratic_alpha(self) -> tuple[float | None, ...] | None:
        """Return the fitted rational-quadratic shape of each output.

        Returns
        -------
        tuple of float or None, or None
            One entry per output. An entry is None for another kernel. None before fitting.
        """

        if not self._output_fits:
            return None
        return tuple(fit.rational_quadratic_alpha for fit in self._output_fits)

    @property
    def fitted_log_marginal_likelihood(self) -> FloatArray | None:
        """Return the profiled log marginal likelihood of each output's fit.

        Returns
        -------
        ndarray of shape (n_measures,) or None
            One value per output, or None before fitting. Compare values only between fits
            of the same output on the same data.
        """

        if not self._output_fits:
            return None
        return np.array([fit.log_marginal_likelihood for fit in self._output_fits])

    def _initial_length_scale(self, designs: FloatArray) -> FloatArray:
        """Broadcast and validate the initial length scales of the Gaussian process (GP).

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Training designs in fitting coordinates.

        Returns
        -------
        ndarray of shape (n_dimensions,)
            Positive finite initial scales. Without :attr:`length_scale`, entry ``j`` is
            the data-based value ``max(1e-3, std(designs[:, j]))``.

        Raises
        ------
        ValueError
            If :attr:`length_scale` is not positive and finite, or is a vector of another
            length.

        Notes
        -----
        Automatic relevance determination (ARD) assigns a separate correlation length to
        each design coordinate. Broadcasting repeats a scalar scale across all
        coordinates. The data-based start matches each scale to the spread of its
        coordinate, so the start correlation neither vanishes nor stays near 1.
        A constant coordinate has spread zero and starts at ``1e-3``; it does not change
        the training covariance.
        """
        dimension = designs.shape[1]
        if self.length_scale is None:
            return np.maximum(_MINIMUM_SCALE, _sample_standard_deviation(designs))
        values = _real_numeric_array(self.length_scale, "length_scale").reshape(-1)
        if values.size == 1:
            values = np.full(dimension, float(values[0]), dtype=np.float64)
        if values.shape != (dimension,) or np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("length_scale must be positive and scalar or match the design width")
        return values

    @staticmethod
    def _prediction_chunk_rows(
        training_count: int,
        kernel: GaussianKernelName | GaussianKernelFunction,
    ) -> int:
        """Choose the query rows of one prediction block.

        Parameters
        ----------
        training_count : int
            Number of fitted training observations.
        kernel : str or callable
            Kernel of the predicted output.

        Returns
        -------
        int
            Positive query-row count. The block's pairwise temporaries use about the
            fixed 32 MiB. At least one row is returned for any training size.

        Notes
        -----
        A posterior prediction uses the fitted training observations.
        Cross-covariance and its whitened form ``L^-1 k(x)'`` each contain one value per
        pair. Native kernels also retain a Boolean mask for extreme-distance recovery.
        Callable kernels need a square query covariance block for their prior diagonal.
        The block size depends only on the training-row count and the kernel type.
        """

        float_bytes = np.dtype(np.float64).itemsize
        block_elements = _PREDICTION_BLOCK_BYTES // float_bytes
        # Cross-covariance and its whitened form coexist while computing variance.
        # Callable kernels also need a square self-covariance block
        # to obtain the prior diagonal through the public matrix interface.
        pair_bytes = 2 * float_bytes
        if not callable(kernel):
            # Native covariance evaluation can retain a Boolean recovery mask.
            pair_bytes += np.dtype(np.bool_).itemsize
        rows = _PREDICTION_BLOCK_BYTES // max(pair_bytes * training_count, 1)
        if callable(kernel):
            rows = min(
                rows, isqrt(training_count * training_count + block_elements) - training_count
            )
        return max(rows, 1)

    def _optimization_flags(self) -> _OptimizedSettings:
        """Resolve which Gaussian process (GP) hyperparameters likelihood optimization changes.

        No call-time inputs.

        Returns
        -------
        _OptimizedSettings
            Flags ``length_scale``, ``signal``, ``noise``, and ``shape``: True when the
            fit optimizes that continuous setting.

        Raises
        ------
        ValueError
            If :attr:`optimize_hyperparameters` names a discrete choice
            (``"basisfunction"`` or ``"kernelfunction"``) or an unknown hyperparameter.

        Notes
        -----
        Likelihood evaluates the observation probability density under candidate model
        settings. Density describes probability spread across continuous response values.
        Comparing likelihoods helps select settings that explain the observed responses.
        Length scales set correlation decay. The signal standard deviation sets the prior
        amplitude. The noise standard deviation sets the modeled observation scatter. The
        shape sets the rational-quadratic tail.
        """
        if isinstance(self.optimize_hyperparameters, bool):
            return _OptimizedSettings(*(self.optimize_hyperparameters,) * 4)
        if isinstance(self.optimize_hyperparameters, str):
            if self.optimize_hyperparameters in {"all", "auto"}:
                return _OptimizedSettings(True, True, True, True)
            if self.optimize_hyperparameters in {"none", "off"}:
                return _OptimizedSettings(False, False, False, False)
            requested: Sequence[str] = (self.optimize_hyperparameters,)
        else:
            requested = self.optimize_hyperparameters
        names = {str(name) for name in requested}
        discrete = names & {"basisfunction", "kernelfunction"}
        if discrete:
            raise ValueError(
                f"{sorted(discrete)} names a discrete choice; continuous optimization "
                "changes only length_scale, signal, noise, and shape. Use basis_candidates "
                "or kernel_candidates for discrete selection"
            )
        unknown = names - {"length_scale", "signal", "noise", "shape"}
        if unknown:
            raise ValueError(f"unrecognized hyperparameters: {sorted(unknown)}")
        return _OptimizedSettings(
            length_scale="length_scale" in names,
            signal="signal" in names,
            noise="noise" in names,
            shape="shape" in names,
        )

    def _fit_single_output(
        self,
        xs: FloatArray,
        response: FloatArray,
        kernel: GaussianKernelName | GaussianKernelFunction,
        basis: GaussianBasisName | GaussianBasisFunction,
        generator: np.random.Generator,
        warm_start: _GaussianOutputFit | None = None,
        warm_length_scale: FloatArray | None = None,
    ) -> _GaussianOutputFit:
        """Fit the continuous settings of one output and factor its final covariance.

        Parameters
        ----------
        xs : ndarray of shape (n_samples, n_dimensions)
            Training designs in fitting coordinates.
        response : ndarray of shape (n_samples,)
            Training responses of one output, in response units.
        kernel : str or callable
            Selected kernel family.
        basis : str or callable
            Selected mean-basis family.
        generator : numpy.random.Generator
            Random source of the additional optimizer starts.
        warm_start : _GaussianOutputFit or None, default=None
            Previous fit of the same kernel and basis (``update_warm_start``). Its shape,
            signal, and noise replace the first-start values of the optimized settings.
            None uses the configured or data-based start.
        warm_length_scale : ndarray of shape (n_dimensions,) or None, default=None
            Previous fitted length scales converted to the fitting coordinates of ``xs``.
            They replace the first-start length scales when ``warm_start`` is given.

        Returns
        -------
        _GaussianOutputFit
            Frozen fitted state of this output.

        Raises
        ------
        _OptimizerConfigurationError
            If the optimizer rejects its configuration with TypeError or ValueError.
        _OptimizerConvergenceError
            If no start returns a converged finite result (see "Convergence" below).
        numpy.linalg.LinAlgError
            If the final covariance is not numerically positive definite.
        ValueError
            If ``length_scale`` does not match the design width, a callback returns an
            invalid matrix, or the fixed settings leave the floating-point range.

        Notes
        -----
        Steps.

        1. The method takes the initial values. Unset values use data-based rules:
           length scale ``max(1e-3, std(x_j))``, signal and noise standard deviations
           ``max(1e-3, std(y) / sqrt(2))``, shape 1, and noise lower bound
           ``max(1e-3, 0.01 * std(y))``.
        2. The method chooses the optimized settings. One training row identifies no
           covariance setting, so it disables optimization.
        3. The method encodes the optimized settings as one unconstrained vector: the
           logarithms of the length scales, the shape, and the signal standard
           deviation, and ``gamma = log(sigma - lower_bound)`` of the noise standard
           deviation ``sigma``. Every vector then decodes to positive settings, and
           ``sigma`` stays above its bound.
        4. The method minimizes the negative profiled log marginal likelihood (see
           :func:`_profile_fit`) from each start. A native kernel supplies its analytic
           gradient. A callable kernel leaves the gradient to the optimizer's finite
           differences. The method keeps the converged start with the lowest value.
           Additional starts draw length scales and noise from the search ranges that
           the ``optimizer_starts`` parameter documents.
        5. The method factors the final covariance with the fitted settings and keeps the
           profiled basis coefficients for prediction. For a native kernel whose returned
           settings equal an evaluated vector exactly, it reuses the factor, coefficients,
           and weights of that evaluation: the same expressions give the same bits. A
           callable kernel is caller code, so its covariance is evaluated again.

        A setting outside the floating-point range, such as a length scale that
        underflows to zero, gets an infinite objective value, so the optimizer steps back.
        A setting whose likelihood gradient is not finite is treated the same way.
        Cholesky factorization writes a positive-definite covariance matrix as a
        triangular factor times its transpose.

        Gradient accuracy. A finite-difference gradient divides the rounding error of the
        likelihood by its step. With SciPy's forward step ``1e-8`` and a likelihood
        rounding error near ``2e-9`` (for example, 20 rows of a smooth quadratic response
        with a fitted signal variance near ``1e8`` and a noise variance near 16), each
        gradient entry is wrong by about 0.2. That is as large as the gradient near the
        maximum, so the optimizer stops early or its line search fails. The analytic
        gradient has only the rounding error of the factorization. It also needs one
        evaluation per gradient instead of one per optimized setting.

        Convergence. A start counts as converged when the optimizer reports success.
        L-BFGS-B also stops with a message that begins with ``ABNORMAL`` when its line
        search finds no lower value even along the steepest-descent direction, after it
        has discarded its curvature memory. It then returns its last accepted iterate.

        Such a start counts as converged when its objective value is lower than the value
        at its start. The value then cannot decrease further at the precision of the
        likelihood and its gradient. These stops count as nonconvergence:

        - a line-search stop without improvement;
        - an iteration or evaluation limit;
        - every other unsuccessful stop.

        An iteration or evaluation limit is a recognized nonconvergence failure. The
        improvement test of the line-search stop is a detail of this backend.
        """
        n_samples, n_dimensions = xs.shape
        spread = float(_sample_standard_deviation(response[:, None])[0])
        basis_matrix = _basis_matrix(xs, basis)
        # Step 1: the configured or the data-based initial values.
        initial_length = self._initial_length_scale(xs)
        initial_alpha = self.rational_quadratic_alpha if kernel == "rational_quadratic" else None
        initial_signal: float | None = None
        if not callable(kernel):
            initial_signal = (
                self.signal_standard_deviation
                if self.signal_standard_deviation is not None
                else max(_MINIMUM_SCALE, spread / np.sqrt(2.0))
            )
        initial_noise = (
            self.noise_standard_deviation
            if self.noise_standard_deviation is not None
            else max(_MINIMUM_SCALE, spread / np.sqrt(2.0))
        )
        lower_bound = (
            self.noise_standard_deviation_lower_bound
            if self.noise_standard_deviation_lower_bound is not None
            else max(_MINIMUM_SCALE, 1e-2 * spread)
        )
        # Step 2: the optimized settings.
        flags = self._optimization_flags()
        trainable = n_samples > 1
        optimize_length = flags.length_scale and trainable
        optimize_shape = flags.shape and trainable and initial_alpha is not None
        optimize_signal = flags.signal and trainable and initial_signal is not None
        optimize_noise = flags.noise and trainable
        # Step 3: the unconstrained vector, in the documented entry order. A warm start
        # replaces only the first-start values of the optimized settings; the fixed
        # settings keep their initial values.
        start_length, start_alpha = initial_length, initial_alpha
        start_signal, start_noise = initial_signal, initial_noise
        if warm_start is not None and warm_length_scale is not None:
            start_length = warm_length_scale
            start_alpha = warm_start.rational_quadratic_alpha
            start_signal = warm_start.signal_standard_deviation
            start_noise = warm_start.noise_standard_deviation
        start_parts: list[FloatArray] = []
        if optimize_length:
            start_parts.append(np.log(start_length))
        if optimize_shape:
            start_parts.append(np.log([cast(float, start_alpha)]))
        if optimize_signal:
            start_parts.append(np.log([cast(float, start_signal)]))
        if optimize_noise:
            start_parts.append(np.log([max(start_noise - lower_bound, _INITIAL_NOISE_OFFSET)]))
        first_start = np.concatenate(start_parts) if start_parts else np.empty(0)

        def decode(
            parameters: FloatArray,
        ) -> tuple[FloatArray, float | None, float | None, float] | None:
            """Decode an optimization vector into positive covariance settings.

            Parameters
            ----------
            parameters : ndarray
                Unconstrained vector in the documented entry order.

            Returns
            -------
            tuple or None
                Length scales, shape, signal standard deviation, and noise standard
                deviation. None when a setting or its square leaves the positive finite
                floating-point range.
            """
            cursor = 0
            length = initial_length
            alpha = initial_alpha
            signal = initial_signal
            noise = max(initial_noise, lower_bound)
            with np.errstate(over="ignore", under="ignore"):
                if optimize_length:
                    length = np.exp(parameters[:n_dimensions])
                    cursor = n_dimensions
                if optimize_shape:
                    alpha = float(np.exp(parameters[cursor]))
                    cursor += 1
                if optimize_signal:
                    signal = float(np.exp(parameters[cursor]))
                    cursor += 1
                if optimize_noise:
                    noise = lower_bound + float(np.exp(parameters[cursor]))
                # NumPy squares overflow to infinity instead of raising OverflowError.
                checked = [*np.atleast_1d(length), noise, np.square(noise)]
                if alpha is not None:
                    checked.append(alpha)
                if signal is not None:
                    checked.extend((signal, np.square(signal)))
            values = np.asarray(checked, dtype=np.float64)
            if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
                return None
            return length, alpha, signal, noise

        # A native kernel has an analytic gradient. A callable kernel, or a gradient-free
        # method, gets no gradient callable: SciPy then uses finite differences or no
        # gradient. evaluate still computes the gradient of a native kernel, to reject a
        # setting with a nonfinite gradient, unless skip_unused_gradient is set.
        uses_gradient = (
            not callable(kernel) and self.optimizer_method.casefold() not in _GRADIENT_FREE_METHODS
        )
        computes_gradient = not callable(kernel) and (
            uses_gradient or not self.skip_unused_gradient
        )
        # The raw coordinate differences of the fixed training designs, once per fit, for
        # the length-scale and shape gradient of a native kernel.
        differences: FloatArray | None = None
        if (
            computes_gradient
            and (optimize_length or optimize_shape)
            and 8 * n_dimensions * n_samples**2 <= _GRADIENT_DIFFERENCE_BYTES
        ):
            with np.errstate(over="ignore"):
                differences = xs.T[:, :, None] - xs.T[:, None, :]
        # A native kernel other than the squared exponential reads r**2 also in its
        # length-scale and shape gradient, so the covariance and the gradient share one
        # scaled squared distance, unless scaling first loses the separation of the designs.
        shares_distances = (
            not callable(kernel)
            and kernel != "squared_exponential"
            and computes_gradient
            and (optimize_length or optimize_shape)
            and _scaled_distances_keep_separation(xs)
        )

        last_parameters: FloatArray | None = None
        last_evaluation: tuple[float, FloatArray] = (float(np.inf), np.zeros(first_start.size))
        # The profile fit (factor, coefficients, weights) of the lowest finite value that
        # evaluate returned for a native kernel, with its parameter vector and value.
        best_profile: tuple[FloatArray, float, FloatArray, FloatArray, FloatArray] | None = None

        def evaluate(parameters: FloatArray) -> tuple[float, FloatArray]:
            """Evaluate the negative profiled log marginal likelihood and its gradient.

            Parameters
            ----------
            parameters : ndarray
                Unconstrained vector in the documented entry order.

            Returns
            -------
            value : float
                Negative log marginal likelihood. Infinity when a setting leaves the
                floating-point range, the covariance factorization fails, or the value
                or the gradient is not finite.
            gradient : ndarray of the shape of ``parameters``
                Analytic gradient for a native kernel. Zeros with an infinite value, zeros
                for a callable kernel, whose optimizer uses finite differences, and zeros
                when ``skip_unused_gradient`` skips the gradient of a gradient-free method.

            Notes
            -----
            The basis coefficients are profiled out for every evaluated setting; see
            :func:`_profile_fit`. Let ``a = C^-1 (y - H beta)`` be the residual weights.
            The derivative for one setting ``theta`` is ``0.5 * sum(W * dC/dtheta)`` with
            ``W = C^-1 - a a'``. The coefficients ``beta`` need no derivative, because the
            likelihood is already maximal in them; this is the envelope theorem.

            The derivatives of ``C = K + sigma**2 I`` are:

            - ``2 K`` for ``log(sigma_f)``;
            - ``2 sigma exp(gamma) I`` for ``gamma``;
            - those of :func:`_native_kernel_log_gradient` for the length scales and the
              shape.

            Every native correlation and its length-scale derivative depend on the designs
            through the scaled squared distance ``r**2``. For a kernel whose gradient reads
            it (every native kernel except the squared exponential), the function computes
            ``r**2`` once with :func:`_scaled_squared_distances` and passes it to both the
            covariance and the gradient. It does so only when
            :func:`_scaled_distances_keep_separation` passes for the training designs.
            Otherwise the gradient forms ``r**2`` by subtracting before scaling, so
            cancellation cannot erase the distance of two distinct designs.

            The optimizer asks for the value and the gradient of one vector in separate
            calls, so the function keeps and reuses the last result. For a native kernel it
            also keeps the profile fit of the lowest finite value that it returned, so the
            final step can reuse the fit of the returned settings.
            """
            nonlocal last_parameters, last_evaluation, best_profile
            parameters = np.asarray(parameters, dtype=np.float64)
            if last_parameters is not None and np.array_equal(parameters, last_parameters):
                return last_evaluation
            last_parameters = np.array(parameters, dtype=np.float64)
            last_evaluation = (float(np.inf), np.zeros(parameters.shape))
            settings = decode(parameters)
            if settings is None:
                return last_evaluation
            length, alpha, signal, noise = settings
            distances: tuple[FloatArray, bool] | None = None
            if shares_distances:
                assert not callable(kernel)
                distances = _scaled_squared_distances(xs, xs, length, kernel)
            prior = _covariance_matrix(xs, xs, kernel, length, alpha, signal, distances)
            covariance = prior.copy()
            covariance.flat[:: n_samples + 1] += noise**2
            try:
                value, factor, coefficients, weights = _profile_fit(
                    covariance, basis_matrix, response
                )
            except np.linalg.LinAlgError:
                return last_evaluation
            if not np.isfinite(value):
                return last_evaluation
            gradient = np.zeros(parameters.shape)
            if not callable(kernel) and computes_gradient:
                assert signal is not None
                weight_matrix = cho_solve((factor, True), np.eye(n_samples), check_finite=False)
                weight_matrix -= np.outer(weights, weights)
                parts: list[FloatArray] = []
                if optimize_length or optimize_shape:
                    length_gradient, shape_gradient = _native_kernel_log_gradient(
                        xs,
                        kernel,
                        length,
                        alpha,
                        signal**2,
                        prior,
                        weight_matrix,
                        differences,
                        distances,
                    )
                    if optimize_length:
                        parts.append(length_gradient)
                    if optimize_shape:
                        parts.append(np.array([cast(float, shape_gradient)]))
                if optimize_signal:
                    parts.append(np.array([float(np.vdot(weight_matrix, prior))]))
                if optimize_noise:
                    # The noise entry is last: sigma = lower_bound + exp(gamma).
                    offset = float(np.exp(parameters[-1]))
                    parts.append(np.array([float(np.trace(weight_matrix)) * noise * offset]))
                gradient = np.concatenate(parts)
                if not np.all(np.isfinite(gradient)):
                    return last_evaluation
            if not callable(kernel) and (best_profile is None or value < best_profile[1]):
                best_profile = (last_parameters, value, factor, coefficients, weights)
            last_evaluation = (value, gradient)
            return last_evaluation

        def negative_log_likelihood(parameters: FloatArray) -> float:
            """Return the negative profiled log marginal likelihood of one vector (see evaluate).

            Parameters
            ----------
            parameters : ndarray of shape (n_optimized_parameters,)
                Log-coordinate optimizer vector. The entry order is the one of the
                enclosing evaluate callback: selected length scales, shape, signal
                scale, and noise offset.

            Returns
            -------
            float
                Negative profiled log marginal likelihood from evaluate. Positive infinity
                rejects unrepresentable parameters, failed covariance factorization, or
                nonfinite likelihood/gradient values; it does not indicate convergence.
            """
            return evaluate(parameters)[0]

        def likelihood_gradient(parameters: FloatArray) -> FloatArray:
            """Return a copy of the analytic gradient of one vector (see evaluate).

            Parameters
            ----------
            parameters : ndarray of shape (n_optimized_parameters,)
                Log-coordinate optimizer vector accepted by the enclosing evaluate callback.

            Returns
            -------
            ndarray with the same shape as parameters
                Independent analytic gradient array. Failed evaluation returns zeros together
                with an infinite objective in evaluate. Callable kernels also produce zeros
                here; their optimizers use finite differences instead of this callback.
            """
            return evaluate(parameters)[1].copy()

        gradient_callable = likelihood_gradient if uses_gradient else None

        def draw_start() -> FloatArray:
            """Draw one additional start from the documented search ranges.

            No call-time inputs.

            Returns
            -------
            ndarray
                Start vector. Length scales and noise are drawn; the shape and the signal
                standard deviation keep their first-start values.
            """
            start = first_start.copy()
            cursor = 0
            if optimize_length:
                start[:n_dimensions] = generator.uniform(
                    *np.log(_START_LENGTH_SCALE_RANGE), size=n_dimensions
                )
                cursor = n_dimensions
            cursor += int(optimize_shape) + int(optimize_signal)
            if optimize_noise:
                upper = max(_MINIMUM_SCALE, 10.0 * spread)
                log_noise = generator.uniform(np.log(_START_NOISE_MINIMUM), np.log(upper))
                noise = float(np.exp(log_noise))
                start[cursor] = np.log(max(noise - lower_bound, _INITIAL_NOISE_OFFSET))
            return start

        # Step 4: maximum marginal likelihood from each start.
        settings = decode(first_start)
        final_parameters: FloatArray | None = None
        if first_start.size:
            starts = [first_start]
            if optimize_length or optimize_noise:
                starts.extend(draw_start() for _ in range(1, self.optimizer_starts))
            best: Any = None
            failure_message: str | None = None
            for start in starts:
                try:
                    solution = (self.optimizer or minimize)(
                        negative_log_likelihood,
                        start,
                        method=self.optimizer_method,
                        jac=gradient_callable,
                        bounds=None,
                        options=dict(self.optimizer_options),
                    )
                except (TypeError, ValueError) as error:
                    raise _OptimizerConfigurationError("invalid optimizer configuration") from error
                converged = bool(solution.success)
                if (
                    not converged
                    and self.optimizer_method.casefold() == "l-bfgs-b"
                    and str(solution.message).startswith("ABNORMAL")
                ):
                    # An L-BFGS-B line-search stop returns its last accepted iterate. It
                    # counts as converged when that iterate improved on the start (Notes).
                    converged = float(solution.fun) < negative_log_likelihood(start)
                if not converged:
                    failure_message = failure_message or (
                        f"Gaussian-process optimizer did not converge: {solution.message}"
                    )
                elif np.any(~np.isfinite(solution.x)) or not np.isfinite(solution.fun):
                    failure_message = failure_message or (
                        "Gaussian-process optimizer returned nonfinite results"
                    )
                elif best is None or float(solution.fun) < float(best.fun):
                    best = solution
            if best is None:
                raise _OptimizerConvergenceError(
                    failure_message or "Gaussian-process optimizer did not converge"
                )
            final_parameters = _real_numeric_array(best.x, "x")
            settings = decode(final_parameters)
            if settings is None:
                raise _OptimizerConvergenceError(
                    "Gaussian-process optimizer returned settings outside the floating-point range"
                )
        if settings is None:
            raise ValueError("initial covariance settings leave the floating-point range")
        length, alpha, signal, noise = settings
        at_bounds = optimize_noise and (
            noise - lower_bound <= _NOISE_BOUND_RELATIVE_TOLERANCE * lower_bound
        )
        # Step 5: the final factorization and the profiled basis coefficients. For a native
        # kernel, the kept evaluation of exactly the returned settings already holds them,
        # with the same bits; every other case factors the covariance again.
        if (
            best_profile is not None
            and final_parameters is not None
            and np.array_equal(best_profile[0], final_parameters)
        ):
            _, value, factor, coefficients, weights = best_profile
        else:
            covariance = _covariance_matrix(xs, xs, kernel, length, alpha, signal)
            covariance.flat[:: n_samples + 1] += noise**2
            value, factor, coefficients, weights = _profile_fit(covariance, basis_matrix, response)
        return _GaussianOutputFit(
            kernel=kernel,
            basis=basis,
            length_scale=_real_numeric_array(length, "length_scale"),
            rational_quadratic_alpha=alpha,
            signal_standard_deviation=signal,
            noise_standard_deviation=noise,
            noise_standard_deviation_lower_bound=lower_bound,
            basis_coefficients=coefficients,
            cholesky_factor=factor,
            representer_weights=weights,
            at_bounds=bool(at_bounds),
            log_marginal_likelihood=-value,
        ).frozen()

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit one Gaussian process per output on the finite training rows.

        Rows with a NaN or infinite value are discarded. A failed fit leaves the model
        unchanged.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs, one row per sample.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Paired output measures.

        Returns
        -------
        Self
            This fitted model.

        Raises
        ------
        RuntimeError
            If the final fit of an output fails and ``fit_failure_action`` is
            ``"error"``, or if its final and recovery fits both fail. The error chains both
            failures.
        ValueError
            If an option is invalid, no row is finite, or the search exceeds
            ``maximum_model_selection_fits``. Also if a design column mean or standard
            deviation, a held-out prediction, or a selection loss is not finite. This occurs
            only for magnitudes near ``1e154`` and above; scale such data before fitting.
        """
        return self._refit(
            design_samples, measures, keep_families=False, warm_start=False, updates=0
        )

    def _refit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        keep_families: bool,
        warm_start: bool,
        updates: int,
    ) -> Self:
        """Fit an isolated candidate and install its state only after success.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs, one row per sample.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Paired output measures.
        keep_families : bool
            True keeps the selected families of the current fit (see :meth:`update`).
        warm_start : bool
            True starts each output from its previous fitted settings when its kernel and
            basis do not change.
        updates : int
            Nonnegative count of updates since the family selection of the new fit. 0 when
            this fit selects the families.

        Returns
        -------
        Self
            This fitted model.

        Raises
        ------
        RuntimeError, ValueError
            As stated in :meth:`fit`. The previous fit then stays in place.
        """
        candidate = copy(self)
        candidate.__post_init__()
        x, y, valid = _finite_training_rows(design_samples, measures)
        candidate._fit_validated(x, y, keep_families=keep_families, warm_start=warm_start)
        accepted_rows, candidate.discarded_rows = _training_row_record(valid)
        candidate.accepted_rows = read_only_array(accepted_rows, dtype=np.int64)
        candidate._updates_since_selection = updates
        for model_field in fields(self):
            setattr(self, model_field.name, getattr(candidate, model_field.name))
        return self

    def _fit_validated(
        self,
        x: FloatArray,
        y: FloatArray,
        *,
        keep_families: bool = False,
        warm_start: bool = False,
    ) -> None:
        """Fit validated matrices on an isolated candidate before atomic commit.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_dimensions)
            Accepted finite training designs.
        y : ndarray of shape (n_samples, n_measures)
            Accepted finite training responses.
        keep_families : bool, default=False
            True skips step 1 and keeps the selected families, the selection scores, and
            the selection row count of the current fit. The method then records 0 scoring
            fits. It requires a current fit with ``y.shape[1]`` outputs.
        warm_start : bool, default=False
            True passes each output's current fit as the warm start of step 2 when that
            fit has the same kernel and basis (see ``update_warm_start``).

        Returns
        -------
        None
            No return value.

        Raises
        ------
        _GaussianProcessFittingError
            If a recognized numerical or convergence failure occurs and
            ``fit_failure_action`` is ``"error"``, or if the recovery fit of an output
            also fails. The exception chain keeps both failures.
        ValueError
            If the design standardization leaves the finite float64 range.

        Notes
        -----
        The method standardizes the designs once
        (:func:`_design_standardization`). Then, for each output separately:

        1. It selects the kernel and basis families (:meth:`_select_output_family`).
        2. It fits the continuous settings and factors the covariance
           (:meth:`_fit_single_output`).
        3. On a recognized failure with ``fit_failure_action="fallback"``, it refits only
           this output with :meth:`_fallback_model`, the configuration with
           ``fallback_options`` applied. It records ``used_fallback``, ``fit_failures``,
           and ``fit_failure_kinds`` for this output, so the recovery is visible in the
           result. The other outputs keep their primary fits and flags.

        Replacement fitted state is installed only after every output fit succeeds. A
        rejected candidate therefore leaves the earlier fitted model usable.

        The method runs on a shallow copy of the model, so the fields of the current fit
        are still readable at its start. Step 1 with ``keep_families`` and the warm start
        read them there.
        """

        previous_fits = self._output_fits
        previous_scale = self._x_scale
        previous_kernels, previous_bases = self.selected_kernel, self.selected_basis
        previous_scores = self.model_selection_scores
        selection_rows = self.model_selection_rows if keep_families else x.shape[0]
        # Primary, scoring, and recovery fits all pass through this step, so every fit uses
        # the same design standardization.
        self._x_mean, self._x_scale = (
            _design_standardization(x)
            if self.standardize
            else (np.zeros(x.shape[1]), np.ones(x.shape[1]))
        )
        xs = (x - self._x_mean) / self._x_scale
        generator = np.random.default_rng(self.rng)
        output_fits: list[_GaussianOutputFit] = []
        kernels: list[GaussianKernelName | GaussianKernelFunction] = []
        bases: list[GaussianBasisName | GaussianBasisFunction] = []
        scores: list[tuple[tuple[object, object, float], ...]] = []
        fit_counts: list[int] = []
        failures: list[str | None] = []
        failure_kinds: list[FitFailureKind | None] = []
        fallback: list[bool] = []
        for output in range(y.shape[1]):
            response = y[:, output]
            # Step 1: the discrete families of this output. An update can keep the families
            # of the last selection (family_selection_interval); then no scoring fit runs.
            if keep_families:
                kernel, basis = previous_kernels[output], previous_bases[output]
                output_scores, fit_count = previous_scores[output], 0
            else:
                kernel, basis, output_scores, fit_count = self._select_output_family(x, response)
            # Optional warm start: the previous fit of the same kernel and basis. Its length
            # scales keep their length in original design units under the new standardization.
            previous: _GaussianOutputFit | None = None
            warm_length: FloatArray | None = None
            if warm_start and output < len(previous_fits) and previous_scale is not None:
                candidate_fit = previous_fits[output]
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    converted = candidate_fit.length_scale * previous_scale / self._x_scale
                if (
                    candidate_fit.kernel == kernel
                    and candidate_fit.basis == basis
                    and np.all(np.isfinite(converted))
                    and np.all(converted > 0.0)
                ):
                    previous, warm_length = candidate_fit, converted
            # Step 2: the continuous settings and the final factorization.
            try:
                output_fit = self._fit_single_output(
                    xs, response, kernel, basis, generator, previous, warm_length
                )
                failure: str | None = None
                failure_kind: FitFailureKind | None = None
            except _OptimizerConfigurationError:
                raise
            except (
                np.linalg.LinAlgError,
                _OptimizerConvergenceError,
                FloatingPointError,
                OverflowError,
            ) as primary_error:
                if self.fit_failure_action == "error":
                    raise _GaussianProcessFittingError(
                        f"Gaussian-process fitting failed for output {output}"
                    ) from primary_error
                # Step 3: one recovery fit of this output only.
                failure = f"{type(primary_error).__name__}: {primary_error}"
                failure_kind = (
                    "convergence"
                    if isinstance(primary_error, _OptimizerConvergenceError)
                    else "numerical"
                )
                recovery = self._fallback_model()
                try:
                    recovery.fit(x, response)
                except _GaussianProcessFittingError as recovery_error:
                    raise _GaussianProcessFittingError(
                        f"Gaussian-process fitting and its fallback both failed for output "
                        f"{output}: primary {failure}; fallback "
                        f"{type(recovery_error.__cause__).__name__}: {recovery_error.__cause__}"
                    ) from recovery_error
                output_fit = recovery._output_fits[0]
            output_fits.append(output_fit)
            kernels.append(kernel)
            bases.append(basis)
            scores.append(output_scores)
            fit_counts.append(fit_count)
            failures.append(failure)
            failure_kinds.append(failure_kind)
            fallback.append(failure is not None)
        self._output_fits = tuple(output_fits)
        self.selected_kernel = tuple(kernels)
        self.selected_basis = tuple(bases)
        self.model_selection_scores = tuple(scores)
        self.model_selection_fit_count = tuple(fit_counts)
        self.model_selection_rows = selection_rows
        self.fit_failures = tuple(failures)
        self.fit_failure_kinds = tuple(failure_kinds)
        self.used_fallback = tuple(fallback)
        self.hyperparameters_at_bounds = tuple(fit.at_bounds for fit in output_fits)
        self.design_samples = x
        self.measures = y
        self._x_standardized = xs
        self._freeze_fitted_arrays()

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append observations and refit the model on all rows.

        ``family_selection_interval`` decides whether the update selects families, and
        ``update_warm_start`` decides where the optimization starts. With the defaults, an
        update costs as much as :meth:`fit` on the combined rows. An update of an unfitted
        model is a fit. A failed update leaves the model unchanged.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New designs, one row per sample.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New output measures.

        Returns
        -------
        Self
            This refitted model.

        Raises
        ------
        ValueError
            If no new row is finite, or the new widths differ from the fitted widths.
        RuntimeError
            If the refit fails, as in :meth:`fit`.
        """
        x, y = _appended_training_matrices(
            design_samples, measures, self.design_samples, self.measures
        )
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        # Step 1 of the fit runs at every family_selection_interval-th update.
        updates = self._updates_since_selection + 1
        interval = self.family_selection_interval
        keep_families = interval is None or updates < interval
        return self._refit(
            x,
            y,
            keep_families=keep_families,
            warm_start=self.update_warm_start,
            updates=updates if keep_families else 0,
        )

    def predict(
        self,
        design_samples: FloatArray,
        *,
        uncertainty_kind: Literal["response", "latent"] | None = None,
        measure_index: MeasureSelection = None,
    ) -> Prediction:
        """Predict posterior means and marginal standard deviations.

        Call :meth:`predict_mean` when you need only the means; it skips the variance step.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the fitted width.
        uncertainty_kind : {"response", "latent"}, optional
            ``"response"`` includes the fitted observation noise; ``"latent"`` excludes it.
            None uses the model's ``uncertainty_kind``.
        measure_index : int, sequence of int, or Boolean vector, optional
            Zero-based output columns, in the requested order. None or an empty sequence
            selects all outputs. A Boolean vector selects its true entries; an all-false
            mask returns zero columns.

        Returns
        -------
        Prediction
            Means and nonnegative standard deviations of shape
            ``(n_samples, n_selected_measures)`` in response units.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If ``uncertainty_kind``, the queries, or ``measure_index`` is invalid, or a
            posterior mean overflows float64 (message ``"prediction mean is not finite:
            ..."``).
        IndexError
            If ``measure_index`` names an unavailable output.
        """
        kind = self.uncertainty_kind if uncertainty_kind is None else uncertainty_kind
        kind = parse_choice(kind, ("response", "latent"), name="uncertainty_kind")
        return self._posterior(design_samples, measure_index, kind)

    def predict_mean(
        self,
        design_samples: FloatArray,
        measure_index: MeasureSelection = None,
    ) -> Prediction:
        """Predict posterior means without standard deviations.

        The means equal those of :meth:`predict` bit for bit. The method skips the variance
        step, which costs about ``q * n**2`` operations for ``q`` queries and ``n`` training
        rows, so the saving grows with ``n``. For example,
        ``SurrogateMapping(performance_model=model.predict_mean)`` maps without variances.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the fitted width.
        measure_index : int, sequence of int, or Boolean vector, optional
            Output selection, as in :meth:`predict`.

        Returns
        -------
        Prediction
            Means of shape ``(n_samples, n_selected_measures)`` in response units, with
            ``standard_deviation=None`` and ``uncertainty_kind=None``.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If the queries or ``measure_index`` is invalid, or a posterior mean overflows
            float64, as in :meth:`predict`.
        IndexError
            If ``measure_index`` names an unavailable output.

        Notes
        -----
        A subclass that overrides :meth:`predict` defines its own means, which the
        posterior formula does not know. If the subclass does not also override this
        method, this method returns the prediction of that override, with its standard
        deviations. Override this method too to keep the saving.

        The method does not evaluate the prior diagonal of a callable kernel, so it does not
        check the symmetry of that kernel on the queries.
        """
        cls = type(self)
        if (
            cls.predict is not GaussianProcessSurrogate.predict
            and cls.predict_mean is GaussianProcessSurrogate.predict_mean
        ):
            # The subclass changed the means; the posterior formula would bypass its change.
            if measure_index is None:
                return self.predict(design_samples)
            return self.predict_selected(design_samples, measure_index)
        return self._posterior(design_samples, measure_index, None)

    def _posterior(
        self,
        design_samples: FloatArray,
        measure_index: MeasureSelection,
        uncertainty_kind: Literal["response", "latent"] | None,
    ) -> Prediction:
        """Evaluate the posterior means and, optionally, the standard deviations.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs matching the fitted input width.
        measure_index : int, sequence of int, Boolean vector, or None
            Output selection with the rules of :meth:`predict`.
        uncertainty_kind : {"response", "latent"} or None
            Kind of the returned standard deviations. None skips the variance step and
            returns no standard deviations.

        Returns
        -------
        Prediction
            Means and, unless ``uncertainty_kind`` is None, standard deviations of shape
            ``(n_samples, n_selected_measures)``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the queries or ``measure_index`` are invalid, as in :meth:`predict`.
        IndexError
            If ``measure_index`` names an unavailable output.

        Notes
        -----
        :meth:`predict` states the two posterior formulas. The block size does not depend
        on ``uncertainty_kind``, so the means are the same with and without the variance.
        """
        if (
            not self._output_fits
            or self.design_samples is None
            or self._x_mean is None
            or self._x_scale is None
            or self._x_standardized is None
        ):
            raise RuntimeError("the surrogate has not been fitted")
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        selected = _measure_selection_indices(measure_index, len(self._output_fits))
        mean = np.empty((x.shape[0], selected.size), dtype=np.float64)
        deviation = None if uncertainty_kind is None else np.empty_like(mean)
        if x.shape[0] == 0 or selected.size == 0:
            return Prediction(mean, deviation, uncertainty_kind)
        train = self._x_standardized
        query = (x - self._x_mean) / self._x_scale
        for column, output in enumerate(selected):
            fit = self._output_fits[output]
            chunk_rows = self._prediction_chunk_rows(train.shape[0], fit.kernel)
            for start in range(0, query.shape[0], chunk_rows):
                stop = min(start + chunk_rows, query.shape[0])
                query_block = query[start:stop]
                cross_covariance = _covariance_matrix(
                    query_block,
                    train,
                    fit.kernel,
                    fit.length_scale,
                    fit.rational_quadratic_alpha,
                    fit.signal_standard_deviation,
                )
                # Prediction raises the owned nonfinite-mean error when a product overflows,
                # so the NumPy overflow warning is suppressed.
                with np.errstate(over="ignore", invalid="ignore"):
                    mean[start:stop, column] = (
                        _basis_matrix(query_block, fit.basis) @ fit.basis_coefficients
                        + cross_covariance @ fit.representer_weights
                    )
                if deviation is not None:
                    with np.errstate(over="ignore", invalid="ignore"):
                        # One forward solve whitens the cross-covariance: v = L^-1 k(x)'.
                        # Then k(x) C^-1 k(x)' = v' v, a sum of squares.
                        whitened = solve_triangular(
                            fit.cholesky_factor,
                            cross_covariance.T,
                            lower=True,
                            check_finite=False,
                        )
                        variance = np.maximum(
                            _prior_variance(query_block, fit)
                            - np.einsum("ij,ij->j", whitened, whitened),
                            0.0,
                        )
                    if uncertainty_kind == "response":
                        variance += fit.noise_standard_deviation**2
                    deviation[start:stop, column] = np.sqrt(variance)
                    del whitened
                del cross_covariance
        return Prediction(mean, deviation, uncertainty_kind)

    def predict_latent(self, design_samples: FloatArray) -> Prediction:
        """Predict posterior means with latent standard deviations for all outputs.

        This is ``predict(design_samples, uncertainty_kind="latent")``. Acquisitions call
        it. A subclass that overrides :meth:`predict` without the ``uncertainty_kind``
        keyword must also override this method.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the fitted width.

        Returns
        -------
        Prediction
            Means and latent standard deviations of shape ``(n_samples, n_measures)``.

        Raises
        ------
        RuntimeError, ValueError
            As in :meth:`predict`.
        """
        return self.predict(design_samples, uncertainty_kind="latent")

    def predict_latent_selected(
        self, design_samples: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Predict the selected outputs with latent standard deviations.

        This is ``predict(design_samples, uncertainty_kind="latent",
        measure_index=measure_index)``. Acquisitions that score one output call it, so the
        other outputs are not computed. A subclass that overrides :meth:`predict` without
        both keywords must also override this method.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the fitted width.
        measure_index : int, sequence of int, Boolean vector, or None
            Output selection, as in :meth:`predict`.

        Returns
        -------
        Prediction
            Means and latent standard deviations of shape
            ``(n_samples, n_selected_measures)``.

        Raises
        ------
        RuntimeError, ValueError, IndexError
            As in :meth:`predict`.
        """
        return self.predict(design_samples, uncertainty_kind="latent", measure_index=measure_index)

    def predict_selected(
        self, design_samples: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Predict the selected outputs with the model's default uncertainty.

        This is ``predict(design_samples, measure_index=measure_index)``.
        ``predict_measures`` calls it. A subclass that overrides :meth:`predict` without
        the ``measure_index`` keyword must also override this method.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs with the fitted width.
        measure_index : int, sequence of int, Boolean vector, or None
            Output selection, as in :meth:`predict`.

        Returns
        -------
        Prediction
            Means and standard deviations of shape ``(n_samples, n_selected_measures)``.

        Raises
        ------
        RuntimeError, ValueError, IndexError
            As in :meth:`predict`.
        """
        return self.predict(design_samples, measure_index=measure_index)


__all__ = [
    "GaussianBasisFunction",
    "GaussianBasisName",
    "GaussianKernelFunction",
    "GaussianKernelName",
    "GaussianProcessSurrogate",
]
