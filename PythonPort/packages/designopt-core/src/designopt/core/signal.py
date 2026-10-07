"""Smooth sampled signals and calculate filtered derivatives.

First-order filters use trapezoidal integration. Spencer smoothing combines fixed interior
weights with polynomial edge filters. These rules reduce short-scale variation while preserving
the documented initial values and endpoint behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.core.arrays import FloatArray, as_vector


def low_pass_filter_first_order(
    signal_values: object,
    time_values: object,
    filter_time_constant: float = 0.01,
) -> FloatArray:
    """Smooth a signal with a first-order low-pass filter and preserve its initial value.

    Implicit trapezoidal integration supports irregular sample times. Increase the effective
    time constant to at least the largest sample interval.

    Parameters
    ----------
    signal_values, time_values : array_like
        Equal-length finite vectors with at least two samples. Times must be strictly
        increasing but need not be equally spaced.
    filter_time_constant : float, default=0.01
        Positive filter time constant in the same units as ``time_values``.

    Returns
    -------
    numpy.ndarray
        Filtered signal with the original shape. The first value is unchanged.

    Notes
    -----
    For numerical stability, the effective time constant is at least the largest sample
    interval. The implicit trapezoidal recurrence solves ``tau * y' + y = signal``, initialized
    with ``y[0] = signal[0]``.
    """

    signal, times = _signal_and_times(signal_values, time_values)
    if not np.isfinite(filter_time_constant) or filter_time_constant <= 0.0:
        raise ValueError("filter_time_constant must be positive and finite")
    time_constant = max(filter_time_constant, float(np.max(np.diff(times))))
    filtered = np.zeros_like(signal)
    filtered[0] = signal[0]
    for index in range(1, signal.size):
        step = times[index] - times[index - 1]
        ratio = step / (2.0 * time_constant)
        filtered[index] = (
            (1.0 - ratio) * filtered[index - 1] + ratio * (signal[index] + signal[index - 1])
        ) / (1.0 + ratio)
    return filtered


def derivative_with_low_pass_filter(
    function_values: object,
    time_values: object,
    filter_time_constant: float = 0.01,
    *,
    first_value_approximation_order: int = 3,
) -> FloatArray:
    """Calculate a filtered derivative of a sampled signal.

    Estimate the initial derivative from actual sample coordinates, then integrate the
    first-order derivative-filter equation with trapezoidal updates.

    The initial evaluation coordinates form a finite-difference stencil: the points whose
    weighted values approximate a derivative. Using their actual locations preserves the
    derivative of a constant-slope signal when sampling intervals differ.

    Parameters
    ----------
    function_values, time_values : array_like
        Equal-length finite vectors with strictly increasing times.
    filter_time_constant : float, default=0.01
        Positive time constant, clamped to at least the largest time step.
    first_value_approximation_order : int, default=3
        Positive forward-difference order for the initial derivative, limited automatically
        by the available sample count.

    Returns
    -------
    numpy.ndarray
        Filtered derivative estimate at every supplied time.

    Notes
    -----
    The initial derivative uses the actual initial interpolation coordinates. Subsequent values
    solve ``tau * d' + d = function'`` with an implicit trapezoidal recurrence and
    piecewise-linear function increments. Thus an affine signal (a constant slope plus an
    offset) retains its constant derivative on irregular grids, subject to floating-point error.
    """

    signal, times = _signal_and_times(function_values, time_values)
    if not isinstance(first_value_approximation_order, int) or first_value_approximation_order < 1:
        raise ValueError("first_value_approximation_order must be positive")
    if not np.isfinite(filter_time_constant) or filter_time_constant <= 0.0:
        raise ValueError("filter_time_constant must be positive and finite")
    time_constant = max(filter_time_constant, float(np.max(np.diff(times))))
    order = min(first_value_approximation_order, signal.size - 1)
    start_values = signal[: order + 1]
    start_step = float(times[order] - times[0])
    coordinates = (times[: order + 1] - times[0]) / start_step
    derivative = np.zeros(order + 1)
    derivative[1] = 1.0
    coefficients = np.linalg.solve(np.vander(coordinates, increasing=True).T, derivative)
    result = np.zeros_like(signal)
    result[0] = coefficients @ start_values / start_step
    for index in range(1, signal.size):
        step = times[index] - times[index - 1]
        result[index] = (
            (time_constant - step / 2.0) * result[index - 1] + signal[index] - signal[index - 1]
        ) / (time_constant + step / 2.0)
    return result


def spencer_smoothing(signal_values: object) -> FloatArray:
    """Smooth a signal with Spencer's 15-point interior rule and Savitzky--Golay polynomial edge
    filters.

    Preserve the first and last three samples. The edge filters use quadratic polynomial fits.

    Parameters
    ----------
    signal_values : array_like
        Finite one-dimensional signal containing at least nine samples.

    Returns
    -------
    numpy.ndarray
        Smoothed signal. The first and last three values are retained, nearby boundary
        values use a five-point quadratic rule, and points with a full neighborhood use
        Spencer's 15-point weights.

    Notes
    -----
    Symmetric weighted neighborhoods cancel odd-power terms about each center. Their
    polynomial moments preserve smooth cubic trends while suppressing short-scale variation.
    The five-point edge rule is a local quadratic least-squares fit evaluated at its center,
    commonly called a Savitzky--Golay filter. Endpoint values outside that rule remain unchanged.
    """

    signal = as_vector(signal_values, name="signal_values")
    if signal.size < 9:
        raise ValueError("signal_values must contain at least nine samples")
    result = np.empty_like(signal)
    unchanged = np.r_[0:3, signal.size - 3 : signal.size]
    result[unchanged] = signal[unchanged]
    edge = np.r_[3:7, signal.size - 7 : signal.size - 3]
    edge = np.unique(edge[(edge >= 3) & (edge < signal.size - 3)])
    result[edge] = (
        -3.0 * (signal[edge - 2] + signal[edge + 2])
        + 12.0 * (signal[edge - 1] + signal[edge + 1])
        + 17.0 * signal[edge]
    ) / 35.0
    interior = np.arange(7, signal.size - 7)
    result[interior] = (
        -3.0 * (signal[interior - 7] + signal[interior + 7])
        - 6.0 * (signal[interior - 6] + signal[interior + 6])
        - 5.0 * (signal[interior - 5] + signal[interior + 5])
        + 3.0 * (signal[interior - 4] + signal[interior + 4])
        + 21.0 * (signal[interior - 3] + signal[interior + 3])
        + 46.0 * (signal[interior - 2] + signal[interior + 2])
        + 67.0 * (signal[interior - 1] + signal[interior + 1])
        + 74.0 * signal[interior]
    ) / 320.0
    return result


def _signal_and_times(signal_values: object, time_values: object) -> tuple[FloatArray, FloatArray]:
    """Require equal-length finite signal and time vectors with strictly increasing times."""
    signal = as_vector(signal_values, name="signal_values")
    times = as_vector(time_values, name="time_values", size=signal.size)
    if signal.size < 2 or np.any(np.diff(times) <= 0.0):
        raise ValueError("at least two strictly increasing time samples are required")
    return signal, times
