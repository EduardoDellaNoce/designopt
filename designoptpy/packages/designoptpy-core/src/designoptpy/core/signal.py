# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Smooth sampled signals and calculate filtered derivatives.

First-order filters use trapezoidal integration. Spencer smoothing combines fixed interior
weights with polynomial edge filters. These rules reduce short-scale variation while preserving
the documented initial values and endpoint behavior. A :class:`FilterState` continues a filter
recurrence over a later chunk of the same signal.

Supported numeric domain: ordinary engineering magnitudes in double precision. The filters use
their plain formulas. Each time ratio divides by the time constant first, and Spencer
smoothing applies predivided weights. An output that is not finite raises ValueError that
names its sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array, as_vector
from designoptpy.core.choices import parse_choice

type TimeConstantPolicy = Literal["clamp", "error"]


@dataclass(frozen=True, slots=True)
class FilterState:
    """Store the last filter sample so that a later signal chunk continues the recurrence.

    A chunk is one consecutive portion of a signal. :func:`low_pass_filter_first_order` and
    :func:`derivative_with_low_pass_filter` return this state with ``return_state=True`` and
    accept it as ``continuation``.

    Parameters
    ----------
    value : float
        Last filter output: the filtered value of the low-pass filter, or the filtered
        derivative of the derivative filter.
    signal_value : float
        Last input signal sample.
    time : float
        Time of the last sample.
    time_constant : float
        Effective time constant of the processed chunk. A continuation keeps it.

    Raises
    ------
    ValueError
        If a field is not a finite real scalar, or if ``time_constant`` is not positive.

    Notes
    -----
    A first-order recurrence needs only the last output, the last input, and the last time to
    continue. Keeping the saved time constant keeps the filter dynamics of the earlier chunks.
    The state does not record which filter produced it; pass it back to the same function.
    """

    value: float
    signal_value: float
    time: float
    time_constant: float

    def __post_init__(self) -> None:
        """Validate scalar fields needed to continue a filter recurrence.

        No input arguments. The method reads ``value``, ``signal_value``, ``time``, and
        ``time_constant`` from this state record.

        Returns
        -------
        None
            The method stores built-in finite real floats. Invalid scalars or a nonpositive
            time constant raise ``ValueError``.

        Notes
        -----
        The prior filtered value, raw signal, and time define the next recurrence step.
        A positive effective time constant keeps its decay factor defined. This method
        validates the state alone. A continuing call checks compatibility with its samples.
        """

        for name in ("value", "signal_value", "time", "time_constant"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        if self.time_constant <= 0.0:
            raise ValueError("time_constant must be positive")


@overload
def low_pass_filter_first_order(
    signal_values: ArrayLike,
    time_values: ArrayLike,
    filter_time_constant: float = 0.01,
    *,
    time_constant_policy: TimeConstantPolicy = "clamp",
    initial_value: float | None = None,
    continuation: FilterState | None = None,
    return_state: Literal[False] = False,
) -> FloatArray:
    """Smooth a signal with a first-order filter without returning state.

    Parameters
    ----------
    signal_values, time_values : array_like
        Equal-length finite real vectors with at least two samples and strictly increasing
        times. A continuation receives new samples strictly after its saved time.
    filter_time_constant : float, default=0.01
        Positive finite time constant. A continuation keeps its saved constant after this
        supplied value passes validation.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Raise a new run's time constant to the largest interval, or reject that adjustment.
        A continued run rejects intervals larger than its saved constant.
    initial_value : float or None, optional
        Finite initial filtered value. None uses the first signal sample.
        A continuation overrides this value after validation.
    continuation : FilterState or None, optional
        Prior state from this same filter. None starts a new recurrence.
    return_state : Literal[False], default=False
        Select this overload's array-only return.

    Returns
    -------
    numpy.ndarray
        One filtered signal value per supplied sample.

    Notes
    -----
    Implicit trapezoidal integration supports unequal time intervals. The time-constant clamp
    keeps the recurrence's previous-output weight nonnegative. The implementation documents
    startup, continuation, rounding limits, and rejected nonfinite results.
    """
    ...


@overload
def low_pass_filter_first_order(
    signal_values: ArrayLike,
    time_values: ArrayLike,
    filter_time_constant: float = 0.01,
    *,
    time_constant_policy: TimeConstantPolicy = "clamp",
    initial_value: float | None = None,
    continuation: FilterState | None = None,
    return_state: Literal[True],
) -> tuple[FloatArray, FilterState]:
    """Smooth a signal with a first-order filter and return continuation state.

    Parameters
    ----------
    signal_values, time_values : array_like
        Equal-length finite real vectors with at least two samples and strictly increasing
        times. A continuation receives new samples strictly after its saved time.
    filter_time_constant : float, default=0.01
        Positive finite time constant. A continuation keeps its saved constant after this
        supplied value passes validation.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Raise a new run's time constant to the largest interval, or reject that adjustment.
        A continued run rejects intervals larger than its saved constant.
    initial_value : float or None, optional
        Finite initial filtered value. None uses the first signal sample.
        A continuation overrides this value after validation.
    continuation : FilterState or None, optional
        Prior state from this same filter. None starts a new recurrence.
    return_state : Literal[True]
        Select this overload's array-and-state tuple.

    Returns
    -------
    tuple of numpy.ndarray and FilterState
        The filtered signal vector and its final continuation state.

    Notes
    -----
    Implicit trapezoidal integration supports unequal time intervals. The time-constant clamp
    keeps the recurrence's previous-output weight nonnegative. The implementation documents
    startup, continuation, rounding limits, and rejected nonfinite results.
    """
    ...


def low_pass_filter_first_order(
    signal_values: ArrayLike,
    time_values: ArrayLike,
    filter_time_constant: float = 0.01,
    *,
    time_constant_policy: TimeConstantPolicy = "clamp",
    initial_value: float | None = None,
    continuation: FilterState | None = None,
    return_state: bool = False,
) -> FloatArray | tuple[FloatArray, FilterState]:
    """Smooth a signal with a first-order low-pass filter.

    Implicit trapezoidal integration supports irregular sample times. By default, the filter
    starts from the first signal value. The effective time constant is the larger of
    ``filter_time_constant`` and the largest sample interval, so a smaller requested value is
    replaced. Options set a known initial value, refuse a too-small time constant, or continue
    the recurrence of a previous signal chunk.

    Parameters
    ----------
    signal_values, time_values : array_like
        Equal-length finite vectors with at least two samples. Times must be strictly
        increasing but need not be equally spaced. With ``continuation``, supply only the new
        samples, after the saved time.
    filter_time_constant : float, default=0.01
        Positive filter time constant in the same units as ``time_values``. Under the
        ``"clamp"`` policy, a value below the largest sample interval has the same effect as
        that interval. A continuation keeps its saved constant after this value passes
        positive-finite validation.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Response to a requested constant below the largest sample interval: ``"clamp"``
        raises it to that interval, and ``"error"`` raises ValueError.
    initial_value : float, optional
        Finite initial filtered value. None starts from the first signal value. A supplied
        value must pass validation even when a continuation overrides it.
    continuation : FilterState, optional
        State returned by a previous call of this function. It sets the initial value and the
        time constant, and it overrides ``initial_value`` and ``filter_time_constant``.
    return_state : bool, default=False
        Also return the :class:`FilterState` of the last sample.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray and FilterState
        Filtered signal with one value per supplied sample. Without a continuation, the first
        value is the initial value. With ``return_state=True``, the result is
        ``(filtered, state)``.

    Raises
    ------
    TypeError
        If ``continuation`` is not a FilterState or None, or ``return_state`` is not Boolean.
    ValueError
        If ``filter_time_constant`` is not positive and finite, or the signal and times are
        invalid. Also if ``time_constant_policy`` is unknown, ``initial_value`` is not a finite
        real scalar, or the ``"error"`` policy rejects the requested constant. Also if the
        continued times do not advance or contain an interval larger than the saved constant.
        Also if a filtered value is not finite.

    Notes
    -----
    The implicit trapezoidal recurrence solves ``tau * y' + y = signal`` from the initial
    value ``y[0]``. For a step ``h``, let ``r = (h / tau) / 2`` and ``w = r / (1 + r)``. Each
    output is ``(1 - 2 * w) * y_previous + w * (signal + signal_previous)``. This equals
    ``((1 - r) * y_previous + r * (signal + signal_previous)) / (1 + r)``. The ratio divides
    by ``tau`` before halving, so the product ``2 * tau`` is never formed. That product can
    overflow to infinity and turn a finite ratio into zero.

    The clamp ``tau >= max(h)`` keeps ``r <= 1/2``, so the weight ``(1 - r) / (1 + r)`` of the
    previous output stays at or above ``1/3``. A time constant below ``h / 2`` gives
    ``r > 1`` and a negative weight. Each step multiplies the part of the output set by the
    initial value, called the homogeneous transient, by this weight. A negative weight
    therefore changes the sign of the transient from one sample to the next. For a constant
    input, the output then alternates around that input. The trapezoidal rule is A-stable:
    the recurrence stays bounded for every positive ``tau``. The clamp therefore prevents this
    sign alternation, not instability. The bound ``tau >= h`` is conservative, because
    ``tau >= h / 2`` already keeps the weight nonnegative. For example, on a grid with
    spacing 0.1, the requested constants 0.01 and 0.1 give the same output. The ``"error"``
    policy refuses this silent change of the filter dynamics.

    A continuation prepends the saved sample to the new chunk and keeps the saved time
    constant, so the filter dynamics do not change between chunks. A new interval larger than
    that constant raises ValueError, because the clamp cannot revise the history already
    processed. When every chunk uses the same effective constant, chunked filtering gives the
    values of one call over the whole signal. Outputs that leave the float64 range raise
    ValueError instead of returning infinity or NaN.
    """

    signal, times = _signal_and_times(signal_values, time_values)
    if not np.isfinite(filter_time_constant) or filter_time_constant <= 0.0:
        raise ValueError("filter_time_constant must be positive and finite")
    start = None if initial_value is None else _finite_scalar(initial_value, "initial_value")
    if not isinstance(return_state, bool):
        raise TypeError("return_state must be bool")
    signal, times = _continued_signal(signal, times, continuation)
    time_constant = _select_time_constant(
        filter_time_constant, times, time_constant_policy, continuation
    )
    # Continuation has the highest precedence, then initial_value, then the first sample.
    filtered = np.empty_like(signal)
    filtered[0] = signal[0]
    if start is not None:
        filtered[0] = start
    if continuation is not None:
        filtered[0] = continuation.value
    # y(i) = (1 - 2*w)*y(i-1) + w*(x(i) + x(i-1)), with w = r/(1 + r) and r = (h/tau)/2.
    # The decay 1 - 2*w and the drive w*(x(i) + x(i-1)) do not depend on earlier outputs, so
    # they are computed as arrays. Only the recurrence runs sample by sample, on Python floats,
    # with the same operations in the same order.
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = (np.diff(times) / time_constant) / 2.0
        weight = ratio / (1.0 + ratio)
        decay = 1.0 - 2.0 * weight
        drive = weight * (signal[1:] + signal[:-1])
    value = float(filtered[0])
    recurrence: list[float] = []
    for decay_value, drive_value in zip(decay.tolist(), drive.tolist(), strict=True):
        value = decay_value * value + drive_value
        recurrence.append(value)
    filtered[1:] = recurrence
    output = filtered if continuation is None else filtered[1:]
    _require_finite_output(output, "low-pass filtered signal")
    state = FilterState(float(filtered[-1]), float(signal[-1]), float(times[-1]), time_constant)
    return (output, state) if return_state else output


@overload
def derivative_with_low_pass_filter(
    function_values: ArrayLike,
    time_values: ArrayLike,
    filter_time_constant: float = 0.01,
    *,
    startup_polynomial_degree: int = 3,
    time_constant_policy: TimeConstantPolicy = "clamp",
    initial_derivative: float | None = None,
    continuation: FilterState | None = None,
    return_state: Literal[False] = False,
) -> FloatArray:
    """Differentiate a sampled signal with a first-order filter without returning state.

    Parameters
    ----------
    function_values, time_values : array_like
        Equal-length finite real vectors with at least two samples and strictly increasing
        times. A continuation receives new samples strictly after its saved time.
    filter_time_constant : float, default=0.01
        Positive finite time constant. A continuation keeps its saved constant after this
        supplied value passes validation.
    startup_polynomial_degree : int, default=3
        Positive degree of the polynomial used to estimate the initial derivative.
        The available sample count limits the degree.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Raise a new run's time constant to the largest interval, or reject that adjustment.
        A continued run rejects intervals larger than its saved constant.
    initial_derivative : float or None, optional
        Finite initial derivative. None uses the startup interpolation derivative.
        A continuation overrides this value after validation.
    continuation : FilterState or None, optional
        Prior state from this same filter. None starts a new recurrence.
    return_state : Literal[False], default=False
        Select this overload's array-only return.

    Returns
    -------
    numpy.ndarray
        One filtered derivative value per supplied sample.

    Notes
    -----
    Implicit trapezoidal integration supports unequal time intervals. The time-constant clamp
    keeps the recurrence's previous-output weight nonnegative. The implementation documents
    startup, continuation, rounding limits, and rejected nonfinite results.
    """
    ...


@overload
def derivative_with_low_pass_filter(
    function_values: ArrayLike,
    time_values: ArrayLike,
    filter_time_constant: float = 0.01,
    *,
    startup_polynomial_degree: int = 3,
    time_constant_policy: TimeConstantPolicy = "clamp",
    initial_derivative: float | None = None,
    continuation: FilterState | None = None,
    return_state: Literal[True],
) -> tuple[FloatArray, FilterState]:
    """Differentiate a sampled signal with a first-order filter and return continuation state.

    Parameters
    ----------
    function_values, time_values : array_like
        Equal-length finite real vectors with at least two samples and strictly increasing
        times. A continuation receives new samples strictly after its saved time.
    filter_time_constant : float, default=0.01
        Positive finite time constant. A continuation keeps its saved constant after this
        supplied value passes validation.
    startup_polynomial_degree : int, default=3
        Positive degree of the polynomial used to estimate the initial derivative.
        The available sample count limits the degree.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Raise a new run's time constant to the largest interval, or reject that adjustment.
        A continued run rejects intervals larger than its saved constant.
    initial_derivative : float or None, optional
        Finite initial derivative. None uses the startup interpolation derivative.
        A continuation overrides this value after validation.
    continuation : FilterState or None, optional
        Prior state from this same filter. None starts a new recurrence.
    return_state : Literal[True]
        Select this overload's array-and-state tuple.

    Returns
    -------
    tuple of numpy.ndarray and FilterState
        The filtered derivative vector and its final continuation state.

    Notes
    -----
    Implicit trapezoidal integration supports unequal time intervals. The time-constant clamp
    keeps the recurrence's previous-output weight nonnegative. The implementation documents
    startup, continuation, rounding limits, and rejected nonfinite results.
    """
    ...


def derivative_with_low_pass_filter(
    function_values: ArrayLike,
    time_values: ArrayLike,
    filter_time_constant: float = 0.01,
    *,
    startup_polynomial_degree: int = 3,
    time_constant_policy: TimeConstantPolicy = "clamp",
    initial_derivative: float | None = None,
    continuation: FilterState | None = None,
    return_state: bool = False,
) -> FloatArray | tuple[FloatArray, FilterState]:
    """Calculate a filtered derivative of a sampled signal.

    The function estimates the initial derivative from actual sample coordinates, then
    integrates the first-order derivative-filter equation with trapezoidal updates. Options
    set a known initial derivative, refuse a too-small time constant, or continue the
    recurrence of a previous signal chunk.

    The initial evaluation coordinates form a finite-difference stencil: the points whose
    weighted values approximate a derivative. Using their actual locations preserves the
    derivative of a constant-slope signal when sampling intervals differ.

    Parameters
    ----------
    function_values, time_values : array_like
        Equal-length finite vectors with at least two samples and strictly increasing times.
        With ``continuation``, supply only the new samples, after the saved time.
    filter_time_constant : float, default=0.01
        Positive time constant. Under the ``"clamp"`` policy, it is raised to at least the
        largest time step. A continuation keeps its saved constant after this value passes
        positive-finite validation.
    startup_polynomial_degree : int, default=3
        Positive degree of the polynomial used to estimate the initial derivative.
        The available sample count limits the degree to at most ``n_samples - 1``.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Response to a requested constant below the largest sample interval: ``"clamp"``
        raises it to that interval, and ``"error"`` raises ValueError.
    initial_derivative : float, optional
        Finite initial derivative. None uses the derivative of the interpolating polynomial
        through the first samples. A supplied value must pass validation even when a
        continuation overrides it.
    continuation : FilterState, optional
        State returned by a previous call of this function. It sets the initial derivative and
        the time constant, and it overrides ``initial_derivative`` and
        ``filter_time_constant``.
    return_state : bool, default=False
        Also return the :class:`FilterState` of the last sample.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray and FilterState
        Filtered derivative estimate at every supplied time. With ``return_state=True``, the
        result is ``(derivative, state)``.

    Raises
    ------
    TypeError
        If ``continuation`` is not a FilterState or None, or ``return_state`` is not Boolean.
    ValueError
        If ``startup_polynomial_degree`` is not a positive integer, or
        ``filter_time_constant`` is not positive and finite. Also if the signal and times are
        invalid, ``time_constant_policy`` is unknown, or ``initial_derivative`` is not a finite
        real scalar. Also if the ``"error"`` policy rejects the requested constant. Also if the
        continued times do not advance or contain an interval larger than the saved constant.
        Also if a derivative is not finite.

    Notes
    -----
    The initial derivative is the derivative of the polynomial through the first samples, on
    their actual coordinates. Its weights sum to zero, so the first sample value is subtracted
    from the initial samples before the weights apply. This keeps the exact result and removes
    a large constant offset, which otherwise cancels with large rounding error.

    Subsequent values solve ``tau * d' + d = function'`` with an implicit trapezoidal
    recurrence and piecewise-linear function increments. For a step ``h``, let
    ``r = (h / tau) / 2``. Each value is ``(1 - r) / (1 + r) * d_previous + ((signal -
    signal_previous) / tau) / (1 + r)``. Each quotient divides by ``tau`` first, so no product
    such as ``2 * tau`` is formed. Thus an affine signal (a constant slope plus an offset)
    retains its constant derivative on irregular grids, subject to floating-point error. The
    weight ``(1 - r) / (1 + r)`` of the previous derivative uses the same clamp
    ``tau >= max(h)`` as :func:`low_pass_filter_first_order`. The clamp keeps this weight at
    or above ``1/3``. It thereby prevents a homogeneous transient (the part set by the initial
    derivative) that alternates sign from sample to sample. The clamp is not needed for
    stability.

    A continuation prepends the saved sample to the new chunk and keeps the saved time
    constant, as in :func:`low_pass_filter_first_order`. Derivatives that leave the float64
    range raise ValueError instead of returning infinity or NaN.
    """

    signal, times = _signal_and_times(function_values, time_values)
    if not isinstance(startup_polynomial_degree, int) or startup_polynomial_degree < 1:
        raise ValueError("startup_polynomial_degree must be positive")
    if not np.isfinite(filter_time_constant) or filter_time_constant <= 0.0:
        raise ValueError("filter_time_constant must be positive and finite")
    start = (
        None
        if initial_derivative is None
        else _finite_scalar(initial_derivative, "initial_derivative")
    )
    if not isinstance(return_state, bool):
        raise TypeError("return_state must be bool")
    signal, times = _continued_signal(signal, times, continuation)
    time_constant = _select_time_constant(
        filter_time_constant, times, time_constant_policy, continuation
    )
    result = np.empty_like(signal)
    with np.errstate(over="ignore", invalid="ignore"):
        # Continuation has the highest precedence, then initial_derivative, then the startup fit.
        if continuation is not None:
            result[0] = continuation.value
        elif start is not None:
            result[0] = start
        else:
            order = min(startup_polynomial_degree, signal.size - 1)
            start_values = signal[: order + 1]
            start_step = float(times[order] - times[0])
            coordinates = (times[: order + 1] - times[0]) / start_step
            derivative = np.zeros(order + 1)
            derivative[1] = 1.0
            coefficients = np.linalg.solve(np.vander(coordinates, increasing=True).T, derivative)
            # The weights sum to zero; subtracting the first value removes a constant offset.
            result[0] = coefficients @ (start_values - start_values[0]) / start_step
        # d(i) = (1 - r)/(1 + r)*d(i-1) + ((x(i) - x(i-1))/tau)/(1 + r), with r = (h/tau)/2.
        # The decay and the increment do not depend on earlier outputs, so they are arrays.
        # Only the recurrence runs sample by sample, on Python floats, in the same order.
        ratio = (np.diff(times) / time_constant) / 2.0
        increment = ((signal[1:] - signal[:-1]) / time_constant) / (1.0 + ratio)
        decay = (1.0 - ratio) / (1.0 + ratio)
    value = float(result[0])
    recurrence: list[float] = []
    for decay_value, increment_value in zip(decay.tolist(), increment.tolist(), strict=True):
        value = decay_value * value + increment_value
        recurrence.append(value)
    result[1:] = recurrence
    output = result if continuation is None else result[1:]
    _require_finite_output(output, "filtered derivative")
    state = FilterState(float(result[-1]), float(signal[-1]), float(times[-1]), time_constant)
    return (output, state) if return_state else output


def spencer_smoothing(signal_values: ArrayLike) -> FloatArray:
    """Smooth a signal with Spencer's 15-point rule and Savitzky--Golay edge filters.

    The function preserves the first and last three samples. The edge filters use quadratic
    polynomial fits.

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

    Raises
    ------
    ValueError
        If the signal is not a finite one-dimensional vector with at least nine samples, or if
        a smoothed value is not finite.

    Notes
    -----
    Symmetric weighted neighborhoods cancel odd-power terms about each center. Their
    polynomial moments preserve smooth cubic trends while suppressing short-scale variation.
    The five-point edge rule is a local quadratic least-squares fit evaluated at its center,
    commonly called a Savitzky--Golay filter. Endpoint values outside that rule remain unchanged.

    Each rule is one dot product of a predivided weight vector with the individual samples:
    ``[-3, 12, 17, 12, -3] / 35`` at the edges and ``[-3, -6, -5, 3, 21, 46, 67, 74, 67, 46,
    21, 3, -5, -6, -3] / 320`` in the interior. This is the textbook form of the filter. The
    weights of each rule sum to one, so every partial sum stays near the size of the samples.
    Integer weights applied before the final division could overflow for large finite samples.
    """

    signal = as_vector(signal_values, name="signal_values")
    if signal.size < 9:
        raise ValueError("signal_values must contain at least nine samples")
    edge_weights = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0
    spencer_weights = (
        np.array(
            [-3.0, -6.0, -5.0, 3.0, 21.0, 46.0, 67.0, 74.0, 67.0, 46.0, 21.0, 3.0, -5.0, -6.0, -3.0]
        )
        / 320.0
    )
    result = np.empty_like(signal)
    unchanged = np.r_[0:3, signal.size - 3 : signal.size]
    result[unchanged] = signal[unchanged]
    # Window k of a sliding view holds the samples k, ..., k + width - 1 around k + width // 2.
    edge = np.r_[3:7, signal.size - 7 : signal.size - 3]
    edge = np.unique(edge[(edge >= 3) & (edge < signal.size - 3)])
    result[edge] = sliding_window_view(signal, edge_weights.size)[edge - 2] @ edge_weights
    interior = np.arange(7, signal.size - 7)
    if interior.size:
        windows = sliding_window_view(signal, spencer_weights.size)
        result[interior] = windows[interior - 7] @ spencer_weights
    _require_finite_output(result, "smoothed signal")
    return result


def _signal_and_times(
    signal_values: ArrayLike, time_values: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Require equal-length finite signal and time vectors with strictly increasing times.

    Parameters
    ----------
    signal_values, time_values : array_like
        Candidate signal and time vectors.

    Returns
    -------
    signal, times : numpy.ndarray
        Validated ``float64`` vectors with at least two entries each.

    Raises
    ------
    ValueError
        If a vector is not finite and one-dimensional, the lengths differ, fewer than two
        samples exist, or the times do not increase strictly.
    """
    signal = as_vector(signal_values, name="signal_values")
    times = as_vector(time_values, name="time_values", size=signal.size)
    if signal.size < 2 or np.any(np.diff(times) <= 0.0):
        raise ValueError("at least two strictly increasing time samples are required")
    return signal, times


def _finite_scalar(value: object, name: str) -> float:
    """Return a finite real scalar as a built-in float.

    Parameters
    ----------
    value : object
        Candidate scalar.
    name : str
        Argument or field name used in errors.

    Returns
    -------
    float
        The finite value.

    Raises
    ------
    ValueError
        If ``value`` is Boolean, complex, not zero-dimensional, NaN, or infinite.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real scalar")
    array = as_float_array(value, name=name)
    if array.ndim != 0 or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(array)


def _continued_signal(
    signal: FloatArray, times: FloatArray, continuation: FilterState | None
) -> tuple[FloatArray, FloatArray]:
    """Prepend the saved sample of a continuation to a new signal chunk.

    Parameters
    ----------
    signal, times : numpy.ndarray
        Validated samples and strictly increasing times of the new chunk.
    continuation : FilterState or None
        Saved state of the previous chunk, or None for a fresh signal.

    Returns
    -------
    signal, times : numpy.ndarray
        The chunk unchanged without a continuation; otherwise the chunk preceded by the saved
        signal value and time.

    Raises
    ------
    TypeError
        If ``continuation`` is neither a FilterState nor None.
    ValueError
        If the first new time does not advance past the saved time.
    """
    if continuation is None:
        return signal, times
    if not isinstance(continuation, FilterState):
        raise TypeError("continuation must be a FilterState or None")
    if times[0] <= continuation.time:
        raise ValueError("continuation times must advance past the saved time")
    return (
        np.concatenate(([continuation.signal_value], signal)),
        np.concatenate(([continuation.time], times)),
    )


def _select_time_constant(
    requested: float,
    times: FloatArray,
    policy: str,
    continuation: FilterState | None,
) -> float:
    """Select the effective filter time constant.

    Parameters
    ----------
    requested : float
        Validated positive finite requested time constant.
    times : numpy.ndarray
        Strictly increasing times, including a prepended continuation time.
    policy : {"clamp", "error"}
        Rule for a requested constant below the largest sample interval.
    continuation : FilterState or None
        Saved state whose time constant a continuation keeps.

    Returns
    -------
    float
        For a fresh signal, ``max(requested, largest interval)`` under ``"clamp"``, or
        ``requested`` when the ``"error"`` policy accepts it. For a continuation, the saved
        time constant.

    Raises
    ------
    ValueError
        If ``policy`` is unknown, the ``"error"`` policy rejects the requested constant, or a
        continued interval exceeds the saved constant.

    Notes
    -----
    A continuation keeps the saved constant, because the earlier chunks already used it, and
    the recurrence cannot revise that history. A larger interval therefore raises instead of
    changing the constant.
    """
    policy = parse_choice(policy, ("clamp", "error"), name="time_constant_policy")
    interval = float(np.max(np.diff(times)))
    if continuation is not None:
        if interval > continuation.time_constant:
            raise ValueError(
                "continuation intervals must not exceed the saved time constant "
                f"{continuation.time_constant:.6g}"
            )
        return continuation.time_constant
    if policy == "error" and requested < interval:
        raise ValueError(
            "filter_time_constant must be at least the largest sample interval "
            f"{interval:.6g} under time_constant_policy='error'"
        )
    return max(float(requested), interval)


def _require_finite_output(values: FloatArray, quantity: str) -> None:
    """Raise ValueError that names the first output sample that is not finite.

    Parameters
    ----------
    values : numpy.ndarray
        Filter output with one value per returned sample.
    quantity : str
        Output description used in the message.

    Returns
    -------
    None
        Return when all output entries are finite. Empty arrays also pass. No value is changed.

    Raises
    ------
    ValueError
        If an entry is NaN or infinite.

    Notes
    -----
    Finite inputs can still give such an entry, because a sum or a quotient of the plain
    formula can leave the float64 range. The functions report it instead of returning it.
    """
    nonfinite = np.flatnonzero(~np.isfinite(values))
    if nonfinite.size:
        raise ValueError(
            f"{quantity} at sample {int(nonfinite[0])} is not finite; it leaves the float64 "
            "range, outside the supported domain"
        )
