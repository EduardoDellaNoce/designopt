# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Smooth sampled signals and calculate filtered derivatives.

First-order filters
-------------------
The first-order low-pass filter solves ``tau * y' + y = x`` for the filtered value ``y`` of
the signal ``x``. The time constant ``tau`` sets the time scale below which variation is
damped. The derivative filter solves ``tau * d' + d = x'``, which gives a smoothed derivative
``d`` without differencing the noise of single samples.

Both filters use the implicit trapezoidal rule, which accepts unequal time steps. For a step
``h``, let ``r = (h / tau) / 2``. The recurrences are::

    y_i = ((1 - r) * y_(i-1) + r * (x_i + x_(i-1))) / (1 + r)
    d_i = (1 - r) / (1 + r) * d_(i-1) + ((x_i - x_(i-1)) / tau) / (1 + r)

The derivative filter treats ``x`` as piecewise linear between samples, so an affine signal
keeps its exact slope on an irregular grid, up to rounding. Its initial derivative comes from
the polynomial through the first samples, on their actual times. These points form a
finite-difference stencil: points whose weighted values approximate a derivative.

The trapezoidal rule is A-stable: the recurrence stays bounded for every positive ``tau``. The
part of the output set by the initial value, the homogeneous transient, is multiplied by
``(1 - r) / (1 + r)`` at each step. For ``tau < h / 2`` this weight is negative, and the
transient changes sign from one sample to the next. A constant input then gives an output that
alternates around it. The time-constant clamp ``tau >= max(h)`` keeps ``r <= 1/2``, so the
weight stays at or above ``1/3``. The clamp prevents this alternation, not instability. It is
conservative, because ``tau >= h / 2`` already keeps the weight nonnegative.

A :class:`FilterState` holds the last output, input, and time, which is all that a
first-order recurrence needs. A continuation prepends this saved sample to the next chunk (a
consecutive portion of the signal) and keeps the saved time constant, because the clamp cannot
revise the history already processed. When every chunk uses the same effective time constant,
chunked filtering gives the values of one call over the whole signal.

Spencer smoothing
-----------------
Spencer's 15-point rule is a symmetric moving average. Symmetric weights cancel the odd-power
terms about each center, and the weights preserve cubic trends while they damp short-scale
variation. Near the ends, where the full neighborhood is missing, a five-point local quadratic
least-squares fit evaluated at its center (a Savitzky--Golay filter) replaces it. The first and
last samples, outside that rule, stay unchanged.

Numeric domain
--------------
The functions support ordinary engineering magnitudes in double precision and use the plain
formulas. Each time ratio divides by ``tau`` first, so no product such as ``2 * tau`` is formed;
that product could overflow and turn a finite ratio into zero. Spencer smoothing applies
predivided weights that sum to one, so every partial sum stays near the size of the samples.
An output that leaves the float64 range raises ValueError that names its sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, as_float_array, as_vector
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer

type TimeConstantPolicy = Literal["clamp", "error"]


@dataclass(frozen=True, slots=True)
class FilterState:
    """Last sample of a first-order filter, used to continue the recurrence on a later chunk.

    :func:`low_pass_filter_first_order` and :func:`derivative_with_low_pass_filter` return it with
    ``return_state=True`` and accept it as ``continuation``. The state does not record which filter
    produced it, so pass it back to the same function.

    Parameters
    ----------
    value : float
        Last filter output: the filtered value or the filtered derivative.
    signal_value : float
        Last input signal sample.
    time : float
        Time of the last sample.
    time_constant : float
        Effective time constant of the processed chunks, positive. A continuation keeps it.

    Raises
    ------
    ValueError
        A field is not a finite real scalar, or ``time_constant`` is not positive.
    """

    value: float
    signal_value: float
    time: float
    time_constant: float

    def __post_init__(self) -> None:
        """Store the fields as finite floats; the class docstring states their domains."""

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
    """Return the filtered signal only; the implementation documents the parameters."""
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
    """Return the filtered signal and its state; the implementation documents the parameters."""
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

    The module docstring explains the recurrence, the time-constant clamp, and continuation.

    Parameters
    ----------
    signal_values, time_values : array_like
        Equal-length finite vectors with at least two samples. Times increase strictly but need
        not be equally spaced. With ``continuation``, supply only the new samples, after the saved
        time.
    filter_time_constant : float, default=0.01
        Time constant, positive and finite, in the units of ``time_values``. Under ``"clamp"``, a
        value below the largest sample interval acts as that interval: on a grid with spacing 0.1,
        the values 0.01 and 0.1 give the same output. A continuation keeps its saved constant; this
        value is still validated.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Response to a time constant below the largest sample interval. ``"clamp"`` raises it to
        that interval. ``"error"`` raises ValueError instead of changing the filter dynamics
        silently. A continuation rejects every interval larger than its saved constant.
    initial_value : float, optional
        Finite initial filtered value. None starts from the first signal value. A continuation
        overrides it; it is still validated.
    continuation : FilterState, optional
        State returned by an earlier call of this function. It sets the initial value and the time
        constant. None starts a new recurrence.
    return_state : bool, default=False
        Also return the :class:`FilterState` of the last sample.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray and FilterState
        One filtered value per supplied sample, or ``(filtered, state)`` with
        ``return_state=True``. Without a continuation, the first value is the initial value.

    Raises
    ------
    TypeError
        ``continuation`` is not a FilterState or None, or ``return_state`` is not a bool.
    ValueError
        ``filter_time_constant`` is not positive and finite, the signal or times are invalid,
        ``time_constant_policy`` is unknown, ``initial_value`` is not a finite real scalar, or the
        ``"error"`` policy rejects the time constant. Also raised when continued times do not
        advance past the saved time or contain an interval larger than the saved constant, and when
        a filtered value is not finite.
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
    """Return the filtered derivative only; the implementation documents the parameters."""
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
    """Return the filtered derivative and its state; the implementation documents the parameters."""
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

    The module docstring explains the recurrence, the initial derivative, the time-constant clamp,
    and continuation.

    Parameters
    ----------
    function_values, time_values : array_like
        Equal-length finite vectors with at least two samples. Times increase strictly. With
        ``continuation``, supply only the new samples, after the saved time.
    filter_time_constant : float, default=0.01
        Time constant, positive and finite, in the units of ``time_values``. Under ``"clamp"``, it
        is raised to at least the largest time step. A continuation keeps its saved constant; this
        value is still validated.
    startup_polynomial_degree : int, default=3
        Degree of the polynomial through the first samples that gives the initial derivative, at
        least 1. The sample count limits it to ``n_samples - 1``.
    time_constant_policy : {"clamp", "error"}, default="clamp"
        Response to a time constant below the largest sample interval. ``"clamp"`` raises it to
        that interval. ``"error"`` raises ValueError. A continuation rejects every interval larger
        than its saved constant.
    initial_derivative : float, optional
        Finite initial derivative. None uses the startup polynomial. A continuation overrides it;
        it is still validated.
    continuation : FilterState, optional
        State returned by an earlier call of this function. It sets the initial derivative and the
        time constant. None starts a new recurrence.
    return_state : bool, default=False
        Also return the :class:`FilterState` of the last sample.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray and FilterState
        One filtered derivative per supplied time, or ``(derivative, state)`` with
        ``return_state=True``.

    Raises
    ------
    TypeError
        ``continuation`` is not a FilterState or None, ``return_state`` is not a bool, or
        ``startup_polynomial_degree`` is not an integer (a bool is rejected).
    ValueError
        ``startup_polynomial_degree`` is below one, ``filter_time_constant`` is not
        positive and finite, the signal or times are invalid, ``time_constant_policy`` is unknown,
        ``initial_derivative`` is not a finite real scalar, or the ``"error"`` policy rejects the
        time constant. Also raised when continued times do not advance past the saved time or
        contain an interval larger than the saved constant, and when a derivative is not finite.

    Notes
    -----
    The startup weights sum to zero, so the code subtracts the first sample value from the
    startup samples before it applies them. The result is the same in exact arithmetic, but a
    large constant offset does not cancel with a large rounding error.
    """

    signal, times = _signal_and_times(function_values, time_values)
    startup_polynomial_degree = validate_integer(
        startup_polynomial_degree, "startup_polynomial_degree", minimum=1
    )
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

    The module docstring explains both rules.

    Parameters
    ----------
    signal_values : array_like
        Finite one-dimensional signal with at least nine samples.

    Returns
    -------
    numpy.ndarray
        Smoothed signal of the same length. The first and last three values are unchanged. The
        next four values at each end, where they exist, use the five-point quadratic rule with
        weights ``[-3, 12, 17, 12, -3] / 35``. Points with a full 15-point neighborhood use
        Spencer's weights ``[-3, -6, -5, 3, 21, 46, 67, 74, 67, 46, 21, 3, -5, -6, -3] / 320``.

    Raises
    ------
    ValueError
        The signal is not a finite one-dimensional vector with at least nine samples, or a
        smoothed value is not finite.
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
    """Return the signal and times as float64 vectors after the common checks.

    Raises
    ------
    ValueError
        A vector is not finite and one-dimensional, the lengths differ, there are fewer than two
        samples, or the times do not increase strictly.
    """
    signal = as_vector(signal_values, name="signal_values")
    times = as_vector(time_values, name="time_values", size=signal.size)
    if signal.size < 2 or np.any(np.diff(times) <= 0.0):
        raise ValueError("at least two strictly increasing time samples are required")
    return signal, times


def _finite_scalar(value: object, name: str) -> float:
    """Return a finite real scalar as a built-in float.

    Raises
    ------
    ValueError
        ``value`` is a bool, complex, not zero-dimensional, NaN, or infinite. ``name`` appears in
        the message.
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
    """Prepend the saved sample of ``continuation`` to a new chunk; None changes nothing.

    Raises
    ------
    TypeError
        ``continuation`` is neither a FilterState nor None.
    ValueError
        The first new time does not advance past the saved time.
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
    """Return the effective time constant of a filter run.

    Parameters
    ----------
    requested : float
        Validated positive, finite time constant.
    times : numpy.ndarray
        Strictly increasing times, including a prepended continuation time.
    policy : {"clamp", "error"}
        Response to a time constant below the largest sample interval.
    continuation : FilterState or None
        Saved state of an earlier chunk.

    Returns
    -------
    float
        The saved time constant for a continuation. Otherwise ``max(requested, largest
        interval)``; under ``"error"`` this is ``requested``.

    Raises
    ------
    ValueError
        ``policy`` is unknown, the ``"error"`` policy rejects ``requested``, or a continued
        interval exceeds the saved time constant.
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
    """Raise ValueError that names the first output sample that is NaN or infinite.

    Finite inputs can still give such a value, because a sum or a quotient of the plain formula
    can leave the float64 range.
    """
    nonfinite = np.flatnonzero(~np.isfinite(values))
    if nonfinite.size:
        raise ValueError(
            f"{quantity} at sample {int(nonfinite[0])} is not finite; it leaves the float64 "
            "range, outside the supported domain"
        )
