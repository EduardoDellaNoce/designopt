# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Spencer smoothing, first-order low-pass filtering, and filtered derivatives.

Polynomial preservation and hand-derived step responses give the expected values.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.signal import (
    FilterState,
    derivative_with_low_pass_filter,
    low_pass_filter_first_order,
    spencer_smoothing,
)


def test_spencer_smoothing_preserves_cubic_signal() -> None:
    """Check Spencer smoothing preserves cubic signal.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Spencer's weights and the quadratic edge rule reproduce cubics.

    Regression: Spencer weights must not distort a cubic signal, including its edges.
    """
    sample_points = np.arange(-10.0, 11.0)
    signal = sample_points**3 - 2.0 * sample_points**2 + 3.0 * sample_points + 1.0
    assert_allclose(spencer_smoothing(signal), signal, atol=1e-12)


def test_spencer_smoothing_preserves_input_shape_and_edges() -> None:
    """Check Spencer smoothing preserves input shape and edges.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A linear signal is reproduced by the polynomial rules; the first and last three samples remain
    unchanged.

    Regression: Smoothing must keep vector shape and the three protected samples at each end.
    """
    signal = np.arange(1.0, 22.0)
    smoothed = spencer_smoothing(signal)
    assert smoothed.shape == signal.shape
    assert_allclose(smoothed[:3], signal[:3])
    assert_allclose(smoothed[-3:], signal[-3:])


def test_spencer_short_signal_preserves_protected_endpoints() -> None:
    """Check Spencer short signal preserves protected endpoints.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The minimum length nine keeps three protected samples at each end.

    The middle samples use the five-point quadratic weights (-3, 12, 17, 12, -3) / 35.
    These weights give 12/35, (-3 * 1 - 3 * 2) / 35 = -9/35, and 12 * 2 / 35 = 24/35.

    Regression: The minimum-length smoother must not overwrite protected endpoints.
    """
    result = spencer_smoothing([0, 0, 1, 0, 0, 0, 2, 0, 0])
    assert_allclose(result[:3], [0, 0, 1], rtol=1e-12, atol=1e-12)
    assert_allclose(result[-3:], [2, 0, 0], rtol=1e-12, atol=1e-12)
    assert_allclose(result[3:6], [12 / 35, -9 / 35, 24 / 35], atol=1e-14)


@pytest.mark.parametrize(
    ("signal", "token"),
    [(np.arange(1.0, 9.0), "signal_values"), (np.ones((3, 3)), "one-dimensional")],
    ids=["eight-samples", "matrix"],
)
def test_spencer_smoothing_rejects_short_or_matrix_signals(signal: np.ndarray, token: str) -> None:
    """Check Spencer smoothing rejects short or matrix signals.

    Parameters
    ----------
    signal : numpy.ndarray
        Parameterized signal data for the valid or invalid case described in Notes.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The cases contain eight samples or a 3-by-3 matrix. Spencer smoothing requires a vector with at
    least nine samples.

    Regression: Signals below nine samples and matrix signals must fail at the public boundary.
    """
    with pytest.raises(ValueError, match=token):
        spencer_smoothing(signal)


@pytest.mark.parametrize("signal", [[0.0, 5.0, 5.0], np.array([0, 5, 5])], ids=["float", "integer"])
def test_low_pass_filter_first_order_has_known_step_response(
    signal: list[float] | np.ndarray,
) -> None:
    """Check low pass filter first order has known step response.

    Parameters
    ----------
    signal : list[float] | numpy.ndarray
        Parameterized signal data for the valid or invalid case described in Notes.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The implicit trapezoidal update with time constant 0.2 and step 0.1 gives 0, 1, and 2.6.

    Regression: Integer and floating signals must use the same trapezoidal step response.
    """
    filtered = low_pass_filter_first_order(signal, [0.0, 0.1, 0.2], 0.2)
    assert_allclose(filtered, [0.0, 1.0, 2.6], atol=1e-12)


def test_integer_constant_filter_preserves_the_signal() -> None:
    """Check integer constant filter preserves the signal.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A constant signal of 200 is a fixed point of the recurrence. Its weights sum to one.

    Regression: Integer storage must not truncate a constant filtered signal.
    """
    assert_allclose(
        low_pass_filter_first_order(np.array([200, 200, 200]), [0, 1, 2], 2),
        [200, 200, 200],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("signal", "times", "time_constant", "token"),
    [
        ([1.0, 2.0], [0.0, 1.0, 2.0], 0.1, "time_values"),
        ([1.0, 2.0], [1.0, 0.0], 0.1, "increasing"),
        ([1.0, 2.0], [0.0, 1.0], 0.0, "filter_time_constant"),
    ],
)
def test_low_pass_filter_first_order_rejects_invalid_inputs(
    signal: list[float], times: list[float], time_constant: float, token: str
) -> None:
    """Check low pass filter first order rejects invalid inputs.

    Parameters
    ----------
    signal : list[float]
        Parameterized signal data for the valid or invalid case described in Notes.
    times : list[float]
        Parameterized sample times, including the invalid length or ordering case.
    time_constant : float
        Parameterized filter time constant; zero is the invalid case.
    token : str
        Expected regular-expression fragment in the parameter's error message.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The parameterized cases violate one contract each: equal lengths, strictly increasing time, or a
    positive time constant.

    Regression: Mismatched times, decreasing times, and nonpositive time constants must be rejected.
    """
    with pytest.raises(ValueError, match=token):
        low_pass_filter_first_order(signal, times, time_constant)


def test_initial_value_options_start_the_filter_recurrences() -> None:
    """Check initial value options start the filter recurrences.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    With tau = 2 and h = 1, the time ratio is r = (1 / 2) / 2 = 1/4.

    The low-pass weight is w = r / (1 + r) = 1/5, so y(1) = 0.6 * 1 + 0.2 * (3 + 0) = 1.2. The
    derivative filter gives d(1) = 0.6 * 5 + ((1 - 0) / 2) / 1.25 = 3.4.

    Regression: Explicit initial filter values must enter the first recurrence.
    """
    assert_allclose(
        low_pass_filter_first_order([0.0, 3.0], [0.0, 1.0], 2.0, initial_value=1.0),
        [1.0, 1.2],
        rtol=1e-12,
    )
    assert_allclose(
        derivative_with_low_pass_filter([0.0, 1.0], [0.0, 1.0], 2.0, initial_derivative=5.0),
        [5.0, 3.4],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "filter_function", [low_pass_filter_first_order, derivative_with_low_pass_filter]
)
def test_continuation_state_reproduces_one_call_over_the_whole_signal(
    filter_function: Callable[..., np.ndarray | tuple[np.ndarray, FilterState]],
) -> None:
    """Check continuation state reproduces one call over the whole signal.

    Parameters
    ----------
    filter_function : Callable[..., numpy.ndarray | tuple[numpy.ndarray, FilterState]]
        First-order low-pass or derivative-filter callable under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Both calls use the effective time constant 1, above the largest interval 0.7.

    The second chunk continues from the saved sample at time 1.7 and ignores its requested constant
    0.01.

    Regression: Chunked filtering must not reset the saved dynamics or lose the boundary sample.
    """
    times = np.array([0.0, 0.5, 1.0, 1.7, 2.0, 2.6])
    signal = np.array([0.0, 1.0, 3.0, 2.0, 5.0, 4.0])
    whole = filter_function(signal, times, 1.0)
    head, state = filter_function(signal[:4], times[:4], 1.0, return_state=True)
    tail = filter_function(signal[4:], times[4:], 0.01, continuation=state)
    assert isinstance(state, FilterState)
    assert (state.time, state.time_constant) == (1.7, 1.0)
    assert_allclose(np.concatenate((head, tail)), whole, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "filter_function", [low_pass_filter_first_order, derivative_with_low_pass_filter]
)
def test_time_constant_policies_reject_intervals_above_the_constant(
    filter_function: Callable[..., np.ndarray | tuple[np.ndarray, FilterState]],
) -> None:
    """Check time constant policies reject intervals above the constant.

    Parameters
    ----------
    filter_function : Callable[..., numpy.ndarray | tuple[numpy.ndarray, FilterState]]
        First-order low-pass or derivative-filter callable under test.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The interval 1 exceeds the requested constant 0.5 and the saved constant 0.5.

    Regression: Oversized intervals must fail under error and continuation policies.
    """
    with pytest.raises(ValueError, match="time_constant_policy='error'"):
        filter_function([0.0, 1.0, 2.0], [0.0, 1.0, 1.5], 0.5, time_constant_policy="error")
    _, state = filter_function([0.0, 1.0], [0.0, 0.5], 0.5, return_state=True)
    with pytest.raises(ValueError, match="saved time constant"):
        filter_function([2.0, 3.0], [1.5, 2.0], continuation=state)


def test_derivative_filter_caps_initial_stencil_for_short_signal() -> None:
    """Check derivative filter caps initial stencil for short signal.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The capped two-point stencil differentiates the unit-slope signal exactly.

    Regression: Short derivative signals must cap the initial stencil and reject a single sample.
    """
    derivative = derivative_with_low_pass_filter([0.0, 1.0], [0.0, 1.0], 1.0)
    assert derivative.shape == (2,)
    assert_allclose(derivative, [1.0, 1.0], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="samples"):
        derivative_with_low_pass_filter([1.0], [0.0], 1.0)
