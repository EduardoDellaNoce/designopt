# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Spencer smoothing, first-order low-pass filtering, and filtered derivatives."""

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
    """Spencer smoothing reproduces a cubic signal, including its edges."""
    sample_points = np.arange(-10.0, 11.0)
    signal = sample_points**3 - 2.0 * sample_points**2 + 3.0 * sample_points + 1.0
    # Spencer's weights and the quadratic edge rule reproduce cubics.
    assert_allclose(spencer_smoothing(signal), signal, atol=1e-12)


def test_spencer_smoothing_preserves_input_shape_and_edges() -> None:
    """Spencer smoothing keeps the vector shape and the three protected samples at each end."""
    signal = np.arange(1.0, 22.0)
    smoothed = spencer_smoothing(signal)
    assert smoothed.shape == signal.shape
    assert_allclose(smoothed[:3], signal[:3])
    assert_allclose(smoothed[-3:], signal[-3:])


def test_spencer_short_signal_preserves_protected_endpoints() -> None:
    """The minimum-length Spencer smoother keeps the protected endpoints."""
    # Nine samples keep three protected samples at each end. The middle samples use the
    # weights (-3, 12, 17, 12, -3) / 35: 12/35, (-3 * 1 - 3 * 2) / 35 = -9/35, and 2 * 12 / 35.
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
    """Spencer smoothing rejects signals shorter than nine samples and matrix signals."""
    with pytest.raises(ValueError, match=token):
        spencer_smoothing(signal)


@pytest.mark.parametrize("signal", [[0.0, 5.0, 5.0], np.array([0, 5, 5])], ids=["float", "integer"])
def test_low_pass_filter_first_order_has_known_step_response(
    signal: list[float] | np.ndarray,
) -> None:
    """Integer and float signals give the same trapezoidal low-pass step response."""
    # The trapezoidal update with time constant 0.2 and step 0.1 gives 0, 1, and 2.6.
    filtered = low_pass_filter_first_order(signal, [0.0, 0.1, 0.2], 0.2)
    assert_allclose(filtered, [0.0, 1.0, 2.6], atol=1e-12)


def test_integer_constant_filter_preserves_the_signal() -> None:
    """Integer storage does not truncate a constant filtered signal."""
    # A constant signal is a fixed point of the recurrence, whose weights sum to one.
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
    """The low-pass filter rejects mismatched or decreasing times and nonpositive constants."""
    with pytest.raises(ValueError, match=token):
        low_pass_filter_first_order(signal, times, time_constant)


def test_initial_value_options_start_the_filter_recurrences() -> None:
    """Explicit initial filter values enter the first recurrence step."""
    # With tau = 2 and h = 1, r = (1 / 2) / 2 = 1/4 and the weight is r / (1 + r) = 1/5.
    # So y(1) = 0.6 * 1 + 0.2 * (3 + 0) = 1.2.
    assert_allclose(
        low_pass_filter_first_order([0.0, 3.0], [0.0, 1.0], 2.0, initial_value=1.0),
        [1.0, 1.2],
        rtol=1e-12,
    )
    # The derivative filter gives d(1) = 0.6 * 5 + ((1 - 0) / 2) / 1.25 = 3.4.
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
    """Chunked filtering with a continuation state reproduces one call over the whole signal."""
    times = np.array([0.0, 0.5, 1.0, 1.7, 2.0, 2.6])
    signal = np.array([0.0, 1.0, 3.0, 2.0, 5.0, 4.0])
    # The time constant 1 is above the largest interval 0.7. The continuation ignores its
    # requested constant 0.01 and uses the saved constant and the saved sample at time 1.7.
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
    """Intervals above the time constant raise under the error and continuation policies."""
    # The interval 1 exceeds the requested constant 0.5 and the saved constant 0.5.
    with pytest.raises(ValueError, match="time_constant_policy='error'"):
        filter_function([0.0, 1.0, 2.0], [0.0, 1.0, 1.5], 0.5, time_constant_policy="error")
    _, state = filter_function([0.0, 1.0], [0.0, 0.5], 0.5, return_state=True)
    with pytest.raises(ValueError, match="saved time constant"):
        filter_function([2.0, 3.0], [1.5, 2.0], continuation=state)


def test_derivative_filter_caps_initial_stencil_for_short_signal() -> None:
    """Short derivative signals cap the initial stencil, and a single sample raises."""
    # The capped two-point stencil differentiates the unit-slope signal exactly.
    derivative = derivative_with_low_pass_filter([0.0, 1.0], [0.0, 1.0], 1.0)
    assert derivative.shape == (2,)
    assert_allclose(derivative, [1.0, 1.0], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="samples"):
        derivative_with_low_pass_filter([1.0], [0.0], 1.0)
