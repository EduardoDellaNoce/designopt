"""Check Spencer smoothing, first-order low-pass filtering, and filtered derivatives.

Polynomial preservation and hand-derived step responses give the expected values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.signal import (
    derivative_with_low_pass_filter,
    low_pass_filter_first_order,
    spencer_smoothing,
)


def test_spencer_smoothing_preserves_cubic_signal() -> None:
    """Spencer's weights and the quadratic edge rule reproduce cubics."""
    sample_points = np.arange(-10.0, 11.0)
    signal = sample_points**3 - 2.0 * sample_points**2 + 3.0 * sample_points + 1.0
    assert_allclose(spencer_smoothing(signal), signal, atol=1e-12)


def test_spencer_smoothing_preserves_input_shape_and_edges() -> None:
    signal = np.arange(1.0, 22.0)
    smoothed = spencer_smoothing(signal)
    assert smoothed.shape == signal.shape
    assert_allclose(smoothed[:3], signal[:3])
    assert_allclose(smoothed[-3:], signal[-3:])


def test_spencer_short_signal_preserves_protected_endpoints() -> None:
    """The minimum length nine keeps three protected samples at each end.

    The middle samples use the five-point quadratic weights (-3, 12, 17, 12, -3) / 35, which give
    12/35, (-3 * 1 - 3 * 2) / 35 = -9/35, and 12 * 2 / 35 = 24/35.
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
    with pytest.raises(ValueError, match=token):
        spencer_smoothing(signal)


@pytest.mark.parametrize("signal", [[0.0, 5.0, 5.0], np.array([0, 5, 5])], ids=["float", "integer"])
def test_low_pass_filter_first_order_has_known_step_response(signal: object) -> None:
    """The implicit trapezoidal update with time constant 0.2 and step 0.1 gives 0, 1, and 2.6."""
    filtered = low_pass_filter_first_order(signal, [0.0, 0.1, 0.2], 0.2)
    assert_allclose(filtered, [0.0, 1.0, 2.6], atol=1e-12)


def test_integer_constant_filter_preserves_the_signal() -> None:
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
    with pytest.raises(ValueError, match=token):
        low_pass_filter_first_order(signal, times, time_constant)


def test_derivative_filter_caps_initial_stencil_for_short_signal() -> None:
    """The capped two-point stencil differentiates the unit-slope signal exactly."""
    derivative = derivative_with_low_pass_filter([0.0, 1.0], [0.0, 1.0], 1.0)
    assert derivative.shape == (2,)
    assert_allclose(derivative, [1.0, 1.0], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="samples"):
        derivative_with_low_pass_filter([1.0], [0.0], 1.0)
