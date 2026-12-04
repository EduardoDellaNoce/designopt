# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check fixed-step Runge--Kutta integration of ordinary differential equations (ODEs)."""

from __future__ import annotations

from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.integrate import RungeKuttaMethod, integrate_runge_kutta


@pytest.mark.parametrize(
    ("method", "tolerance"),
    [
        (RungeKuttaMethod.FORWARD_EULER, 0.16),
        (RungeKuttaMethod.HEUN, 6e-4),
        (RungeKuttaMethod.MIDPOINT, 2e-3),
        (RungeKuttaMethod.THIRD_ORDER, 2e-5),
        (RungeKuttaMethod.FOURTH_ORDER, 5e-8),
        (RungeKuttaMethod.THREE_EIGHTHS, 2e-7),
        (RungeKuttaMethod.DORMAND_PRINCE_5_FIXED, 4e-11),
    ],
    ids=lambda value: value.name if isinstance(value, RungeKuttaMethod) else None,
)
def test_each_method_reaches_its_accuracy_on_a_time_dependent_equation(
    method: RungeKuttaMethod, tolerance: float
) -> None:
    """Each Runge-Kutta stage uses its own time, so each method reaches its order of accuracy."""
    # y' = t * y from y(0) = (1, -2) has the solution y(0) * exp(t**2 / 2). Each tolerance is
    # 1.5 to 2 times the true error; stages at the interval start give errors near 0.08.
    times = np.linspace(0.0, 1.0, 21)
    result = integrate_runge_kutta(
        lambda state, time: time * state, times, [1.0, -2.0], method=method
    )
    exact = np.exp(times**2 / 2.0)[:, None] * np.array([1.0, -2.0])
    assert_allclose(result.states, exact, rtol=0.0, atol=tolerance)


def test_rk4_exponential_and_auxiliary_output() -> None:
    """Fourth-order integration keeps the exponential trajectory and the auxiliary outputs."""

    def ode(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the derivative x' = x and the auxiliary output x + t."""
        return state, np.array([state[0] + time])

    # Intervals of 0.01 keep the fourth-order error below the tolerance.
    times = np.linspace(0.0, 1.0, 101)
    result = integrate_runge_kutta(ode, times, [1.0], method=RungeKuttaMethod.FOURTH_ORDER)
    assert_allclose(result.states[:, 0], np.exp(times), rtol=1e-9)
    assert result.outputs is not None
    assert_allclose(result.outputs[:, 0], result.states[:, 0] + times)


def test_first_stage_output_reuse_gives_the_same_outputs_with_fewer_calls() -> None:
    """First-stage output reuse gives the separate-pass outputs with one call less per interval."""
    calls = [0]

    def counted(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Count the call and return the derivative x' = x and the output x + t."""
        calls[0] += 1
        return state, np.array([state[0] + time])

    times = np.linspace(0.0, 1.0, 5)
    separate = integrate_runge_kutta(
        counted, times, [1.0], method="4thOrder", reuse_first_stage_outputs=False
    )
    # Four intervals of four stages plus five output calls give 21 calls; reuse gives 17.
    assert calls[0] == 21
    calls[0] = 0
    reused = integrate_runge_kutta(counted, times, [1.0], method="4thOrder")
    assert calls[0] == 17
    assert_array_equal(reused.states, separate.states)
    assert separate.outputs is not None
    assert reused.outputs is not None
    assert_array_equal(reused.outputs, separate.outputs)


def test_vector_rk4_matches_analytic_oscillator() -> None:
    """Vector fourth-order integration matches the analytic oscillator state (cos t, -sin t)."""
    result = integrate_runge_kutta(
        lambda state, _: [state[1], -state[0]], [0, 0.1], [1, 0], method="4thOrder"
    )
    assert_allclose(result.states[-1], [np.cos(0.1), -np.sin(0.1)], atol=9e-8)


def test_external_input_is_held_during_stages() -> None:
    """External inputs stay fixed at the left endpoint through every stage."""

    def ode(state: np.ndarray, input_value: np.ndarray, time: float) -> np.ndarray:
        """Return the external input as the state derivative."""
        del state, time
        return input_value

    result = integrate_runge_kutta(
        ode,
        [0.0, 1.0, 2.0],
        [0.0],
        [[1.0], [2.0], [100.0]],
        method=RungeKuttaMethod.FOURTH_ORDER,
    )
    # Inputs 1 and 2 on [0, 1] and [1, 2] give 0, 1, 3; the last input 100 has no interval.
    assert_allclose(result.states[:, 0], [0.0, 1.0, 3.0])


def test_independent_ode_results_compare_as_trajectory_values() -> None:
    """Trajectory records compare by stored values, not by array identity."""

    def equation(state: np.ndarray, time: float) -> np.ndarray:
        """Return a unit derivative for every state coordinate."""
        return np.ones_like(state)

    first = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    same = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    different = integrate_runge_kutta(equation, [0, 0.5, 1], [3])
    assert_allclose(first.states[:, 0], [2, 2.5, 3], atol=1e-12)
    assert first == same
    assert first != different


def test_single_time_returns_initial_state_without_using_callback() -> None:
    """A single time returns the initial state without a derivative call."""

    def unavailable(_: np.ndarray, __: float) -> Never:
        """Raise, because a single time needs no derivative call."""
        raise RuntimeError("derivative unavailable")

    result = integrate_runge_kutta(unavailable, [2], [3, 4])
    assert_allclose(result.states, [[3, 4]], atol=1e-14)
    assert result.outputs is None


def test_single_time_validates_explicit_auxiliary_request_only() -> None:
    """A single time validates only an explicitly requested auxiliary output."""
    result = integrate_runge_kutta(
        lambda _, time: ([np.nan], [time + 1]), [2], [3], evaluate_auxiliary_outputs=True
    )
    # The unused derivative may be NaN; the output time + 1 at time 2 is 3.
    assert_allclose(result.outputs, [[3]], atol=1e-14)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: [np.nan], [2], [3], evaluate_auxiliary_outputs=True)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: ([0], [1 + 2j]), [2], [3], evaluate_auxiliary_outputs=True)


def test_derivative_width_must_match_the_state() -> None:
    """A derivative with a width other than the state width raises."""
    with pytest.raises(ValueError, match="derivative"):
        integrate_runge_kutta(lambda _state, _time: np.ones(2), [0.0, 1.0], [1.0])


def test_large_derivative_over_short_interval_gives_the_finite_state_change() -> None:
    """Stage updates scale a huge derivative by the step before the sum, to avoid overflow."""
    result = integrate_runge_kutta(
        lambda _state, _time: [1e308], [0.0, 1e-308], [0.0], method=RungeKuttaMethod.THIRD_ORDER
    )
    # y' = 1e308 over [0, 1e-308] changes y by exactly 1. Unscaled, the third-order
    # stage term 2 * k_2 = 2e308 overflows.
    assert_allclose(result.states, [[0.0], [1.0]], rtol=1e-12)


def test_auxiliary_output_that_becomes_invalid_later_is_rejected() -> None:
    """An auxiliary output that becomes NaN after the first time raises."""

    def inconsistent_output(
        state: np.ndarray, time: float
    ) -> tuple[np.ndarray, np.ndarray | float]:
        """Return a finite auxiliary vector at time zero and NaN later."""
        output: np.ndarray | float = state if time == 0.0 else np.nan
        return np.ones_like(state), output

    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(inconsistent_output, [0.0, 1.0], [1.0])


def test_auxiliary_output_that_appears_later_is_rejected() -> None:
    """An auxiliary output that appears after a derivative-only first call raises."""

    def inconsistent(_: np.ndarray, time: float) -> list[int] | tuple[list[int], list[float]]:
        """Return the derivative only at time zero and a derivative and output pair later."""
        return [1] if time == 0 else ([1], [time])

    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(inconsistent, [0, 0.5, 1], [0])


@pytest.mark.parametrize("boundary", ["derivative", "input"])
def test_complex_derivatives_and_inputs_are_rejected(boundary: str) -> None:
    """Complex derivatives and complex external inputs raise."""
    with pytest.raises(ValueError, match=r"derivative|external_input"):
        if boundary == "derivative":
            integrate_runge_kutta(lambda *_: np.array([1 + 2j]), [0, 1], [0])
        else:
            integrate_runge_kutta(lambda *_: [1], [0, 1], [0], np.array([[1 + 2j], [0j]]))


def test_unsupported_method_name_raises_naming_it() -> None:
    """An unsupported method name raises an error that names it."""
    with pytest.raises(ValueError, match="rk99"):
        RungeKuttaMethod.parse("rk99")
