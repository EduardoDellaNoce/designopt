"""Check fixed-step Runge--Kutta integration of ordinary differential equations (ODEs).

Analytic solutions of constant, exponential, and oscillator equations give the expected states.
Each interval holds its left-endpoint external input through all stages.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core.integrate import RungeKuttaMethod, integrate_runge_kutta


@pytest.mark.parametrize("method", list(RungeKuttaMethod))
def test_each_method_recovers_a_constant_derivative_solution(method: RungeKuttaMethod) -> None:
    """A unit derivative advances each state by the elapsed time."""
    result = integrate_runge_kutta(
        lambda state, _time: np.ones_like(state), [0.0, 0.2, 1.0], [1.0, -1.0], method=method
    )
    assert_allclose(result.states, [[1.0, -1.0], [1.2, -0.8], [2.0, 0.0]], atol=1e-14)


def test_rk4_exponential_and_auxiliary_output() -> None:
    """The ODE x' = x with x(0) = 1 has the solution exp(t).

    Fixed 0.01 intervals keep fourth-order error below the tolerance. The auxiliary output x + t
    uses the state at each stored time.
    """

    def ode(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        return state, np.array([state[0] + time])

    times = np.linspace(0.0, 1.0, 101)
    result = integrate_runge_kutta(ode, times, [1.0], method=RungeKuttaMethod.FOURTH_ORDER)
    assert_allclose(result.states[:, 0], np.exp(times), rtol=1e-9)
    assert result.outputs is not None
    assert_allclose(result.outputs[:, 0], result.states[:, 0] + times)


def test_vector_rk4_matches_analytic_oscillator() -> None:
    """The oscillator x'' = -x from (1, 0) has the state (cos t, -sin t)."""
    result = integrate_runge_kutta(
        lambda state, _: [state[1], -state[0]], [0, 0.1], [1, 0], method="4thOrder"
    )
    assert_allclose(result.states[-1], [np.cos(0.1), -np.sin(0.1)], atol=9e-8)


def test_external_input_is_held_during_stages() -> None:
    """For x' = u and x(0) = 0, inputs 1 and 2 on [0, 1] and [1, 2] give states 0, 1, and 3.

    The final input 100 has no later interval, so it does not change the final state.
    """

    def ode(state: np.ndarray, input_value: np.ndarray, time: float) -> np.ndarray:
        del state, time
        return input_value

    result = integrate_runge_kutta(
        ode,
        [0.0, 1.0, 2.0],
        [0.0],
        [[1.0], [2.0], [100.0]],
        method=RungeKuttaMethod.FOURTH_ORDER,
    )
    assert_allclose(result.states[:, 0], [0.0, 1.0, 3.0])


def test_independent_ode_results_compare_as_trajectory_values() -> None:
    def equation(state: np.ndarray, time: float) -> np.ndarray:
        return np.ones_like(state)

    first = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    same = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    different = integrate_runge_kutta(equation, [0, 0.5, 1], [3])
    assert_allclose(first.states[:, 0], [2, 2.5, 3], atol=1e-12)
    assert first == same
    assert first != different


def test_single_time_returns_initial_state_without_using_callback() -> None:
    def unavailable(_: np.ndarray, __: float) -> object:
        raise RuntimeError("derivative unavailable")

    result = integrate_runge_kutta(unavailable, [2], [3, 4])
    assert_allclose(result.states, [[3, 4]], atol=1e-14)
    assert result.outputs is None


def test_single_time_validates_explicit_auxiliary_request_only() -> None:
    """The auxiliary output time + 1 at time 2 is 3; the unused derivative may be NaN."""
    result = integrate_runge_kutta(
        lambda _, time: ([np.nan], [time + 1]), [2], [3], evaluate_auxiliary_outputs=True
    )
    assert_allclose(result.outputs, [[3]], atol=1e-14)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: [np.nan], [2], [3], evaluate_auxiliary_outputs=True)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: ([0], [1 + 2j]), [2], [3], evaluate_auxiliary_outputs=True)


def test_derivative_width_must_match_the_state() -> None:
    with pytest.raises(ValueError, match="derivative"):
        integrate_runge_kutta(lambda _state, _time: np.ones(2), [0.0, 1.0], [1.0])


def test_auxiliary_output_that_becomes_invalid_later_is_rejected() -> None:
    def inconsistent_output(state: np.ndarray, time: float) -> tuple[np.ndarray, object]:
        output: object = state if time == 0.0 else np.nan
        return np.ones_like(state), output

    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(inconsistent_output, [0.0, 1.0], [1.0])


def test_auxiliary_output_that_appears_later_is_rejected() -> None:
    def inconsistent(_: np.ndarray, time: float) -> object:
        return [1] if time == 0 else ([1], [time])

    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(inconsistent, [0, 0.5, 1], [0])


@pytest.mark.parametrize("boundary", ["derivative", "input"])
def test_complex_derivatives_and_inputs_are_rejected(boundary: str) -> None:
    with pytest.raises(ValueError, match=r"derivative|external_input"):
        if boundary == "derivative":
            integrate_runge_kutta(lambda *_: np.array([1 + 2j]), [0, 1], [0])
        else:
            integrate_runge_kutta(lambda *_: [1], [0, 1], [0], np.array([[1 + 2j], [0j]]))


def test_unsupported_method_name_raises_naming_it() -> None:
    with pytest.raises(ValueError, match="rk99"):
        RungeKuttaMethod.parse("rk99")
