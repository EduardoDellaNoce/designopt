# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check fixed-step Runge--Kutta integration of ordinary differential equations (ODEs).

Analytic solutions of time-dependent, exponential, and oscillator equations give the expected
states.
Each interval holds its left-endpoint external input through all stages.
"""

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
    """Check each method reaches its accuracy on a time dependent equation.

    Parameters
    ----------
    method : RungeKuttaMethod
        Supported fixed-step Runge-Kutta tableau selected for the accuracy case.
    tolerance : float
        Positive absolute error bound for the selected tableau on twenty intervals.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The equation y' = t*y from y(0) = (1, -2) has the solution y(0) * exp(t**2 / 2).

    The derivative depends on time, so each stage must use its own stage time. On twenty equal
    intervals of [0, 1], each tolerance is 1.5 to 2 times the error of the correct tableau, so it
    reflects the order of the method. If every stage used the interval start time, each method with
    two or more stages would have an error of about 0.08, above its tolerance.

    Regression: Runge-Kutta stages must use their own times and retain each method's accuracy.
    """
    times = np.linspace(0.0, 1.0, 21)
    result = integrate_runge_kutta(
        lambda state, time: time * state, times, [1.0, -2.0], method=method
    )
    exact = np.exp(times**2 / 2.0)[:, None] * np.array([1.0, -2.0])
    assert_allclose(result.states, exact, rtol=0.0, atol=tolerance)


def test_rk4_exponential_and_auxiliary_output() -> None:
    """Check fourth-order Runge-Kutta exponential and auxiliary output.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The ODE x' = x with x(0) = 1 has the solution exp(t).

    Fixed 0.01 intervals keep fourth-order error below the tolerance. The auxiliary output x + t
    uses the state at each stored time.

    Regression: Fourth-order integration must keep trajectories and auxiliary outputs.
    """

    def ode(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the exponential-growth derivative and a time-dependent auxiliary value.

        Parameters
        ----------
        state : numpy.ndarray
            Finite one-element real state vector.
        time : float
            Finite evaluation time in [0, 1].

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Pair of the derivative state and the one-element output [state[0]+time].

        Notes
        -----
        The equation x'=x has solution exp(t); the auxiliary value must use the stored state and
        time.
        """
        return state, np.array([state[0] + time])

    times = np.linspace(0.0, 1.0, 101)
    result = integrate_runge_kutta(ode, times, [1.0], method=RungeKuttaMethod.FOURTH_ORDER)
    assert_allclose(result.states[:, 0], np.exp(times), rtol=1e-9)
    assert result.outputs is not None
    assert_allclose(result.outputs[:, 0], result.states[:, 0] + times)


def test_first_stage_output_reuse_gives_the_same_outputs_with_fewer_calls() -> None:
    """Check that the default first-stage reuse equals the separate output pass.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Five times and four stages give ``4 * 4 + 5 = 21`` calls with the separate pass and
    ``4 * 4 + 1 = 17`` calls with reuse. The first stage of each interval evaluates the
    deterministic function at the stored state and time, so the outputs are equal.

    Regression: The default first-stage reuse must return the stored-state outputs and save
    one call per interval, and ``reuse_first_stage_outputs=False`` must keep the separate pass.
    """
    calls = [0]

    def counted(state: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the exponential-growth derivative and the output ``state + time``.

        Parameters
        ----------
        state : numpy.ndarray
            Finite one-element real state vector.
        time : float
            Finite evaluation time in [0, 1].

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Derivative ``state`` and the one-element output ``[state[0] + time]``.
        """
        calls[0] += 1
        return state, np.array([state[0] + time])

    times = np.linspace(0.0, 1.0, 5)
    separate = integrate_runge_kutta(
        counted, times, [1.0], method="4thOrder", reuse_first_stage_outputs=False
    )
    assert calls[0] == 21
    calls[0] = 0
    reused = integrate_runge_kutta(counted, times, [1.0], method="4thOrder")
    assert calls[0] == 17
    assert_array_equal(reused.states, separate.states)
    assert separate.outputs is not None
    assert reused.outputs is not None
    assert_array_equal(reused.outputs, separate.outputs)


def test_vector_rk4_matches_analytic_oscillator() -> None:
    """Check vector fourth-order Runge-Kutta matches analytic oscillator.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The oscillator x'' = -x from (1, 0) has the state (cos t, -sin t).

    Regression: Vector integration must retain oscillator state order and fourth-order accuracy.
    """
    result = integrate_runge_kutta(
        lambda state, _: [state[1], -state[0]], [0, 0.1], [1, 0], method="4thOrder"
    )
    assert_allclose(result.states[-1], [np.cos(0.1), -np.sin(0.1)], atol=9e-8)


def test_external_input_is_held_during_stages() -> None:
    """Check external input is held during stages.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    For x' = u and x(0) = 0, inputs 1 and 2 on [0, 1] and [1, 2] give states 0, 1, and 3.

    The final input 100 has no later interval, so it does not change the final state.

    Regression: External inputs must remain fixed at the left endpoint throughout every stage.
    """

    def ode(state: np.ndarray, input_value: np.ndarray, time: float) -> np.ndarray:
        """Use the external input as the state derivative.

        Parameters
        ----------
        state : numpy.ndarray
            Finite state vector, deliberately unused.
        input_value : numpy.ndarray
            Finite one-element input held at the interval's left endpoint.
        time : float
            Finite stage time, deliberately unused.

        Returns
        -------
        numpy.ndarray
            The supplied input_value vector, returned unchanged.

        Notes
        -----
        Integrating piecewise-constant forcing adds input times interval width. State and stage time
        do not affect this equation.
        """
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
    """Check independent ordinary differential equation results compare as trajectory values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Integrating x'=1 from two gives [2, 2.5, 3]. Repeated solves compare equal; changing the initial
    state changes the record.

    Regression: Trajectory records must compare stored values rather than array identity.
    """

    def equation(state: np.ndarray, time: float) -> np.ndarray:
        """Return a unit derivative for every state coordinate.

        Parameters
        ----------
        state : numpy.ndarray
            Finite real state vector whose shape defines the derivative.
        time : float
            Finite stage time, deliberately unused.

        Returns
        -------
        numpy.ndarray
            Vector of ones with the same shape as state.

        Notes
        -----
        The exact trajectory adds elapsed time to the initial state.
        """
        return np.ones_like(state)

    first = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    same = integrate_runge_kutta(equation, [0, 0.5, 1], [2])
    different = integrate_runge_kutta(equation, [0, 0.5, 1], [3])
    assert_allclose(first.states[:, 0], [2, 2.5, 3], atol=1e-12)
    assert first == same
    assert first != different


def test_single_time_returns_initial_state_without_using_callback() -> None:
    """Check single time returns initial state without using callback.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    No interval exists, so the unavailable callback has no mathematical work to perform and no
    auxiliary outputs are inferred.

    Regression: A single time must return the initial state without a derivative call.
    """

    def unavailable(_: np.ndarray, __: float) -> Never:
        """Raise if the solver asks for a derivative without a time interval.

        Parameters
        ----------
        _ : numpy.ndarray
            Unexpected real state vector.
        __ : float
            Unexpected finite stage time.

        Returns
        -------
        Never
            No value; always raises RuntimeError.

        Notes
        -----
        A single requested time needs no integration step or derivative evaluation.
        """
        raise RuntimeError("derivative unavailable")

    result = integrate_runge_kutta(unavailable, [2], [3, 4])
    assert_allclose(result.states, [[3, 4]], atol=1e-14)
    assert result.outputs is None


def test_single_time_validates_explicit_auxiliary_request_only() -> None:
    """Check single time validates explicit auxiliary request only.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The auxiliary output time + 1 at time 2 is 3; the unused derivative may be NaN.

    Regression: Single-time auxiliary requests must validate only the requested output.
    """
    result = integrate_runge_kutta(
        lambda _, time: ([np.nan], [time + 1]), [2], [3], evaluate_auxiliary_outputs=True
    )
    assert_allclose(result.outputs, [[3]], atol=1e-14)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: [np.nan], [2], [3], evaluate_auxiliary_outputs=True)
    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(lambda *_: ([0], [1 + 2j]), [2], [3], evaluate_auxiliary_outputs=True)


def test_derivative_width_must_match_the_state() -> None:
    """Check derivative width must match the state.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A one-state system needs one derivative value; the controlled two-value callback violates that
    domain.

    Regression: Derivative callbacks must not return a width different from the state width.
    """
    with pytest.raises(ValueError, match="derivative"):
        integrate_runge_kutta(lambda _state, _time: np.ones(2), [0.0, 1.0], [1.0])


def test_large_derivative_over_short_interval_gives_the_finite_state_change() -> None:
    """Check large derivative over short interval gives the finite state change.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The equation y' = 1e308 over [0, 1e-308] changes y by exactly 1.

    The third stage of the third-order tableau combines -k_1 + 2 * k_2. Unscaled, the term 2 * k_2 =
    2e308 overflows; with each coefficient scaled by h first, every term is near 1.

    Regression: Stage updates must scale huge derivatives before overflowing sums.
    """
    result = integrate_runge_kutta(
        lambda _state, _time: [1e308], [0.0, 1e-308], [0.0], method=RungeKuttaMethod.THIRD_ORDER
    )
    assert_allclose(result.states, [[0.0], [1.0]], rtol=1e-12)


def test_auxiliary_output_that_becomes_invalid_later_is_rejected() -> None:
    """Check auxiliary output that becomes invalid later is rejected.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The controlled callback returns finite state data at time zero and NaN later; later invalid
    output must still raise.

    Regression: Auxiliary output validation must continue after the initial sample.
    """

    def inconsistent_output(
        state: np.ndarray, time: float
    ) -> tuple[np.ndarray, np.ndarray | float]:
        """Return a finite auxiliary vector initially and NaN at later times.

        Parameters
        ----------
        state : numpy.ndarray
            Finite real state vector.
        time : float
            Stage or stored time; zero selects the initial valid auxiliary value.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray | float]
            Unit derivative vector and either the state at time zero or scalar NaN later.

        Notes
        -----
        Changing finite output into NaN makes delayed auxiliary validation observable.
        """
        output: np.ndarray | float = state if time == 0.0 else np.nan
        return np.ones_like(state), output

    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(inconsistent_output, [0.0, 1.0], [1.0])


def test_auxiliary_output_that_appears_later_is_rejected() -> None:
    """Check auxiliary output that appears later is rejected.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The callback changes from derivative-only output to a derivative/output pair, making the stored
    trajectory schema inconsistent.

    Regression: An auxiliary output must not appear after the output schema was established.
    """

    def inconsistent(_: np.ndarray, time: float) -> list[int] | tuple[list[int], list[float]]:
        """Change from derivative-only output to a derivative and auxiliary pair.

        Parameters
        ----------
        _ : numpy.ndarray
            Finite state vector, deliberately unused.
        time : float
            Finite time; zero selects derivative-only output.

        Returns
        -------
        list[int] | tuple[list[int], list[float]]
            [1] at time zero; otherwise the pair ([1], [time]).

        Notes
        -----
        The changing result schema must fail after the solver established an absent auxiliary
        output.
        """
        return [1] if time == 0 else ([1], [time])

    with pytest.raises(ValueError, match="auxiliary"):
        integrate_runge_kutta(inconsistent, [0, 0.5, 1], [0])


@pytest.mark.parametrize("boundary", ["derivative", "input"])
def test_complex_derivatives_and_inputs_are_rejected(boundary: str) -> None:
    """Check complex derivatives and inputs are rejected.

    Parameters
    ----------
    boundary : str
        Invalid complex-value boundary: derivative output or external input.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The integration state and forcing use real numerical arrays; either complex boundary is invalid.

    Regression: Complex derivatives and external inputs must fail before real conversion.
    """
    with pytest.raises(ValueError, match=r"derivative|external_input"):
        if boundary == "derivative":
            integrate_runge_kutta(lambda *_: np.array([1 + 2j]), [0, 1], [0])
        else:
            integrate_runge_kutta(lambda *_: [1], [0, 1], [0], np.array([[1 + 2j], [0j]]))


def test_unsupported_method_name_raises_naming_it() -> None:
    """Check unsupported method name raises naming it.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``rk99`` does not name a supported fixed-step Runge-Kutta tableau.

    Regression: Unsupported solver names must fail with the requested name.
    """
    with pytest.raises(ValueError, match="rk99"):
        RungeKuttaMethod.parse("rk99")
