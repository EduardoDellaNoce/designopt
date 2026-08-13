"""Fixed-step explicit Runge--Kutta integration.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from designopt.core._arrays import FloatArray, as_vector

OdeFunction = Callable[..., object]


class RungeKuttaMethod(StrEnum):
    """Supported fixed-step explicit Runge--Kutta tableaus."""

    FORWARD_EULER = "ForwardEuler"
    HEUN = "HeunMethod"
    MIDPOINT = "MidpointRule"
    THIRD_ORDER = "3rdOrder"
    FOURTH_ORDER = "4thOrder"
    THREE_EIGHTHS = "3/8Rule"
    DORMAND_PRINCE_5_FIXED = "DormandPrince5Fixed"

    @classmethod
    def parse(cls, value: RungeKuttaMethod | str) -> RungeKuttaMethod:
        """Parse case-insensitive method names."""

        if isinstance(value, cls):
            return value
        for member in cls:
            if member.value.casefold() == value.casefold():
                return member
        raise ValueError(f"unknown Runge-Kutta method {value!r}")


@dataclass(frozen=True, slots=True)
class OdeResult:
    """Integrated state and optional auxiliary output trajectories."""

    times: FloatArray
    states: FloatArray
    outputs: FloatArray | None = None


def integrate_runge_kutta(
    ode_function: OdeFunction,
    time_values: object,
    initial_state: object,
    external_input: object | None = None,
    *,
    method: RungeKuttaMethod | str = RungeKuttaMethod.FORWARD_EULER,
) -> OdeResult:
    """Integrate an ODE at specified times with a fixed-step explicit tableau.

    Arrays are Python-idiomatic and time-major: states are
    ``(n_times, n_states)`` and external inputs are ``(n_times, n_inputs)``.
    Inputs are held from the previous output time during every internal stage.
    """

    times = as_vector(time_values, name="time_values")
    initial = as_vector(initial_state, name="initial_state")
    if times.size == 0 or initial.size == 0 or np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be nonempty and strictly increasing; state must be nonempty")
    inputs: FloatArray | None
    if external_input is None or np.asarray(external_input).size == 0:
        inputs = None
    else:
        input_array = np.asarray(external_input, dtype=np.float64)
        if input_array.ndim == 1:
            input_array = input_array[:, None]
        if (
            input_array.ndim != 2
            or input_array.shape[0] != times.size
            or not np.all(np.isfinite(input_array))
        ):
            raise ValueError("external_input must have one finite row per time")
        inputs = input_array
    a, b, c = _tableau(RungeKuttaMethod.parse(method))
    states = np.empty((times.size, initial.size), dtype=np.float64)
    states[0] = initial
    for time_index in range(1, times.size):
        previous_index = time_index - 1
        step = times[time_index] - times[previous_index]
        previous = states[previous_index]
        stages = np.empty((b.size, initial.size), dtype=np.float64)
        held_input = None if inputs is None else inputs[previous_index]
        for stage_index in range(b.size):
            temporary = previous + step * (a[stage_index, :stage_index] @ stages[:stage_index])
            temporary_time = times[previous_index] + step * c[stage_index]
            stages[stage_index] = _derivative(
                ode_function, temporary, held_input, temporary_time, initial.size
            )
        states[time_index] = previous + step * (b @ stages)
    outputs = _auxiliary_trajectory(ode_function, states, inputs, times)
    return OdeResult(times.copy(), states, outputs)


def _invoke(
    function: OdeFunction,
    state: FloatArray,
    input_value: FloatArray | None,
    time: float,
) -> object:
    return function(state, time) if input_value is None else function(state, input_value, time)


def _derivative(
    function: OdeFunction,
    state: FloatArray,
    input_value: FloatArray | None,
    time: float,
    n_state: int,
) -> FloatArray:
    value = _invoke(function, state, input_value, time)
    derivative = value[0] if isinstance(value, tuple) else value
    result = np.asarray(derivative, dtype=np.float64).reshape(-1)
    if result.size != n_state or not np.all(np.isfinite(result)):
        raise ValueError("ODE derivative must contain one finite value per state")
    return result


def _auxiliary_trajectory(
    function: OdeFunction,
    states: FloatArray,
    inputs: FloatArray | None,
    times: FloatArray,
) -> FloatArray | None:
    first = _invoke(function, states[0], None if inputs is None else inputs[0], float(times[0]))
    if not isinstance(first, tuple) or len(first) < 2:
        return None
    initial_output = np.asarray(first[1], dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(initial_output)):
        raise ValueError("ODE auxiliary output must be finite")
    outputs = np.empty((times.size, initial_output.size), dtype=np.float64)
    outputs[0] = initial_output
    for index in range(1, times.size):
        value = _invoke(
            function,
            states[index],
            None if inputs is None else inputs[index],
            float(times[index]),
        )
        if not isinstance(value, tuple) or len(value) < 2:
            raise ValueError("ODE auxiliary output must be returned consistently")
        output = np.asarray(value[1], dtype=np.float64).reshape(-1)
        if output.size != initial_output.size or not np.all(np.isfinite(output)):
            raise ValueError("ODE auxiliary output shape must remain constant and finite")
        outputs[index] = output
    return outputs


def _tableau(method: RungeKuttaMethod) -> tuple[FloatArray, FloatArray, FloatArray]:
    if method is RungeKuttaMethod.FORWARD_EULER:
        return np.array([[0.0]]), np.array([1.0]), np.array([0.0])
    if method is RungeKuttaMethod.HEUN:
        return np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([0.5, 0.5]), np.array([0.0, 1.0])
    if method is RungeKuttaMethod.MIDPOINT:
        return np.array([[0.0, 0.0], [0.5, 0.0]]), np.array([0.0, 1.0]), np.array([0.0, 0.5])
    if method is RungeKuttaMethod.THIRD_ORDER:
        return (
            np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-1.0, 2.0, 0.0]]),
            np.array([1 / 6, 4 / 6, 1 / 6]),
            np.array([0.0, 0.5, 1.0]),
        )
    if method is RungeKuttaMethod.FOURTH_ORDER:
        return (
            np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.5, 0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ]
            ),
            np.array([1 / 6, 1 / 3, 1 / 3, 1 / 6]),
            np.array([0.0, 0.5, 0.5, 1.0]),
        )
    if method is RungeKuttaMethod.THREE_EIGHTHS:
        return (
            np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [1 / 3, 0.0, 0.0, 0.0],
                    [-1 / 3, 1.0, 0.0, 0.0],
                    [1.0, -1.0, 1.0, 0.0],
                ]
            ),
            np.array([1 / 8, 3 / 8, 3 / 8, 1 / 8]),
            np.array([0.0, 1 / 3, 2 / 3, 1.0]),
        )
    a = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [1 / 5, 0, 0, 0, 0, 0, 0],
            [3 / 40, 9 / 40, 0, 0, 0, 0, 0],
            [44 / 45, -56 / 15, 32 / 9, 0, 0, 0, 0],
            [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0, 0],
            [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0, 0],
            [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0],
        ],
        dtype=np.float64,
    )
    b = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
    c = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
    return a, b, c
