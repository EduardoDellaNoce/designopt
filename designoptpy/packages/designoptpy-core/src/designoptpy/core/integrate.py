# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Integrate ordinary differential equations (ODEs) with fixed-step explicit Runge--Kutta methods.

The user ODE function is a callback that returns the state derivative ``f(y, t)``. A
Runge--Kutta method advances the state over one interval ``[t_i, t_(i+1)]`` with step
``h = t_(i+1) - t_i``. It evaluates the derivative at intermediate points, called stages, and
combines them::

    k_s = f(y_i + h * sum_r A[s, r] * k_r, t_i + c[s] * h)
    y_(i+1) = y_i + h * sum_s b[s] * k_s

The coefficients ``(A, b, c)`` form the Butcher tableau of the method. In an explicit method,
``A`` is strictly lower triangular, so each stage uses only earlier stages and no implicit
equation needs solving. A method of order ``p`` has a local error proportional to ``h**(p+1)``
for a smooth solution.

The integrator uses exactly the supplied times as interval ends. It does not estimate the
integration error and does not adapt the step, so the user chooses times that resolve the
dynamics. Over each interval, every stage uses the external-input row of the interval start: a
zero-order hold. An overflow or a divergence raises an error instead of returning infinity.

The code scales each tableau coefficient by ``h`` before it weights a stage derivative, as in
``y_i + sum_s (h * b[s]) * k_s``. Every partial sum then stays near the size of the state
change. A sum of unscaled terms such as ``-k_1 + 2 * k_2`` could overflow for large derivatives
over a short interval, although the state change is finite.

The ODE function can also return an auxiliary output, ``(derivative, output)``, such as a
force or an energy. Auxiliary outputs are evaluated at the stored states, not at the stage
states, because a stage is an intermediate estimate. Every supported tableau has ``c[0] = 0``
and a zero first row of ``A``, so the first stage of an interval already calls the function at
the stored state and time of the interval start. The integrator can reuse the auxiliary output
of that call instead of calling the function again (see :func:`integrate_runge_kutta`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array, as_vector
from designoptpy.core.choices import parse_choice

OdeFunction = Callable[..., object]


class RungeKuttaMethod(StrEnum):
    """Fixed-step explicit Runge--Kutta methods.

    The methods range from the first-order forward Euler method to the fifth-order
    Dormand--Prince formula, used here with a fixed step and without its error estimate.
    """

    FORWARD_EULER = "ForwardEuler"
    HEUN = "HeunMethod"
    MIDPOINT = "MidpointRule"
    THIRD_ORDER = "3rdOrder"
    FOURTH_ORDER = "4thOrder"
    THREE_EIGHTHS = "3/8Rule"
    DORMAND_PRINCE_5_FIXED = "DormandPrince5Fixed"

    @classmethod
    def parse(cls, value: RungeKuttaMethod | str) -> RungeKuttaMethod:
        """Return a member, or the member that a method name matches under the choice-name rule.

        The choice-name rule is defined in :mod:`designoptpy.core.choices`.

        Parameters
        ----------
        value : RungeKuttaMethod or str
            Member or member value.

        Returns
        -------
        RungeKuttaMethod
            The method.

        Raises
        ------
        TypeError
            ``value`` is neither a member nor a string.
        ValueError
            The name matches no method.
        """

        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(
                f"Runge-Kutta method must be RungeKuttaMethod or str, not {type(value).__name__}"
            )
        return parse_choice(value, cls, name="Runge-Kutta method")


@dataclass(frozen=True, slots=True, eq=False)
class OdeResult(ImmutableArrayRecord):
    """Integration times, states, and optional auxiliary-output trajectory.

    Parameters
    ----------
    times : numpy.ndarray
        Integration times with shape ``(n_times,)``.
    states : numpy.ndarray
        State trajectory with shape ``(n_times, n_states)``.
    outputs : numpy.ndarray, optional
        Auxiliary-output trajectory with shape ``(n_times, n_outputs)``, or None when no
        auxiliary output was evaluated or returned.
    """

    times: FloatArray
    states: FloatArray
    outputs: FloatArray | None = None


def integrate_runge_kutta(
    ode_function: OdeFunction,
    time_values: ArrayLike,
    initial_state: ArrayLike,
    external_input: ArrayLike | None = None,
    *,
    method: RungeKuttaMethod | str = RungeKuttaMethod.FORWARD_EULER,
    evaluate_auxiliary_outputs: bool | None = None,
    reuse_first_stage_outputs: bool = True,
) -> OdeResult:
    """Integrate an ODE at the supplied times with a fixed-step explicit Runge--Kutta method.

    The module docstring explains the method, the input hold, and the auxiliary outputs.

    Parameters
    ----------
    ode_function : callable
        Called as ``f(state, time)`` without external input, or as ``f(state, input_value, time)``
        with it. It returns one finite derivative per state, or ``(derivative, auxiliary_output)``.
    time_values : array_like
        Nonempty, finite, strictly increasing integration times.
    initial_state : array_like
        Nonempty, finite initial-state vector.
    external_input : array_like, optional
        Input with shape ``(n_times, n_inputs)``, one finite row per time. A vector is one input
        column. None or an empty array gives no input argument.
    method : RungeKuttaMethod or str, default=RungeKuttaMethod.FORWARD_EULER
        Tableau used on every interval.
    evaluate_auxiliary_outputs : bool or None, default=None
        None evaluates the auxiliary outputs, when the function returns them, for more than one
        time; a single time gives the initial state without any call. True requires an auxiliary
        output at every stored time, also for a single time. False evaluates no auxiliary output.
    reuse_first_stage_outputs : bool, default=True
        True takes the auxiliary output at each stored time except the last from the first stage
        call of the interval that starts there. Only the last time gets its own call, so ``n``
        times and ``s`` stages cost ``(n - 1) * s + 1`` calls. False calls the function once more
        at every stored time after the integration: ``(n - 1) * s + n`` calls. Without auxiliary
        outputs, the option has no effect. Tradeoff: the reuse saves calls, but it gives the same
        outputs only for a deterministic function that ignores the sign of zero and the type of
        the time (see Notes). Set False for a function that can change between calls or must see
        every stored state again.

    Returns
    -------
    OdeResult
        A copy of the times, the state trajectory, and the optional auxiliary outputs, with one row
        per time in time order.

    Raises
    ------
    TypeError
        ``method`` is neither a :class:`RungeKuttaMethod` member nor a string,
        ``evaluate_auxiliary_outputs`` is neither a bool nor None, or
        ``reuse_first_stage_outputs`` is not a bool.
    ValueError
        The times, state, external input, derivatives, or auxiliary outputs have invalid shapes or
        NaN or infinite values, the state overflows or diverges, the auxiliary output is returned
        for some times and not for others, or ``method`` names no method. A requested auxiliary
        output is checked without checking the derivative of that call.

    Notes
    -----
    With ``reuse_first_stage_outputs=True``, the first stage passes the state ``y_i + 0.0`` and the
    time ``t_i + 0.0 * h``. A stored ``-0.0`` therefore arrives as ``+0.0``, and the time arrives as
    a NumPy float instead of a Python float. A function that tests the sign of zero (for example
    with ``numpy.signbit``) or the time type can then return other auxiliary outputs. The number
    and order of the calls also differ, so a function that is not deterministic can return other
    outputs. A nonreal auxiliary output raises during the integration, so this error can come
    before a later divergence error.
    """

    times = as_vector(time_values, name="time_values")
    initial = as_vector(initial_state, name="initial_state")
    if times.size == 0 or initial.size == 0 or np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be nonempty and strictly increasing; state must be nonempty")
    inputs: FloatArray | None
    if external_input is None or np.asarray(external_input).size == 0:
        inputs = None
    else:
        input_array = as_float_array(external_input, name="external_input")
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
    if evaluate_auxiliary_outputs is not None and not isinstance(evaluate_auxiliary_outputs, bool):
        raise TypeError("evaluate_auxiliary_outputs must be bool or None")
    if not isinstance(reuse_first_stage_outputs, bool):
        raise TypeError("reuse_first_stage_outputs must be bool")
    request_outputs = (
        times.size > 1 if evaluate_auxiliary_outputs is None else evaluate_auxiliary_outputs
    )
    keep_first_stage = request_outputs and reuse_first_stage_outputs
    # Auxiliary part of the first stage call of each interval, kept only on request.
    first_stage_results: list[object] = []
    states = np.empty((times.size, initial.size), dtype=np.float64)
    states[0] = initial
    for time_index in range(1, times.size):
        previous_index = time_index - 1
        step = times[time_index] - times[previous_index]
        previous = states[previous_index]
        stages = np.empty((b.size, initial.size), dtype=np.float64)
        held_input = None if inputs is None else inputs[previous_index]
        for stage_index in range(b.size):
            # Scale each coefficient by h before it weights a stage derivative.
            temporary = previous + (step * a[stage_index, :stage_index]) @ stages[:stage_index]
            if not np.all(np.isfinite(temporary)):
                raise ValueError("ODE state overflow or divergence during integration")
            temporary_time = times[previous_index] + step * c[stage_index]
            value = _invoke(ode_function, temporary, held_input, temporary_time)
            stages[stage_index] = _derivative(value, initial.size)
            if keep_first_stage and stage_index == 0:
                # c[0] = 0 and A[0, :] = 0, so this call used the stored state and time.
                first_stage_results.append(_owned_auxiliary_result(value))
        states[time_index] = previous + (step * b) @ stages
        if not np.all(np.isfinite(states[time_index])):
            raise ValueError("ODE state overflow or divergence during integration")
    outputs = (
        _auxiliary_trajectory(
            ode_function,
            states,
            inputs,
            times,
            required=evaluate_auxiliary_outputs is True,
            known_results=first_stage_results,
        )
        if request_outputs
        else None
    )
    return OdeResult(times.copy(), states, outputs)


def _invoke(
    function: OdeFunction,
    state: FloatArray,
    input_value: FloatArray | None,
    time: float,
) -> object:
    """Call ``function(state, time)``, or ``function(state, input_value, time)`` with input."""
    return function(state, time) if input_value is None else function(state, input_value, time)


def _derivative(value: object, n_state: int) -> FloatArray:
    """Return the derivative of one stage result as a finite vector with ``n_state`` entries.

    Parameters
    ----------
    value : object
        Raw result of one ODE call. A tuple holds the derivative first.
    n_state : int
        Number of states.

    Returns
    -------
    numpy.ndarray
        Flattened finite derivative.

    Raises
    ------
    ValueError
        The derivative is absent, not real, not finite, or has another width. Matching the width
        prevents a partial update or an unintended broadcast.
    """
    if isinstance(value, tuple) and not value:
        raise ValueError("ODE derivative tuple must contain a derivative")
    derivative = value[0] if isinstance(value, tuple) else value
    result = as_float_array(derivative, name="ODE derivative").reshape(-1)
    if result.size != n_state or not np.all(np.isfinite(result)):
        raise ValueError("ODE derivative must contain one finite value per state")
    return result


def _owned_auxiliary_result(value: object) -> object:
    """Keep the auxiliary output of a first-stage result for the later output pass.

    Parameters
    ----------
    value : object
        Raw result of the first stage call of one interval.

    Returns
    -------
    object
        ``(None, output)`` with an owned float64 copy of the auxiliary output, when the result is
        a tuple of at least two entries. Otherwise None. The derivative is not kept.

    Raises
    ------
    ValueError
        The auxiliary output is not real.

    Notes
    -----
    The copy keeps the output even when the function returns one buffer from every call and
    overwrites it in a later stage.
    """
    if isinstance(value, tuple) and len(value) >= 2:
        output = as_float_array(value[1], name="ODE auxiliary output").reshape(-1)
        return (None, output.copy())
    return None


def _auxiliary_trajectory(
    function: OdeFunction,
    states: FloatArray,
    inputs: FloatArray | None,
    times: FloatArray,
    *,
    required: bool,
    known_results: list[object],
) -> FloatArray | None:
    """Return the finite auxiliary output rows at every stored state and time.

    Parameters
    ----------
    function : callable
        The ODE function. Its tuple result holds the auxiliary output second. The derivative is
        not checked.
    states : numpy.ndarray
        Stored trajectory with shape ``(n_times, n_states)``.
    inputs : numpy.ndarray or None
        External-input rows for the stored times, or None for no input argument.
    times : numpy.ndarray
        Nonempty vector of stored times.
    required : bool
        True rejects a missing auxiliary output at the first time.
    known_results : list of object
        Results of :func:`_owned_auxiliary_result` for the first ``len(known_results)`` times. The
        function is called only for the other times. Known and new results pass the same checks.

    Returns
    -------
    numpy.ndarray or None
        Finite matrix with shape ``(n_times, n_outputs)``. None when no call returns an auxiliary
        output and ``required`` is False.

    Raises
    ------
    ValueError
        The auxiliary output is returned for some times and not for others, is not real or not
        finite, or changes width.
    """

    def result_at(index: int) -> object:
        """Return the known result at stored time ``index``, or call the function there."""
        if index < len(known_results):
            return known_results[index]
        input_value = None if inputs is None else inputs[index]
        return _invoke(function, states[index], input_value, float(times[index]))

    first = result_at(0)
    has_output = isinstance(first, tuple) and len(first) >= 2
    if required and not has_output:
        raise ValueError("ODE auxiliary output was requested but not returned")
    initial_output = (
        as_float_array(first[1], name="ODE auxiliary output").reshape(-1)
        if isinstance(first, tuple) and len(first) >= 2
        else np.empty(0)
    )
    if has_output and not np.all(np.isfinite(initial_output)):
        raise ValueError("ODE auxiliary output must be finite")
    outputs = np.empty((times.size, initial_output.size), dtype=np.float64) if has_output else None
    if outputs is not None:
        outputs[0] = initial_output
    for index in range(1, times.size):
        value = result_at(index)
        current_has_output = isinstance(value, tuple) and len(value) >= 2
        if current_has_output != has_output:
            raise ValueError("ODE auxiliary output must be returned consistently")
        if not isinstance(value, tuple) or len(value) < 2:
            continue
        output = as_float_array(value[1], name="ODE auxiliary output").reshape(-1)
        if output.size != initial_output.size or not np.all(np.isfinite(output)):
            raise ValueError("ODE auxiliary output shape must remain constant and finite")
        if outputs is not None:
            outputs[index] = output
    return outputs


def _tableau(method: RungeKuttaMethod) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the Butcher tableau ``(A, b, c)`` of an explicit method.

    ``A`` is the strictly lower-triangular stage matrix, ``b`` the update weights, and ``c`` the
    stage-time fractions, with one entry per stage.
    """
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
