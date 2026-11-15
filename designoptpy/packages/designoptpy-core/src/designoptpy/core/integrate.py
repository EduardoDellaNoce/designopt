# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Integrate ordinary differential equations (ODEs) with fixed-step explicit Runge--Kutta methods.

The integrator stores states at the supplied times and optionally evaluates auxiliary outputs
there. Each method combines derivative stages to advance the state over one supplied
interval. The methods do not estimate integration error or adapt the interval length.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array, as_vector

OdeFunction = Callable[..., object]


class RungeKuttaMethod(StrEnum):
    """Define the supported fixed-step explicit Runge--Kutta coefficient tables.

    Methods range from first-order forward Euler to the fixed-step fifth-order Dormand--Prince
    formula. Every method uses the supplied intervals without adaptive step-size control.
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
        """Accept a Runge--Kutta enumeration or a case-insensitive method name.

        Parameters
        ----------
        value : RungeKuttaMethod or str
            Enum member or case-insensitive member value.

        Returns
        -------
        RungeKuttaMethod
            Normalized method.

        Raises
        ------
        TypeError
            If ``value`` is neither a member nor a string.
        ValueError
            If the name is unknown.
        """

        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(
                f"Runge-Kutta method must be RungeKuttaMethod or str, not {type(value).__name__}"
            )
        for member in cls:
            if member.value.casefold() == value.casefold():
                return member
        raise ValueError(f"unknown Runge-Kutta method {value!r}")


@dataclass(frozen=True, slots=True, eq=False)
class OdeResult(ImmutableArrayRecord):
    """Store integration times, states, and optional auxiliary-output trajectories.

    Parameters
    ----------
    times : numpy.ndarray
        Evaluation times with shape ``(n_times,)``.
    states : numpy.ndarray
        State trajectory with shape ``(n_times, n_states)``.
    outputs : numpy.ndarray, optional
        Auxiliary trajectory with shape ``(n_times, n_outputs)`` when the ordinary
        differential equation (ODE) returns ``(derivative, output)``; otherwise ``None``.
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
    """Integrate an ordinary differential equation (ODE) at the supplied times.

    An explicit Runge--Kutta table combines intermediate derivative evaluations, called stages,
    over each supplied interval. Each stage uses already computed states and derivatives, so no
    implicit equations need solving.

    The supplied ordinary differential equation function is a callback: the integrator calls it
    at stage states and times. The explicit coefficient table is a Butcher tableau. Its
    coefficients define how those stage derivatives approximate one state update.

    Parameters
    ----------
    ode_function : callable
        Called as ``f(state, time)`` without external inputs or ``f(state, input_value,
        time)`` otherwise. It must return one finite derivative per state and may return
        ``(derivative, auxiliary_output)``.
    time_values : array_like
        Nonempty, finite, strictly increasing integration times.
    initial_state : array_like
        Nonempty finite initial-state vector.
    external_input : array_like, optional
        Array with one row per time and shape ``(n_times, n_inputs)``. A vector is
        interpreted as one time-varying input column.
    method : RungeKuttaMethod or str, default=RungeKuttaMethod.FORWARD_EULER
        Fixed explicit tableau (coefficient table) used on every supplied time interval.
    evaluate_auxiliary_outputs : bool or None, default=None
        None evaluates available auxiliary outputs for multi-time trajectories and returns a
        state-only single-time trajectory. True requests and validates auxiliary outputs at
        every stored time, including a single time; False returns states without a separate
        output evaluation.
    reuse_first_stage_outputs : bool, default=True
        If True (the default), the auxiliary output at each stored time except the last comes
        from the first stage call of the interval that starts there. Only the last time gets a
        separate output call. This exact reuse assumes a deterministic function of the values
        ``(state, input_value, time)`` that treats ``-0.0`` and ``+0.0`` alike and does not
        depend on the type of the time; see the notes. False calls the function once more at
        every stored time, after the integration. Set False for a function that can change
        between calls, distinguishes signed zero, depends on the time type, or must see every
        stored state again. The option has no effect when no auxiliary output is evaluated.

    Returns
    -------
    OdeResult
        Copies of the times, the state trajectory with one row per time, and optional
        auxiliary outputs with the same row ordering.

    Raises
    ------
    TypeError
        If ``method`` is neither a :class:`RungeKuttaMethod` member nor a string.
    ValueError
        If times, state, external input, derivatives, or auxiliary outputs have invalid
        shapes or contain nonfinite (NaN or infinite) values. Also if auxiliary output is
        returned inconsistently. Also if ``evaluate_auxiliary_outputs`` is neither Boolean nor
        None, if ``reuse_first_stage_outputs`` is not Boolean, or if ``method`` names no
        supported method.

    Notes
    -----
    The function uses exactly the intervals in ``time_values``. It does not estimate
    integration error or refine intervals adaptively. Over each interval ``[t_i, t_(i+1)]``,
    every internal stage uses the external input row of the interval start ``t_i``. The
    input is held constant, a zero-order hold. For a single-time state-only request, the
    function returns the initial state without calling the supplied function. If auxiliary
    output is requested explicitly, it validates that output without validating an unused
    derivative. If numerical overflow or divergence occurs, it raises ``ValueError`` instead
    of returning infinity.

    With stages ``k_s = f(y_i + h * sum_r A[s, r] * k_r, t_i + c[s] * h)`` and step
    ``h = t_(i+1) - t_i``, the update is ``y_(i+1) = y_i + h * sum_s b[s] * k_s``. A method of
    order ``p`` has a local error proportional to ``h**(p+1)`` for a smooth solution.

    The stage states and the update evaluate the same formula as ``y_i + sum_r (h * A[s, r]) *
    k_r`` and ``y_i + sum_s (h * b[s]) * k_s``. Each tableau coefficient is scaled by ``h``
    before it weights a stage derivative. Every partial sum then stays near the size of the
    state change. A sum of unscaled terms such as ``-k_1 + 2 * k_2`` can overflow for large
    derivatives over a short interval, although the state change is finite.

    Auxiliary outputs are evaluated at the stored states, not at the intermediate stage
    states. Every supported tableau has ``c[0] = 0`` and a zero first row of ``A``, so the
    first stage of each interval already evaluates the function at the stored state, input
    row, and time of the interval start. By default (``reuse_first_stage_outputs=True``), the
    integration keeps the auxiliary output of that call and calls the function once more, at
    the last time only. A trajectory with ``n`` times and ``s`` stages then costs
    ``(n - 1) * s + 1`` calls. With ``reuse_first_stage_outputs=False``, a separate pass after
    the integration calls the function once per stored time, which costs
    ``(n - 1) * s + n`` calls. Both settings give the same outputs for a deterministic
    function of the values ``(state, input_value, time)`` that treats ``-0.0`` and ``+0.0``
    alike and does not depend on the type of the time. Three differences remain. First, the
    number and order of the calls differ, so a function that is not deterministic can return
    other outputs. Second, the first stage passes the state ``y_i + 0.0`` and the time
    ``t_i + 0.0 * h``. A stored ``-0.0`` in the state or the time therefore arrives as ``+0.0``,
    and the time arrives as a NumPy float instead of a Python float. A deterministic function
    that distinguishes signed zero (for example with ``numpy.signbit``) or checks the time type
    can therefore return other auxiliary outputs. Third, with the reuse, a nonreal auxiliary
    output raises ``ValueError`` during the integration, so it can take precedence over a later
    divergence error.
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
        raise ValueError("evaluate_auxiliary_outputs must be bool or None")
    if not isinstance(reuse_first_stage_outputs, bool):
        raise ValueError("reuse_first_stage_outputs must be bool")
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
    """Call the ordinary differential equation (ODE) with or without its external-input argument.

    Parameters
    ----------
    function : callable
        The supplied ODE function.
    state : numpy.ndarray
        State vector passed first.
    input_value : numpy.ndarray or None
        External input row passed second, or None to omit the argument.
    time : float
        Evaluation time passed last.

    Returns
    -------
    object
        Raw result: ``f(state, time)`` or ``f(state, input_value, time)``.
    """
    return function(state, time) if input_value is None else function(state, input_value, time)


def _derivative(value: object, n_state: int) -> FloatArray:
    """Extract one finite derivative value per state from a Runge--Kutta stage result.

    Parameters
    ----------
    value : object
        Raw result of one ordinary differential equation (ODE) call at a stage state. A tuple
        result stores the derivative first.
    n_state : int
        Required derivative width.

    Returns
    -------
    numpy.ndarray
        Flattened finite derivative vector with ``n_state`` entries.

    Raises
    ------
    ValueError
        If the derivative is absent, nonreal, nonfinite, or has the wrong width.

    Notes
    -----
    Each stage estimates the rate of change of the complete state vector. Matching its
    width to the state prevents partial updates or unintended array broadcasting.
    """
    if isinstance(value, tuple) and not value:
        raise ValueError("ODE derivative tuple must contain a derivative")
    derivative = value[0] if isinstance(value, tuple) else value
    result = as_float_array(derivative, name="ODE derivative").reshape(-1)
    if result.size != n_state or not np.all(np.isfinite(result)):
        raise ValueError("ODE derivative must contain one finite value per state")
    return result


def _owned_auxiliary_result(value: object) -> object:
    """Keep the auxiliary part of a first-stage result for the later output pass.

    Parameters
    ----------
    value : object
        Raw result of the first stage call of one interval.

    Returns
    -------
    object
        ``(None, output)`` with an owned ``float64`` copy of the auxiliary output when the
        result is a tuple with at least two entries. Otherwise ``None``, which states that the
        call returned no auxiliary output. :func:`_auxiliary_trajectory` reads only the second
        entry, so the derivative is not kept.

    Raises
    ------
    ValueError
        If the auxiliary output is not real.

    Notes
    -----
    The copy keeps the output even when the function returns the same buffer from every call
    and overwrites it in a later stage.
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
    """Evaluate finite auxiliary output rows at every stored state and time.

    Parameters
    ----------
    function : callable
        Ordinary differential equation (ODE) whose tuple result stores auxiliary values
        second. This pass does not validate the unused derivative result.
    states : numpy.ndarray
        Stored trajectory of shape ``(n_times, n_states)``.
    inputs : numpy.ndarray or None
        External input rows paired with stored times, or no external-input argument.
    times : numpy.ndarray
        Nonempty vector of stored evaluation times.
    required : bool
        If True, absent auxiliary output at the first time is rejected.
    known_results : list of object
        Results already known for the first ``len(known_results)`` stored times, from
        :func:`_owned_auxiliary_result`. The function is called only for the other times. An
        empty list calls it at every stored time.

    Returns
    -------
    numpy.ndarray or None
        Finite output matrix of shape ``(n_times, n_outputs)``. The result is None when every
        call omits the auxiliary group and ``required`` is False.

    Raises
    ------
    ValueError
        If auxiliary presence changes, values are nonreal or nonfinite, or widths differ.

    Notes
    -----
    The function re-evaluates stored states, because integration stages are intermediate
    estimates. Their outputs do not generally equal the outputs at the completed trajectory
    states. Only the first stage of an interval uses the stored state itself, which is why its
    result can serve as a known result. Known and new results pass the same checks.
    """

    def result_at(index: int) -> object:
        """Return the known result at a stored time, or call the function there.

        Parameters
        ----------
        index : int
            Stored-time index.

        Returns
        -------
        object
            Known or new raw result of the function at that stored state and time.
        """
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
    """Return the explicit Runge--Kutta coefficients ``(A, b, c)`` for the selected method.

    Parameters
    ----------
    method : RungeKuttaMethod
        Validated explicit integration method.

    Returns
    -------
    A : numpy.ndarray
        Square stage matrix. Its lower triangle combines previously computed derivatives.
    b : numpy.ndarray
        Final-update weights with one entry per stage.
    c : numpy.ndarray
        Stage-time fractions with one entry per stage.

    Notes
    -----
    These coefficients form a Butcher table. A strictly lower-triangular ``A`` lets each
    stage use earlier derivatives without solving simultaneous stage equations.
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
