# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Integrate an undamped mass-spring oscillator with Runge-Kutta methods and compare the result.

Problem: the oscillator ``mass * x'' + spring_stiffness * x = 0`` starts at the position 1
with the velocity 0. The lesson integrates it with fixed-step explicit Runge-Kutta methods
and compares each numerical trajectory with the analytic solution.

Assumptions: the state is ``[position, velocity]`` and its derivative is
``[velocity, -omega^2 * position]`` with ``omega = sqrt(spring_stiffness / mass)``. The
analytic solution is the position ``cos(omega * t)`` and the velocity
``-omega * sin(omega * t)``. The time grid holds ``t_k = k * time_step`` for
``k = 0, 1, ..., K`` with ``K = floor(end_time / time_step + 1e-9)``; the last time can be
smaller than ``end_time``.

A call of :func:`run`, and also direct execution, prints for each method the largest
position error on the grid, the final state, and the energy ratio ``E(t_K) / E(0)``. For
Forward Euler, it also prints the analytic energy ratio. It records this console output in a
new ``RESULTS/runge_kutta_oscillator/<timestamp>`` folder below the current folder and saves
one figure, ``oscillator_position.png``: the position of every method and the analytic
position over time. Then it shows the figure and waits until its window closes.
``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window. ``keep_figures=True`` keeps the
figure open after the call for interactive inspection.

Theory: the difference between a numerical and the analytic trajectory is the accumulated
integration error. Truncation error comes from the terms of the exact solution that a
method formula omits. The classical fourth-order method (``"4thOrder"``) combines four
coupled derivative evaluations (stages) per interval. On this smooth trajectory its error
falls much faster with the step than the error of Forward Euler, which uses one stage. The
oscillator energy is ``E = (mass * v^2 + spring_stiffness * x^2) / 2``. The exact motion
keeps it constant. One Forward Euler step of length ``h`` multiplies ``E`` exactly by
``1 + (omega * h)^2``: the cross terms cancel because ``spring_stiffness = mass * omega^2``.
Forward Euler therefore adds energy at every step. A long run such as
``run(end_time=10.0, time_step=0.01)`` shows the growth (``E / E0 = 1.0001^1000``, about
1.105).
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.integrate import RungeKuttaMethod, integrate_runge_kutta
from designoptpy.core.io import RunArchive

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

MAXIMUM_TIMES = 1_000_000
"""Largest number of grid times; a memory guard of the lesson (8 MB per float64 array)."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OscillatorComparison(ImmutableArrayRecord):
    """Numerical and analytic oscillator trajectories with their error and energy summaries.

    Attributes
    ----------
    times : numpy.ndarray of shape (n_times,)
        Grid times ``k * time_step``.
    methods : tuple of str
        Canonical method names in the requested order, for example
        ``("4thOrder", "ForwardEuler")``.
    states : tuple of numpy.ndarray
        One trajectory of shape ``(n_times, 2)`` per method, with the columns position and
        velocity.
    exact_states : numpy.ndarray of shape (n_times, 2)
        Analytic position ``cos(omega t)`` and velocity ``-omega sin(omega t)``.
    maximum_position_errors : numpy.ndarray of shape (n_methods,)
        Largest absolute position error ``max |x - cos(omega t)|`` of each method on the grid.
    energy_ratios : numpy.ndarray of shape (n_methods,)
        Energy at the last grid time divided by the initial energy, for each method.
    """

    times: FloatArray
    methods: tuple[str, ...]
    states: tuple[FloatArray, ...]
    exact_states: FloatArray
    maximum_position_errors: FloatArray
    energy_ratios: FloatArray


def run(
    *,
    time_step: float = 0.05,
    end_time: float = 1.0,
    mass: float = 1.0,
    spring_stiffness: float = 1.0,
    methods: Sequence[RungeKuttaMethod | str] = ("4thOrder", "ForwardEuler"),
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> OscillatorComparison:
    """Integrate the oscillator with each method, print the errors, and draw the positions.

    Parameters
    ----------
    time_step : float, default=0.05
        Grid spacing; a positive finite number.
    end_time : float, default=1.0
        End of the grid; a positive finite number. The last grid time is at most this value.
    mass : float, default=1.0
        Oscillator mass; a positive finite number.
    spring_stiffness : float, default=1.0
        Spring stiffness; a positive finite number.
    methods : sequence of RungeKuttaMethod or str, default=("4thOrder", "ForwardEuler")
        Nonempty sequence of methods. A name is matched without regard to letter case:
        ``"ForwardEuler"``, ``"HeunMethod"``, ``"MidpointRule"``, ``"3rdOrder"``,
        ``"4thOrder"``, ``"3/8Rule"``, or ``"DormandPrince5Fixed"``.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/runge_kutta_oscillator/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figure
        ``oscillator_position.png``. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    OscillatorComparison
        Grid, trajectories, analytic states, largest position errors, and energy ratios.

    Raises
    ------
    TypeError
        If a scalar is not a real number (a Boolean is rejected), ``methods`` is not a
        sequence, a method is neither a member nor a name, or ``show_figures`` or
        ``keep_figures`` is not a Boolean.
    ValueError
        If a scalar is not positive and finite, ``methods`` is empty or names an unknown
        method, or the grid holds fewer than two or more than 1,000,000 times. These checks
        run before the run folder is created. The integration also raises it when an
        acceleration or a state is not finite: for ``spring_stiffness / mass`` above about
        ``1.8e308``, or for a method that diverges until a state overflows.

    Notes
    -----
    With the defaults, the grid holds 21 times. The largest position error is about
    ``4.26e-08`` for ``"4thOrder"`` and ``1.47e-02`` for ``"ForwardEuler"``.
    The energy ratio uses the scaled energy ``x^2 + (v / omega)^2``, the energy divided by
    ``spring_stiffness / 2``. The trajectories and the ratios therefore depend on ``mass``
    and ``spring_stiffness`` only through ``omega``, which a common factor on both constants
    leaves unchanged up to rounding. A figure that fails to draw or save is closed before
    the error propagates.

    Supported magnitudes: ``omega = sqrt(spring_stiffness) / sqrt(mass)`` avoids the
    quotient ``spring_stiffness / mass``, which can underflow or overflow although ``omega``
    is representable. The derivative evaluates the acceleration ``-omega^2 * x`` in float64,
    so ``spring_stiffness / mass`` must stay below about ``1.8e308``. Below about
    ``2.2e-308``, the acceleration loses precision and can become zero. This is harmless
    while ``omega * end_time`` is tiny, because the motion then stays below the float64
    resolution: ``mass=1e200`` with ``spring_stiffness=1e-200`` gives constant trajectories
    and energy ratios of exactly 1. An energy ratio above about ``1.8e308`` is infinity, for
    example after 1024 Forward Euler steps with ``omega * time_step = 1``.
    """
    time_step = _positive_finite(time_step, "time_step")
    end_time = _positive_finite(end_time, "end_time")
    mass = _positive_finite(mass, "mass")
    spring_stiffness = _positive_finite(spring_stiffness, "spring_stiffness")
    if isinstance(methods, str) or not isinstance(methods, Sequence):
        raise TypeError("methods must be a sequence of Runge-Kutta method names or members")
    if len(methods) == 0:
        raise ValueError("methods must hold at least one Runge-Kutta method")
    method_names = tuple(RungeKuttaMethod.parse(method).value for method in methods)
    times = _time_grid(time_step, end_time)
    if times.size < 2:
        raise ValueError(
            "the time grid needs at least two times; decrease time_step or increase end_time"
        )
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("runge_kutta_oscillator", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # sqrt(k) / sqrt(m) equals sqrt(k / m), but its intermediate values stay in the
        # float64 range. The quotient k / m can underflow to zero or overflow to infinity
        # (k = 1e-200, m = 1e200) although omega itself is representable (1e-200).
        omega = math.sqrt(spring_stiffness) / math.sqrt(mass)
        print(
            f"Oscillator: mass {mass:g}, spring stiffness {spring_stiffness:g}, "
            f"omega {omega:g}; {times.size} times from 0 to {times[-1]:g}",
            flush=True,
        )

        def derivative(state: FloatArray, time: float) -> FloatArray:
            """Return the oscillator derivative ``[velocity, -omega^2 * position]``.

            Parameters
            ----------
            state : numpy.ndarray of shape (2,)
                Finite position and velocity.
            time : float
                Time; the autonomous oscillator does not use it.

            Returns
            -------
            numpy.ndarray of shape (2,)
                Velocity and acceleration.
            """
            del time
            # omega * omega gives infinity when omega^2 overflows, and the integrator then
            # raises ValueError. omega**2 on a Python float raises OverflowError instead.
            return np.array([state[1], -(omega * omega) * state[0]])

        exact_states = np.column_stack((np.cos(omega * times), -omega * np.sin(omega * times)))
        # The scaled energy of the initial state [1, 0] is exactly 1.
        initial_energy = _scaled_energy(np.array([1.0, 0.0]), omega)
        states: list[FloatArray] = []
        errors: list[float] = []
        ratios: list[float] = []
        for name in method_names:
            trajectory = integrate_runge_kutta(
                derivative, times, np.array([1.0, 0.0]), method=name
            ).states
            error = float(np.max(np.abs(trajectory[:, 0] - exact_states[:, 0])))
            ratio = _scaled_energy(trajectory[-1], omega) / initial_energy
            print(
                f"{name:>19}: largest position error {error:.3g}, final state "
                f"[{trajectory[-1, 0]:.16g}, {trajectory[-1, 1]:.16g}], energy ratio {ratio:.12g}",
                flush=True,
            )
            if name == RungeKuttaMethod.FORWARD_EULER.value:
                # One Euler step multiplies the energy exactly by 1 + (omega h)^2.
                analytic = float(np.prod(1.0 + (omega * np.diff(times)) ** 2))
                print(
                    f"{'':>19}  analytic Euler energy ratio prod(1 + (omega h_k)^2) = "
                    f"{analytic:.12g}: Euler adds energy at every step",
                    flush=True,
                )
            states.append(trajectory)
            errors.append(error)
            ratios.append(ratio)
        print(
            f"{'analytic':>19}: final state [{exact_states[-1, 0]:.16g}, "
            f"{exact_states[-1, 1]:.16g}], energy ratio 1",
            flush=True,
        )
        comparison = OscillatorComparison(
            times=times,
            methods=method_names,
            states=tuple(states),
            exact_states=exact_states,
            maximum_position_errors=np.array(errors),
            energy_ratios=np.array(ratios),
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing the figure before the
            # show step. figure_style() gives the figure the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figure = plt.figure(figsize=figure_size("landscape"))
                    figures.append(figure)
                    _draw_positions(figure.subplots(), comparison)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "oscillator_position.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return comparison


def _positive_finite(value: object, name: str) -> float:
    """Return a positive finite real number as a built-in float.

    Parameters
    ----------
    value : object
        Candidate value. A Boolean is not a number here.
    name : str
        Keyword name for the error message.

    Returns
    -------
    float
        ``float(value)``, in ``(0, +inf)``.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not positive and finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a positive finite number; received {type(value).__name__}")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be a positive finite number; received {number!r}")
    return number


def _time_grid(time_step: float, end_time: float) -> FloatArray:
    """Return the grid ``k * time_step`` for ``k = 0, ..., floor(end_time / time_step + 1e-9)``.

    Parameters
    ----------
    time_step, end_time : float
        Positive finite grid spacing and grid end.

    Returns
    -------
    numpy.ndarray of shape (n_times,)
        Grid times; the last time is at most ``end_time`` up to the ``1e-9`` allowance.

    Raises
    ------
    ValueError
        If the grid would hold more than :data:`MAXIMUM_TIMES` times.

    Notes
    -----
    The ``1e-9`` term absorbs the rounding of a quotient that is an integer in exact
    arithmetic, such as ``1 / 0.05``. The quotient is tested before the floor:
    ``floor(q + 1e-9) <= 999_999`` holds exactly when ``q + 1e-9 < 1_000_000``. This one
    comparison also rejects an infinite quotient, for which ``math.floor`` would raise
    ``OverflowError``.
    """
    quotient = end_time / time_step
    if not quotient + 1e-9 < MAXIMUM_TIMES:
        raise ValueError(
            "the time grid holds at most 1,000,000 times; increase time_step or decrease end_time"
        )
    last = math.floor(quotient + 1e-9)
    return np.asarray(np.arange(last + 1) * time_step, dtype=np.float64)


def _scaled_energy(state: FloatArray, omega: float) -> float:
    """Return the oscillator energy divided by ``spring_stiffness / 2``: ``x^2 + (v / omega)^2``.

    Parameters
    ----------
    state : numpy.ndarray of shape (2,)
        Position ``x`` and velocity ``v``.
    omega : float
        Angular frequency ``sqrt(spring_stiffness / mass)``; a positive finite number.

    Returns
    -------
    float
        Nonnegative scaled energy. The initial state ``[1, 0]`` gives exactly 1, so the value
        of a later state is also its energy ratio ``E / E(0)``. A value above about
        ``1.8e308`` is infinity.

    Notes
    -----
    The energy is ``E = (mass * v^2 + spring_stiffness * x^2) / 2``. With
    ``spring_stiffness = mass * omega^2``, the division by ``spring_stiffness / 2`` gives
    ``x^2 + (v / omega)^2``. This scaled form uses the two constants only through their
    ratio in ``omega``, as the motion does. A common factor on ``mass`` and
    ``spring_stiffness`` therefore changes the motion and the energy ratio at most through
    the rounding of ``omega``. The direct products ``mass * v^2`` and
    ``spring_stiffness * x^2`` can instead overflow to infinity or underflow to zero for
    valid constants near the float64 limits, such as ``1e308`` or ``5e-324``.
    """
    return float(state[0] ** 2 + (state[1] / omega) ** 2)


def _draw_positions(axes: Axes, comparison: OscillatorComparison) -> None:
    """Draw the position of every method and the analytic position over time.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    comparison : OscillatorComparison
        Result whose trajectories are drawn.

    Returns
    -------
    None
        The function adds one line per method, the analytic line, labels, legend, and title.

    Notes
    -----
    Method ``i`` takes ``item_color(i)`` and the marker circle, square, diamond, or triangle
    (``i mod 4``) on a few grid times, so the methods stay apart also without color. A light
    item color gets a darker marker edge. The analytic position is a grey dashed reference.
    """
    from designoptpy.core.plotting.style import (
        NEUTRAL_COLOR,
        darker_color,
        is_light_color,
        item_color,
    )

    markers = ("o", "s", "D", "^")
    stride = max(1, comparison.times.size // 20)
    for index, (name, trajectory) in enumerate(
        zip(comparison.methods, comparison.states, strict=True)
    ):
        color = item_color(index)
        axes.plot(
            comparison.times,
            trajectory[:, 0],
            color=color,
            marker=markers[index % len(markers)],
            markevery=stride,
            markersize=5,
            markeredgecolor=darker_color(color) if is_light_color(color) else color,
            label=name,
        )
    axes.plot(
        comparison.times,
        comparison.exact_states[:, 0],
        linestyle="--",
        color=NEUTRAL_COLOR,
        label="analytic",
    )
    axes.grid(True)
    axes.set_xlabel("time")
    axes.set_ylabel("position")
    axes.legend()
    axes.set_title("Mass-spring oscillator: numerical and analytic position")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Integrate a mass-spring oscillator with two Runge-Kutta methods, record the run "
            "below RESULTS in the current folder, and show the figure."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
