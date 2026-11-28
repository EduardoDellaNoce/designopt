# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Smooth, filter, and differentiate a noisy sine signal, and continue a filter chunk by chunk.

Problem: a sampled signal ``sin(t)`` carries additive Gaussian noise. The lesson reduces the
noise with Spencer smoothing and with a first-order low-pass filter, estimates the derivative
``cos(t)`` with and without a filter, and shows two filter details: a chunked run that equals
the complete run, and the two policies for a time constant below the sample interval.

Assumptions: the time grid holds ``t_k = k * time_step`` for ``k = 0, 1, ..., K`` with
``K = floor(end_time / time_step + 1e-9)``, so the last time can be smaller than
``end_time``. The noise is ``noise_standard_deviation`` times standard normal values from one
seeded generator, one value per time.

A call of :func:`run`, and also direct execution, prints the root-mean-square (RMS) errors of
the noisy, smoothed, and filtered signals against ``sin(t)`` and of the raw and filtered
derivatives against ``cos(t)``. It prints whether the chunked filter equals the complete run,
the clamped time constant beside the largest sample interval, the message of the ``"error"``
policy, and the two final filter states. It records this console output in a new
``RESULTS/signal_filtering/<timestamp>`` folder below the current folder and saves two
figures, ``signal_smoothing.png`` and ``signal_derivative.png``. Then it shows the figures
and waits until their windows close. ``results_folder=None``, or the script option
``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, shows no window.
``keep_figures=True`` keeps the figures open after the call for interactive inspection.

Theory: differentiation amplifies rapid noise, because a finite difference divides a noise
difference by a small time step. Near the ends of the signal, the seven-point stencil is
one-sided; its weights are larger, so the noise grows most there. A derivative filter limits
this amplification. Spencer
smoothing and a first-order low-pass filter weight the samples differently. Spencer
smoothing is a symmetric 15-point weighted average: it reduces the noise with little delay.
The low-pass filter solves ``tau * y' + y = signal`` from the past samples only, so its
output lags the signal by about its time constant ``tau``. A filter state (the last output,
input, time, and effective time constant) continues the recurrence in a later chunk of the
signal, so a chunked run equals the complete run. The default ``"clamp"`` policy raises a
time constant below the largest sample interval to that interval. This keeps the weight of
the previous output in the recurrence at or above 1/3, so the step response does not
alternate in sign. The ``"error"`` policy refuses such a time constant instead.
"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.numdiff import signal_derivative
from designoptpy.core.signal import (
    FilterState,
    derivative_with_low_pass_filter,
    low_pass_filter_first_order,
    spencer_smoothing,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

MAXIMUM_TIMES = 1_000_000
"""Largest number of grid times; a memory guard of the lesson (8 MB per float64 array)."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SignalFilteringComparison(ImmutableArrayRecord):
    """Signals, derivative estimates, filter states, and policy outcomes of the lesson.

    Attributes
    ----------
    times : numpy.ndarray of shape (n_times,)
        Grid times ``k * time_step``.
    signal : numpy.ndarray of shape (n_times,)
        Noise-free signal ``sin(t)``.
    noisy_signal : numpy.ndarray of shape (n_times,)
        Signal plus scaled standard normal noise.
    smoothed_signal : numpy.ndarray of shape (n_times,)
        Spencer smoothing of the noisy signal.
    filtered_signal : numpy.ndarray of shape (n_times,)
        First-order low-pass filter of the noisy signal.
    derivative : numpy.ndarray of shape (n_times,)
        Analytic derivative ``cos(t)``.
    raw_derivative : numpy.ndarray of shape (n_times,)
        Seven-point finite-difference derivative of the noisy signal.
    filtered_derivative : numpy.ndarray of shape (n_times,)
        Derivative filter of the noisy signal.
    filter_state : FilterState
        State of the low-pass filter after the last sample.
    derivative_state : FilterState
        State of the derivative filter after the last sample.
    chunked_filtered_signal : numpy.ndarray of shape (n_times,)
        Low-pass filter applied to the first and the second half of the samples, the second
        half continued from the state of the first.
    clamped_time_constant : float
        Effective time constant of the ``"clamp"`` policy for the request ``time_step / 10``;
        the largest sample interval.
    time_constant_policy_error : str
        Message of the ``ValueError`` of the ``"error"`` policy for the same request; empty if
        no error was raised.
    """

    times: FloatArray
    signal: FloatArray
    noisy_signal: FloatArray
    smoothed_signal: FloatArray
    filtered_signal: FloatArray
    derivative: FloatArray
    raw_derivative: FloatArray
    filtered_derivative: FloatArray
    filter_state: FilterState
    derivative_state: FilterState
    chunked_filtered_signal: FloatArray
    clamped_time_constant: float
    time_constant_policy_error: str


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    time_step: float = 0.01,
    end_time: float = 2 * math.pi,
    filter_time_constant: float = 0.1,
    noise_standard_deviation: float = 0.01,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> SignalFilteringComparison:
    """Filter and differentiate a noisy sine signal, print the comparison, and draw it.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Random generator, integer seed, or None for fresh operating-system entropy.
        ``numpy.random.default_rng`` converts it once; it draws one standard normal value per
        time. A supplied generator advances. NumPy's global random state is never used.
    time_step : float, default=0.01
        Grid spacing; a positive finite number.
    end_time : float, default=2*pi
        End of the grid; a positive finite number. The last grid time is at most this value.
    filter_time_constant : float, default=0.1
        Requested time constant of both filters; a positive finite number. The ``"clamp"``
        policy raises a value below the largest sample interval to that interval.
    noise_standard_deviation : float, default=0.01
        Standard deviation of the additive noise; a nonnegative finite number. Zero gives
        the noise-free signal.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/signal_filtering/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figures
        ``signal_smoothing.png`` and ``signal_derivative.png``. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    SignalFilteringComparison
        Signals, derivative estimates, filter states, the chunked run, and the policy outcomes.

    Raises
    ------
    TypeError
        If a scalar is not a real number (a Boolean is rejected), ``rng`` is not a
        generator, a seed, or None, or ``show_figures`` or ``keep_figures`` is not a Boolean.
    ValueError
        If ``time_step``, ``end_time``, or ``filter_time_constant`` is not positive and
        finite, ``noise_standard_deviation`` is not nonnegative and finite, the grid holds
        fewer than nine or more than 1,000,000 times, or ``rng`` is an invalid seed. These
        checks run before the run folder is created.

    Notes
    -----
    Spencer smoothing needs at least nine samples. The chunk split is
    ``floor(n_times / 2)``; the first chunk requests the effective time constant of the
    complete run, so both chunks use the same dynamics as the complete run. With the
    defaults, the RMS errors are about 0.0101 (noisy), 0.0045 (smoothed), 0.0687 (filtered,
    mostly lag), 1.42 (raw derivative), and 0.188 (filtered derivative). A figure that fails
    to draw or save is closed before the error propagates.
    """
    time_step = _finite_number(time_step, "time_step", allow_zero=False)
    end_time = _finite_number(end_time, "end_time", allow_zero=False)
    filter_time_constant = _finite_number(
        filter_time_constant, "filter_time_constant", allow_zero=False
    )
    noise_standard_deviation = _finite_number(
        noise_standard_deviation, "noise_standard_deviation", allow_zero=True
    )
    times = _time_grid(time_step, end_time)
    if times.size < 9:
        raise ValueError("the time grid needs at least nine times for Spencer smoothing")
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("signal_filtering", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            f"{times.size} times from 0 to {times[-1]:g}; noise standard deviation "
            f"{noise_standard_deviation:g}; filter time constant {filter_time_constant:g}",
            flush=True,
        )
        signal = np.sin(times)
        derivative = np.cos(times)
        noisy = signal + noise_standard_deviation * generator.standard_normal(times.size)
        smoothed = spencer_smoothing(noisy)
        filtered, filter_state = low_pass_filter_first_order(
            noisy, times, filter_time_constant, return_state=True
        )
        # Seven-point stencils: centered inside the signal, shifted at its ends.
        raw_derivative = signal_derivative(noisy, times, 1, 7)
        filtered_derivative, derivative_state = derivative_with_low_pass_filter(
            noisy, times, filter_time_constant, return_state=True
        )
        print("RMS error against sin(t):", flush=True)
        for name, values in (
            ("noisy signal", noisy),
            ("Spencer smoothing", smoothed),
            ("low-pass filter", filtered),
        ):
            print(f"  {name:>28}: {_rms(values - signal):.4g}", flush=True)
        print("RMS error against cos(t):", flush=True)
        for name, values in (
            ("finite-difference derivative", raw_derivative),
            ("filtered derivative", filtered_derivative),
        ):
            print(f"  {name:>28}: {_rms(values - derivative):.4g}", flush=True)
        # Chunked run: the first chunk requests the effective constant of the complete run,
        # and the second chunk continues from the state of the first.
        split = times.size // 2
        first, first_state = low_pass_filter_first_order(
            noisy[:split], times[:split], filter_state.time_constant, return_state=True
        )
        second = low_pass_filter_first_order(
            noisy[split:], times[split:], filter_state.time_constant, continuation=first_state
        )
        chunked = np.concatenate((first, second))
        difference = float(np.max(np.abs(chunked - filtered)))
        print(
            f"Chunked filter ({split} + {times.size - split} samples) equals the complete run: "
            f"{bool(np.array_equal(chunked, filtered))} (largest difference {difference:g})",
            flush=True,
        )
        # Both policies receive a request ten times smaller than the sample interval.
        requested = time_step / 10.0
        _, clamp_state = low_pass_filter_first_order(noisy, times, requested, return_state=True)
        largest_interval = float(np.max(np.diff(times)))
        print(
            f"Policy 'clamp': request {requested:g}, effective time constant "
            f"{clamp_state.time_constant!r}, largest sample interval {largest_interval!r}",
            flush=True,
        )
        policy_error = ""
        try:
            low_pass_filter_first_order(noisy, times, requested, time_constant_policy="error")
        except ValueError as error:
            policy_error = str(error)
        print(f"Policy 'error': {policy_error or 'no error'}", flush=True)
        for name, state in (("Low-pass", filter_state), ("Derivative", derivative_state)):
            print(
                f"{name} filter state: value {state.value:.6g}, signal value "
                f"{state.signal_value:.6g}, time {state.time:g}, time constant "
                f"{state.time_constant:g}",
                flush=True,
            )
        comparison = SignalFilteringComparison(
            times=times,
            signal=signal,
            noisy_signal=noisy,
            smoothed_signal=smoothed,
            filtered_signal=filtered,
            derivative=derivative,
            raw_derivative=raw_derivative,
            filtered_derivative=filtered_derivative,
            filter_state=filter_state,
            derivative_state=derivative_state,
            chunked_filtered_signal=chunked,
            clamped_time_constant=clamp_state.time_constant,
            time_constant_policy_error=policy_error,
        )
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing a figure before the show
            # step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    for stem, draw in (
                        ("signal_smoothing", _draw_smoothing),
                        ("signal_derivative", _draw_derivative),
                    ):
                        figure = plt.figure(figsize=figure_size("landscape"))
                        figures.append(figure)
                        draw(figure.subplots(), comparison)
                        if archive is not None:
                            assert archive.path is not None
                            save_figure(figure, archive.path / f"{stem}.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return comparison


def _finite_number(value: object, name: str, *, allow_zero: bool) -> float:
    """Return a positive (or nonnegative) finite real number as a built-in float.

    Parameters
    ----------
    value : object
        Candidate value. A Boolean is not a number here.
    name : str
        Keyword name for the error message.
    allow_zero : bool
        Accept zero (a nonnegative number) when True; require a positive number otherwise.

    Returns
    -------
    float
        ``float(value)``, in ``[0, +inf)`` or ``(0, +inf)``.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not finite or lies below its domain.
    """
    requirement = "a nonnegative finite number" if allow_zero else "a positive finite number"
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be {requirement}; received {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or (number == 0.0 and not allow_zero):
        raise ValueError(f"{name} must be {requirement}; received {number!r}")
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


def _rms(values: FloatArray) -> float:
    """Return the root mean square ``sqrt(mean(values^2))``.

    Parameters
    ----------
    values : numpy.ndarray
        Finite error values.

    Returns
    -------
    float
        Nonnegative root mean square.
    """
    return float(np.sqrt(np.mean(values**2)))


def _draw_smoothing(axes: Axes, comparison: SignalFilteringComparison) -> None:
    """Draw the signal, the noisy signal, Spencer smoothing, and the low-pass filter.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    comparison : SignalFilteringComparison
        Result to draw.

    Returns
    -------
    None
        The function adds four lines, the axis labels, the legend, and the title.

    Notes
    -----
    The noise-free signal is the grey dashed reference. The noisy signal is a thin line, so
    the smoothed and filtered lines stay visible on top of it.
    """
    from designoptpy.core.plotting.style import NEUTRAL_COLOR, item_color

    times = comparison.times
    # The reference is listed first in the legend and drawn on top of the other lines.
    axes.plot(
        times,
        comparison.signal,
        linestyle="--",
        color=NEUTRAL_COLOR,
        zorder=3,
        label="signal sin(t)",
    )
    axes.plot(
        times, comparison.noisy_signal, color=item_color(0), linewidth=0.6, label="noisy signal"
    )
    axes.plot(times, comparison.smoothed_signal, color=item_color(1), label="Spencer smoothing")
    axes.plot(times, comparison.filtered_signal, color=item_color(2), label="low-pass filter")
    axes.grid(True)
    axes.set_xlabel("time")
    axes.set_ylabel("signal")
    axes.legend()
    axes.set_title("Smoothing and low-pass filtering of a noisy signal")


def _draw_derivative(axes: Axes, comparison: SignalFilteringComparison) -> None:
    """Draw the analytic derivative, the finite-difference derivative, and the filtered one.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    comparison : SignalFilteringComparison
        Result to draw.

    Returns
    -------
    None
        The function adds three lines, the axis labels, the legend, and the title.

    Notes
    -----
    The analytic derivative is the grey dashed reference. The finite-difference derivative is
    a thin line, because its noise covers a wide band.
    """
    from designoptpy.core.plotting.style import NEUTRAL_COLOR, item_color

    times = comparison.times
    # The reference is listed first in the legend and drawn on top of the other lines.
    axes.plot(
        times,
        comparison.derivative,
        linestyle="--",
        color=NEUTRAL_COLOR,
        zorder=3,
        label="analytic derivative cos(t)",
    )
    axes.plot(
        times,
        comparison.raw_derivative,
        color=item_color(0),
        linewidth=0.6,
        label="finite-difference derivative",
    )
    axes.plot(
        times, comparison.filtered_derivative, color=item_color(1), label="filtered derivative"
    )
    axes.grid(True)
    axes.set_xlabel("time")
    axes.set_ylabel("derivative")
    axes.legend()
    axes.set_title("Derivative of a noisy signal with and without a filter")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Smooth, filter, and differentiate a noisy sine signal, record the run below "
            "RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
