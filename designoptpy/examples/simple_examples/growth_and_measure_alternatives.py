# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare growth-rate models and box measures of box solution space optimization on an ellipse.

Run from designoptpy with ``python examples/simple_examples/growth_and_measure_alternatives.py``.

Problem. Two design variables lie in ``[-1.5, 1.5]^2``. A design is good when
``x1^2 + 4 x2^2 <= 1``: the performance deficit is ``x1^2 + 4 x2^2 - 1``, and no physical
feasibility requirement exists. The good designs fill an ellipse with the semi-axes 1 and 0.5.
Box solution space optimization (SSO) starts from the design ``[0, 0]``.

Analytic references. The inscribed axis-aligned box with the largest area has the half-widths
``a = 1/sqrt(2)`` and ``b = 1/(2 sqrt(2))``, from maximizing ``4ab`` subject to
``a^2 + 4b^2 = 1``: widths ``sqrt(2) = 1.414`` and ``sqrt(2)/2 = 0.707``, area 1. The inscribed
square with the largest smallest width has the half-width ``s`` with ``s^2 + 4 s^2 = 1``:
width ``2/sqrt(5) = 0.894``, area 0.8.

Steps. The lesson runs box SSO four times. Each run starts from the same random stream state,
so the first batch of every run evaluates the same designs. Each run changes one setting of the
defaults:

- ``"volume"``: default growth model and volume measure (no change).
- ``"volume-conservative"``: conservative volume growth model
  (``growth_adaptation=growth_rate_adaptation_volume_conservative``).
- ``"linear"``: linear purity growth model (``growth_adaptation=growth_rate_adaptation_linear``).
- ``"minimum-length"``: smallest-width measure (``measure=box_measure_minimum_length``).

Every run takes 50 samples per iteration, 10 exploration and 10 consolidation iterations, and
writes only WARNING records (``logging_level="warning"``).

Theory. The notation follows the growth-adaptation policies: ``p`` is the sampled purity (the
fraction of acceptable samples), ``t`` the target purity, ``d`` the dimension, ``a`` the
estimated acceptable fraction of the added volume, ``m`` the minimum growth exponent, and
``e = d - (d - m) a`` the growth exponent.

- Exploration grows the accepted box on every face by the growth rate times the domain width.
  After an accepted batch, the growth-rate update multiplies the rate by a factor from ``p``
  and ``t``. ``a`` only sets the exponent ``e``. Every run uses the policy default ``m = 1``,
  so ``e = 2 - a`` here. The volume policies take ``minimum_growth_exponent`` as a keyword; pass
  another value with :func:`functools.partial`.
- Volume model (default): factor ``((p (1 - t)) / (t (1 - p)))^(1/e)``. It compares the ratio of
  accepted to rejected volume with its target ratio.
- Conservative volume model: factor ``((1 - t) / (1 - p))^(1/e)``, the volume factor divided by
  ``(p/t)^(1/e)``. For ``t < p < 1`` it increases the rate less than the volume model; for
  ``p < t`` it decreases the rate less.
- Linear model: factor ``p / t``. It ignores the dimension and the added-volume evidence.
- The measure function ranks trimming alternatives and reports measures. The volume measure
  maximizes the area times the useful fraction. The smallest-width measure maximizes the
  smallest width, so it prefers a balanced box with a smaller area. It is a length, not a
  volume.
- The growth-rate update never uses the configured measure: box runs estimate ``a`` from
  normalized geometric volumes, because the update formula assumes that purity times volume
  estimates the acceptable volume. A changed measure therefore changes trimming decisions and
  reported measures, not the growth formula.

Limit. Every result is sampled evidence of a finite run. ``inside_ellipse`` is an exact check
of the returned box, but the search does not certify the box. Validate a box with independent
samples before use.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
the problem, one progress line for each search, a table of the returned boxes, the exploration
growth rates, and the analytic references. It records the console output and saves the
Portable Network Graphics (PNG) figure ``growth_and_measure_alternatives.png`` in a new
``RESULTS/growth_and_measure_alternatives/<timestamp>`` folder below the current folder. The
figure shows the growth rates of each run and the returned boxes over the ellipse. Then it shows
the figure and waits until its window closes. ``results_folder=None``, or the script option
``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, opens no window.

Interactive path. Import the module and call :func:`compare_alternatives` without a figure:

>>> from examples.simple_examples.growth_and_measure_alternatives import compare_alternatives
>>> runs = compare_alternatives(number_samples=200, rng=2)  # doctest: +SKIP

Change the sample count or the seed, and watch which conclusions remain: does the
smallest-width run still return the most balanced box, and does every box still leave the
ellipse at a corner? Compare ``runs[i].growth_rates`` between the growth models, and draw the
runs with :func:`draw_alternatives`.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    OptimizationPhase,
    box_measure_minimum_length,
    growth_rate_adaptation_linear,
    growth_rate_adaptation_volume_conservative,
    optimize_box,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.figure import Figure

#: ``(name, description)`` of each run, in run order.
ALTERNATIVES: Final[tuple[tuple[str, str], ...]] = (
    ("volume", "default growth model and volume measure"),
    ("volume-conservative", "conservative volume growth model"),
    ("linear", "linear purity growth model"),
    ("minimum-length", "smallest-width measure"),
)

#: Widths of the inscribed axis-aligned box with the largest area (area 1).
LARGEST_BOX_WIDTHS: Final = (math.sqrt(2.0), math.sqrt(2.0) / 2.0)

#: Width of the inscribed square with the largest smallest width (area 0.8).
LARGEST_SQUARE_WIDTH: Final = 2.0 / math.sqrt(5.0)

#: Design space of the lesson.
DESIGN_SPACE: Final = Box(np.full(2, -1.5), np.full(2, 1.5))


def ellipse_deficit(designs: FloatArray) -> tuple[FloatArray]:
    """Return the performance deficit ``x1^2 + 4 x2^2 - 1`` of each design.

    Parameters
    ----------
    designs : FloatArray
        Finite designs of shape ``(n, 2)``, one design per row.

    Returns
    -------
    tuple of FloatArray
        One deficit matrix of shape ``(n, 1)``. A deficit at or below zero marks a good design,
        inside the ellipse with the semi-axes 1 and 0.5.
    """
    deficit = designs[:, 0] ** 2 + 4.0 * designs[:, 1] ** 2 - 1.0
    return (deficit.reshape(-1, 1),)


@dataclass(frozen=True, slots=True, eq=False)
class AlternativeRun(ImmutableArrayRecord):
    """Store one box SSO run of the comparison and the geometry of its returned box.

    Attributes
    ----------
    name : str
        Run name of :data:`ALTERNATIVES`.
    description : str
        Run description of :data:`ALTERNATIVES`.
    result : BoxOptimizationResult
        Borrowed result of :func:`~designoptpy.sso.optimize_box`. Each iteration record holds
        its evaluated samples (``save_evaluated_samples=True``).
    area : float
        Product of the widths of the returned box.
    minimum_width : float
        Smallest width of the returned box.
    growth_rates : FloatArray
        Growth rate of every exploration record, in iteration order.
    inside_ellipse : bool
        True when all four corners of the returned box satisfy ``x1^2 + 4 x2^2 <= 1``. The
        ellipse is convex and the box is the convex hull of its corners, so this check is exact
        for the whole box.
    """

    name: str
    description: str
    result: BoxOptimizationResult
    area: float
    minimum_width: float
    growth_rates: FloatArray
    inside_ellipse: bool


def _checked_counts(
    number_samples: object,
    maximum_exploration_iterations: object,
    maximum_consolidation_iterations: object,
) -> tuple[int, int, int]:
    """Return the three run counts after their checks.

    Parameters
    ----------
    number_samples : object
        Candidate samples per iteration, an integer of at least 1.
    maximum_exploration_iterations : object
        Candidate exploration iterations, an integer of at least 1.
    maximum_consolidation_iterations : object
        Candidate consolidation iterations, an integer of at least 0.

    Returns
    -------
    tuple of int
        The three counts as built-in integers, in parameter order.

    Raises
    ------
    TypeError
        If a count is not an integer (a Boolean or a float is not a count).
    ValueError
        If a count lies below its minimum.
    """
    return (
        validate_integer(number_samples, "number_samples", minimum=1),
        validate_integer(
            maximum_exploration_iterations, "maximum_exploration_iterations", minimum=1
        ),
        validate_integer(
            maximum_consolidation_iterations, "maximum_consolidation_iterations", minimum=0
        ),
    )


def compare_alternatives(
    *,
    number_samples: int = 50,
    maximum_exploration_iterations: int = 10,
    maximum_consolidation_iterations: int = 10,
    rng: np.random.Generator | int | None = 1,
) -> tuple[AlternativeRun, ...]:
    """Run box SSO on the ellipse problem with each growth model and box measure.

    The function prints one line that states the problem and the settings. It then runs
    :func:`~designoptpy.sso.optimize_box` once for each entry of :data:`ALTERNATIVES`, from the
    initial design ``[0, 0]`` in ``[-1.5, 1.5]^2``, and prints one progress line when each run
    finishes. It draws no figure and writes no file.

    Parameters
    ----------
    number_samples : int, default=50
        Samples per iteration, at least 1.
    maximum_exploration_iterations : int, default=10
        Exploration iterations of each run, at least 1.
    maximum_consolidation_iterations : int, default=10
        Consolidation iterations of each run, at least 0.
    rng : numpy.random.Generator, int, or None, default=1
        Source of the shared initial stream, converted once with ``numpy.random.default_rng``.
        Each run receives a copy of that generator, so all four runs start from the same state.
        A supplied Generator therefore does not advance. None draws fresh operating-system
        entropy once. NumPy's global random state stays unchanged.

    Returns
    -------
    tuple of AlternativeRun
        One run for each entry of :data:`ALTERNATIVES`, in that order.

    Raises
    ------
    TypeError
        If a count is not an integer.
    ValueError
        If a count lies below its minimum.
    RuntimeError
        If an exploration record has no growth rate. The library always records one, so this
        error marks a broken contract, never a zero rate.

    Notes
    -----
    Every run sets ``logging_level="warning"``, so the four searches write no INFO iteration
    record, also when the caller displays INFO records. Warnings, such as a rollback, still
    appear. ``save_evaluated_samples=True`` retains each evaluated batch and changes no result.
    It makes the shared start observable: ``result.iterations[0].evaluated_samples`` is equal
    in every run. The first growth rate cannot show it, because it is the initial rate 0.1 in
    every run.
    """
    samples, exploration, consolidation = _checked_counts(
        number_samples, maximum_exploration_iterations, maximum_consolidation_iterations
    )
    base = np.random.default_rng(rng)
    print(
        "Ellipse x1^2 + 4 x2^2 <= 1 in [-1.5, 1.5]^2 from [0, 0]: "
        f"{samples} samples per iteration, {exploration} exploration and {consolidation} "
        "consolidation iterations",
        flush=True,
    )
    common = BoxSsoOptions(
        number_samples=samples,
        maximum_exploration_iterations=exploration,
        maximum_consolidation_iterations=consolidation,
        logging_level="warning",
        save_evaluated_samples=True,
    )
    # Each run changes one setting of the defaults.
    variants = {
        "volume": common,
        "volume-conservative": replace(
            common, growth_adaptation=growth_rate_adaptation_volume_conservative
        ),
        "linear": replace(common, growth_adaptation=growth_rate_adaptation_linear),
        "minimum-length": replace(common, measure=box_measure_minimum_length),
    }
    runs: list[AlternativeRun] = []
    for index, (name, description) in enumerate(ALTERNATIVES):
        options = variants[name]
        start = time.perf_counter()
        result = optimize_box(
            ellipse_deficit, np.zeros(2), DESIGN_SPACE, options=options, rng=copy_generator(base)
        )
        seconds = time.perf_counter() - start
        print(
            f"Run {index + 1} of {len(ALTERNATIVES)}, {name} ({description}): "
            f"{result.termination_reason.value} in {seconds:.2f} s",
            flush=True,
        )
        rates: list[float] = []
        for record in result.iterations:
            if record.phase == OptimizationPhase.EXPLORATION:
                if record.growth_rate is None:
                    raise RuntimeError(f"exploration record of run {name} has no growth rate")
                rates.append(record.growth_rate)
        box = result.candidate_box
        lengths = box.lengths
        # The four corners in the order lower-left, lower-right, upper-right, upper-left.
        corners = np.array(
            [
                [box.lower[0], box.lower[1]],
                [box.upper[0], box.lower[1]],
                [box.upper[0], box.upper[1]],
                [box.lower[0], box.upper[1]],
            ]
        )
        runs.append(
            AlternativeRun(
                name=name,
                description=description,
                result=result,
                area=float(np.prod(lengths)),
                minimum_width=float(np.min(lengths)),
                growth_rates=np.array(rates, dtype=float),
                inside_ellipse=bool(np.all(ellipse_deficit(corners)[0] <= 0.0)),
            )
        )
    return tuple(runs)


def _print_runs(runs: Sequence[AlternativeRun]) -> None:
    """Print the table of returned boxes, the growth rates, and the analytic references.

    Parameters
    ----------
    runs : sequence of AlternativeRun
        Runs of :func:`compare_alternatives`.

    Returns
    -------
    None
        No return value. The function prints to standard output with ``flush=True``.
    """

    def interval(lower: float, upper: float) -> str:
        """Return ``[lower, upper]`` with three decimals.

        Parameters
        ----------
        lower, upper : float
            Finite interval bounds.

        Returns
        -------
        str
            Bracketed interval text.
        """
        return f"[{lower:.3f}, {upper:.3f}]"

    print(
        f"{'name':<22}{'termination':<24}{'x1 interval':<19}{'x2 interval':<19}{'area':<7}"
        f"{'minimum width':<15}inside ellipse",
        flush=True,
    )
    for item in runs:
        box = item.result.candidate_box
        print(
            f"{item.name:<22}{item.result.termination_reason.value:<24}"
            f"{interval(box.lower[0], box.upper[0]):<19}"
            f"{interval(box.lower[1], box.upper[1]):<19}"
            f"{item.area:<7.3f}{item.minimum_width:<15.3f}"
            f"{'yes' if item.inside_ellipse else 'no'}",
            flush=True,
        )
    print("Exploration growth rates:", flush=True)
    for item in runs:
        rates = " ".join(f"{rate:.3f}" for rate in item.growth_rates)
        print(f"  {item.name}: {rates}", flush=True)
    box_widths = LARGEST_BOX_WIDTHS
    print(
        "Analytic references: largest-area inscribed box widths "
        f"{box_widths[0]:.3f} and {box_widths[1]:.3f}, area {box_widths[0] * box_widths[1]:.3f}; "
        f"inscribed square width {LARGEST_SQUARE_WIDTH:.3f}, "
        f"area {LARGEST_SQUARE_WIDTH**2:.3f}",
        flush=True,
    )


def draw_alternatives(runs: Sequence[AlternativeRun]) -> Figure:
    """Draw the exploration growth rates and the returned boxes of the runs.

    The left panel draws the growth rates of each run against the one-based exploration
    iteration. The right panel draws the ellipse boundary and each returned box as a closed
    outline. Run ``i`` takes the item color ``i`` and the line style ``i``, the second cue
    that keeps the runs apart without color. One legend above the panels names each run and
    the ellipse.

    Parameters
    ----------
    runs : sequence of AlternativeRun
        Runs of :func:`compare_alternatives`; at most four, one for each item color.

    Returns
    -------
    Figure
        Pyplot figure with two panels. Pyplot keeps the figure until
        ``matplotlib.pyplot.close(figure)``.

    Raises
    ------
    ValueError
        If ``runs`` holds more than four runs.

    Notes
    -----
    The function draws inside ``matplotlib.pyplot.rc_context(figure_style())``, the look of
    the library views. A light item color (cyan and yellow) draws its line, its outline, and
    its marker edges in a darker shade, so the line stays visible on white. The box panel has
    equal axis scales, so the ellipse keeps its shape. A figure that fails to draw is closed
    before the error propagates.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import (
        ITEM_COLORS,
        ITEM_LINESTYLES,
        NEUTRAL_COLOR,
        darker_color,
        figure_style,
        is_light_color,
    )

    if len(runs) > len(ITEM_COLORS):
        raise ValueError("draw_alternatives draws at most four runs")
    with plt.rc_context(figure_style()):
        figure = plt.figure(figsize=(10.0, 4.6))
        try:
            rates_axes, boxes_axes = figure.subplots(1, 2)
            angles = np.linspace(0.0, 2.0 * np.pi, 200)
            boxes_axes.plot(
                np.cos(angles),
                0.5 * np.sin(angles),
                color=NEUTRAL_COLOR,
                label="$x_1^2 + 4 x_2^2 = 1$",
            )
            for index, item in enumerate(runs):
                color = ITEM_COLORS[index]
                # A light item color gets the darker shade of the core geometry views.
                edge = darker_color(color, 0.75) if is_light_color(color) else color
                style = ITEM_LINESTYLES[index]
                iterations = np.arange(1, item.growth_rates.size + 1)
                rates_axes.plot(
                    iterations,
                    item.growth_rates,
                    color=edge,
                    linestyle=style,
                    marker=".",
                    markersize=9,
                    markerfacecolor=color,
                    markeredgecolor=edge,
                    label=item.name,
                )
                box = item.result.candidate_box
                outline = np.array(
                    [
                        [box.lower[0], box.lower[1]],
                        [box.upper[0], box.lower[1]],
                        [box.upper[0], box.upper[1]],
                        [box.lower[0], box.upper[1]],
                        [box.lower[0], box.lower[1]],
                    ]
                )
                boxes_axes.plot(
                    outline[:, 0],
                    outline[:, 1],
                    color=edge,
                    linestyle=style,
                    linewidth=1.6,
                    label=item.name,
                )
            rates_axes.set_xlabel("exploration iteration")
            rates_axes.set_ylabel("growth rate")
            rates_axes.set_title("Exploration growth rates")
            boxes_axes.set_aspect("equal")
            boxes_axes.set_xlim(-1.2, 1.2)
            boxes_axes.set_ylim(-0.75, 0.75)
            boxes_axes.set_xlabel("$x_{1}$")
            boxes_axes.set_ylabel("$x_{2}$")
            boxes_axes.set_title("Returned boxes")
            # Each label once: the run lines of the left panel (with their markers), then the
            # ellipse of the right panel.
            handles: dict[str, Artist] = {}
            for axes in (rates_axes, boxes_axes):
                for handle, label in zip(*axes.get_legend_handles_labels(), strict=True):
                    handles.setdefault(label, handle)
            figure.legend(
                list(handles.values()),
                list(handles),
                loc="outside upper center",
                ncols=len(handles),
            )
        except BaseException:
            plt.close(figure)
            raise
    return figure


def run(
    *,
    number_samples: int = 50,
    maximum_exploration_iterations: int = 10,
    maximum_consolidation_iterations: int = 10,
    rng: np.random.Generator | int | None = 1,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[AlternativeRun, ...]:
    """Compare the growth models and box measures, print the results, and draw one figure.

    The function calls :func:`compare_alternatives`, prints a table of the returned boxes, the
    exploration growth rates of each run, and the analytic references, and draws the figure of
    :func:`draw_alternatives`.

    Parameters
    ----------
    number_samples : int, default=50
        Samples per iteration, at least 1.
    maximum_exploration_iterations : int, default=10
        Exploration iterations of each run, at least 1.
    maximum_consolidation_iterations : int, default=10
        Consolidation iterations of each run, at least 0.
    rng : numpy.random.Generator, int, or None, default=1
        Source of the shared initial stream (see :func:`compare_alternatives`). A supplied
        Generator does not advance. NumPy's global random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/growth_and_measure_alternatives/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) file ``growth_and_measure_alternatives.png``. None writes no
        file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    tuple of AlternativeRun
        The four runs, in the order of :data:`ALTERNATIVES`.

    Raises
    ------
    TypeError
        If a count is not an integer, or ``rng`` has a type that
        ``numpy.random.default_rng`` rejects.
    ValueError
        If a count lies below its minimum, or ``numpy.random.default_rng`` rejects the value
        of ``rng``.
    RuntimeError
        If an exploration record has no growth rate (see :func:`compare_alternatives`).

    Notes
    -----
    Every input check runs before the run folder is created. The default run prints, for
    example (DesignOptPy, seed 1)::

        name                  termination             x1 interval        x2 interval        area   minimum width  inside ellipse
        volume                consolidation-complete  [-0.842, 0.875]    [-0.327, 0.354]    1.169  0.681          no

    The returned box of the volume run is larger than the largest inscribed box (area 1), so it
    holds bad designs near its corners that the finite samples did not reveal. The figure is
    shown only after the run folder closes, because the open run folder copies the console
    output of the whole process. A figure that fails to draw or save is closed before the
    error propagates.
    """  # noqa: E501
    _checked_counts(
        number_samples, maximum_exploration_iterations, maximum_consolidation_iterations
    )
    base = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("growth_and_measure_alternatives", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        runs = compare_alternatives(
            number_samples=number_samples,
            maximum_exploration_iterations=maximum_exploration_iterations,
            maximum_consolidation_iterations=maximum_consolidation_iterations,
            rng=base,
        )
        _print_runs(runs)
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also
            # with show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    figure = draw_alternatives(runs)
                    figures.append(figure)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "growth_and_measure_alternatives.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare growth-rate models and box measures of box solution space optimization, "
            "record the run below RESULTS in the current folder, and show one figure."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The four searches write only WARNING records (logging_level="warning"), so the script
    # displays warnings, such as a rollback, and nothing below them.
    logging.basicConfig(level=logging.WARNING)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
