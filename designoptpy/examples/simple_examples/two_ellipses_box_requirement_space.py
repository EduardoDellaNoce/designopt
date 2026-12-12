# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Search a box requirement space between two ellipses with a selectable requirement-space rule.

The problem has two design variables, ``x_1`` and ``x_2``. A design is good when it lies inside
the performance ellipse, physically feasible when it lies inside the physical feasibility
ellipse, and valid when both hold. The model ``two_ellipses_requirement_space`` of the adjacent
``geometric_models`` module returns one normalized measure per ellipse; a measure of at most one
means inside. :func:`run` searches a box requirement space with solution space optimization
(SSO) from the initial design ``(10, 6)``, which lies inside both ellipses.

A run prints the requirement-space rule, the box (one interval per variable), its area and
termination reason, and the elapsed time. It draws one figure, ``ellipses_and_box``: both
ellipses, the box, and the initial design. It also draws the usual SSO metric views of the
search, one figure per metric over the iterations. By default the run records the console output,
the figures as PNG files, and ``Results.json``, the settings with the box, its area, and the
termination reason, in a new ``RESULTS/two_ellipses_box_requirement_space/<timestamp>`` folder
below the current folder, and shows the figures after the run folder closes.
``results_folder=None`` writes no file, ``show_figures=False`` opens no window, and
``keep_figures=True`` keeps the figures open after the call. Direct execution runs the default
lesson; ``--no-save`` and ``--no-show`` turn off the run folder and the windows. Importing the
module runs no search.

Theory:

1. Ellipse measure. For an ellipse with center ``v``, semi-axes ``a`` and ``b``, and the
   counterclockwise rotation ``theta``, the measure of a design ``x`` is
   ``m(x) = (u_1/a)**2 + (u_2/b)**2``, with ``u`` the vector ``x - v`` rotated by ``-theta``.
   A semi-axis is the distance from the center to the boundary along one principal direction.
   The design lies inside when ``m(x) <= 1``. Both requirements therefore have the lower limit
   ``-inf`` and the upper limit 1.
2. Requirement spaces. A requirement-space rule decides which sampled designs the search
   accepts and which it counts as useful (G good, F physically feasible):

   ========  ==============================  ======================
   Rule      Accepted                        Useful
   ========  ==============================  ======================
   Omega0    G                               every design
   Omega1    G and F                         every design
   Omega2    G                               F
   Omega3    G or not F                      F
   ========  ==============================  ======================

   This lesson uses Omega2 by default: it accepts every good sample and counts only physically
   feasible samples as useful, so the box can hold physically infeasible designs. The component
   lesson ``two_ellipses_component_requirement_space`` uses Omega1 by default. The two lessons
   use different rules, so their region sizes do not compare the methods alone.
3. Box search. SSO samples designs in a candidate box, grows and trims it in the exploration
   phase, and only trims it in the consolidation phase. Leanness, a final trim of the regions
   without useful samples, runs only at the end (``end-only``).

Limits. The box comes from finite samples and certifies nothing; a smaller budget can give a
smaller or less pure box.

Interactive path. Compare the rules with the same seed, then try a fast first run::

    from examples.simple_examples.two_ellipses_box_requirement_space import run

    omega1 = run(requirement_space="Omega1")
    quick = run(iterations_per_phase=5, number_samples=100, results_folder=None)
    quick.result.candidate_box
"""

from __future__ import annotations

import argparse
import functools
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.evaluation import RequirementSpace
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    LeannessPolicy,
    MappingEvaluator,
    optimize_box,
)

if TYPE_CHECKING or __package__:
    from .geometric_models import two_ellipses_requirement_space
else:
    from geometric_models import two_ellipses_requirement_space

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

#: Words of each requirement-space rule: the designs that the search accepts, then the
#: designs that it counts as useful.
REQUIREMENT_SPACE_RULES: Final[dict[RequirementSpace, tuple[str, str]]] = {
    RequirementSpace.OMEGA_0: ("good", "every design"),
    RequirementSpace.OMEGA_1: ("good and physically feasible", "every design"),
    RequirementSpace.OMEGA_2: ("good", "physically feasible"),
    RequirementSpace.OMEGA_3: ("good or physically infeasible", "physically feasible"),
}
_ELLIPSE_FORMAT: Final[str] = (
    "five finite values [center_x, center_y, semi_axis_1, semi_axis_2, rotation] with "
    "positive semi-axes"
)


@dataclass(frozen=True, slots=True, eq=False)
class TwoEllipsesBoxRun(ImmutableArrayRecord):
    """Store one run of the two-ellipse box lesson.

    Attributes
    ----------
    ellipses : ndarray of shape (2, 5)
        Performance ellipse row, then physical feasibility ellipse row, each
        ``[center_x, center_y, semi_axis_1, semi_axis_2, rotation]`` (rotation in radians,
        counterclockwise).
    requirement_space : RequirementSpace
        Requirement-space rule of the search.
    design_space : Box
        Bounds of the two design variables.
    initial_design : ndarray of shape (2,)
        Start design of the search.
    result : BoxOptimizationResult
        Box search; ``result.candidate_box`` is the box requirement space.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall-clock time of the lesson, in seconds. It ends before the figure windows open.
    figures : tuple of matplotlib.figure.Figure
        Figures kept open after the call; empty when ``keep_figures`` is False.
    """

    ellipses: FloatArray
    requirement_space: RequirementSpace
    design_space: Box
    initial_design: FloatArray
    result: BoxOptimizationResult
    run_folder: Path | None
    elapsed_seconds: float
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def checked_two_ellipse_problem(
    *,
    performance_ellipse: ArrayLike,
    physical_feasibility_ellipse: ArrayLike,
    lower_bound: ArrayLike,
    upper_bound: ArrayLike,
    initial_design: ArrayLike,
) -> tuple[FloatArray, Box, FloatArray]:
    """Check the ellipses, the design space, and the initial design of a two-ellipse lesson.

    Parameters
    ----------
    performance_ellipse, physical_feasibility_ellipse : array_like of shape (5,)
        ``[center_x, center_y, semi_axis_1, semi_axis_2, rotation]``: finite values with
        positive semi-axes; rotation in radians, counterclockwise.
    lower_bound, upper_bound : array_like of shape (2,)
        Finite bounds of the two design variables with ``lower_bound < upper_bound``.
    initial_design : array_like of shape (2,)
        Finite start design inside the bounds.

    Returns
    -------
    ellipses : ndarray of shape (2, 5)
        Performance row, then physical feasibility row.
    design_space : Box
        Bounds of the design variables.
    initial : ndarray of shape (2,)
        Initial design.

    Raises
    ------
    ValueError
        If a value is not numeric, has the wrong shape, is not finite, or is outside its
        domain. The message names the keyword, for example ``"performance_ellipse must hold
        five finite values [center_x, center_y, semi_axis_1, semi_axis_2, rotation] with
        positive semi-axes"``.
    """
    rows = []
    for name, value in (
        ("performance_ellipse", performance_ellipse),
        ("physical_feasibility_ellipse", physical_feasibility_ellipse),
    ):
        row = _real_vector(name, value, 5, _ELLIPSE_FORMAT)
        if np.any(row[2:4] <= 0.0):
            raise ValueError(f"{name} must hold {_ELLIPSE_FORMAT}")
        rows.append(row)
    message = "two finite values with lower_bound < upper_bound"
    lower = _real_vector("lower_bound", lower_bound, 2, message)
    upper = _real_vector("upper_bound", upper_bound, 2, message)
    if np.any(lower >= upper):
        raise ValueError(f"lower_bound and upper_bound must hold {message}")
    initial = _real_vector("initial_design", initial_design, 2, "two finite values")
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("initial_design must lie inside the bounds")
    return np.vstack(rows), Box(lower, upper), initial


def plot_two_ellipses(axes: Axes, ellipses: FloatArray) -> list[Line2D]:
    """Add the outlines of the performance and the physical feasibility ellipse to ``axes``.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    ellipses : ndarray of shape (2, 5)
        Performance row, then physical feasibility row (see
        :func:`checked_two_ellipse_problem`).

    Returns
    -------
    list[matplotlib.lines.Line2D]
        Legend keys of the two outlines, in drawing order.

    Notes
    -----
    Both outlines take the neutral reference color, solid for performance and dashed for
    physical feasibility. Green and red mean good and bad designs only, so the outlines do
    not use them. A line keys each outline: a rectangle key reads as a filled region or a box.
    """
    from designoptpy.core.plotting.geometry import plot_ellipse_2d
    from designoptpy.core.plotting.style import NEUTRAL_COLOR

    keys = []
    for row, dashed, label in (
        (ellipses[0], False, "performance ellipse (good inside)"),
        (ellipses[1], True, "physical feasibility ellipse (physically feasible inside)"),
    ):
        plot_ellipse_2d(
            axes,
            row[:2],
            row[2:4],
            float(row[4]),
            fill=False,
            edgecolor=NEUTRAL_COLOR,
            linestyle="--" if dashed else "-",
            linewidth=1.4,
        )
        keys.append(line_key(NEUTRAL_COLOR, 1.4, label, dashed=dashed))
    return keys


def line_key(color: str, width: float, label: str, *, dashed: bool = False) -> Line2D:
    """Return a legend key line; a dashed key shows three whole dashes at the key length.

    Parameters
    ----------
    color : str
        Matplotlib color of the line.
    width : float
        Line width in points, positive.
    label : str
        Legend text.
    dashed : bool, default=False
        Whether the key is dashed. The default dash pattern would leave a short last dash.

    Returns
    -------
    matplotlib.lines.Line2D
        The key, not drawn in any axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D

    linestyle: Literal["-"] | tuple[float, tuple[float, float]] = "-"
    if dashed:
        # Three dashes and two gaps in the ratio 3.7 to 1.6 fill the key length.
        length = (
            float(plt.rcParams["legend.handlelength"])
            * FontProperties(size=plt.rcParams["legend.fontsize"]).get_size_in_points()
        )
        unit = length / (width * (3 * 3.7 + 2 * 1.6))
        linestyle = (0, (3.7 * unit, 1.6 * unit))
    return Line2D([], [], color=color, linewidth=width, linestyle=linestyle, label=label)


def finish_design_axes(axes: Axes, design_space: Box) -> None:
    """Show the design space of the lesson with one screen scale and one tick step on both axes.

    One scale keeps the true shape and rotation of the ellipses. One tick step keeps the grid
    cells square, so equal distances look equal. The step is the finer of the two automatic
    steps.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes of the ellipse figure.
    design_space : Box
        Two-dimensional design space; it gives the axis limits.
    """
    from matplotlib.ticker import MultipleLocator

    axes.set_xlim(design_space.lower[0], design_space.upper[0])
    axes.set_ylim(design_space.lower[1], design_space.upper[1])
    axes.set_aspect("equal")
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    axes.grid(True)
    steps = [
        float(np.diff(axis.get_major_locator().tick_values(*limits)).min())
        for axis, limits in ((axes.xaxis, axes.get_xlim()), (axes.yaxis, axes.get_ylim()))
    ]
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_locator(MultipleLocator(min(steps)))


def fit_figure_height(figure: Figure, axes: Axes) -> None:
    """Lower ``figure`` by the empty band that one scale on both axes leaves around ``axes``.

    The layout gives the axes a box that the equal scale does not fill. The axes move to the
    top of that box, under the legend, and the figure loses the unused height. The vertical
    layout padding is also smaller: the constrained layout adds it three times between a figure
    legend and the axes.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure with a layout engine, such as constrained layout.
    axes : matplotlib.axes.Axes
        Axes with one screen scale on both axes.
    """
    from matplotlib.layout_engine import ConstrainedLayoutEngine

    engine = figure.get_layout_engine()
    if engine is None:
        return
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(h_pad=0.03)
    axes.set_anchor("N")
    for _ in range(2):
        engine.execute(figure)
        axes.apply_aspect()
        unused = (
            axes.get_position(original=True).height - axes.get_position(original=False).height
        ) * figure.get_figheight()
        if unused > 0.01:
            figure.set_figheight(figure.get_figheight() - unused)


def run(
    *,
    performance_ellipse: ArrayLike = (11.0, 5.0, 7.0, 2.0, 1.8),
    physical_feasibility_ellipse: ArrayLike = (5.0, 6.0, 7.0, 2.0, 0.2),
    lower_bound: ArrayLike = (-2.0, -2.0),
    upper_bound: ArrayLike = (14.0, 12.0),
    initial_design: ArrayLike = (10.0, 6.0),
    requirement_space: RequirementSpace | str = "Omega2",
    iterations_per_phase: int = 20,
    number_samples: int = 300,
    growth_rate: float = 0.1,
    logging_level: int | str | None = "info",
    rng: np.random.Generator | int | None = 6,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> TwoEllipsesBoxRun:
    """Search a box requirement space between two ellipses and draw it.

    The function checks every input, including ``logging_level``, before the run folder opens, so
    an invalid call writes no file. It then searches a box from the initial design with the
    selected requirement-space rule, adaptive growth, leanness only at the end, and fixed
    iteration counts. It keeps the box before and after each trim for the ``IntervalBounds``
    metric view; every other option keeps the library default. The module docstring
    explains the printed output and the figures.

    Parameters
    ----------
    performance_ellipse : array_like of shape (5,), default=(11, 5, 7, 2, 1.8)
        ``[center_x, center_y, semi_axis_1, semi_axis_2, rotation]`` of the performance
        ellipse: finite values with positive semi-axes; rotation in radians, counterclockwise.
    physical_feasibility_ellipse : array_like of shape (5,), default=(5, 6, 7, 2, 0.2)
        The physical feasibility ellipse, in the same form.
    lower_bound, upper_bound : array_like of shape (2,), default=(-2, -2) and (14, 12)
        Finite bounds of the design space with ``lower_bound < upper_bound``.
    initial_design : array_like of shape (2,), default=(10, 6)
        Finite start design inside the bounds. The default lies inside both ellipses (measures
        0.1688 and 0.7368).
    requirement_space : RequirementSpace or str, default="Omega2"
        Requirement-space rule: ``"Omega0"`` to ``"Omega3"`` (choice-name rule) or a member.
    iterations_per_phase : int, default=20
        Nonnegative number of iterations of each phase. Both phases run all of them.
    number_samples : int, default=300
        Positive number of samples per iteration.
    growth_rate : float, default=0.1
        Finite, nonnegative initial growth rate of the box. Adaptive growth then adapts it.
    logging_level : int, str, or None, default="info"
        Lowest severity of the progress records of the search (see
        :class:`designoptpy.sso.BoxSsoOptions`). ``"info"`` writes one record per iteration.
        The records reach the console only when the caller configures logging; direct
        execution of this module shows them.
    rng : numpy.random.Generator, int, or None, default=6
        Random generator, integer seed, or ``None`` for fresh entropy, converted with
        ``numpy.random.default_rng``. A supplied generator advances.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped ``two_ellipses_box_requirement_space`` run folder. The run
        folder holds ``Console Output.txt``, ``ellipses_and_box.png``, the metric views as PNG
        files named after their views, and ``Results.json``, the settings with the box, its
        area, and the termination reason. ``None`` writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows and then closes the figures.
    keep_figures : bool, default=False
        Keep the figures open after the call and return them in
        :attr:`TwoEllipsesBoxRun.figures`. With ``results_folder=None`` and both figure options
        false, no figure is drawn. A figure that fails to draw or save is closed before the
        error propagates.

    Returns
    -------
    TwoEllipsesBoxRun
        The checked inputs, the search result, the run folder, the run time, and the kept
        figures.

    Raises
    ------
    TypeError
        If a count is not an integer (a Boolean is not an integer), the growth rate is not a
        real number, the rule is neither a member nor a string, or a figure option is not a
        Boolean.
    ValueError
        If a value is outside its domain, for example an unknown rule name, an ellipse with a
        nonpositive semi-axis, or an initial design outside the bounds.
    """
    started = time.perf_counter()
    # Check every input before the run folder opens, so an invalid call writes no file.
    ellipses, design_space, initial = checked_two_ellipse_problem(
        performance_ellipse=performance_ellipse,
        physical_feasibility_ellipse=physical_feasibility_ellipse,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        initial_design=initial_design,
    )
    rule = RequirementSpace.parse(requirement_space)
    iterations = validate_integer(iterations_per_phase, "iterations_per_phase", minimum=0)
    samples = validate_integer(number_samples, "number_samples", minimum=1)
    rate = checked_growth_rate(growth_rate)
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean")
    # Search settings: the rule, leanness only at the end, the sample count, the growth rate,
    # and fixed iteration counts in both phases. The options also check logging_level.
    options = BoxSsoOptions(
        requirement_space=rule,
        apply_leanness=LeannessPolicy.END_ONLY,
        number_samples=samples,
        growth_rate=rate,
        maximum_exploration_iterations=iterations,
        maximum_consolidation_iterations=iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        adaptive_growth=True,
        save_candidate_box_before_trim=True,
        save_candidate_box_after_trim=True,
        logging_level=logging_level,
    )
    generator = np.random.default_rng(rng)

    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("two_ellipses_box_requirement_space", results_folder=Path(results_folder))
    ) as archive:
        run_folder = None if archive is None else archive.path
        if run_folder is not None:
            print(f"Run folder: {run_folder}", flush=True)
        accepted, useful = REQUIREMENT_SPACE_RULES[rule]
        print(f"Requirement space {rule.value}: accepted {accepted}; useful {useful}.", flush=True)

        # Both measures are inside at most one: the upper limit of each requirement is 1.
        evaluator = MappingEvaluator(
            functools.partial(two_ellipses_requirement_space, system_parameters=ellipses),
            performance_upper=1.0,
            physical_upper=1.0,
        )
        result = optimize_box(evaluator, initial, design_space, options=options, rng=generator)
        box = result.candidate_box
        area = float(np.prod(box.upper - box.lower))
        print(
            f"Box requirement space: x_1 in [{box.lower[0]:.4g}, {box.upper[0]:.4g}], "
            f"x_2 in [{box.lower[1]:.4g}, {box.upper[1]:.4g}].",
            flush=True,
        )
        print(f"Box area {area:.4g}; termination {result.termination_reason.value}.", flush=True)

        # The figures are drawn only when they are saved, shown, or kept.
        if run_folder is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure, set_omission_note
            from designoptpy.core.plotting.style import (
                ITEM_COLORS,
                NEUTRAL_COLOR,
                figure_size,
                figure_style,
                text_size,
            )
            from designoptpy.sso.plotting import plot_box, plot_box_metrics

            # Interactive mode would display a figure when it is created; plt.ioff() turns it
            # off here and restores it on exit. figure_style() gives the library look.
            with plt.ioff(), plt.rc_context(figure_style()):
                # The square shape, 0.35 inch taller for the three lines of the note, so the
                # plot keeps about two thirds of the width (as in DesignOptRs).
                width, height = figure_size("square")
                figure = plt.figure(figsize=(width, height + 0.35))
                figures.append(figure)
                try:
                    axes = figure.subplots()
                    keys = plot_two_ellipses(axes, ellipses)
                    plot_box(axes, box, color=ITEM_COLORS[0], line_width=1.8)
                    keys.append(line_key(ITEM_COLORS[0], 1.8, "box requirement space"))
                    (cross,) = axes.plot(
                        *initial,
                        linestyle="none",
                        marker="x",
                        markersize=5,
                        color=NEUTRAL_COLOR,
                        label="initial design",
                        # Above the box outline, so the box does not hide an arm of the cross.
                        zorder=4,
                    )
                    keys.append(cross)
                    finish_design_axes(axes, design_space)
                    # An "outside" legend location needs a figure legend with constrained layout.
                    # The title is the legend title, so it stands above the centered legend.
                    figure.legend(
                        handles=keys,
                        loc="outside upper center",
                        ncols=1,
                        frameon=False,
                        title=f"{rule.value}: box requirement space",
                        title_fontsize=text_size("figure_title"),
                    )
                    # The rule decides whether the box can leave the physical feasibility
                    # ellipse; the note says so below the plot, one clause per line (a figure
                    # footer is not wrapped).
                    note = f"{rule.value} accepts {accepted} designs;\nit counts " + (
                        "every design as useful"
                        if useful == "every design"
                        else f"only {useful} designs as useful"
                    )
                    if rule is not RequirementSpace.OMEGA_1:
                        note += ",\nso the box can hold physically infeasible designs"
                    set_omission_note(figure, (), footer=note)
                    fit_figure_height(figure, axes)
                    if run_folder is not None:
                        save_figure(figure, run_folder / "ellipses_and_box.png")
                    # The usual SSO metric views: one figure per metric over the iterations.
                    figures.extend(
                        plot_box_metrics(
                            result,
                            save_folder=run_folder,
                            save_options={"formats": ("png",)},
                        )
                    )
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if run_folder is not None:
            # The results file is the last file of the run: the checked inputs and the box.
            write_run_results(
                run_folder,
                run_name="two_ellipses_box_requirement_space",
                elapsed_seconds=elapsed,
                settings={
                    "performance_ellipse": ellipses[0].tolist(),
                    "physical_feasibility_ellipse": ellipses[1].tolist(),
                    "design_space": {
                        "lower": design_space.lower.tolist(),
                        "upper": design_space.upper.tolist(),
                    },
                    "initial_design": initial.tolist(),
                    "requirement_space": rule.value,
                    "iterations_per_phase": iterations,
                    "number_samples": samples,
                    "growth_rate": rate,
                    "seed": (
                        int(rng)
                        if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                        else None
                    ),
                },
                results={
                    "box": {"lower": box.lower.tolist(), "upper": box.upper.tolist()},
                    "box_area": area,
                    "termination_reason": result.termination_reason.value,
                },
            )

    # Show the figures after the run folder closes; while it is open, it captures the console.
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return TwoEllipsesBoxRun(
        ellipses=ellipses,
        requirement_space=rule,
        design_space=design_space,
        initial_design=initial,
        result=result,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        figures=tuple(figures) if keep_figures else (),
    )


def checked_growth_rate(growth_rate: float) -> float:
    """Return a finite, nonnegative growth rate as a built-in float.

    Parameters
    ----------
    growth_rate : float
        Candidate initial growth rate.

    Raises
    ------
    TypeError
        If the value is a Boolean or not a real number.
    ValueError
        If the value is not finite or is negative.
    """
    if isinstance(growth_rate, (bool, np.bool_)) or not isinstance(
        growth_rate, (int, float, np.integer, np.floating)
    ):
        raise TypeError("growth_rate must be a real number")
    rate = float(growth_rate)
    if not math.isfinite(rate) or rate < 0.0:
        raise ValueError("growth_rate must be finite and nonnegative")
    return rate


def _real_vector(name: str, value: ArrayLike, size: int, requirement: str) -> FloatArray:
    """Return a finite ``float64`` copy of a vector of length ``size``.

    Raises
    ------
    ValueError
        If the value is not numeric, has another shape, or holds a value that is not finite.
        The message is ``f"{name} must hold {requirement}"``.
    """
    try:
        vector = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must hold {requirement}") from error
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must hold {requirement}")
    return vector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the two-ellipse box lesson, record it below RESULTS in the current folder, "
            "and show its figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records,
    # one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
