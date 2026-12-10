# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Search component requirement spaces between two ellipses with configurable component groups.

The problem is the one of the box lesson ``two_ellipses_box_requirement_space``: two design
variables ``x_1`` and ``x_2``, a performance ellipse (good inside), and a physical feasibility
ellipse (physically feasible inside). :func:`run` groups the variables into components and
searches one planar-trimming region per component with solution space optimization (SSO). The
default groups ``((0,), (1,))`` give one component per variable. The group ``((0, 1),)`` gives
one component of both variables, whose region is a convex polygon.

A run prints the requirement-space rule, the components, the box of the component sampling
boxes, the measure of each component region, the product measure with the termination reason,
and the elapsed time. It draws one figure, ``ellipses_and_components``: both ellipses, the
product of the component sampling boxes, each component region in the color of its
ComponentMeasures line (a bar on the axis of a one-variable component, a filled polygon for a
two-variable component), and the initial design. It also
draws the SSO metric views of the search. By default the run records the console output, the
figures, and ``Results.json`` in a new
``RESULTS/two_ellipses_component_requirement_space/<timestamp>`` folder below the current
folder, and shows the figures after the run folder closes. ``results_folder=None`` writes no
file, ``show_figures=False`` opens no window, and ``keep_figures=True`` keeps the figures open
after the call. Direct execution runs the default lesson; ``--no-save`` and ``--no-show`` turn
off the run folder and the windows. Importing the module runs no search.

Theory:

1. Ellipse measure. For an ellipse with center ``v``, semi-axes ``a`` and ``b``, and the
   counterclockwise rotation ``theta``, the measure of a design ``x`` is
   ``m(x) = (u_1/a)**2 + (u_2/b)**2``, with ``u`` the vector ``x - v`` rotated by ``-theta``.
   The design lies inside when ``m(x) <= 1``, so both requirements have the upper limit 1.
2. Requirement spaces. A rule decides which sampled designs the search accepts and which it
   counts as useful (see the box lesson for the table of Omega0 to Omega3). This lesson uses
   Omega1 by default: it accepts only valid designs (good and physically feasible), and every
   accepted sample is useful, so the regions show the intersection of the ellipses. The box
   lesson uses Omega2 by default, so the region sizes of the two lessons do not compare the
   methods alone.
3. Component search. Each component gets its own candidate region. Planar trimming cuts each
   region with planes. Padding samples, extra draws of the component regions, also take part
   in trimming, and the consolidation phase reuses the samples of earlier iterations.
4. Product of the components. The region of the whole design is the Cartesian product of the
   component regions. For one variable, a planar cut is a point that ends an interval, so
   ``((0,), (1,))`` gives a box. For two variables, a cut is a line of any direction, so the
   region of ``((0, 1),)`` is a convex polygon that can follow the accepted region more
   closely than a box.

Limits. The regions come from finite samples and certify nothing. A component region measure
can be a Monte Carlo estimate.

Interactive path. Compare one polygon with the default two intervals, then another rule::

    from examples.simple_examples.two_ellipses_component_requirement_space import run

    polygon = run(component_indices=((0, 1),))
    omega2 = run(requirement_space="Omega2")
    polygon.result.final_measure, omega2.sampling_box
"""

from __future__ import annotations

import argparse
import functools
import logging
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.evaluation import RequirementSpace
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    LeannessPolicy,
    MappingEvaluator,
    PlanarRegion,
    TrimmingOrderMode,
    TrimmingPasses,
    optimize_components,
)

if TYPE_CHECKING or __package__:
    from .geometric_models import two_ellipses_requirement_space
    from .two_ellipses_box_requirement_space import (
        REQUIREMENT_SPACE_RULES,
        checked_growth_rate,
        checked_two_ellipse_problem,
        finish_design_axes,
        fit_figure_height,
        line_key,
        plot_two_ellipses,
    )
else:
    from geometric_models import two_ellipses_requirement_space
    from two_ellipses_box_requirement_space import (
        REQUIREMENT_SPACE_RULES,
        checked_growth_rate,
        checked_two_ellipse_problem,
        finish_design_axes,
        fit_figure_height,
        line_key,
        plot_two_ellipses,
    )

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True, eq=False)
class TwoEllipsesComponentRun(ImmutableArrayRecord):
    """Store one run of the two-ellipse component lesson.

    Attributes
    ----------
    ellipses : ndarray of shape (2, 5)
        Performance ellipse row, then physical feasibility ellipse row, each
        ``[center_x, center_y, semi_axis_1, semi_axis_2, rotation]``.
    requirement_space : RequirementSpace
        Requirement-space rule of the search.
    component_indices : tuple of tuple of int
        Zero-based variable indices of each component, in the coordinate order of the
        component.
    design_space : Box
        Bounds of the two design variables.
    initial_design : ndarray of shape (2,)
        Start design of the search.
    result : ComponentOptimizationResult
        Component search; ``result.candidate_regions`` holds one planar-trimming region per
        component.
    sampling_box : Box
        Box of the component sampling boxes: column ``j`` holds ``x_j``, taken from the
        sampling box of the component that contains ``x_j``.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall-clock time of the lesson, in seconds. It ends before the figure windows open.
    figures : tuple of matplotlib.figure.Figure
        Figures kept open after the call; empty when ``keep_figures`` is False.
    """

    ellipses: FloatArray
    requirement_space: RequirementSpace
    component_indices: tuple[tuple[int, ...], ...]
    design_space: Box
    initial_design: FloatArray
    result: ComponentOptimizationResult
    sampling_box: Box
    run_folder: Path | None
    elapsed_seconds: float
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def run(
    *,
    performance_ellipse: ArrayLike = (11.0, 5.0, 7.0, 2.0, 1.8),
    physical_feasibility_ellipse: ArrayLike = (5.0, 6.0, 7.0, 2.0, 0.2),
    lower_bound: ArrayLike = (-2.0, -2.0),
    upper_bound: ArrayLike = (14.0, 12.0),
    initial_design: ArrayLike = (10.0, 6.0),
    requirement_space: RequirementSpace | str = "Omega1",
    component_indices: Sequence[Sequence[int]] = ((0,), (1,)),
    iterations_per_phase: int = 10,
    number_samples: int = 300,
    growth_rate: float = 0.2,
    logging_level: int | str | None = "info",
    rng: np.random.Generator | int | None = 18,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> TwoEllipsesComponentRun:
    """Search planar-trimming component requirement spaces between two ellipses and draw them.

    Parameters
    ----------
    performance_ellipse, physical_feasibility_ellipse : array_like of shape (5,)
        ``[center_x, center_y, semi_axis_1, semi_axis_2, rotation]`` of each ellipse: finite
        values with positive semi-axes; rotation in radians, counterclockwise. Defaults:
        ``(11, 5, 7, 2, 1.8)`` and ``(5, 6, 7, 2, 0.2)``.
    lower_bound, upper_bound : array_like of shape (2,), default=(-2, -2) and (14, 12)
        Finite bounds of the design space with ``lower_bound < upper_bound``.
    initial_design : array_like of shape (2,), default=(10, 6)
        Finite start design inside the bounds. The default lies inside both ellipses.
    requirement_space : RequirementSpace or str, default="Omega1"
        Requirement-space rule: ``"Omega0"`` to ``"Omega3"`` (choice-name rule) or a member.
    component_indices : sequence of sequence of int, default=((0,), (1,))
        Zero-based variable indices of each component, in the coordinate order of the
        component: a nonempty sequence of nonempty, disjoint groups that together hold 0 and
        1. ``((0,), (1,))`` gives one component per variable, ``((0, 1),)`` one component of
        both variables, and ``((1, 0),)`` the same component with ``x_2`` as its first
        coordinate.
    iterations_per_phase : int, default=10
        Nonnegative number of iterations of each phase. Both phases run all of them.
    number_samples : int, default=300
        Positive number of samples per iteration in both phases.
    growth_rate : float, default=0.2
        Finite initial growth rate of the component regions. Adaptive growth then adapts it in
        ``[0, 0.2]``. It must be positive when ``iterations_per_phase`` is positive, because
        the search starts from a point and zero growth keeps it flat.
    logging_level : int, str, or None, default="info"
        Lowest severity of the progress records of the search (see
        :class:`designoptpy.sso.ComponentSsoOptions`). ``"info"`` writes one record per
        iteration. The records reach the console only when the caller configures logging;
        direct execution of this module shows them.
    rng : numpy.random.Generator, int, or None, default=18
        Random generator, integer seed, or ``None`` for fresh entropy, converted with
        ``numpy.random.default_rng``. A supplied generator advances.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped ``two_ellipses_component_requirement_space`` run folder.
        The run folder holds ``Console Output.txt``, ``ellipses_and_components.png``, the
        metric views as PNG files named after their views, and ``Results.json``, the settings
        with the box of the sampling boxes, the measures, and the termination reason. ``None``
        writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows and then closes the figures.
    keep_figures : bool, default=False
        Keep the figures open after the call and return them in
        :attr:`TwoEllipsesComponentRun.figures`.

    Returns
    -------
    TwoEllipsesComponentRun
        The checked inputs, the search result, and the run record.

    Raises
    ------
    TypeError
        If a component index or a count is not an integer (a Boolean is not an integer), the
        growth rate is not a real number, the rule is neither a member nor a string, or a
        figure option is not a Boolean.
    ValueError
        If a value is outside its domain, for example component groups that repeat a
        variable or miss one, an unknown rule name, or a zero growth rate with iterations.
        Every check, including the check of ``logging_level`` by the search options, runs
        before the run folder opens, so an invalid call writes no file.

    Notes
    -----
    Fixed search settings: planar trimming for every component, adaptive growth, leanness
    only at the end, padding samples used in trimming, the reuse of earlier evaluated samples
    in consolidation, reduced trimming passes, and the trimming order
    score-ascending-then-descending. Every other option keeps the library default.

    The figure draws ``x_1`` horizontal, also for the group ``(1, 0)``. With
    ``results_folder=None`` and both figure options False, no figure is drawn. A figure that
    fails to draw or save is closed before the error propagates.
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
    groups = _checked_component_indices(component_indices)
    iterations = validate_integer(iterations_per_phase, "iterations_per_phase", minimum=0)
    samples = validate_integer(number_samples, "number_samples", minimum=1)
    rate = checked_growth_rate(growth_rate)
    # The search starts from one design, a box of zero width. Zero growth keeps it flat, so
    # the component search rejects it; the check moves that rejection before any work.
    if rate == 0.0 and iterations > 0:
        raise ValueError("growth_rate must be positive when iterations_per_phase is positive")
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean")
    # The fixed search settings are listed in the Notes of run. The options also check
    # logging_level.
    options = ComponentSsoOptions(
        requirement_space=rule,
        number_samples=samples,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        maximum_exploration_iterations=iterations,
        maximum_consolidation_iterations=iterations,
        candidate_factories=PlanarRegion,
        growth_rate=rate,
        apply_leanness=LeannessPolicy.END_ONLY,
        use_padding=True,
        reuse_previous_samples=True,
        trimming_passes=TrimmingPasses.REDUCED,
        trimming_order=TrimmingOrderMode.SCORE_ASCENDING_THEN_DESCENDING,
        logging_level=logging_level,
    )
    layout = ComponentLayout(tuple(np.array(group) for group in groups), dimension=2)
    generator = np.random.default_rng(rng)

    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(
            "two_ellipses_component_requirement_space", results_folder=Path(results_folder)
        )
    ) as archive:
        run_folder = None if archive is None else archive.path
        if run_folder is not None:
            print(f"Run folder: {run_folder}", flush=True)
        accepted, useful = REQUIREMENT_SPACE_RULES[rule]
        print(f"Requirement space {rule.value}: accepted {accepted}; useful {useful}.", flush=True)
        print(f"Components: {', '.join(_group_text(group) for group in groups)}.", flush=True)

        # Both measures are inside at most one: the upper limit of each requirement is 1.
        evaluator = MappingEvaluator(
            functools.partial(two_ellipses_requirement_space, system_parameters=ellipses),
            performance_upper=1.0,
            physical_upper=1.0,
        )
        result = optimize_components(
            evaluator, initial, design_space, layout, options=options, rng=generator
        )
        regions = [cast(CandidateRegion, region) for region in result.candidate_regions]

        # The box of the sampling boxes: each component writes its sampling box into the
        # columns of its variables, in the coordinate order of the component.
        lower = np.empty(2)
        upper = np.empty(2)
        for group, region in zip(groups, regions, strict=True):
            lower[list(group)] = region.sampling_box.lower
            upper[list(group)] = region.sampling_box.upper
        sampling_box = Box(lower, upper)
        print(
            "Sampling boxes of the component requirement spaces: "
            f"x_1 in [{lower[0]:.4g}, {upper[0]:.4g}], x_2 in [{lower[1]:.4g}, {upper[1]:.4g}].",
            flush=True,
        )
        measures = result.final_component_measure
        for index, group in enumerate(groups):
            measure = "unavailable" if measures is None else f"{float(measures[index]):.4g}"
            variables = ", ".join(f"x_{variable + 1}" for variable in group)
            print(f"Component {index + 1} (variables {variables}): measure {measure}", flush=True)
        product = "unavailable" if result.final_measure is None else f"{result.final_measure:.4g}"
        print(
            f"Product measure {product}; termination {result.termination_reason.value}.",
            flush=True,
        )

        # The figures are drawn only when they are saved, shown, or kept.
        if run_folder is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt
            from matplotlib.artist import Artist
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            from matplotlib.transforms import ScaledTranslation

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import (
                ITEM_COLORS,
                NEUTRAL_COLOR,
                figure_size,
                figure_style,
                item_color,
                text_size,
            )
            from designoptpy.sso.plotting import plot_box, plot_component_metrics, plot_region

            # Interactive mode would display a figure when it is created; plt.ioff() turns it
            # off here and restores it on exit. figure_style() gives the library look.
            with plt.ioff(), plt.rc_context(figure_style()):
                # The one-column legend holds up to five entries, so the figure is taller than
                # the one of the box lesson; the axes keep about the same size.
                figure = plt.figure(figsize=figure_size("square"))
                figures.append(figure)
                try:
                    axes = figure.subplots()
                    keys: list[Artist] = list(plot_two_ellipses(axes, ellipses))
                    # A one-variable component requirement space is an interval, equal to its
                    # sampling box; the product of the sampling boxes is then the product of
                    # the component requirement spaces.
                    intervals_only = all(len(group) == 1 for group in groups)
                    for index, group in enumerate(groups):
                        region = regions[index]
                        color = item_color(index)
                        names = ", ".join(f"$x_{{{variable + 1}}}$" for variable in group)
                        if len(group) == 2:
                            # dimensions orders the region coordinates so that x_1 is
                            # horizontal, also for the group (1, 0), whose first coordinate is
                            # x_2.
                            plot_region(
                                axes,
                                region,
                                dimensions=tuple(int(item) for item in np.argsort(group)),
                                step_size=0.005,
                                colors=[color],
                                alpha=0.35,
                            )
                            # A filled contour has no legend entry, so a patch keys the region.
                            keys.append(
                                Patch(
                                    color=color,
                                    alpha=0.35,
                                    label=f"component {index + 1} requirement space ({names})",
                                )
                            )
                        else:
                            # A one-variable region is an interval: a bar on the axis of its
                            # variable, in the color of the component, drawn inside the axes
                            # so that it covers neither the axis line nor the ticks.
                            variable = group[0]
                            span = (region.sampling_box.lower[0], region.sampling_box.upper[0])
                            # Half the bar width (2 points) from the axis line, in axes units.
                            inset = ScaledTranslation(
                                *((2.0 / 72.0, 0.0) if variable == 1 else (0.0, 2.0 / 72.0)),
                                figure.dpi_scale_trans,
                            )
                            on_axis = (0.0, 0.0)
                            (bar,) = axes.plot(
                                *((span, on_axis) if variable == 0 else (on_axis, span)),
                                color=color,
                                linewidth=4.0,
                                solid_capstyle="butt",
                                clip_on=False,
                                zorder=3,
                                transform=(
                                    axes.get_xaxis_transform()
                                    if variable == 0
                                    else axes.get_yaxis_transform()
                                )
                                + inset,
                            )
                            key = Line2D([], [])
                            key.update_from(bar)
                            key.set_label(f"component {index + 1} requirement space ({names})")
                            keys.append(key)
                    plot_box(
                        axes,
                        sampling_box,
                        # Purple: the colors of the ComponentMeasures view name the components.
                        color=ITEM_COLORS[3],
                        line_width=1.8,
                    )
                    keys.append(
                        line_key(
                            ITEM_COLORS[3],
                            1.8,
                            "product of the component requirement spaces"
                            if intervals_only
                            else "product of the component sampling boxes",
                        )
                    )
                    (initial_marker,) = axes.plot(
                        *initial,
                        linestyle="none",
                        marker="x",
                        markersize=5,
                        color=NEUTRAL_COLOR,
                        label="initial design",
                        # Above the box outline, so the box does not hide an arm of the cross.
                        zorder=4,
                    )
                    keys.append(initial_marker)
                    finish_design_axes(axes, design_space)
                    # An "outside" legend location needs a figure legend with constrained layout.
                    # One column keeps the legend as wide as its longest entry. Two columns put
                    # both long entries in one row for the default groups, wider than the figure.
                    # The title is the legend title, so it stands above the centered legend.
                    figure.legend(
                        handles=keys,
                        loc="outside upper center",
                        ncols=1,
                        frameon=False,
                        title=f"{rule.value}: component requirement spaces",
                        title_fontsize=text_size("figure_title"),
                    )
                    fit_figure_height(figure, axes)
                    if run_folder is not None:
                        save_figure(figure, run_folder / "ellipses_and_components.png")
                    # The SSO metric views: one figure per metric over the iterations.
                    figures.extend(
                        plot_component_metrics(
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
            # The results file is the last file of the run: the checked inputs, the box of the
            # sampling boxes, and the measures.
            write_run_results(
                run_folder,
                run_name="two_ellipses_component_requirement_space",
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
                    "component_indices": [list(group) for group in groups],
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
                    "sampling_box": {"lower": lower.tolist(), "upper": upper.tolist()},
                    "component_measures": None if measures is None else measures.tolist(),
                    "product_measure": result.final_measure,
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
    return TwoEllipsesComponentRun(
        ellipses=ellipses,
        requirement_space=rule,
        component_indices=groups,
        design_space=design_space,
        initial_design=initial,
        result=result,
        sampling_box=sampling_box,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        figures=tuple(figures) if keep_figures else (),
    )


def _checked_component_indices(component_indices: object) -> tuple[tuple[int, ...], ...]:
    """Return the component groups of the two design variables as built-in integers, in order.

    Raises
    ------
    TypeError
        If an index is a Boolean or not a Python or NumPy integer.
    ValueError
        If the value is not a nonempty sequence of nonempty sequences, or the groups are not
        disjoint or do not hold exactly the variables 0 and 1.
    """
    message = (
        "component_indices must hold disjoint groups that together contain 0 and 1, "
        "for example ((0,), (1,)) or ((0, 1),)"
    )
    if isinstance(component_indices, str) or not isinstance(
        component_indices, (Sequence, np.ndarray)
    ):
        raise ValueError(message)
    groups: list[tuple[int, ...]] = []
    for group in component_indices:
        if (
            isinstance(group, str)
            or not isinstance(group, (Sequence, np.ndarray))
            or len(group) == 0
        ):
            raise ValueError(message)
        for index in group:
            if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
                raise TypeError("component_indices must hold integer variable indices")
        groups.append(tuple(int(index) for index in group))
    flat = [index for group in groups for index in group]
    if not groups or len(flat) != len(set(flat)) or set(flat) != {0, 1}:
        raise ValueError(message)
    return tuple(groups)


def _group_text(group: tuple[int, ...]) -> str:
    """Return the one-based variable names of one component in its order, such as ``{x_2, x_1}``."""
    return "{" + ", ".join(f"x_{index + 1}" for index in group) + "}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the two-ellipse component lesson, record it below RESULTS in the current "
            "folder, and show its figures."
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
