# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 09: search coupled component regions inside a sphere of good designs.

A design ``[x1, x2, x3]`` is good when its distance from the origin is at most 5. A component
is a group of design variables that one team or one part owns. The lesson groups the
variables into two components: ``[x1, x3]`` and ``x2``. Solution Space Optimization (SSO)
searches one candidate region per component: a two-variable region for ``[x1, x3]`` and an
interval for ``x2``. The combined designs are all combinations of one design from each
component region: their Cartesian product. The product condition asks that every combined
design is good. Then each team can choose any design of its region without checking the
others. The distance couples ``x1``, ``x2``, and ``x3``, so the component regions depend on
each other: a larger interval for ``x2`` leaves a smaller disk for ``[x1, x3]``.

Analytic product. A disk of radius ``r`` in ``[x1, x3]`` times the interval ``[-h, h]`` in
``x2`` stays in the ball when ``r**2 + h**2 = 25``. Maximizing the volume
``2 * pi * r**2 * h = 2 * pi * (25 - h**2) * h`` gives ``25 - 3 * h**2 = 0``, so
``h = 5 / sqrt(3)`` (about 2.8868) and ``r = 5 * sqrt(2/3)`` (about 4.0825). The disk area is
about 52.3599 and the interval length about 5.7735; the volume is about 302.2999. No product
of a disk and an interval inside the ball is larger. The planar region of ``[x1, x3]`` is a
polygon, not a disk, so its best possible area differs slightly.

Ratio and purity. Tutorial 02 explains the reference comparison. Without physical
feasibility requirements the acceptable designs are the good designs. The product volume
multiplies the component measures. The run estimates the Monte Carlo measure of component
``i`` with the seed ``measure_options.seed + i``, so the two estimates are independent, and
their product has no bias from a shared random stream (``E[X Y] = E[X] E[Y]`` for independent
estimates). The product volume is therefore an estimate with sampling error, not an exact
volume, and a ratio above one is no proof of bad designs here. Each component estimate, with
its standard error and its Wilson score interval, is in ``result.final_measure_estimates``.
Sampled purity draws each component uniformly inside its region, with its own generator. It
is a Monte Carlo estimate; a purity of one does not prove that every combined design is good.

Geometry. Planar trimming keeps the side of a plane supported by kept samples. Its slack of
0.5 places the cut halfway through the displacement that the evidence allows. Corner removal
excludes an axis-aligned corner beyond its anchor in every coordinate. In one dimension, both
trim interval ends. The evolution view shows how growth expands a region and trimming removes
the parts with bad samples.

The output. The run prints the stopping reason and the component measures beside the
analytic disk area and interval length. It then prints the reference comparison table of the
product and the analytic product. The figures:

- ``components.png``: both component regions, their definition samples, and the analytic
  disk and interval.
- ``metrics``: the SSO convergence views of the component search.
- ``evolution``: the evolution of the first component region, with ``plot_evolution``.

Run ``uv run python examples/tutorials/tutorial_09_component_solution_space.py`` from
``designoptpy``. The script prints one progress record per iteration, records the run in a new
``RESULTS/tutorial_09_component_solution_space/<timestamp>`` folder below the current folder,
writes ``Results.json`` (the settings and the numbers of the run), and shows the figures.
``--no-save`` writes no file, and ``--no-show`` opens no window. :data:`FAST_FIRST_RUN`
holds smaller settings for a first run; the script option ``--fast-first-run`` runs them::

    from examples.tutorials.tutorial_09_component_solution_space import FAST_FIRST_RUN, run

    run(**FAST_FIRST_RUN)
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict, cast

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    MappingEvaluator,
    PlanarRegion,
    PlanarTrimmingOptions,
    estimate_solution_space_purity,
    optimize_components,
)

if TYPE_CHECKING or __package__:
    from ._lesson_records import (
        ReferenceComparison,
        comparison_record,
        component_measures,
        component_search_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )
else:
    from _lesson_records import (
        ReferenceComparison,
        comparison_record,
        component_measures,
        component_search_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Zero-based design variables of each component: ``[x1, x3]`` and ``x2``.
COMPONENT_INDICES: Final = ((0, 2), (1,))
#: Radius of the ball of good designs.
SPHERE_RADIUS: Final = 5.0
#: Radius of the disk of the best disk-and-interval product, ``5 * sqrt(2/3)``.
DISK_RADIUS: Final = 5.0 * math.sqrt(2.0 / 3.0)
#: Half-width of the interval of that product, ``5 / sqrt(3)``.
INTERVAL_HALF_WIDTH: Final = 5.0 / math.sqrt(3.0)
#: Volume of that product, ``2 * pi * DISK_RADIUS**2 * INTERVAL_HALF_WIDTH``.
PRODUCT_VOLUME: Final = 2.0 * math.pi * DISK_RADIUS**2 * INTERVAL_HALF_WIDTH
#: Seed of the independent validation generator.
VALIDATION_SEED: Final = 31


def distance_from_origin(designs: FloatArray) -> FloatArray:
    """Return the Euclidean distance of each design row from the origin, shape (n_samples, 1).

    The distance couples all three variables, so no component can be judged alone.
    """
    return np.linalg.norm(designs, axis=1, keepdims=True)


def lesson_options(
    *, number_samples: int = 300, maximum_iterations: int = 20
) -> ComponentSsoOptions:
    """Return the component search settings of the lesson.

    Parameters
    ----------
    number_samples : int, default=300
        Positive number of designs per iteration.
    maximum_iterations : int, default=20
        Positive iteration limit of each phase, exploration and consolidation.

    Returns
    -------
    ComponentSsoOptions
        Planar trimming with the slack 0.5 for the two-variable component, corner removal
        for the one-variable component, ``number_samples`` per iteration, and
        ``maximum_iterations`` in each phase with fixed iteration counts.

    Raises
    ------
    TypeError, ValueError
        If ``ComponentSsoOptions`` rejects a value.
    """
    return ComponentSsoOptions(
        candidate_factories=(
            partial(PlanarRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.5)),
            CornerRemovalRegion,
        ),
        number_samples=number_samples,
        maximum_exploration_iterations=maximum_iterations,
        maximum_consolidation_iterations=maximum_iterations,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
    )


class _FastFirstRun(TypedDict, total=False):
    """Keywords of :func:`run` for a fast first run: ``options``, the search settings."""

    options: ComponentSsoOptions


#: Smaller settings for a fast first run: 100 samples and 5 iterations per phase instead of
#: 300 and 20. Less search work can give smaller or less pure regions.
FAST_FIRST_RUN: Final[_FastFirstRun] = {
    "options": lesson_options(number_samples=100, maximum_iterations=5)
}


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ComponentLesson(ImmutableArrayRecord):
    """Results of the component lesson.

    Attributes
    ----------
    result : ComponentOptimizationResult
        Component search result: one region for ``[x1, x3]`` and one for ``x2``.
    layout : ComponentLayout
        Zero-based design variables of each component, ``([0, 2], [1])``.
    component_measures : tuple[float | None, float | None]
        Measure of each returned region, the disk-like area and the interval length.
        ``None`` marks an unavailable measure.
    comparison : ReferenceComparison
        Volume, analytic reference, ratio, and sampled purity of the component product.
    """

    result: ComponentOptimizationResult
    layout: ComponentLayout
    component_measures: tuple[float | None, float | None]
    comparison: ReferenceComparison


def run(
    *,
    options: ComponentSsoOptions | None = None,
    plot_evolution: bool = True,
    rng: np.random.Generator | int | None = 19,
    validation_samples: int = 10_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ComponentLesson:
    """Search the coupled components ``{[x1, x3], x2}`` in the sphere and compare the product.

    The search starts from ``[0, 0, 0]`` in ``[-6, 6] ** 3``. The validation draws new designs
    uniformly in each component region. The module docstring explains the theory and the
    output. A figure that fails to draw or save is closed before the error propagates.

    Parameters
    ----------
    options : ComponentSsoOptions, optional
        Component factories, search limits, sampling policy, and saved diagnostics. Omitted
        uses :func:`lesson_options`. Change a few settings with
        ``dataclasses.replace(lesson_options(), ...)``. A supplied factory list must match the
        two components.
    plot_evolution : bool, default=True
        Draw the evolution of the first component region: up to six evenly spaced
        iterations with their initial, grown, and trimmed regions. When figures are drawn, it
        makes the search save the candidate regions, the evaluated samples, and their labels
        of every iteration. Saving does not change the search.
    rng : numpy.random.Generator, int, or None, default=19
        Source of the search generator: a Generator, an integer seed, or None for fresh
        entropy. The search draws from a full copy (``designoptpy.core.sampling.copy_generator``)
        of ``numpy.random.default_rng(rng)``. A supplied generator does not advance, and NumPy's
        global random state does not change.
    validation_samples : int, default=10000
        Positive number of uniform validation designs of the product.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder
        ``<results_folder>/tutorial_09_component_solution_space/<timestamp>``, which holds
        ``Console Output.txt``, ``components.png``, the subfolders ``metrics`` and
        ``evolution``, and ``Results.json``. A relative path starts at the current folder. None
        writes no file.
    show_figures : bool, default=True
        Show the figures in windows after the run folder closes. Without ``keep_figures``, the
        call waits until the windows close, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open after the call returns. With ``show_figures``, the call does not
        wait; without it, call ``matplotlib.pyplot.show()`` to display the figures.

    Returns
    -------
    ComponentLesson
        The search result, the layout, the component measures, and the comparison row.

    Raises
    ------
    TypeError
        If ``plot_evolution`` is not a Boolean, ``validation_samples`` is not an integer, or
        ``rng`` is a generator that ``copy_generator`` cannot copy.
    ValueError
        If ``validation_samples`` is below one.
    RuntimeError
        If the validation returns no estimate. A positive ``validation_samples`` always
        gives one, so this signals a library defect.

    Examples
    --------
    A study configuration changes a few settings of the lesson options::

        import dataclasses

        from designoptpy.sso import LeannessPolicy, ShapeType, TrimmingPasses
        from examples.tutorials.tutorial_09_component_solution_space import (
            lesson_options,
            run,
        )

        run(
            options=dataclasses.replace(
                lesson_options(),
                growth_rate=0.2,
                minimum_padding=1000,
                apply_leanness=LeannessPolicy.NEVER,
                trimming_passes=TrimmingPasses.FULL,
                shape_type=ShapeType.ADVANCED,
            )
        )

    - ``growth_rate=0.2`` starts with a larger growth step.
    - ``minimum_padding=1000`` adds at least 1000 padding samples per iteration: points that
      fill a region geometrically without an evaluation.
    - ``apply_leanness=LeannessPolicy.NEVER`` keeps regions without useful sampled designs.
    - ``trimming_passes=TrimmingPasses.FULL`` tries every good design of a region as the
      anchor of a cut.
    - ``shape_type=ShapeType.ADVANCED`` uses the advanced boundary shapes in both phases.
    """
    started = time.perf_counter()
    if not isinstance(plot_evolution, bool):
        raise TypeError("plot_evolution must be a bool")
    validation_samples = validate_integer(validation_samples, "validation_samples", minimum=1)
    options = lesson_options() if options is None else options
    draw_figures = results_folder is not None or show_figures or keep_figures
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_09_component_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        evaluator = MappingEvaluator(distance_from_origin, performance_upper=SPHERE_RADIUS)
        design_space = Box(np.full(3, -6.0), np.full(3, 6.0))
        layout = ComponentLayout(
            tuple(np.array(indices) for indices in COMPONENT_INDICES), dimension=3
        )
        if plot_evolution and draw_figures:
            # The evolution view reads the regions, samples, and labels of every iteration.
            options = dataclasses.replace(
                options,
                save_candidate_regions_before_trim=True,
                save_candidate_regions_after_trim=True,
                save_evaluated_samples=True,
                save_is_acceptable=True,
            )
            print(
                "The search saves the regions and samples of every iteration for the evolution "
                "view (about 2 MB for 20 + 20 iterations of 300 samples). Saving does not "
                "change the search.",
                flush=True,
            )
        result = optimize_components(
            evaluator,
            np.zeros(3),
            design_space,
            layout,
            options=options,
            rng=copy_generator(np.random.default_rng(rng)),
        )
        disk_measure, interval_measure = component_measures(result)
        print(
            f"Component search: {result.termination_reason.value}, {len(result.iterations)} "
            "iterations",
            flush=True,
        )
        print(
            f"Component measures: [x1, x3] {_text(disk_measure)} (analytic disk area "
            f"{math.pi * DISK_RADIUS**2:.4f}), x2 {_text(interval_measure)} (analytic interval "
            f"length {2.0 * INTERVAL_HALF_WIDTH:.4f})",
            flush=True,
        )

        # Independent validation: each component sampled uniformly inside its region.
        estimate = estimate_solution_space_purity(
            evaluator,
            [cast(CandidateRegion, region) for region in result.candidate_regions],
            design_space,
            validation_samples,
            component_layout=layout,
            rng=np.random.default_rng(VALIDATION_SEED),
        )
        if estimate is None:
            raise RuntimeError("the validation drew no design")
        comparison = reference_comparison(
            "Component product",
            volume=(
                None
                if disk_measure is None or interval_measure is None
                else disk_measure * interval_measure
            ),
            reference_volume=PRODUCT_VOLUME,
            labels=estimate.labels,
            validation_sample_count=estimate.draw_count,
        )
        print_reference_comparisons((comparison,))
        print(
            f"Analytic product: disk radius {DISK_RADIUS:.4f}, interval half-width "
            f"{INTERVAL_HALF_WIDTH:.4f}, volume {PRODUCT_VOLUME:.4f}",
            flush=True,
        )

        if draw_figures:
            # Matplotlib and the plotting views load only when a figure is drawn.
            import matplotlib.pyplot as plt
            from matplotlib.colors import to_hex, to_rgba
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.geometry import plot_circle_2d
            from designoptpy.core.plotting.style import (
                ITEM_COLORS,
                NEUTRAL_COLOR,
                darker_color,
                figure_size,
                figure_style,
            )
            from designoptpy.sso.plotting import (
                plot_component_evolution,
                plot_component_metrics,
                plot_region,
            )

            # plt.ioff() keeps interactive mode from displaying a figure before the show step;
            # figure_style() gives the figures the font, sizes, and layout of the library.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    # pyplot registers the figure, so plt.show() can display it in a window.
                    figure = plt.figure(figsize=figure_size("double_landscape"))
                    figures.append(figure)
                    disk_axes, interval_axes = figure.subplots(
                        1, 2, gridspec_kw={"width_ratios": (1.0, 1.0)}
                    )
                    regions = [cast(CandidateRegion, region) for region in result.candidate_regions]
                    inside_color = to_hex(darker_color(ITEM_COLORS[0], 0.6))
                    # The returned regions first, then the definition samples on top.
                    plot_region(disk_axes, regions[0])
                    # The one-variable region is a wide bar in the middle row of its panel.
                    plot_region(interval_axes, regions[1], y_value=0.0, linewidth=8.0)
                    for axes, region in zip((disk_axes, interval_axes), regions, strict=True):
                        definition = region.definition
                        if definition is None:
                            continue
                        samples = np.asarray(definition.samples)
                        inside = np.asarray(definition.is_inside, dtype=bool)
                        # One-variable samples lie in the top row, above the region bar, so the
                        # bar and its ends stay visible.
                        heights = (
                            samples[:, 1] if samples.shape[1] > 1 else np.full(len(samples), 0.5)
                        )
                        # Inside and outside the region are not good and bad designs, so they
                        # take a dark item color and the neutral color. The dark blue stays
                        # visible on the light region fill.
                        axes.scatter(samples[inside, 0], heights[inside], s=8, c=inside_color)
                        axes.scatter(
                            samples[~inside, 0],
                            heights[~inside],
                            s=12,
                            c=NEUTRAL_COLOR,
                            marker="x",
                            # The cross weight of the not acceptable samples of the evolution.
                            linewidths=0.95,
                        )
                    # Component 1: [x1, x3] and the disk of the analytic product.
                    plot_circle_2d(
                        disk_axes,
                        (0.0, 0.0),
                        DISK_RADIUS,
                        fill=False,
                        linestyle="--",
                        edgecolor=NEUTRAL_COLOR,
                        linewidth=1.1,
                    )
                    # The axes reach a little past the grid of [-5, 5], so a sample at its
                    # edge stays whole.
                    disk_axes.set_xlim(-5.4, 5.4)
                    disk_axes.set_ylim(-5.4, 5.4)
                    disk_axes.set_aspect("equal")
                    disk_axes.set_xlabel("$x_1$")
                    disk_axes.set_ylabel("$x_3$")
                    disk_axes.set_title("component 1: $[x_1, x_3]$", loc="left")
                    # Component 2: x2 and the analytic interval as a dashed line with end ticks
                    # in the bottom row, below the region bar.
                    interval_axes.plot(
                        [-INTERVAL_HALF_WIDTH, INTERVAL_HALF_WIDTH],
                        [-0.5, -0.5],
                        color=NEUTRAL_COLOR,
                        linestyle="--",
                        linewidth=1.1,
                    )
                    for end in (-INTERVAL_HALF_WIDTH, INTERVAL_HALF_WIDTH):
                        interval_axes.plot(
                            [end, end], [-0.65, -0.35], color=NEUTRAL_COLOR, linewidth=1.1
                        )
                    interval_axes.set_xlim(-5.4, 5.4)
                    interval_axes.set_ylim(-1.0, 1.0)
                    # The vertical axis of a one-variable component has no values: it names the
                    # rows of the samples, the region, and the analytic interval. A square panel
                    # shares the baseline of the disk panel.
                    interval_axes.set_yticks(
                        [0.5, 0.0, -0.5], ["samples", "region", "analytic interval"]
                    )
                    interval_axes.grid(visible=False, axis="y")
                    interval_axes.set_box_aspect(1.0)
                    interval_axes.set_xlabel("$x_2$")
                    interval_axes.set_title("component 2: $x_2$", loc="left")
                    figure.legend(
                        handles=[
                            # The fill and outline of plot_region in two dimensions.
                            Patch(
                                facecolor=to_rgba(ITEM_COLORS[0], 0.25),
                                edgecolor=to_hex(darker_color(ITEM_COLORS[0])),
                                label="component region",
                            ),
                            Line2D(
                                [],
                                [],
                                color=inside_color,
                                marker="o",
                                markersize=3,
                                linestyle="none",
                                label="definition samples inside the region",
                            ),
                            Line2D(
                                [],
                                [],
                                color=NEUTRAL_COLOR,
                                marker="x",
                                linestyle="none",
                                label="definition samples outside the region",
                            ),
                            Line2D(
                                [],
                                [],
                                color=NEUTRAL_COLOR,
                                linestyle="--",
                                linewidth=1.1,
                                # The maximum-volume product of a disk and an interval
                                # inside the sphere, not the largest disk or interval alone.
                                label=(
                                    # Two lines, so the two legend columns fit the width.
                                    "analytic optimum: maximum-volume\n"
                                    r"disk $\times$ interval in the sphere"
                                ),
                            ),
                        ],
                        loc="outside upper center",
                        ncols=2,
                        frameon=False,
                    )
                    if archive is not None and archive.path is not None:
                        save_figure(figure, archive.path / "components.png")
                    # The usual SSO convergence views of the component search.
                    figures.extend(
                        plot_component_metrics(
                            result,
                            reference_measure=PRODUCT_VOLUME,
                            reference_label="largest disk-and-interval product",
                            save_folder=(
                                None
                                if archive is None or archive.path is None
                                else archive.path / "metrics"
                            ),
                        )
                    )
                    iteration_count = len(result.iterations)
                    if plot_evolution and iteration_count:
                        # Up to six evenly spaced iterations, zero-based. linspace(0, n - 1, k)
                        # with k <= 6 never gives a half, so rounding needs no tie rule.
                        selected = np.unique(
                            np.round(
                                np.linspace(0, iteration_count - 1, min(6, iteration_count))
                            ).astype(int)
                        )
                        figures.extend(
                            plot_component_evolution(
                                result,
                                component_indices=(0,),
                                iteration_indices=tuple(int(index) for index in selected),
                                layout="series",
                                # Three columns: the exploration iterations in the first row,
                                # the consolidation iterations in the second, as DesignOptRs
                                # draws them.
                                columns=3,
                                # One name per design variable: the view indexes the names
                                # with the full-design indices of the component.
                                variable_names=("$x_1$", "$x_2$", "$x_3$"),
                                save_folder=(
                                    None
                                    if archive is None or archive.path is None
                                    else archive.path / "evolution"
                                ),
                            )
                        )
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="tutorial_09_component_solution_space",
                elapsed_seconds=elapsed,
                settings={
                    "seed": seed_record(rng),
                    "plot_evolution": plot_evolution,
                    "validation_samples": validation_samples,
                },
                results={
                    "search": component_search_record(result),
                    "reference": {
                        "disk_radius": DISK_RADIUS,
                        "interval_half_width": INTERVAL_HALF_WIDTH,
                        "volume": PRODUCT_VOLUME,
                    },
                    "comparison": comparison_record(comparison),
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return ComponentLesson(
        result=result,
        layout=layout,
        component_measures=(disk_measure, interval_measure),
        comparison=comparison,
    )


def _text(value: float | None) -> str:
    """Return a measure with four decimals, or ``"unavailable"`` for None."""
    return "unavailable" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 09, record it below RESULTS in the current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the smaller settings of FAST_FIRST_RUN instead of the full lesson",
    )
    arguments = parser.parse_args()
    settings: _FastFirstRun = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
