# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 09: search separate candidate regions for two groups of design variables.

Solution Space Optimization (SSO) evaluates the combined designs while retaining each
component's geometry. The combined designs are all combinations of one value from each
component region: their Cartesian product.
The exact acceptable intervals ``[-1, 1]`` and ``[-0.5, 0.5]`` are the analytic reference.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.sso import (
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    MappingEvaluator,
    PlanarRegion,
    PlanarTrimmingOptions,
    optimize_components,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Exact acceptable interval of each component: ``x[0]**2 <= 1`` and ``x[1]**2 <= 0.25``.
ANALYTIC_INTERVALS: tuple[tuple[float, float], ...] = ((-1.0, 1.0), (-0.5, 0.5))


def sampled_purity(
    result: ComponentOptimizationResult,
    *,
    number_samples: int = 2_000,
    rng: np.random.Generator | int | None = 31,
) -> float:
    """Return the fraction of sampled combined designs that meet both requirements.

    The function draws ``number_samples`` values uniformly from each component region, pairs
    them into combined designs ``[x0, x1]``, and tests ``x0**2 <= 1`` and ``x1**2 <= 0.25``
    directly.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Result of :func:`run`, with one one-variable region per component in variable order.
    number_samples : int, default=2000
        Positive number of combined designs to test.
    rng : numpy.random.Generator, int, or None, default=31
        Source of the validation random generator: a Generator, an integer seed, or None
        for fresh operating-system entropy. The default seed differs from the search seed.

    Returns
    -------
    float
        Purity: the fraction of tested combined designs that meet both requirements, in ``[0, 1]``.

    Raises
    ------
    RuntimeError
        If a component region accepts too few uniform candidates, for example an empty region.

    Notes
    -----
    Draw candidates uniformly in a box that contains the region, its membership box, and keep
    the candidates that the region classifies as inside. This method is rejection sampling.
    The kept values are uniform in the region. Independent uniform values for each component
    are uniform in the Cartesian product, the set of all combined designs. The new generator
    keeps this check separate from the samples that shaped the regions. A purity of one
    describes the tested designs only.
    """
    generator = np.random.default_rng(rng)
    columns = []
    for index, item in enumerate(result.candidate_regions):
        region = cast(CandidateRegion, item)
        box = region.membership_box if region.membership_box is not None else region.bounds
        # Keep each accepted block and stack the blocks once, so no pass copies earlier rows.
        accepted = []
        kept = 0
        attempts = 0
        while kept < number_samples:
            attempts += 1
            if attempts > 100:
                raise RuntimeError(f"component region {index} accepted too few candidates")
            candidates = generator.uniform(
                box.lower, box.upper, size=(number_samples, box.dimension)
            )
            accepted.append(candidates[region.classify(candidates).is_inside])
            kept += len(accepted[-1])
        columns.append(np.vstack(accepted)[:number_samples])
    designs = np.hstack(columns)
    return float(np.mean((designs[:, 0] ** 2 <= 1.0) & (designs[:, 1] ** 2 <= 0.25)))


def run(
    *,
    options: ComponentSsoOptions | None = None,
    rng: np.random.Generator | int | None = 19,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ComponentOptimizationResult:
    """Return two component regions for a system with separable squared-variable measures.

    The requirements are ``x[0] ** 2 <= 1`` and ``x[1] ** 2 <= 0.25``.
    ComponentLayout places each variable in its own group.
    Solution Space Optimization (SSO) assesses the combined designs while each region uses its
    own trimming geometry.
    Factories initialize those geometries from local seed boxes.
    The default generator starts from seed 19, so default runs give the same regions.
    The function prints the region measures beside the analytic interval lengths and an
    independent sampled purity. It then draws one figure: each component region (the library
    view ``plot_region``) over its exact acceptable interval.

    Parameters
    ----------
    options : ComponentSsoOptions, optional
        Component factories, search limits, sampling policy, and saved diagnostics.
        Omitted compares planar trimming and corner removal with 100 samples and eight
        iterations, split into five exploration iterations and three consolidation iterations.
        A supplied factory list must match the two one-variable component groups.
    rng : numpy.random.Generator, int, or None, default=19
        Random generator, integer seed, or None for fresh entropy. A supplied generator
        advances directly. NumPy's global random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_09_component_solution_space/<timestamp>``. A relative
        path starts at the current folder. The run folder holds ``Console Output.txt``, a
        copy of the console output, and the figure as ``figure.png``, a Portable Network
        Graphics (PNG) file. None writes no file. Source files are never copied.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns, for further interaction.
        With ``show_figures``, the window opens and the call returns without waiting.
        Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    ComponentOptimizationResult
        Candidate region for each component, combined feasibility estimates,
        phase history, and termination information.

    Raises
    ------
    RuntimeError
        If the independent purity check cannot sample a component region, for example an
        empty region (see :func:`sampled_purity`).

    Notes
    -----
    A factory is a function or object that creates a new geometry. The Cartesian product
    combines one design from each component region.
    Planar trimming retains the side of a plane supported by kept samples.
    Its slack of 0.5 places the cut halfway through the displacement allowed by the evidence.
    Corner removal excludes an axis-aligned corner beyond its anchor in every coordinate.
    In one dimension, both geometries trim interval ends. Their difference becomes clearer
    in a two-variable component, where an oblique plane differs from an axis-aligned corner.
    To explore that difference interactively, group two variables in one component and
    define the corresponding system measures before comparing factories.
    The sample and iteration limits keep this first lesson small. Returned feasibility
    fractions describe sampled combinations; they do not certify the full Cartesian product.
    Compare the region measures with the analytic interval lengths 2 and 1, and check the
    combined designs with :func:`sampled_purity`.
    With ``results_folder=None`` and both figure options false, no figure is drawn.
    A figure that fails to draw or save is closed before the error propagates.
    """
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_09_component_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        def component_measures(designs: FloatArray) -> FloatArray:
            """Return [x0**2, x1**2] as an (n_samples, 2) performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                [x0**2, x1**2] as an (n_samples, 2) performance matrix.

            Notes
            -----
            Each response depends on one component, so the exact acceptable product has
            separable interval bounds.
            """
            return np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2))

        evaluator = MappingEvaluator(
            component_measures,
            performance_upper=np.array([1.0, 0.25]),
        )
        domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
        layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
        if options is None:
            options = ComponentSsoOptions(
                candidate_factories=(
                    partial(
                        PlanarRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.5)
                    ),
                    CornerRemovalRegion,
                ),
                number_samples=100,
                maximum_iterations=8,
                maximum_exploration_iterations=5,
                maximum_consolidation_iterations=3,
            )
        result = optimize_components(
            evaluator,
            np.array([0.0, 0.0]),
            domain,
            layout,
            options=options,
            rng=np.random.default_rng(rng),
        )
        measures = [cast(CandidateRegion, region).measure for region in result.candidate_regions]
        print(f"Component measures {measures}, analytic interval lengths [2.0, 1.0]")
        print(f"Independent sampled purity of combined designs {sampled_purity(result):.4f}")
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt
            from matplotlib.colors import to_hex

            from designoptpy.core.plotting.style import (
                ITEM_COLORS,
                NEUTRAL_COLOR,
                PHASE_COLOR,
                darker_color,
                figure_style,
            )
            from designoptpy.sso.plotting import plot_region

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # figure_style() gives the figure the font, sizes, and layout of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                # pyplot registers the figure, so plt.show() can display it in a window.
                figure = plt.figure(figsize=(6.4, 3.2))
                try:
                    axes = figure.subplots()
                    count = len(ANALYTIC_INTERVALS)
                    for index, (item, (lower, upper)) in enumerate(
                        zip(result.candidate_regions, ANALYTIC_INTERVALS, strict=True)
                    ):
                        # x_1 is the top row. The exact acceptable interval is a wide
                        # light-grey bar; the region the search returned (blue, from
                        # plot_region) lies on it.
                        level = float(count - 1 - index)
                        axes.plot(
                            [lower, upper],
                            [level, level],
                            color=PHASE_COLOR,
                            linewidth=10,
                            solid_capstyle="butt",
                            label="exact acceptable interval" if index == 0 else "_nolegend_",
                        )
                        lines = plot_region(axes, cast(CandidateRegion, item), y_value=level)
                        if not isinstance(lines, tuple) or not lines:
                            continue
                        if index == 0:
                            lines[0].set_label("component region (search result)")
                        # The bounds of the search result (above the bar) and of the exact
                        # interval (below it) make small differences readable.
                        found = np.concatenate([np.asarray(line.get_xdata()) for line in lines])
                        for value, shift, color in (
                            (float(found.min()), 7.0, to_hex(darker_color(ITEM_COLORS[0]))),
                            (float(found.max()), 7.0, to_hex(darker_color(ITEM_COLORS[0]))),
                            (lower, -7.0, NEUTRAL_COLOR),
                            (upper, -7.0, NEUTRAL_COLOR),
                        ):
                            axes.annotate(
                                f"${value:.3f}$",
                                xy=(value, level),
                                xytext=(0.0, shift),
                                textcoords="offset points",
                                horizontalalignment="center",
                                verticalalignment="bottom" if shift > 0 else "top",
                                color=color,
                                fontsize=10,
                            )
                    axes.set_yticks(
                        [float(count - 1 - index) for index in range(count)],
                        [f"$x_{{{index + 1}}}$" for index in range(count)],
                    )
                    axes.set_ylim(-0.6, count - 0.4)
                    axes.set_xlabel("variable value")
                    axes.grid(visible=False, axis="y")
                    figure.legend(loc="outside upper center", ncols=2, frameon=False)
                    if archive is not None:
                        assert archive.path is not None
                        figure.savefig(archive.path / "figure.png", dpi=150)
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    plt.close(figure)
                    raise
            figures.append(figure)
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 09, record it below RESULTS in the current folder, and show its figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
