# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 02: search a candidate box inside a circular region of good designs.

Solution Space Optimization (SSO) grows and trims the box using finite sampled labels.
The largest square inside the circle is the analytic reference for the returned box.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.sso import BoxOptimizationResult, BoxSsoOptions, MappingEvaluator, optimize_box

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def largest_square_half_width(radius: float = 1.0) -> float:
    """Return the half-width of the largest axis-aligned square inside a circle.

    Parameters
    ----------
    radius : float, default=1.0
        Positive circle radius.

    Returns
    -------
    float
        ``radius / sqrt(2)``, about 0.7071 for the unit circle.

    Notes
    -----
    A box with half-widths ``a`` and ``b`` centered at the origin lies inside the circle
    exactly when its corner does: ``a**2 + b**2 <= radius**2``. Its area ``4 * a * b`` is
    largest for ``a = b`` on that limit. The reason is ``2 * a * b <= a**2 + b**2``, with
    equality only for ``a = b``. The largest box is therefore the square with
    ``a = b = radius / sqrt(2)`` and area ``2 * radius**2``.
    """
    return float(radius / np.sqrt(2.0))


def sampled_purity(
    box: Box, *, number_samples: int = 10_000, rng: np.random.Generator | int | None = 29
) -> float:
    """Return the fraction of uniform samples in a box that lie inside the unit circle.

    Parameters
    ----------
    box : Box
        Two-dimensional box to check.
    number_samples : int, default=10000
        Number of independent uniform samples in the box.
    rng : numpy.random.Generator, int, or None, default=29
        Source of the validation random generator: a Generator, an integer seed, or None
        for fresh operating-system entropy. The default seed differs from the search seed.

    Returns
    -------
    float
        Purity: the fraction of samples with ``x**2 + y**2 <= 1``, in ``[0, 1]``.

    Notes
    -----
    The search labels its own samples. This check draws new samples with a separate
    generator, so it does not reuse the evidence that shaped the box. A purity below one
    proves that the box contains designs outside the circle. A purity of one describes only
    the tested samples; it does not prove that every design in the box is good.
    """
    samples = np.random.default_rng(rng).uniform(
        box.lower, box.upper, size=(number_samples, box.lower.size)
    )
    return float(np.mean(np.sum(samples**2, axis=1) <= 1.0))


def run(
    *,
    options: BoxSsoOptions | None = None,
    rng: np.random.Generator | int | None = 7,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BoxOptimizationResult:
    """Return a sampled box-search result for designs inside the unit circle.

    Squared distance from the origin must be no greater than one.
    The Solution Space Optimization (SSO) run starts at the origin and searches inside
    ``[-1.5, 1.5] ** 2``.
    Its default random generator starts from seed 7, so default runs give the same box.
    Finite sampled labels guide growth and trimming. They do not prove that every design
    in the returned box is good.
    The function prints the returned box beside the analytic largest square and an
    independent sampled purity. It then draws one figure: the unit circle, the analytic
    largest square, the returned box (the library view ``plot_box``), and the labeled samples
    of the last iteration. It also draws the usual SSO convergence views of the search, one
    figure per metric over the iterations (the library view ``plot_box_metrics``).

    Parameters
    ----------
    options : BoxSsoOptions, optional
        Search settings, including sample counts, iteration limits, and saved diagnostics.
        Omitted uses ``number_samples=100`` and 20 iterations, split into 14 exploration
        iterations and 6 consolidation iterations. It retains the samples, the acceptance
        labels, and the candidate box of every iteration before and after trimming (the
        boxes feed the ``IntervalBounds`` view).
    rng : numpy.random.Generator, int, or None, default=7
        Random generator, integer seed, or None for fresh entropy. A supplied generator
        advances directly. This function does not change NumPy's global random state.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_02_box_solution_space/<timestamp>``. A relative path
        starts at the current folder. The run folder holds ``Console Output.txt``, a copy of
        the console output, the box figure as ``figure.png``, a Portable Network Graphics
        (PNG) file, and the convergence views as PNG files named after their views in the
        subfolder ``metrics``. None writes no file. Source files are never copied.
    show_figures : bool, default=True
        Show the figures in windows after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the windows, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open in pyplot after the call returns, for further interaction.
        With ``show_figures``, the window opens and the call returns without waiting.
        Without ``show_figures``, nothing is displayed until the caller calls
        ``matplotlib.pyplot.show()``.

    Returns
    -------
    BoxOptimizationResult
        Final candidate box, convergence information, phase history, and the saved
        samples and acceptance labels of every iteration.

    Notes
    -----
    The intentionally small iteration count is suitable for a tutorial, not a
    production convergence recommendation.
    Compare the returned box with :func:`largest_square_half_width`, and check it with
    :func:`sampled_purity`.
    With ``results_folder=None`` and both figure options false, no figure is drawn.
    A figure that fails to draw or save is closed before the error propagates.
    The convergence views read the saved history of every iteration. A view whose metric
    the history does not hold is skipped. The default options keep everything they need.
    """
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_02_box_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        radius = 1.0

        def squared_radius(designs: FloatArray) -> FloatArray:
            """Return squared radius as an (n_samples, 1) raw-performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                squared radius as an (n_samples, 1) raw-performance matrix.

            Notes
            -----
            Summing squared coordinates gives squared Euclidean distance from the origin.
            """
            return np.sum(designs**2, axis=1, keepdims=True)

        evaluator = MappingEvaluator(
            squared_radius,
            performance_upper=radius**2,
        )
        design_space = Box(np.array([-1.5, -1.5]), np.array([1.5, 1.5]))
        if options is None:
            options = BoxSsoOptions(
                number_samples=100,
                maximum_iterations=20,
                maximum_exploration_iterations=14,
                maximum_consolidation_iterations=6,
                save_evaluated_samples=True,
                save_is_acceptable=True,
                save_candidate_box_before_trim=True,
                save_candidate_box_after_trim=True,
            )
        result = optimize_box(
            evaluator,
            np.array([0.0, 0.0]),
            design_space,
            options=options,
            rng=np.random.default_rng(rng),
        )
        box = result.candidate_box
        half_widths = (box.upper - box.lower) / 2.0
        reference = largest_square_half_width(radius)
        # The corner farthest from the origin decides whether the whole box fits in the circle.
        farthest_corner = float(np.sum(np.maximum(box.lower**2, box.upper**2)))
        print("Returned box (lower row, upper row):")
        print(box.as_array())
        print(f"Half-widths {half_widths}, reference square half-width {reference:.4f}")
        print(f"Box area {np.prod(2.0 * half_widths):.4f}, reference square area 2.0000")
        print(f"Farthest corner squared radius {farthest_corner:.4f} (above 1 means outside)")
        validation_samples = 10_000
        purity = sampled_purity(box, number_samples=validation_samples)
        print(f"Independent sampled purity {purity:.4f} ({validation_samples} new samples)")
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt
            from matplotlib.colors import to_hex, to_rgba
            from matplotlib.patches import Circle, PathPatch
            from matplotlib.path import Path as DrawingPath

            from designoptpy.core.plotting.style import (
                BAD_COLOR,
                GOOD_COLOR,
                ITEM_COLORS,
                NEUTRAL_COLOR,
                darker_color,
                figure_style,
            )
            from designoptpy.sso.plotting import plot_box, plot_box_metrics

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # figure_style() gives the figure the font, sizes, and layout of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                # pyplot registers the figure, so plt.show() can display it in a window.
                figure = plt.figure(figsize=(6.4, 6.6))
                figures.append(figure)
                try:
                    axes = figure.subplots()
                    last = result.iterations[-1]
                    if last.evaluated_samples is not None and last.is_acceptable is not None:
                        samples = np.asarray(last.evaluated_samples)
                        acceptable = np.asarray(last.is_acceptable, dtype=bool)
                        inside, outside = samples[acceptable], samples[~acceptable]
                        # This model has no physical feasibility requirement, so accepted means
                        # good. Green and red mean good and bad designs in every library view;
                        # the cross keeps bad designs apart also without color.
                        axes.scatter(
                            inside[:, 0],
                            inside[:, 1],
                            s=12,
                            c=GOOD_COLOR,
                            label="good designs (last iteration)",
                        )
                        if outside.size:
                            axes.scatter(
                                outside[:, 0],
                                outside[:, 1],
                                s=18,
                                c=BAD_COLOR,
                                marker="x",
                                linewidths=1.0,
                                label="bad designs (last iteration)",
                            )
                    # The corners of the returned box can leave the circle by a sliver that
                    # is too thin to see at full size, so an inset magnifies one corner.
                    lower, upper = box.lower, box.upper
                    inset = axes.inset_axes((0.75, 0.75, 0.24, 0.24))
                    half_window = 0.08
                    inset.set_xlim(upper[0] - half_window, upper[0] + half_window)
                    inset.set_ylim(upper[1] - half_window, upper[1] + half_window)
                    inset.set_xticks([])
                    inset.set_yticks([])
                    # The figure style hides the top and right axis lines; the inset keeps a
                    # full frame.
                    inset.spines[["top", "right"]].set_visible(True)
                    inset.spines[:].set_color(NEUTRAL_COLOR)
                    inset.set_title("corner, magnified", fontsize=9, color=NEUTRAL_COLOR, pad=2)
                    for target in (axes, inset):
                        # Only the main axes adds legend entries.
                        main = target is axes
                        target.add_patch(
                            Circle(
                                (0.0, 0.0),
                                radius,
                                fill=False,
                                linestyle="--",
                                edgecolor=NEUTRAL_COLOR,
                            )
                        )
                        plot_box(
                            target,
                            np.array([[-reference] * 2, [reference] * 2]),
                            color=NEUTRAL_COLOR,
                            line_width=1.6,
                            linestyle=(0, (1, 1.5)),
                            label="largest square in the circle" if main else "_nolegend_",
                        )
                        plot_box(
                            target,
                            box.as_array(),
                            color=ITEM_COLORS[0],
                            line_width=2.2 if main else 1.2,
                            label=f"returned box, purity {purity:.3f}" if main else "_nolegend_",
                        )
                        if farthest_corner > radius**2:
                            # The parts of the box outside the circle hold bad designs that
                            # the finite samples did not reveal. The circle, moved onto the box
                            # where it leaves it, outlines the part of the disk in the box. That
                            # outline, traced the other way round after the box outline, leaves
                            # a hole in the box (the nonzero winding rule): the rest of the box
                            # is the area outside the circle. A corner outside the circle keeps
                            # every circle point outside the box within one bound, so moving
                            # the points onto the box gives the exact outline.
                            angles = np.linspace(0.0, -2.0 * np.pi, 721)
                            circle = np.clip(
                                radius * np.column_stack((np.cos(angles), np.sin(angles))),
                                lower,
                                upper,
                            )
                            outline = np.array(
                                [lower, [upper[0], lower[1]], upper, [lower[0], upper[1]], lower]
                            )
                            # Red marks bad designs; the hatch keeps the area apart also
                            # without color, for example in grayscale print.
                            corners = PathPatch(
                                DrawingPath(np.vstack((outline, circle))),
                                facecolor=to_rgba(BAD_COLOR, 0.5),
                                edgecolor=to_hex(darker_color(BAD_COLOR)),
                                hatch="////",
                                linewidth=0.0,
                                label="box area outside the circle" if main else "_nolegend_",
                            )
                            target.add_patch(corners)
                    # A circle patch would get a rectangle legend key; a dashed line keys it.
                    axes.plot(
                        [],
                        [],
                        linestyle="--",
                        color=NEUTRAL_COLOR,
                        label="unit circle (good inside)",
                    )
                    # Lines from the inset to the magnified corner.
                    axes.indicate_inset_zoom(inset, edgecolor=NEUTRAL_COLOR)
                    axes.set_xlim(-1.5, 1.5)
                    axes.set_ylim(-1.5, 1.5)
                    axes.set_aspect("equal")
                    axes.set_xlabel("$x_1$")
                    axes.set_ylabel("$x_2$")
                    # Purity is the fraction of good designs among new uniform samples of the
                    # returned box; the search did not see these samples.
                    axes.text(
                        0.02,
                        0.02,
                        f"purity: share of good designs among {validation_samples:,}\n"
                        "new uniform samples in the returned box",
                        transform=axes.transAxes,
                        fontsize=10,
                        color=NEUTRAL_COLOR,
                    )
                    figure.legend(loc="outside upper center", ncols=2, frameon=False)
                    if archive is not None:
                        assert archive.path is not None
                        figure.savefig(archive.path / "figure.png", dpi=150)

                    def explain_measure(view: Figure) -> None:
                        """Add the validation purity below the measure view.

                        Parameters
                        ----------
                        view : Figure
                            One convergence view; only the measure view gets the note.

                        Returns
                        -------
                        None
                            The function adds a note to ``view`` and returns nothing.

                        Notes
                        -----
                        ``plot_box_metrics`` calls this function for each view before it
                        saves the view, so the saved file holds the note too. The note
                        gives the independent purity; when the final measure is above the
                        reference, it connects that measure with the bad designs that the
                        independent purity check finds.
                        """
                        measure_axes = [
                            axis for axis in view.axes if axis.get_ylabel() == "box measure $V$"
                        ]
                        if not measure_axes:
                            return
                        # The lower middle of the axes, left of the consolidation phase, is
                        # free: there the measure lies well above the axis.
                        # The purity is always reported; the explanation of a measure above
                        # the reference is added only when the measure is above it.
                        exceeds = float(np.prod(2.0 * half_widths)) > (2.0 * reference) ** 2
                        measure_axes[0].text(
                            0.2,
                            0.04,
                            f"independent purity of the\nreturned box: {purity:.3f}"
                            + (
                                "; its bad\ndesigns let $V$ exceed the\nall-good reference"
                                if exceeds
                                else ""
                            ),
                            transform=measure_axes[0].transAxes,
                            ha="left",
                            va="bottom",
                            fontsize=10,
                            color=NEUTRAL_COLOR,
                        )

                    # The usual SSO convergence views: one figure per metric over the
                    # iterations, such as the box measure, its growth rate, the sample
                    # purity, the evaluation count, and the elapsed time. They show how the
                    # exploration phase grows the box and the consolidation phase trims it.
                    figures.extend(
                        plot_box_metrics(
                            # The purity panel draws the target purity of the growth adaptation;
                            # the result holds the options of the run, so the view reads it there.
                            result,
                            # The measure view draws the analytic optimum, the area of the
                            # largest square inside the circle. No box inside the circle is
                            # larger, so a final measure above this line proves that the box
                            # holds bad designs that the finite samples did not find.
                            reference_measure=(2.0 * reference) ** 2,
                            # A box larger than this reference holds bad designs.
                            reference_label="largest all-good box",
                            # Runs before each view is saved: the measure view gets a note.
                            figure_formatter=explain_measure,
                            save_folder=(
                                None
                                if archive is None or archive.path is None
                                else archive.path / "metrics"
                            ),
                        )
                    )
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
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
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Tutorial 02, record it below RESULTS in the current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
