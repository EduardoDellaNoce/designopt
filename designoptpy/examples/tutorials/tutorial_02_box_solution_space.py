# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 02: search candidate boxes inside a disk and inside a sphere of good designs.

Solution Space Optimization (SSO) grows and trims a box using finite sampled labels.
Part 1 searches a box inside the unit disk; the largest square inside the circle is its
analytic reference. Part 2 searches a box inside the ball of radius 5 in three variables;
the largest cube inside the sphere is its analytic reference. The lesson compares each box
with its reference in one table: its volume, the volume ratio, and an independent sampled
purity. It draws the boxes, the usual SSO convergence views, and coordinate-pair projections
of the sphere box, and it saves the settings and numbers of the run in ``Results.json``.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    MappingEvaluator,
    ProjectionEvaluation,
    estimate_solution_space_purity,
    optimize_box,
)

if TYPE_CHECKING or __package__:
    from ._lesson_records import (
        ReferenceComparison,
        bounds_record,
        box_search_record,
        comparison_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )
else:
    from _lesson_records import (
        ReferenceComparison,
        bounds_record,
        box_search_record,
        comparison_record,
        print_reference_comparisons,
        reference_comparison,
        seed_record,
    )

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import Axes3D

#: Radius of the ball of good designs in Part 2: a design is good when its distance from the
#: origin is at most this value.
SPHERE_RADIUS: Final = 5.0
#: Half-width of the largest centered cube inside the sphere, ``5 / sqrt(3)``.
SPHERE_CUBE_HALF_WIDTH: Final = SPHERE_RADIUS / math.sqrt(3.0)
#: Volume of that cube, ``(10 / sqrt(3)) ** 3``, about 192.45.
SPHERE_CUBE_VOLUME: Final = (2.0 * SPHERE_CUBE_HALF_WIDTH) ** 3
#: Number of uniform validation designs of the disk box in Part 1.
DISK_VALIDATION_SAMPLES: Final = 10_000
#: Seed of the independent validation generator of the sphere box.
SPHERE_VALIDATION_SEED: Final = 31
#: Zero-based coordinate pairs of the sphere projections: (x1, x2), (x1, x3), and (x2, x3).
SPHERE_PROJECTION_PAIRS: Final = ((0, 1), (0, 2), (1, 2))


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


def distance_from_origin(designs: FloatArray) -> FloatArray:
    """Return the Euclidean distance of each design from the origin.

    Parameters
    ----------
    designs : FloatArray
        Finite real design matrix of shape (n_samples, 3), one design per row.

    Returns
    -------
    FloatArray
        Distances as an (n_samples, 1) raw-performance matrix.

    Notes
    -----
    With the upper limit 5, the good designs fill the ball of radius 5. ``MappingEvaluator``
    divides by the limit magnitude, so the deficit is ``(distance - 5) / 5``.
    """
    return np.linalg.norm(designs, axis=1, keepdims=True)


def sphere_options() -> BoxSsoOptions:
    """Return the search settings of the sphere part of the lesson.

    No inputs.

    Returns
    -------
    BoxSsoOptions
        100 samples per iteration, 20 exploration and 20 consolidation iterations with fixed
        iteration counts, and the candidate boxes before and after trimming saved for the
        ``IntervalBounds`` convergence view.
    """
    return BoxSsoOptions(
        number_samples=100,
        maximum_exploration_iterations=20,
        maximum_consolidation_iterations=20,
        fixed_exploration_iterations=True,
        fixed_consolidation_iterations=True,
        save_candidate_box_before_trim=True,
        save_candidate_box_after_trim=True,
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BoxLesson(ImmutableArrayRecord):
    """Results of the box lesson: the disk and sphere searches and their comparisons.

    Attributes
    ----------
    disk : BoxOptimizationResult
        Box search inside the unit disk (Part 1), with the saved samples and labels of
        every iteration under the default options.
    sphere : BoxOptimizationResult
        Box search inside the ball of radius 5 (Part 2).
    sphere_reference : Box
        Largest cube inside the sphere, with the half-width ``5 / sqrt(3)``.
    comparisons : tuple[ReferenceComparison, ReferenceComparison]
        Reference comparison rows of the disk box and of the sphere box, in this order.
    sphere_projections : tuple[ProjectionEvaluation, ...] or None
        Evaluated coordinate-pair projections of the sphere box for the pairs
        ``(x1, x2)``, ``(x1, x3)``, and ``(x2, x3)``. ``None`` when no figure was drawn.
    """

    disk: BoxOptimizationResult
    sphere: BoxOptimizationResult
    sphere_reference: Box
    comparisons: tuple[ReferenceComparison, ReferenceComparison]
    sphere_projections: tuple[ProjectionEvaluation, ...] | None


def run(
    *,
    options: BoxSsoOptions | None = None,
    sphere_search_options: BoxSsoOptions | None = None,
    rng: np.random.Generator | int | None = 7,
    projection_samples: int = 10_000,
    validation_samples: int = 10_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BoxLesson:
    """Search a box inside the unit disk and a box inside the sphere, and compare both.

    Part 1, the disk: a design ``[x1, x2]`` is good when its squared distance from the origin
    is at most one. The search starts at the origin inside ``[-1.5, 1.5] ** 2``. The function
    prints the returned box beside the largest square inside the circle, the squared radius of
    its farthest corner, and an independent sampled purity.

    Part 2, the sphere: a design ``[x1, x2, x3]`` is good when its distance from the origin is
    at most 5. The search starts at ``[3, 0, 0]`` inside ``[-6, 6] ** 3``. The function prints
    the stopping reason, the iterations, the evaluated designs, and the returned box, then the
    largest cube inside the sphere.

    After both parts, it prints one reference comparison table with the volume, the analytic
    reference, their ratio, and the sampled purity of each box. Finite sampled labels guide
    growth and trimming. They do not prove that every design in a returned box is good.

    Figures, when drawn: the disk figure ``figure.png`` (the circle, the largest square, the
    returned box, and the labeled samples of the last iteration), the convergence views of
    the disk search in ``metrics``, the 3-D view of the sphere, the returned box, the largest
    cube, and the initial design in ``sphere_box.png``, and three coordinate-pair projections
    of the sphere box in ``sphere_projection.png``. A saved run also saves the convergence
    views of the sphere search in ``sphere_metrics``; they are closed at once and never shown.
    Last, the function prints the elapsed time and, with a run folder, writes ``Results.json``.

    Parameters
    ----------
    options : BoxSsoOptions, optional
        Search settings of the disk part. Omitted uses ``number_samples=100`` and 20
        iterations, split into 14 exploration iterations and 6 consolidation iterations. It
        retains the samples, the acceptance labels, and the candidate box of every iteration
        before and after trimming (the boxes feed the ``IntervalBounds`` view).
    sphere_search_options : BoxSsoOptions, optional
        Search settings of the sphere part. Omitted uses :func:`sphere_options`: 100
        samples, 20 exploration and 20 consolidation iterations.
    rng : numpy.random.Generator, int, or None, default=7
        Start of the search generators: a Generator, an integer seed, or None for fresh
        entropy. The function converts it once with ``numpy.random.default_rng`` and gives each
        search a full copy of that start (``designoptpy.core.sampling.copy_generator``). Both
        searches therefore start from the same state, and a supplied generator does not
        advance. A generator whose seed source is a user-defined ``ISeedSequence`` cannot be
        copied and raises ``TypeError``. This function does not change NumPy's global random
        state.
    projection_samples : int, default=10000
        Positive number of designs of each coordinate-pair projection of the sphere box.
    validation_samples : int, default=10000
        Positive number of uniform validation designs of the sphere box. When it differs from
        the 10000 designs of the disk box, the comparison prints one table per part.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped run folder,
        ``<results_folder>/tutorial_02_box_solution_space/<timestamp>``. A relative path
        starts at the current folder. The run folder holds ``Console Output.txt``, a copy of
        the console output, the figures as Portable Network Graphics (PNG) files
        (``figure.png``, ``sphere_box.png``, ``sphere_projection.png``, and the convergence
        views in the subfolders ``metrics`` and ``sphere_metrics``), and ``Results.json``, the
        settings and numbers of the run. None writes no file. Source files are never copied.
    show_figures : bool, default=True
        Show the figures in windows after the run folder closes. Without ``keep_figures``,
        the call waits until the user closes the windows, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open in pyplot after the call returns, for further interaction,
        for example to rotate the 3-D view. With ``show_figures``, the windows open and the
        call returns without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. The sphere convergence views are saved and
        closed at once, so they are never kept; this keeps the number of open figures low.

    Returns
    -------
    BoxLesson
        Both search results, the analytic cube, the two comparison rows, and the evaluated
        sphere projections.

    Raises
    ------
    TypeError
        If ``projection_samples`` or ``validation_samples`` is not an integer, or ``rng`` is a
        generator that cannot be copied.
    ValueError
        If ``projection_samples`` or ``validation_samples`` is below one. Both checks run
        before the run folder is created.
    RuntimeError
        If the sphere validation returns no estimate. A positive ``validation_samples``
        always gives one, so this signals a library defect.

    Notes
    -----
    How the box search works, with a two-dimensional example: the search starts from a box
    around a good design and grows it in the exploration phase. Suppose the square
    ``[-2, 2] ** 2`` grows to ``[-4, 4] ** 2`` inside the disk of radius 5. Its corner
    ``(4, 4)`` has the squared distance 32 > 25, so the samples near the corners are bad.
    Trimming then moves box faces inward until the sampled bad designs are outside. The
    rectangle ``[-3, 3] x [-4, 4]`` is one good trim: its corners lie on the circle, and its
    area is 48. The consolidation phase samples the box again and trims what remains, without
    growth. A completed search does not establish purity or convergence: its samples are
    finite.

    Analytic cube: a centered cube with the half-width ``a`` has its farthest corner at the
    distance ``sqrt(3) * a``. Setting ``sqrt(3) * a = 5`` gives ``a = 5 / sqrt(3)``, about
    2.8868, and the volume ``(10 / sqrt(3)) ** 3``, about 192.4501. No box inside the ball is
    larger, so the cube is the reference of the sphere box, as the square is the reference of
    the disk box.

    Ratio and purity: the ratio divides the box volume by the reference volume. The problem
    has no physical feasibility requirement, so the acceptable designs are the good designs,
    and a ratio above one proves that the box holds bad designs, even with a sampled purity
    close to one. A larger box is therefore not a better box. Sampled purity is the fraction
    of good designs among new uniform designs in the box. It is a Monte Carlo estimate with
    the standard error ``sqrt(p * (1 - p) / n)``, at most 0.005 for 10000 designs. A purity of
    one does not prove that every design in the box is good.

    Projections: each projection panel varies one coordinate pair over the design space and
    draws the third coordinate uniformly inside the returned box. Green points are good
    designs and red crosses are bad designs; the panel also draws the projected box. A
    projection is a view: it does not change the box. Each point is one sampled completion
    of its two displayed coordinates, so other completions can have other labels.

    Random streams: both searches start from copies of one start state, so a change of the
    options of one search cannot change the other search. The projection designs draw from the
    sphere search generator after its search, so the projection count never changes the box.
    The validation designs come from separate generators with fixed seeds, 29 for the disk and
    31 for the sphere, so validation never reuses the evidence that shaped a box, and the
    validation count never changes a search.

    The intentionally small iteration counts suit a tutorial, not a production convergence
    recommendation. With ``results_folder=None`` and both figure options false, no figure is
    drawn and no projection is evaluated. A figure that fails to draw or save is closed before
    the error propagates. The convergence views read the saved history of every iteration. A
    view whose metric the history does not hold is skipped.
    """
    started = time.perf_counter()
    projection_samples = validate_integer(projection_samples, "projection_samples", minimum=1)
    validation_samples = validate_integer(validation_samples, "validation_samples", minimum=1)
    figures: list[Figure] = []
    sphere_projections: tuple[ProjectionEvaluation, ...] | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_02_box_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # One start state for every search. Each search receives a full copy of it, so the
        # searches do not depend on each other, and a supplied generator does not advance.
        start = np.random.default_rng(rng)

        # Part 1: a box inside the unit disk.
        print("Part 1: box inside the unit disk", flush=True)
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
            rng=copy_generator(start),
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
        disk_validation_samples = DISK_VALIDATION_SAMPLES
        purity = sampled_purity(box, number_samples=disk_validation_samples)
        print(f"Independent sampled purity {purity:.4f} ({disk_validation_samples} new samples)")
        # The comparison row of the disk takes its labels from the same draws as
        # sampled_purity (seed 29), so its purity equals the printed purity.
        disk_samples = np.random.default_rng(29).uniform(
            box.lower, box.upper, size=(disk_validation_samples, 2)
        )
        disk_row = reference_comparison(
            "Disk box (2 variables)",
            volume=float(np.prod(box.upper - box.lower)),
            reference_volume=2.0 * radius**2,
            labels=np.sum(disk_samples**2, axis=1) <= radius**2,
            validation_sample_count=disk_validation_samples,
        )

        # Part 2: a box inside the ball of radius 5 in three variables.
        print(flush=True)
        print("Part 2: box inside the sphere of radius 5", flush=True)
        sphere_evaluator = MappingEvaluator(distance_from_origin, performance_upper=SPHERE_RADIUS)
        sphere_space = Box(np.full(3, -6.0), np.full(3, 6.0))
        sphere_initial = np.array([3.0, 0.0, 0.0])
        # optimize_box draws from this generator directly. After the search, the projection
        # figure continues from its state, so the projection never changes the box.
        sphere_rng = copy_generator(start)
        sphere = optimize_box(
            sphere_evaluator,
            sphere_initial,
            sphere_space,
            options=sphere_options() if sphere_search_options is None else sphere_search_options,
            rng=sphere_rng,
        )
        sphere_box = sphere.candidate_box
        sphere_record = box_search_record(sphere)
        print(
            f"Sphere search: {sphere.termination_reason.value}, {len(sphere.iterations)} "
            f"iterations, {sphere_record['evaluated_rows']} evaluated designs",
            flush=True,
        )
        print("Returned box (lower row, upper row):")
        print(sphere_box.as_array())
        print("A completed search does not establish purity or convergence.")
        sphere_reference = Box(
            np.full(3, -SPHERE_CUBE_HALF_WIDTH), np.full(3, SPHERE_CUBE_HALF_WIDTH)
        )
        print(
            f"Largest cube in the sphere: half-width 5/sqrt(3) = {SPHERE_CUBE_HALF_WIDTH:.4f}, "
            f"volume {SPHERE_CUBE_VOLUME:.4f}"
        )
        # Independent validation: new uniform designs in the box, from their own generator.
        estimate = estimate_solution_space_purity(
            sphere_evaluator,
            sphere_box,
            sphere_box,
            validation_samples,
            rng=SPHERE_VALIDATION_SEED,
        )
        if estimate is None:
            raise RuntimeError("the sphere validation drew no design")
        sphere_row = reference_comparison(
            "Sphere box (3 variables)",
            volume=float(np.prod(sphere_box.upper - sphere_box.lower)),
            reference_volume=SPHERE_CUBE_VOLUME,
            labels=estimate.labels,
            validation_sample_count=estimate.draw_count,
        )
        if sphere_row.validation_sample_count == disk_row.validation_sample_count:
            print_reference_comparisons((disk_row, sphere_row))
        else:
            # The table header states one validation count, so each part gets its own table.
            print_reference_comparisons((disk_row,))
            print_reference_comparisons((sphere_row,))

        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib and the plotting views load only when a figure is drawn, so a run
            # without figures does not pay their import time.
            import matplotlib.pyplot as plt
            from matplotlib.colors import to_hex, to_rgba
            from matplotlib.lines import Line2D
            from matplotlib.patches import Circle, Patch, PathPatch
            from matplotlib.path import Path as DrawingPath

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.geometry import plot_sphere_3d
            from designoptpy.core.plotting.style import (
                BAD_COLOR,
                GOOD_COLOR,
                ITEM_COLORS,
                NEUTRAL_COLOR,
                darker_color,
                figure_size,
                figure_style,
            )
            from designoptpy.sso.plotting import (
                plot_box,
                plot_box_metrics,
                plot_selective_projection,
            )

            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when it is created: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            # figure_style() gives the figure the font, sizes, and layout of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    if archive is not None and archive.path is not None:
                        # The convergence views of the sphere search are many diagnostic
                        # figures. A saved run saves and closes them at once, before the
                        # figures that stay open are drawn, so the number of open figures
                        # stays low.
                        plot_box_metrics(
                            sphere,
                            # The measure view draws the volume of the largest cube.
                            reference_measure=SPHERE_CUBE_VOLUME,
                            reference_label="largest all-good box",
                            save_folder=archive.path / "sphere_metrics",
                            close_after_saving=True,
                        )
                    figure = plt.figure(figsize=figure_size("square"))
                    figures.append(figure)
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
                    figure.legend(loc="outside upper center", ncols=1, frameon=False)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "figure.png")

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
                        # The purity is always reported; the explanation of a measure above
                        # the reference is added only when the measure is above it.
                        exceeds = float(np.prod(2.0 * half_widths)) > (2.0 * reference) ** 2
                        # A legend with only a title is a text box that Matplotlib places
                        # where it covers the fewest data points and lines (loc="best"), so
                        # the note stays clear of the measure and the reference line.
                        note = measure_axes[0].legend(
                            handles=[],
                            # Lines of at most 20 characters keep the box narrow, so a free
                            # place beside the data can hold it.
                            title=f"independent purity\nof the returned box:\n{purity:.3f}"
                            + (
                                "; its bad\ndesigns let $V$\nexceed the all-good\nreference"
                                if exceeds
                                else ""
                            ),
                            title_fontproperties={"size": 10},
                            alignment="left",
                            loc="best",
                            frameon=False,
                        )
                        note.get_title().set_color(NEUTRAL_COLOR)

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
                    # The sphere, the returned box, the largest cube, and the initial design.
                    # pyplot registers the figure, so plt.show() can display it in a window.
                    sphere_figure = plt.figure(figsize=figure_size("square"))
                    figures.append(sphere_figure)
                    scene = cast("Axes3D", sphere_figure.add_subplot(projection="3d"))
                    # At most five ticks per axis keep the tick labels of the square view apart.
                    scene.locator_params(nbins=4)
                    # Green marks good designs: the ball holds every good design.
                    plot_sphere_3d(scene, np.zeros(3), SPHERE_RADIUS, color=GOOD_COLOR, alpha=0.15)
                    plot_box(scene, sphere_box, color=ITEM_COLORS[0], alpha=0.25)
                    plot_box(
                        scene,
                        sphere_reference,
                        color=NEUTRAL_COLOR,
                        alpha=0.0,
                        line_width=1.2,
                        linestyles="--",
                    )
                    scene.scatter(
                        sphere_initial[0:1],
                        sphere_initial[1:2],
                        sphere_initial[2:3],
                        marker="x",
                        s=60,
                        c=NEUTRAL_COLOR,
                        depthshade=False,
                    )
                    scene.set_xlim(-6.0, 6.0)
                    scene.set_ylim(-6.0, 6.0)
                    scene.set_zlim(-6.0, 6.0)
                    scene.set_xlabel("$x_1$")
                    scene.set_ylabel("$x_2$")
                    scene.set_zlabel("$x_3$")
                    # One scale on the three axes keeps the sphere round and the cube cubic.
                    # The zoom below one keeps the tick labels inside the figure.
                    scene.set_box_aspect((1.0, 1.0, 1.0), zoom=0.85)
                    # Surfaces and boxes of 3-D axes have no simple legend keys, so explicit
                    # keys stand for them.
                    sphere_figure.legend(
                        handles=[
                            Patch(
                                facecolor=to_rgba(GOOD_COLOR, 0.3),
                                edgecolor="none",
                                label="limit of good designs (sphere of radius 5)",
                            ),
                            Patch(
                                facecolor=to_rgba(ITEM_COLORS[0], 0.25),
                                edgecolor=ITEM_COLORS[0],
                                label="returned box",
                            ),
                            Line2D(
                                [],
                                [],
                                color=NEUTRAL_COLOR,
                                linestyle="--",
                                label="largest cube in the sphere",
                            ),
                            Line2D(
                                [],
                                [],
                                color=NEUTRAL_COLOR,
                                marker="x",
                                linestyle="none",
                                label="initial design",
                            ),
                        ],
                        loc="outside upper center",
                        # One column keeps the legend inside the width of the square figure.
                        ncols=1,
                        frameon=False,
                    )
                    if archive is not None and archive.path is not None:
                        save_figure(sphere_figure, archive.path / "sphere_box.png")
                    # Each panel varies one coordinate pair over the design space and draws the
                    # third coordinate inside the returned box. The samples continue the
                    # generator of the sphere search, so they never change the box.
                    projection = plot_selective_projection(
                        sphere_evaluator,
                        sphere_box,
                        sphere_space,
                        desired_pairs=SPHERE_PROJECTION_PAIRS,
                        number_samples=projection_samples,
                        rng=sphere_rng,
                        columns=3,
                        axes_labels=("$x_1$", "$x_2$", "$x_3$"),
                    )
                    figures.append(projection.figure)
                    sphere_projections = projection.projections
                    if archive is not None and archive.path is not None:
                        save_figure(projection.figure, archive.path / "sphere_projection.png")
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
                run_name="tutorial_02_box_solution_space",
                elapsed_seconds=elapsed,
                settings={
                    "seed": seed_record(rng),
                    "projection_samples": projection_samples,
                    "validation_samples": validation_samples,
                },
                results={
                    "disk": {
                        "search": box_search_record(result),
                        "reference_half_width": reference,
                        "farthest_corner_squared_radius": farthest_corner,
                        "comparison": comparison_record(disk_row),
                    },
                    "sphere": {
                        "search": sphere_record,
                        "reference_box": bounds_record(sphere_reference),
                        "comparison": comparison_record(sphere_row),
                        "projection": _projection_record(sphere_projections, projection_samples),
                    },
                },
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return BoxLesson(
        disk=result,
        sphere=sphere,
        sphere_reference=sphere_reference,
        comparisons=(disk_row, sphere_row),
        sphere_projections=sphere_projections,
    )


def _projection_record(
    projections: tuple[ProjectionEvaluation, ...] | None, sample_count: int
) -> dict[str, RunResultsValue] | None:
    """Return the counts of good and bad projection designs per pair, or ``None``.

    Parameters
    ----------
    projections : tuple[ProjectionEvaluation, ...] or None
        Evaluated projections of the sphere box, or ``None`` when no figure was drawn.
    sample_count : int
        Designs per projection pair.

    Returns
    -------
    dict or None
        ``pairs`` (zero-based variable pairs), ``sample_count``, ``good_counts``, and
        ``bad_counts`` per pair, or ``None`` without projections. The problem has no physical
        feasibility requirement, so every design that is not good is bad.
    """
    if projections is None:
        return None
    good_counts = [int(np.count_nonzero(item.is_good)) for item in projections]
    return {
        "pairs": [list(pair) for pair in SPHERE_PROJECTION_PAIRS],
        "sample_count": sample_count,
        "good_counts": [count for count in good_counts],
        "bad_counts": [sample_count - count for count in good_counts],
    }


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
    # Display the INFO records, one per iteration, while the searches run.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
