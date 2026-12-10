# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 02: search boxes of good designs inside a disk and inside a sphere.

A box solution space is an axis-aligned box in which every design should be good. Each
variable then gets an interval, and any combination of values from the intervals is good.
Solution Space Optimization (SSO) finds such a box from finite sampled labels. The search
starts from a box around a good design. The exploration phase grows the box and trims it.
Trimming moves box faces inward until the sampled bad designs lie outside. The consolidation
phase samples the box again and trims what remains, without growth.

A two-dimensional example: the square ``[-2, 2] ** 2`` grows to ``[-4, 4] ** 2`` inside the
disk of radius 5. Its corner ``(4, 4)`` has the squared distance 32 > 25, so the samples near
the corners are bad. The rectangle ``[-3, 3] x [-4, 4]`` is one good trim: its corners lie on
the circle, and its area is 48.

The lesson has two parts:

1. The disk. A design ``[x1, x2]`` is good when ``x1**2 + x2**2 <= 1``. The search starts
   at the origin inside ``[-1.5, 1.5] ** 2``. The analytic reference is the largest square
   inside the circle (:func:`largest_square_half_width`).
2. The sphere. A design ``[x1, x2, x3]`` is good when its distance from the origin is at most
   5. The search starts at ``[3, 0, 0]`` inside ``[-6, 6] ** 3``. A centered cube with the
   half-width ``a`` has its farthest corner at the distance ``sqrt(3) * a``. Setting
   ``sqrt(3) * a = 5`` gives ``a = 5 / sqrt(3)``, about 2.8868, and the volume
   ``(10 / sqrt(3)) ** 3``, about 192.45. No box inside the ball is larger, so this cube is
   the analytic reference.

Reference comparison. The lesson sets each box beside its reference: the volume, the ratio
of the volume to the reference volume, and the sampled purity. The problem has no physical
feasibility requirement, so the acceptable designs are the good designs. A ratio above one of
an exact volume, such as a box volume, then proves that the box holds bad designs, even when
its sampled purity is close to one. A larger box is therefore not a better box. A Monte Carlo
volume estimate, such as the measure of a planar component region (tutorial 09), has sampling
error. Its ratio can exceed one although the region holds only good designs, so such a ratio
alone proves nothing. Sampled purity is the fraction of acceptable designs among new uniform
validation designs in the box. It is a Monte Carlo estimate with the standard error
``sqrt(p * (1 - p) / n)``, at most 0.005 for 10000 designs. A purity below one proves that
the box holds bad designs. A purity of one does not prove that every design in the box is
good, and a completed search does not establish purity or convergence.

Projections. Each panel of the sphere projection varies one coordinate pair over the design
space and draws the third coordinate uniformly inside the returned box. A projection is a
view: it does not change the box. Each point is one sampled completion of its two displayed
coordinates, so other completions can have other labels.

Random streams. Both searches start from copies of one start state, so a change of the
options of one search cannot change the other search. The projection designs continue the
generator of the sphere search after the search, so the projection count never changes the
box. The validation designs come from separate generators with fixed seeds, so validation
never reuses the evidence that shaped a box, and the validation count never changes a search.

The small iteration counts suit a tutorial. They are not a recommendation for production
convergence.

The output. The run prints the disk box beside the largest square, the squared radius of
its farthest corner (above 1 means outside the circle), and its sampled purity. It then
prints the stopping reason, the iterations, the evaluated designs, and the box of the sphere
search beside the largest cube, the reference comparison table, and the elapsed time. The
figures:

- ``figure.png``: the circle, the largest square, the returned box, and the labeled samples
  of the last iteration. Green dots are good designs and red crosses are bad designs. An
  inset magnifies one corner. When the box leaves the circle, a hatched red area marks the
  box area outside the circle.
- ``metrics``: the SSO convergence views of the disk search. The measure view draws the area
  of the largest square; a final measure above this line proves that the box holds bad
  designs.
- ``sphere_box.png``: the sphere, the returned box, the largest cube, and the initial design
  in 3-D.
- ``sphere_projection.png``: the three coordinate-pair projections of the sphere box.
- ``sphere_metrics``: the convergence views of the sphere search, only in a saved run. They
  are saved and closed at once, and never shown.

Run ``uv run python examples/tutorials/tutorial_02_box_solution_space.py`` from
``designoptpy``. The script prints one progress record per iteration, records the run in a
new ``RESULTS/tutorial_02_box_solution_space/<timestamp>`` folder below the current folder,
writes ``Results.json`` (the settings and the numbers of the run), and shows the figures.
``--no-save`` writes no file, and ``--no-show`` opens no window.

Interactive path (from a Python session started in ``designoptpy``)::

    from examples.tutorials.tutorial_02_box_solution_space import run

    result = run(results_folder=None, show_figures=False)
    result.disk.candidate_box, result.sphere.candidate_box
    result.comparisons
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
    largest for ``a = b`` on that limit, because ``2 * a * b <= a**2 + b**2`` with equality
    only for ``a = b``. The largest box is therefore the square with
    ``a = b = radius / sqrt(2)`` and the area ``2 * radius**2``.
    """
    return float(radius / np.sqrt(2.0))


def sampled_purity(
    box: Box, *, number_samples: int = 10_000, rng: np.random.Generator | int | None = 29
) -> float:
    """Return the fraction of uniform samples in a box that lie inside the unit circle.

    The samples come from their own generator, so the check does not reuse the evidence that
    shaped the box.

    Parameters
    ----------
    box : Box
        Two-dimensional box to check.
    number_samples : int, default=10000
        Number of independent uniform samples in the box.
    rng : numpy.random.Generator, int, or None, default=29
        Validation generator, integer seed, or None for fresh operating-system entropy. The
        default seed differs from the search seed.

    Returns
    -------
    float
        Purity: the fraction of samples with ``x**2 + y**2 <= 1``, in ``[0, 1]``.
    """
    samples = np.random.default_rng(rng).uniform(
        box.lower, box.upper, size=(number_samples, box.lower.size)
    )
    return float(np.mean(np.sum(samples**2, axis=1) <= 1.0))


def distance_from_origin(designs: FloatArray) -> FloatArray:
    """Return the Euclidean distance of each design row from the origin, shape (n_samples, 1)."""
    return np.linalg.norm(designs, axis=1, keepdims=True)


def sphere_options() -> BoxSsoOptions:
    """Return the search settings of the sphere part of the lesson.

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

    The module docstring describes the two parts, the theory, and the output. A figure that
    fails to draw or save is closed before the error propagates.

    Parameters
    ----------
    options : BoxSsoOptions, optional
        Search settings of the disk part. Omitted uses ``number_samples=100`` and 20
        iterations, split into 14 exploration iterations and 6 consolidation iterations. It
        saves the samples, the acceptance labels, and the candidate box of every iteration
        before and after trimming. The convergence views read this saved history; a view whose
        metric the history does not hold is skipped.
    sphere_search_options : BoxSsoOptions, optional
        Search settings of the sphere part. Omitted uses :func:`sphere_options`.
    rng : numpy.random.Generator, int, or None, default=7
        Start of the search generators: a Generator, an integer seed, or None for fresh
        entropy. The function converts it once with ``numpy.random.default_rng``, and each
        search draws from a full copy (``designoptpy.core.sampling.copy_generator``). A supplied
        generator does not advance, and NumPy's global random state does not change.
    projection_samples : int, default=10000
        Positive number of designs of each coordinate-pair projection of the sphere box.
    validation_samples : int, default=10000
        Positive number of uniform validation designs of the sphere box. When it differs from
        the 10000 designs of the disk box, the comparison prints one table per part.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder ``<results_folder>/tutorial_02_box_solution_space/<timestamp>``,
        which holds ``Console Output.txt``, the figures of the module docstring, and
        ``Results.json``. A relative path starts at the current folder. None writes no file.
    show_figures : bool, default=True
        Show the figures in windows after the run folder closes. Without ``keep_figures``, the
        call waits until the windows close, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open after the call returns, for example to rotate the 3-D view.
        With ``show_figures``, the call does not wait; without it, call
        ``matplotlib.pyplot.show()`` to display the figures. The sphere convergence views are
        never kept.

    Returns
    -------
    BoxLesson
        Both search results, the analytic cube, the two comparison rows, and the evaluated
        sphere projections.

    Raises
    ------
    TypeError
        If ``projection_samples`` or ``validation_samples`` is not an integer, or ``rng`` is a
        generator that ``copy_generator`` cannot copy.
    ValueError
        If ``projection_samples`` or ``validation_samples`` is below one.
    RuntimeError
        If the sphere validation returns no estimate. A positive ``validation_samples``
        always gives one, so this signals a library defect.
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
            """Return the squared radius of each design row, shape (n_samples, 1)."""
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
                text_size,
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
                    # The right-aligned title ends at the inset edge, inside the figure.
                    inset.set_title(
                        "corner, magnified",
                        fontsize=text_size("note"),
                        color=NEUTRAL_COLOR,
                        pad=2,
                        loc="right",
                    )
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
                        f"purity: share of good designs among {disk_validation_samples:,}\n"
                        "new uniform samples in the returned box",
                        transform=axes.transAxes,
                        fontsize=text_size("note"),
                        color=NEUTRAL_COLOR,
                    )
                    # Two columns keep the legend short, so the axes get more of the square figure.
                    figure.legend(
                        loc="outside upper center", ncols=2, columnspacing=1.0, frameon=False
                    )
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "figure.png")

                    def explain_measure(view: Figure) -> None:
                        """Add the validation purity to the measure view.

                        ``plot_box_metrics`` calls this function for each view before it
                        saves the view, so the saved file holds the note too. When the final
                        measure is above the reference, the note connects that measure with
                        the bad designs that the purity check finds.

                        Parameters
                        ----------
                        view : Figure
                            One convergence view. Other views stay unchanged.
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
                            title_fontproperties={"size": text_size("legend")},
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
                    # Fixed drawing order instead of depth sorting: the box and the dashed cube,
                    # the sphere, its outline, then the initial design on top. The box and the
                    # cube lie inside the sphere, so the translucent sphere tints them, as in the
                    # depth-sorted DesignOptRs scene. The box edge of 1.8 points is the
                    # DesignOptRs edge of 2.5 pixels.
                    scene.computed_zorder = False
                    plot_box(scene, sphere_box, color=ITEM_COLORS[0], alpha=0.25, line_width=1.8)
                    # The twelve cube edges are separate dashed lines. Box faces would draw each
                    # edge twice with different dash phases, so a dashed edge could look solid.
                    # The thin dash is the 1.2-pixel cube edge of DesignOptRs.
                    cube_corners = np.array(
                        [
                            [x, y, z]
                            for x in (sphere_reference.lower[0], sphere_reference.upper[0])
                            for y in (sphere_reference.lower[1], sphere_reference.upper[1])
                            for z in (sphere_reference.lower[2], sphere_reference.upper[2])
                        ]
                    )
                    for first in range(8):
                        for axis in range(3):
                            if first >> (2 - axis) & 1:
                                continue
                            edge = cube_corners[[first, first | 1 << (2 - axis)]]
                            scene.plot(
                                edge[:, 0],
                                edge[:, 1],
                                edge[:, 2],
                                color=NEUTRAL_COLOR,
                                linewidth=0.9,
                                linestyle="--",
                            )
                    plot_sphere_3d(scene, np.zeros(3), SPHERE_RADIUS, color=GOOD_COLOR, alpha=0.15)
                    # The outline of the sphere: in the orthographic view, the circle of the
                    # sphere radius in the screen plane through the center. The camera angles
                    # set below give the two screen directions.
                    azimuth, elevation = np.radians(35.0), np.radians(25.0)
                    horizontal = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
                    vertical = np.array(
                        [
                            -np.sin(elevation) * np.cos(azimuth),
                            -np.sin(elevation) * np.sin(azimuth),
                            np.cos(elevation),
                        ]
                    )
                    angles = np.linspace(0.0, 2.0 * np.pi, 257)
                    outline = SPHERE_RADIUS * (
                        np.cos(angles)[:, np.newaxis] * horizontal
                        + np.sin(angles)[:, np.newaxis] * vertical
                    )
                    sphere_edge = to_hex(darker_color(GOOD_COLOR, 0.6))
                    scene.plot(*outline.T, color=sphere_edge, linewidth=0.75)
                    scene.scatter(
                        sphere_initial[0:1],
                        sphere_initial[1:2],
                        sphere_initial[2:3],
                        # A dot, as DesignOptRs draws the initial design: a cross marks bad designs.
                        marker="o",
                        s=40,
                        c=NEUTRAL_COLOR,
                        depthshade=False,
                    )
                    scene.set_xlim(-6.0, 6.0)
                    scene.set_ylim(-6.0, 6.0)
                    scene.set_zlim(-6.0, 6.0)
                    # The larger label pad keeps the x1 and x2 labels clear of the middle ticks.
                    scene.set_xlabel("$x_1$", labelpad=10)
                    scene.set_ylabel("$x_2$", labelpad=10)
                    scene.set_zlabel("$x_3$")
                    # One scale on the three axes keeps the sphere round and the cube cubic.
                    # The zoom below one keeps the tick labels inside the figure.
                    scene.set_box_aspect((1.0, 1.0, 1.0), zoom=0.84)
                    # The orthographic view of DesignOptRs keeps parallel box edges parallel.
                    scene.set_proj_type("ortho")
                    scene.view_init(elev=25, azim=35)
                    # Open panes without grid lines: the frame reads as the wire frame of the
                    # DesignOptRs scene and does not compete with the box edges.
                    scene.grid(False)
                    for axis in (scene.xaxis, scene.yaxis, scene.zaxis):
                        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
                        axis.pane.set_edgecolor("0.75")
                    # Surfaces and boxes of 3-D axes have no simple legend keys, so explicit
                    # keys stand for them.
                    sphere_figure.legend(
                        handles=[
                            Patch(
                                facecolor=to_rgba(GOOD_COLOR, 0.3),
                                edgecolor=sphere_edge,
                                label="sphere of radius 5 (good inside)",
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
                                marker="o",
                                linestyle="none",
                                label="initial design",
                            ),
                        ],
                        # Inside the figure, out of the layout: the scene keeps the whole square,
                        # and the legend sits in the empty top band of the orthographic view,
                        # directly above the frame.
                        loc="upper center",
                        bbox_to_anchor=(0.5, 0.99),
                        # Two columns keep the legend short, so the scene gets more of the figure;
                        # short keys and column gaps keep both columns inside the figure width.
                        ncols=2,
                        handlelength=1.4,
                        columnspacing=1.0,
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
                        # One row of three square panels, as DesignOptRs draws them.
                        columns=3,
                        axes_labels=("$x_1$", "$x_2$", "$x_3$"),
                        # The only performance requirement, named by what a bad design does.
                        projection_options={
                            "requirement_labels": ("bad design: distance from the origin above 5",)
                        },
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
