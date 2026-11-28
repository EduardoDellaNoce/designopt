# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the cumulative score of one, two, and three product variants that share a component.

Run from designoptpy with ``python examples/research_studies/partial_commonality_score.py``.

Problem. A product family shares a component between several product variants. One component
design serves all variants of a commonality pattern (a set of variants that share the
component) only if it lies in the component solution space of every variant in the pattern.
The study draws the score that ranks component designs for the patterns of the first ``k``
variants, ``k = 1, 2, 3``.

Model. Each variant region is a circle in the unit square ``[0, 1]^2``, an
:class:`~designoptpy.sso.AnalyticalRegion` with the score
``(x1 - c1)^2 + (x2 - c2)^2 - R^2`` (:func:`circle_score`). The centers are ``(0.3, 0.3)``,
``(0.7, 0.6)``, and ``(0.4, 0.7)``, and every radius is ``R = 0.3``. The regions ignore their
sampling boxes (``consider_sampling_box=False``), so membership and score come from the
circles alone.

The cumulative score, :func:`designoptpy.sso.family.component_cumulative_score` with
``use_variant_score=True``, treats the region scores of a design as deficits. A row with a
positive deficit scores the Euclidean norm of its positive deficits. A row whose deficits all
satisfy their regions scores the negative geometric mean of the margin magnitudes. Membership
then fixes the sign: a design inside every region of the pattern gets ``-|s|``, any other
design ``max(|s|, tiny)`` with the smallest positive normal float ``tiny``. The score is
therefore at most zero exactly when every variant of the pattern accepts the design. The
magnitude still changes continuously near a smooth boundary, so the score leads a search
toward the shared region.

Reading the figures. The shared region of the pattern is where every circle accepts the
design, the area inside the zero contour. It shrinks quickly as variants join the pattern. The
negative contour levels are finer for two and three variants, so they resolve the small
interior of the shared region. Near zero, the negative levels take colors near the grey center
of the signed colormap; they stay visible, because that grey has a contrast of 3:1 with white.

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints,
for each ``k``, the minimum score with its location and the fraction of grid points with a
score of at most zero (an area estimate of the shared region). It records the console output
in a new ``RESULTS/partial_commonality_score/<timestamp>`` folder below the current folder and
saves the figures ``variant_regions.png`` (the three circles) and
``partial_commonality_score_1.png`` to ``partial_commonality_score_3.png`` (the score contours
of the first ``k`` variants), and ``Results.json``, the settings and the printed values. Then
it shows the figures and waits until their windows close. ``results_folder=None``, or the
script option ``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, opens
no window.

Interactive path. Import the module and compute the scores without figures:

>>> from examples.research_studies.partial_commonality_score import run
>>> scores = run(grid_points=101, results_folder=None, show_figures=False)  # doctest: +SKIP

``scores.scores[k - 1]`` holds the score grid of the first ``k`` variants; its rows run along
``x2``.
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.grid import compute_design_space_grid_value
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import AnalyticalRegion
from designoptpy.sso.family import component_cumulative_score

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Circle centers of the three product variants.
VARIANT_CENTERS: Final[tuple[tuple[float, float], ...]] = ((0.3, 0.3), (0.7, 0.6), (0.4, 0.7))

#: Circle radius of every product variant.
VARIANT_RADIUS: Final[float] = 0.3

#: Domain of the component designs.
UNIT_DOMAIN: Final[Box] = Box(np.zeros(2), np.ones(2))


def circle_score(designs: FloatArray, center: FloatArray, radius: float) -> FloatArray:
    """Return the circle score ``(x1 - c1)^2 + (x2 - c2)^2 - radius^2`` of each design.

    Parameters
    ----------
    designs : FloatArray
        Finite designs of shape ``(n_samples, 2)``.
    center : FloatArray
        Circle center ``c`` of shape ``(2,)``.
    radius : float
        Positive circle radius.

    Returns
    -------
    FloatArray
        One score per row, in ``[-radius^2, +inf)``. A score at or below zero is inside the
        closed circle.
    """
    return np.sum((designs - center[None, :]) ** 2, axis=1) - radius**2


def variant_regions() -> tuple[AnalyticalRegion, ...]:
    """Return the circular regions of the three product variants.

    No inputs.

    Returns
    -------
    tuple of AnalyticalRegion
        One region per entry of :data:`VARIANT_CENTERS`, in that order, on ``[0, 1]^2`` with
        the score :func:`circle_score`, the sampling box ``[c - R, c + R]``, and
        ``consider_sampling_box=False``, so membership and score come from the circle alone.
    """
    regions: list[AnalyticalRegion] = []
    for center in VARIANT_CENTERS:
        point = np.array(center)
        regions.append(
            AnalyticalRegion(
                UNIT_DOMAIN,
                score_function=circle_score,
                score_parameters=(point, VARIANT_RADIUS),
                sampling_bounds=Box(point - VARIANT_RADIUS, point + VARIANT_RADIUS),
                consider_sampling_box=False,
            )
        )
    return tuple(regions)


def _contour_levels(n_variants: int) -> FloatArray:
    """Return the contour levels of the score figure of the first ``n_variants`` variants.

    Parameters
    ----------
    n_variants : int
        Number of variants in the pattern, at least 1.

    Returns
    -------
    FloatArray
        One variant: 16 levels in ``[-0.30, 0]`` and 20 in ``[0.05, 1]``. Two or more
        variants: 21 levels in ``[-0.10, 0]`` and 20 in ``[0.05, 1]``, finer below zero, where
        the shared region is small.
    """
    negative = np.linspace(-0.30, 0.0, 16) if n_variants == 1 else np.linspace(-0.10, 0.0, 21)
    return np.concatenate((negative, np.linspace(0.05, 1.0, 20)))


@dataclass(frozen=True, slots=True, eq=False)
class PartialCommonalityScores(ImmutableArrayRecord):
    """Store the cumulative score grids of the patterns of the first one, two, and three variants.

    Attributes
    ----------
    grid_x1 : FloatArray
        Grid coordinates of ``x1``, shape ``(grid_points,)``.
    grid_x2 : FloatArray
        Grid coordinates of ``x2``, shape ``(grid_points,)``.
    scores : tuple of FloatArray
        Three score grids of shape ``(grid_points, grid_points)``; entry ``k - 1`` belongs to the
        first ``k`` variants. Row ``i`` and column ``j`` hold the score at
        ``(grid_x1[j], grid_x2[i])``: the rows run along ``x2``.
    """

    grid_x1: FloatArray
    grid_x2: FloatArray
    scores: tuple[FloatArray, ...]


def run(
    *,
    grid_points: int = 500,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PartialCommonalityScores:
    """Compute the cumulative score grids, print their summaries, and draw them.

    Parameters
    ----------
    grid_points : int, default=500
        Points per axis of the score grid over ``[0, 1]^2``; an integer of at least 2.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/partial_commonality_score/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, the four figures,
        and ``Results.json`` with the settings and the printed values. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    PartialCommonalityScores
        The grid coordinates and the three score grids.

    Raises
    ------
    TypeError
        If ``grid_points`` is not an integer, or ``show_figures`` or ``keep_figures`` is not a
        Boolean.
    ValueError
        If ``grid_points`` is below 2. These checks run before the run folder is created.

    Notes
    -----
    The inside fraction counts grid points, so it estimates the area of the shared region with
    an error that falls as the grid grows. On a 201-point grid, the fractions are about 0.279,
    0.022, and 0.014 for one, two, and three variants. A figure that fails to draw or save is
    closed before the error propagates.
    """
    grid_points = validate_integer(grid_points, "grid_points", minimum=2)
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("partial_commonality_score", results_folder=Path(results_folder))
    ) as archive:
        started = time.perf_counter()
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        regions = variant_regions()
        scores: list[FloatArray] = []
        grid_x1 = grid_x2 = np.zeros(0)
        summaries: list[dict[str, object]] = []
        for n_variants in range(1, len(regions) + 1):
            pattern = regions[:n_variants]
            grid, _ = compute_design_space_grid_value(
                lambda designs, pattern=pattern: component_cumulative_score(
                    designs, pattern, use_variant_score=True
                ),
                UNIT_DOMAIN,
                number_points=grid_points,
            )
            assert isinstance(grid, np.ndarray)
            # The grid axes follow meshgrid "xy" indexing: the first axis runs along x2.
            grid_x1, grid_x2, score = grid[0, :, 0], grid[:, 0, 1], grid[..., 2]
            scores.append(score)
            row, column = np.unravel_index(int(np.argmin(score)), score.shape)
            location = (float(grid_x1[column]), float(grid_x2[row]))
            inside_fraction = float(np.mean(score <= 0.0))
            print(
                f"First {n_variants} variant(s): minimum score {float(score[row, column]):.5g} "
                f"at ({location[0]:.4f}, {location[1]:.4f}), "
                f"fraction of grid points with score <= 0: {inside_fraction:.4f}",
                flush=True,
            )
            summaries.append(
                {
                    "n_variants": n_variants,
                    "minimum_score": float(score[row, column]),
                    "minimum_location": list(location),
                    "inside_fraction": inside_fraction,
                }
            )
        result = PartialCommonalityScores(grid_x1=grid_x1, grid_x2=grid_x2, scores=tuple(scores))
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing the figures before the
            # show step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figure = plt.figure(figsize=figure_size("square"))
                    figures.append(figure)
                    _draw_variant_regions(figure.subplots())
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "variant_regions.png")
                    for n_variants in range(1, len(regions) + 1):
                        figure = plt.figure(figsize=figure_size("square"))
                        figures.append(figure)
                        _draw_scores(figure.subplots(), result, n_variants)
                        if archive is not None:
                            assert archive.path is not None
                            save_figure(
                                figure,
                                archive.path / f"partial_commonality_score_{n_variants}.png",
                            )
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="partial_commonality_score",
                elapsed_seconds=elapsed,
                settings={"grid_points": grid_points},
                results={"patterns": summaries},
            )
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return result


def _draw_circles(axes: Axes, n_variants: int, *, linewidth: float) -> None:
    """Draw the circle boundaries of the first ``n_variants`` variants without fill.

    Parameters
    ----------
    axes : Axes
        Two-dimensional axes.
    n_variants : int
        Number of circles to draw, from the first variant on.
    linewidth : float
        Boundary line width in points.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Variant ``j`` takes the item color ``j - 1`` and the item line style ``j - 1``, so the
    circles stay apart in grayscale print. A light item color draws in a darker shade.
    """
    from designoptpy.core.plotting.geometry import plot_circle_2d
    from designoptpy.core.plotting.style import (
        ITEM_LINESTYLES,
        darker_color,
        is_light_color,
        item_color,
    )

    for index in range(n_variants):
        color = item_color(index)
        plot_circle_2d(
            axes,
            np.array(VARIANT_CENTERS[index]),
            VARIANT_RADIUS,
            fill=False,
            edgecolor=darker_color(color, 0.75) if is_light_color(color) else color,
            linestyle=ITEM_LINESTYLES[index % len(ITEM_LINESTYLES)],
            linewidth=linewidth,
            label=f"product variant {index + 1}",
        )


def _set_unit_view(axes: Axes) -> None:
    """Show ``[0, 1]^2`` with equal axis scales and the axis labels.

    Parameters
    ----------
    axes : Axes
        Two-dimensional axes.

    Returns
    -------
    None
        No return value.
    """
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.0)
    axes.set_aspect("equal")
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")


def _draw_variant_regions(axes: Axes) -> None:
    """Draw the three variant circles with a legend outside the axes on the right.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.

    Returns
    -------
    None
        No return value.
    """
    _draw_circles(axes, len(VARIANT_CENTERS), linewidth=2.0)
    _set_unit_view(axes)
    axes.figure.legend(loc="outside right center", fontsize="small")


def _draw_scores(axes: Axes, result: PartialCommonalityScores, n_variants: int) -> None:
    """Draw the score contours of the first ``n_variants`` variants and their circles.

    Parameters
    ----------
    axes : Axes
        Empty two-dimensional axes.
    result : PartialCommonalityScores
        Score grids of the run.
    n_variants : int
        Number of variants in the pattern, 1 to 3.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The score is signed (at most zero in the shared region), so the contours take the signed
    colormap with limits symmetric about zero, ``[-1, 1]``, where 1 is the largest level
    magnitude. Proportional spacing places each level line at its score on the colorbar; the
    finer negative levels would otherwise take half of the bar. The thick circles with their
    line styles stay apart from the thin blue negative contours.
    """
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    from designoptpy.core.plotting.style import SIGNED_COLORMAP

    levels = _contour_levels(n_variants)
    largest = float(np.max(np.abs(levels)))
    contours = axes.contour(
        result.grid_x1,
        result.grid_x2,
        result.scores[n_variants - 1],
        levels=levels,
        cmap=SIGNED_COLORMAP,
        norm=Normalize(-largest, largest),
        linewidths=1.0,
    )
    colorbar = axes.figure.colorbar(
        contours, ax=axes, label="cumulative score", spacing="proportional"
    )
    # Few ticks keep the labels of the short negative part of the bar apart.
    colorbar.set_ticks([float(levels[0]), 0.0, 0.25, 0.5, 0.75, 1.0])
    _draw_circles(axes, n_variants, linewidth=3.0)
    _set_unit_view(axes)
    handles, labels = axes.get_legend_handles_labels()
    handles.append(Line2D([], [], color=SIGNED_COLORMAP(0.5), linewidth=1.0))
    labels.append("partial commonality score")
    # The legend sits below the axes, because the contours fill the whole view.
    axes.figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize="small")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Draw the cumulative score of one, two, and three product variants, record the run "
            "below RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
