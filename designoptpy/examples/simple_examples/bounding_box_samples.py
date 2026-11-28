# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit strict and relaxed bounding boxes to labeled samples and mark the boundary samples.

Problem: a set of samples carries the label true (included) or false (excluded). The lesson
finds the smallest axis-aligned box that holds every included sample, widens it toward the
nearest excluded samples, and marks the samples that define the box faces and the samples
that lie next to the other label.

Assumptions: ``number_included`` included samples are uniform in ``[-1, 1]^2`` and
``number_excluded`` excluded samples are uniform in ``[-2, 2]^2``, drawn in this order from
one generator. The excluded samples can lie inside the included square, so the labels
overlap there. The candidate region of the shape-definition samples is fitted in the design
space ``[-2, 2]^2``.

A call of :func:`run`, and also direct execution, prints the sample counts, the bounds of
the strict and the relaxed box, the count of excluded samples inside the strict box, and the
counts of boundary and shape-definition samples. It records this console output in a new
``RESULTS/bounding_box_samples/<timestamp>`` folder below the current folder and saves one
figure, ``bounding_boxes.png``: the labeled samples, both boxes, the boundary samples, and
the shape-definition samples. Then it shows the figure and waits until its window closes.
``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window. ``keep_figures=True`` keeps the
figure open after the call for interactive inspection.

Theory: the coordinate minima and maxima of the included samples give the unique smallest
axis-aligned box that contains them (the strict box). The strict box can also contain
excluded samples. The relaxed box moves each face outward to the nearest excluded sample
whose other coordinates lie inside the strict box (a projected excluded sample); without
such a sample, the face moves to the overall sample extremum of that coordinate. Projected
expansion uses observed nearby samples, not a certified boundary. The shape-definition
samples of a bounding-box candidate region are, for each face, the nearest samples on each
side of the face among the samples whose other coordinates lie in the box. The boundary
samples are the union, over the Euclidean, standardized Euclidean, city-block, Chebyshev,
and Mahalanobis distances, of each sample's nearest sample of the other label. Different
distances emphasize different coordinate relationships, so their union broadens the
observed boundary estimate. Neither box certifies the labels in its interior.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box, bounding_boxes
from designoptpy.core.io import RunArchive
from designoptpy.core.regions import boundary_samples
from designoptpy.core.validation import validate_integer
from designoptpy.sso import BoundingBoxRegion

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

DESIGN_SPACE: Final[Box] = Box(np.array([-2.0, -2.0]), np.array([2.0, 2.0]))
"""Design space of the fitted candidate region and of the excluded samples."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BoundingBoxEvidence(ImmutableArrayRecord):
    """Labeled samples, both bounding boxes, and the boundary and shape-definition marks.

    Attributes
    ----------
    samples : numpy.ndarray of shape (number_included + number_excluded, 2)
        Sample rows, the included rows first.
    labels : numpy.ndarray of bool, shape (n_samples,)
        True for the included rows.
    strict_box : Box
        Coordinate extrema of the included rows.
    relaxed_box : Box
        Strict box with each face moved to the nearest projected excluded row, or to the
        sample extremum of that coordinate when no projected excluded row exists.
    is_boundary : numpy.ndarray of bool, shape (n_samples,)
        Union of the nearest opposite-label selections of the five distances.
    is_shape : numpy.ndarray of bool, shape (n_samples,)
        Face-support rows (shape-definition samples) of the fitted candidate region.
    """

    samples: FloatArray
    labels: BoolArray
    strict_box: Box
    relaxed_box: Box
    is_boundary: BoolArray
    is_shape: BoolArray


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    number_included: int = 200,
    number_excluded: int = 100,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> BoundingBoxEvidence:
    """Draw labeled samples, fit both bounding boxes, mark boundary samples, and draw them.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Random generator, integer seed, or None for fresh operating-system entropy.
        ``numpy.random.default_rng`` converts it once. It draws the included rows first and
        the excluded rows second. The fixed default seed makes a run repeat. A supplied
        generator advances. NumPy's global random state is never used.
    number_included : int, default=200
        Number of included samples, uniform in ``[-1, 1]^2``; a positive integer. With
        ``number_excluded``, the run needs at least three samples in total (see Notes).
    number_excluded : int, default=100
        Number of excluded samples, uniform in ``[-2, 2]^2``; a positive integer. With
        ``number_included``, the run needs at least three samples in total.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/bounding_box_samples/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figure
        ``bounding_boxes.png``. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    BoundingBoxEvidence
        Samples, labels, both boxes, and the boundary and shape-definition marks.

    Raises
    ------
    TypeError
        If a sample count is not an integer, ``rng`` is not a generator, a seed, or None, or
        ``show_figures`` or ``keep_figures`` is not a Boolean.
    ValueError
        If a sample count is below 1, the two counts sum to less than 3, or ``rng`` is an
        invalid seed. These checks run before the run folder is created.

    Notes
    -----
    The Mahalanobis distance of the boundary selection estimates one covariance matrix from
    all samples. Two samples in two coordinates give a covariance of rank one at most, which
    is singular and has no inverse. Three samples that do not lie on one line give a
    nonsingular covariance, so the run needs at least three samples in total. Samples that
    lie almost on one line can still fail the conditioning test of the boundary selection,
    which then raises ``ValueError``; uniform draws make this very unlikely.

    With the default seed, the run marks 94 boundary samples and 8 shape-definition samples,
    and 21 excluded samples lie inside the strict box. These counts depend on the random
    draws. A figure that fails to draw or save is closed before the error propagates.
    """
    number_included = validate_integer(number_included, "number_included", minimum=1)
    number_excluded = validate_integer(number_excluded, "number_excluded", minimum=1)
    if number_included + number_excluded < 3:
        raise ValueError(
            "number_included + number_excluded must be at least 3, because the Mahalanobis "
            "boundary distance needs a nonsingular covariance of the two coordinates"
        )
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("bounding_box_samples", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # Uniform draws lower + (upper - lower) * U, the included rows first.
        included = -1.0 + 2.0 * generator.random((number_included, 2))
        excluded = -2.0 + 4.0 * generator.random((number_excluded, 2))
        samples = np.vstack((included, excluded))
        labels = np.concatenate(
            (np.ones(number_included, dtype=np.bool_), np.zeros(number_excluded, dtype=np.bool_))
        )
        print(
            f"Samples: {number_included} included (label true), "
            f"{number_excluded} excluded (label false)",
            flush=True,
        )
        strict_box, relaxed_box = bounding_boxes(samples, labels)
        print(f"Strict box:  lower {strict_box.lower}, upper {strict_box.upper}", flush=True)
        print(f"Relaxed box: lower {relaxed_box.lower}, upper {relaxed_box.upper}", flush=True)
        excluded_inside = int(np.count_nonzero(strict_box.contains(excluded)))
        print(
            f"Excluded samples inside the strict box: {excluded_inside} "
            "(a strict box can contain excluded samples)",
            flush=True,
        )
        definition = BoundingBoxRegion.fit(DESIGN_SPACE, samples, labels).definition
        # A fitted region always holds its definition, and the fit marks the face-support rows.
        assert definition is not None and definition.is_shape is not None
        is_shape = np.asarray(definition.is_shape, dtype=np.bool_)
        is_boundary = boundary_samples(samples, labels)
        print(
            f"Boundary samples: {int(np.count_nonzero(is_boundary))}; "
            f"shape-definition samples: {int(np.count_nonzero(is_shape))}",
            flush=True,
        )
        evidence = BoundingBoxEvidence(
            samples=samples,
            labels=labels,
            strict_box=strict_box,
            relaxed_box=relaxed_box,
            is_boundary=is_boundary,
            is_shape=is_shape,
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing the figure before the
            # show step. figure_style() gives the figure the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figure = plt.figure(figsize=figure_size("square"))
                    figures.append(figure)
                    _draw_boxes(figure.subplots(), evidence)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "bounding_boxes.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return evidence


def _draw_boxes(axes: Axes, evidence: BoundingBoxEvidence) -> None:
    """Draw the labeled samples, both boxes, and the two kinds of marked samples.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    evidence : BoundingBoxEvidence
        Result to draw.

    Returns
    -------
    None
        The function adds six labeled layers, the axis labels, the legend, and the title.

    Notes
    -----
    Green circles mark included samples and red crosses excluded samples, so the labels stay
    apart also without color. The marked samples are drawn on top: boundary samples as
    larger grey rings and shape-definition samples as purple stars. Each box is a rectangle
    outline without fill. A light outline color (cyan) gets a darker shade, as in the library
    views, so that it stays visible on white.
    """
    from matplotlib.patches import Rectangle

    from designoptpy.core.plotting.style import (
        BAD_COLOR,
        GOOD_COLOR,
        NEUTRAL_COLOR,
        darker_color,
        is_light_color,
        item_color,
    )

    samples, labels = evidence.samples, evidence.labels
    axes.plot(
        *samples[labels].T,
        linestyle="none",
        marker="o",
        markersize=3,
        color=GOOD_COLOR,
        label="included (label true)",
    )
    axes.plot(
        *samples[~labels].T,
        linestyle="none",
        marker="x",
        markersize=5,
        markeredgewidth=1.0,
        color=BAD_COLOR,
        label="excluded (label false)",
    )
    axes.plot(
        *samples[evidence.is_boundary].T,
        linestyle="none",
        marker="o",
        markersize=9,
        markerfacecolor="none",
        markeredgewidth=1.0,
        color=NEUTRAL_COLOR,
        label="boundary samples",
    )
    axes.plot(
        *samples[evidence.is_shape].T,
        linestyle="none",
        marker="*",
        markersize=11,
        color=item_color(3),
        label="shape-definition samples",
    )
    for box, index, linestyle, name in (
        (evidence.strict_box, 0, "-", "strict box"),
        (evidence.relaxed_box, 1, "--", "relaxed box"),
    ):
        color = item_color(index)
        edge = darker_color(color) if is_light_color(color) else color
        axes.add_patch(
            Rectangle(
                (float(box.lower[0]), float(box.lower[1])),
                float(box.upper[0] - box.lower[0]),
                float(box.upper[1] - box.lower[1]),
                fill=False,
                edgecolor=edge,
                linestyle=linestyle,
                linewidth=1.8,
                label=name,
            )
        )
    axes.set_aspect("equal")
    axes.grid(True)
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")
    # The legend sits below the axes, so it covers no sample.
    axes.figure.legend(loc="outside lower center", ncols=2)
    axes.set_title("Strict and relaxed bounding boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Fit strict and relaxed bounding boxes to labeled samples, record the run below "
            "RESULTS in the current folder, and show the figure."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
