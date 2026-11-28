# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Classify Latin-hypercube samples against a rotated ellipse and a rotated ellipsoid.

Problem: decide which samples of a design box lie inside a rotated ellipse (two dimensions)
and inside a rotated ellipsoid (three dimensions). The lesson compares the sampled inside
fraction with the exact ratio of the shape measure to the box measure.

Assumptions: the ellipse has the center ``[2, 1]``, the semi-axes ``[4, 3]``, and the
counterclockwise rotation 0.5 rad; its box is ``[-3, 7] x [-3, 5]``. The ellipsoid has the
center ``[2, 1, 3]``, the semi-axes ``[4, 3, 5]``, and the angles ``[0.5, -0.1, 0.2]`` rad
about the x, y, and z axes, applied as ``Rz @ Ry @ Rx``; its box is
``[-3, 7] x [-3, 5] x [-3, 9]``. Both shapes lie completely inside their boxes. One random
generator draws the two-dimensional samples first and the three-dimensional samples second.

A call of :func:`run`, and also direct execution, prints for each shape the inside count,
the sampled inside fraction, and the expected fraction with its formula. It records this
console output in a new ``RESULTS/ellipse_classification/<timestamp>`` folder below the
current folder and saves two figures, ``ellipse_2d.png`` and ``ellipsoid_3d.png``: the shape
boundaries with the inside and outside samples. Then it shows the figures and waits until
their windows close. ``results_folder=None``, or the script option ``--no-save``, writes no
file. ``show_figures=False``, or ``--no-show``, shows no window. ``keep_figures=True`` keeps
the figures open after the call for interactive inspection.

Theory: subtract the center from a sample, rotate the difference into the local axes of the
shape, divide each local coordinate by its semi-axis, and sum the squares. This sum is the
normalized squared radius. It equals one on the boundary, so a sample with a value of at
most one is inside or on the boundary. Because each shape lies inside its box, the expected
inside fraction of uniform samples is the area or volume ratio: ``pi * 4 * 3 / 80`` for the
ellipse and ``(4/3) * pi * 4 * 3 * 5 / 960`` for the ellipsoid. A Latin hypercube puts one
sample in each of ``number_samples`` equal intervals of every coordinate (a stratum), so its
fraction estimates the ratio with stratified samples. Finite samples illustrate the boundary
equation; they do not certify the boundary or the coverage of the shape.
"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box, ellipse_2d, ellipsoid_3d
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.axes3d import Axes3D

CENTER_2D: Final[FloatArray] = np.array([2.0, 1.0])
"""Center of the ellipse."""

SEMI_AXES_2D: Final[FloatArray] = np.array([4.0, 3.0])
"""Semi-axes of the ellipse, along its local axes."""

ANGLE_2D: Final[float] = 0.5
"""Counterclockwise rotation of the ellipse in radians."""

BOX_2D: Final[Box] = Box(np.array([-3.0, -3.0]), np.array([7.0, 5.0]))
"""Design box of the ellipse; area 80."""

CENTER_3D: Final[FloatArray] = np.array([2.0, 1.0, 3.0])
"""Center of the ellipsoid."""

SEMI_AXES_3D: Final[FloatArray] = np.array([4.0, 3.0, 5.0])
"""Semi-axes of the ellipsoid, along its local axes."""

ANGLES_3D: Final[tuple[float, float, float]] = (0.5, -0.1, 0.2)
"""Rotation angles of the ellipsoid in radians about the x, y, and z axes."""

BOX_3D: Final[Box] = Box(np.array([-3.0, -3.0, -3.0]), np.array([7.0, 5.0, 9.0]))
"""Design box of the ellipsoid; volume 960."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class EllipseClassification(ImmutableArrayRecord):
    """Samples, normalized squared radii, and inside labels of the ellipse and the ellipsoid.

    Attributes
    ----------
    samples_2d : numpy.ndarray of shape (number_samples, 2)
        Latin-hypercube samples in :data:`BOX_2D`.
    normalized_radius_squared_2d : numpy.ndarray of shape (number_samples,)
        Normalized squared radius of each sample with respect to the ellipse; nonnegative.
    inside_2d : numpy.ndarray of bool, shape (number_samples,)
        True where ``normalized_radius_squared_2d <= 1``.
    samples_3d : numpy.ndarray of shape (number_samples, 3)
        Latin-hypercube samples in :data:`BOX_3D`.
    normalized_radius_squared_3d : numpy.ndarray of shape (number_samples,)
        Normalized squared radius of each sample with respect to the ellipsoid.
    inside_3d : numpy.ndarray of bool, shape (number_samples,)
        True where ``normalized_radius_squared_3d <= 1``.
    """

    samples_2d: FloatArray
    normalized_radius_squared_2d: FloatArray
    inside_2d: BoolArray
    samples_3d: FloatArray
    normalized_radius_squared_3d: FloatArray
    inside_3d: BoolArray


def run(
    *,
    rng: np.random.Generator | int | None = 18,
    number_samples: int = 1000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> EllipseClassification:
    """Sample both boxes, classify the samples, print the fractions, and draw both shapes.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=18
        Random generator, integer seed, or None for fresh operating-system entropy.
        ``numpy.random.default_rng`` converts it once. The generator draws the
        two-dimensional samples first and the three-dimensional samples second. A supplied
        generator advances. NumPy's global random state is never used.
    number_samples : int, default=1000
        Number of Latin-hypercube samples in each box; a positive integer.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/ellipse_classification/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the figures
        ``ellipse_2d.png`` and ``ellipsoid_3d.png``. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    EllipseClassification
        Samples, normalized squared radii, and inside labels of both shapes.

    Raises
    ------
    TypeError
        If ``number_samples`` is not an integer, ``rng`` is not a generator, a seed, or
        None, or ``show_figures`` or ``keep_figures`` is not a Boolean.
    ValueError
        If ``number_samples`` is below 1 or ``rng`` is an invalid seed. These checks run
        before the run folder is created.

    Notes
    -----
    With the default seed, the sampled fractions are 0.472 (ellipse) and 0.258
    (ellipsoid), against the exact ratios 0.4712389 and 0.2617994. A figure that fails to
    draw or save is closed before the error propagates.
    """
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("ellipse_classification", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # One generator, in a fixed order: the two-dimensional samples first.
        samples_2d = latin_hypercube_sample(BOX_2D, number_samples, rng=generator)
        samples_3d = latin_hypercube_sample(BOX_3D, number_samples, rng=generator)
        radius_2d = ellipse_2d(CENTER_2D, SEMI_AXES_2D, ANGLE_2D).normalized_radius_squared(
            samples_2d
        )
        radius_3d = ellipsoid_3d(CENTER_3D, SEMI_AXES_3D, *ANGLES_3D).normalized_radius_squared(
            samples_3d
        )
        inside_2d = radius_2d <= 1.0
        inside_3d = radius_3d <= 1.0
        # Each shape lies inside its box, so the expected fraction is the measure ratio.
        expected_2d = math.pi * 4.0 * 3.0 / 80.0
        expected_3d = (4.0 / 3.0) * math.pi * 4.0 * 3.0 * 5.0 / 960.0
        _print_fraction(
            "Ellipse", inside_2d, expected_2d, "pi * 4 * 3 / 80 (ellipse area / box area)"
        )
        _print_fraction(
            "Ellipsoid",
            inside_3d,
            expected_3d,
            "(4/3) * pi * 4 * 3 * 5 / 960 (ellipsoid volume / box volume)",
        )
        print(
            "The sampled fraction estimates the measure ratio; it does not certify the boundary.",
            flush=True,
        )
        classification = EllipseClassification(
            samples_2d=samples_2d,
            normalized_radius_squared_2d=radius_2d,
            inside_2d=inside_2d,
            samples_3d=samples_3d,
            normalized_radius_squared_3d=radius_3d,
            inside_3d=inside_3d,
        )
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import figure_size, figure_style

            # plt.ioff() keeps an interactive session from showing a figure before the show
            # step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    figure = plt.figure(figsize=figure_size("square"))
                    figures.append(figure)
                    _draw_ellipse(figure.subplots(), classification)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "ellipse_2d.png")
                    figure = plt.figure(figsize=figure_size("square"))
                    figures.append(figure)
                    _draw_ellipsoid(figure.add_subplot(projection="3d"), classification)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "ellipsoid_3d.png")
                except BaseException:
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
    return classification


def _print_fraction(name: str, inside: BoolArray, expected: float, formula: str) -> None:
    """Print the inside count, the sampled inside fraction, and the expected fraction.

    Parameters
    ----------
    name : str
        Printed shape name.
    inside : numpy.ndarray of bool
        Inside label of each sample.
    expected : float
        Exact measure ratio of the shape to its box, in ``(0, 1]``.
    formula : str
        Printed formula of ``expected``.

    Returns
    -------
    None
        The function prints one line.
    """
    count = int(np.count_nonzero(inside))
    print(
        f"{name}: {count} of {inside.size} samples inside, sampled fraction "
        f"{count / inside.size:.3f}, expected {expected:.7f} = {formula}",
        flush=True,
    )


def _draw_ellipse(axes: Axes, classification: EllipseClassification) -> None:
    """Draw the ellipse boundary and the classified two-dimensional samples.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Empty destination axes, created inside the figure style.
    classification : EllipseClassification
        Result whose two-dimensional samples and labels are drawn.

    Returns
    -------
    None
        The function adds the artists, labels, legend, and title to ``axes``.

    Notes
    -----
    Green circles mark inside samples and red crosses outside samples, so the classes stay
    apart also without color.
    """
    from designoptpy.core.plotting.geometry import plot_ellipse_2d
    from designoptpy.core.plotting.style import item_color

    plot_ellipse_2d(
        axes,
        CENTER_2D,
        SEMI_AXES_2D,
        ANGLE_2D,
        facecolor="none",
        edgecolor=item_color(0),
        linewidth=1.8,
        label="ellipse boundary",
    )
    _draw_samples(axes, classification.samples_2d, classification.inside_2d)
    axes.set_xlim(BOX_2D.lower[0], BOX_2D.upper[0])
    axes.set_ylim(BOX_2D.lower[1], BOX_2D.upper[1])
    axes.set_aspect("equal")
    axes.grid(True)
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")
    # The legend sits below the axes, so it covers no sample.
    axes.figure.legend(loc="outside lower center", ncols=2)
    axes.set_title("Rotated ellipse:\n" r"normalized squared radius $\leq 1$ inside")


def _draw_ellipsoid(axes: Axes3D, classification: EllipseClassification) -> None:
    """Draw the ellipsoid surface and the classified three-dimensional samples.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Empty destination 3-D axes, created inside the figure style.
    classification : EllipseClassification
        Result whose three-dimensional samples and labels are drawn.

    Returns
    -------
    None
        The function adds the surface, the samples, labels, legend, and title to ``axes``.

    Notes
    -----
    The surface faces are nearly transparent and its edges thin, so inside samples stay
    visible through the surface.
    """
    from designoptpy.core.plotting.geometry import plot_ellipsoid_3d
    from designoptpy.core.plotting.style import item_color

    # At most five ticks per axis keep the tick labels of the square view apart.
    axes.locator_params(nbins=4)

    plot_ellipsoid_3d(
        axes,
        CENTER_3D,
        SEMI_AXES_3D,
        *ANGLES_3D,
        color=item_color(0),
        alpha=0.08,
        edgecolor=item_color(0),
        linewidth=0.3,
    )
    _draw_samples(axes, classification.samples_3d, classification.inside_3d)
    axes.set_aspect("equal")
    axes.set_xlabel("$x_{1}$")
    axes.set_ylabel("$x_{2}$")
    axes.set_zlabel("$x_{3}$")
    axes.figure.legend(loc="outside lower center", ncols=2)
    axes.set_title("Rotated ellipsoid")


def _draw_samples(axes: Axes | Axes3D, samples: FloatArray, inside: BoolArray) -> None:
    """Draw inside samples as green circles and outside samples as red crosses.

    Parameters
    ----------
    axes : matplotlib.axes.Axes or mpl_toolkits.mplot3d.axes3d.Axes3D
        Destination axes; the sample width selects two or three coordinates.
    samples : numpy.ndarray of shape (n_samples, 2) or (n_samples, 3)
        Sample rows.
    inside : numpy.ndarray of bool, shape (n_samples,)
        Inside label of each row.

    Returns
    -------
    None
        The function adds two line artists, labeled with their counts.
    """
    from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR

    for mask, marker, color, name in (
        (inside, "o", GOOD_COLOR, "inside"),
        (~inside, "x", BAD_COLOR, "outside"),
    ):
        columns = samples[mask].T
        axes.plot(
            *columns,
            linestyle="none",
            marker=marker,
            markersize=3,
            markeredgewidth=0.8,
            color=color,
            label=f"{name} ({int(np.count_nonzero(mask))})",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Classify samples against a rotated ellipse and ellipsoid, record the run below "
            "RESULTS in the current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
