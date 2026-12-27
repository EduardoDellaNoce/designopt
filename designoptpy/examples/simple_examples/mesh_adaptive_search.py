# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a finer mesh lets orthogonal mesh adaptive direct search (OrthoMADS) turn.

Run ``python examples/simple_examples/mesh_adaptive_search.py`` from ``designoptpy``.
The objective is ``f(x, y) = |3x - 4y| + (x - 4)^2 / 4``. For each x, the
valley floor is at y = 3x/4. Both terms vanish at (4, 3). The search starts
at (0, 0), where any change in just one coordinate raises the objective.

The mesh sets the spacing between possible trial points. The frame limits how
far a trial can move. After a failed poll the mesh shrinks faster than the frame.
More grid points fit inside the frame, so the solver can try more angles.
Poll 4 uses a step of four mesh intervals across and three up. The other
three steps have the same length and differ by right angles.

The solver records both sizes as fractions of the bound width. The figure uses
design coordinates. The second panel doubles the magnification to show its finer mesh.
See :mod:`designoptpy.point.methods.pattern_search` for the direction construction.

The script records the run in ``RESULTS/mesh_adaptive_search/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the fourth poll in a Python session started in ``designoptpy``::

    from examples.simple_examples.mesh_adaptive_search import run
    result = run(results_folder=None, keep_figures=True)
    poll = result.history[3]
    print(poll.poll_points, poll.poll_objectives, poll.accepted)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    OptimizationProblem,
    PatternSearchOptions,
    PatternSearchResult,
    pattern_search,
)
from designoptpy.point.methods.pattern_search import PatternSearchIteration


def _objective(points: FloatArray) -> FloatArray:
    """Return one objective value per design in the valley."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray(np.abs(3 * x - 4 * y) + (x - 4) ** 2 / 4, dtype=np.float64)


def _draw_poll(axes: Axes, poll: PatternSearchIteration, width: float) -> None:
    """Draw the recorded trial points around the origin in design coordinates."""
    radius = width * poll.frame_size
    spacing = width * poll.mesh_size
    blue = TOL_BRIGHT["blue"]
    purple = TOL_BRIGHT["purple"]
    ink = "#12283d"
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.set_aspect("equal")
    axes.spines[:].set_visible(False)
    ticks = np.linspace(-radius, radius, 5)
    axes.set(xticks=ticks, yticks=ticks, xlabel="$x$", ylabel="$y$")
    axes.tick_params(length=0, pad=8, colors="#526174")
    axes.grid(False)
    axes.set(xlim=(-radius, radius), ylim=(-radius, radius))
    axes.add_patch(Circle((0, 0), radius, facecolor="#eff6fc", edgecolor="none", zorder=0))
    grid = np.arange(-radius, radius + spacing, spacing)
    axes.vlines(grid, -radius, radius, color="#d1dce6", linewidth=0.85, zorder=1)
    axes.hlines(grid, -radius, radius, color="#d1dce6", linewidth=0.85, zorder=1)
    axes.add_patch(
        Circle((0, 0), radius, facecolor="none", edgecolor=blue, linewidth=2, clip_on=False)
    )
    axes.text(
        -0.96 * radius,
        0.94 * radius,
        f"Frame radius {radius:g}",
        color=blue,
        path_effects=halo,
        va="center",
    )
    axes.plot(ticks, 0.75 * ticks, "--", color=purple, linewidth=2)
    axes.text(
        0.68 * radius,
        0.33 * radius,
        "Valley floor",
        color=purple,
        rotation=np.degrees(np.arctan(0.75)),
        path_effects=halo,
        ha="center",
        va="center",
        rotation_mode="anchor",
    )
    # Mark the distance between two adjacent vertical grid lines.
    left = 0.0
    axes.plot(
        [left, left + spacing],
        [-0.8 * radius] * 2,
        color=ink,
        linewidth=1.6,
        marker="|",
        markersize=10,
        markeredgewidth=1.6,
    )
    axes.text(
        left + spacing / 2,
        -0.87 * radius,
        f"Mesh spacing {spacing:g}",
        ha="center",
        va="center",
        bbox={"fc": "#eff6fc", "ec": "none", "pad": 1},
        color=ink,
    )
    for (x, y), value, accepted in zip(
        poll.poll_points, poll.poll_objectives, poll.accepted, strict=True
    ):
        color = GOOD_COLOR if accepted else "#b0444d"
        axes.plot([0, x], [0, y], color=ink, linewidth=2.1, zorder=3)
        axes.plot(
            x,
            y,
            marker="D" if accepted else "X",
            markersize=11,
            markeredgecolor="white",
            color=color,
            zorder=4,
        )
        axes.annotate(
            ("Accepted\n" if accepted else "") + f"$f = {value:g}$",
            linespacing=1.35,
            xy=(x, y),
            xytext=(-26 if accepted else (13 if x < 0 and y < 0 else 0), 12 if y >= 0 else -12),
            textcoords="offset points",
            ha="center",
            va="bottom" if y >= 0 else "top",
            color=ink,
            path_effects=halo,
            zorder=5,
        )
    axes.plot(0, 0, "o", markersize=9, markeredgecolor="white", color=ink, zorder=4)
    axes.annotate(
        "$f = 4$",
        xy=(0, 0),
        xytext=(-15, -3) if np.any(poll.accepted) else (-10, 9),
        textcoords="offset points",
        ha="right",
        color=ink,
        path_effects=halo,
        zorder=5,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> PatternSearchResult:
    """Compare two consecutive OrthoMADS polls at the same design.

    Parameters
    ----------
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figure after recording the run.
    keep_figures : bool, default=False
        Leave the figure open for inspection and return without waiting.

    Returns
    -------
    PatternSearchResult
        Complete solver result with the trial points and objectives of every poll.

    Raises
    ------
    ArithmeticError
        The first three polls move the center or the fourth misses the minimum.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-128, -128], [128, 128])
    result = pattern_search(
        problem,
        options=PatternSearchOptions(poll="orthomads", initial_mesh_size=0.25, complete_poll=True),
    )
    if len(result.history) < 4 or any(np.any(row.point) for row in result.history[:3]):
        raise ArithmeticError("The first three polls must keep the center at the origin.")
    before, after = result.history[2:4]
    assert isinstance(before, PatternSearchIteration) and isinstance(after, PatternSearchIteration)
    if not result.success or not np.array_equal(after.point, [4, 3]):
        raise ArithmeticError("The fourth poll must reach the minimum at (4, 3).")
    width = float(problem.bounds.width[0])

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("mesh_adaptive_search", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        for poll in (before, after):
            print(
                f"Poll {poll.iteration} has frame radius {width * poll.frame_size:g} "
                f"and mesh spacing {width * poll.mesh_size:g}."
            )
            print(f"Its best trial has objective {poll.poll_objectives.min():g}.")
        print(f"The solver returns {result.point} after {result.n_iterations} polls.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11.5, 6.95))
                try:
                    figure.suptitle(
                        "A finer mesh lets the orthogonal poll change direction", fontsize=19
                    )
                    figure.text(
                        0.5,
                        0.92,
                        "The frame radius halves. The mesh spacing falls to one quarter.",
                        fontsize=13,
                        ha="center",
                        color="#354861",
                    )
                    left, right = figure.subplots(1, 2)
                    _draw_poll(left, before, width)
                    _draw_poll(right, after, width)
                    left.set_title("Poll 3 finds no improvement along the axes", pad=14)
                    right.set_title(
                        r"Poll 4 reaches the minimum at (4, 3)  ($2\times$ zoom)", pad=14
                    )
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "mesh_adaptive_search.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect OrthoMADS mesh refinement.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
