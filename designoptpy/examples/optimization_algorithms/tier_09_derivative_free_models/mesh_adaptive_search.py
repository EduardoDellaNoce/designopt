# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a finer mesh lets orthogonal mesh adaptive direct search (OrthoMADS) turn.

The objective is ``f(x, y) = |3x - 4y| + (x - 4)^2 / 4``. For each x, the
valley floor is at y = 3x/4. Both terms vanish at (4, 3). The search starts
at (0, 0), where any change in just one coordinate raises the objective.

The mesh sets the spacing between possible trial points. The frame limits how
far a trial can move. After a failed poll the mesh shrinks faster than the frame.
More grid points fit inside the frame, so the solver can try more angles.
An integer vector q defines two orthogonal directions through the columns
of (q dot q) I - 2 q q^T. Both signs of each column enter the poll.
Poll 4 uses a step of four mesh intervals across and three up. The other
three steps have the same length and differ by right angles.

The solver records both sizes as fractions of the bound width.
The view in decision.png uses design coordinates.
The second panel doubles the magnification to show its finer mesh.
See :mod:`designoptpy.point.methods.pattern_search` for the direction construction.

Inspect run().history[3].poll_points. Express each point in mesh units.
Which two directions have zero dot product?

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder. After import, run(keep_figures=True)
leaves the views open for inspection.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> PatternSearchResult:
    """Run the lesson and optionally draw the recorded steps.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.
    animate : bool
        False selects still figures only.
    save_gifs : bool
        Save each replay alongside its still image.

    Returns
    -------
    PatternSearchResult
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("mesh_adaptive_search", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-128, -128], [128, 128])
        options = PatternSearchOptions(poll="orthomads", initial_mesh_size=0.25, complete_poll=True)
        result = pattern_search(problem, options=options)
        explain_steps(problem, result, options)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    problem: OptimizationProblem, result: PatternSearchResult, options: PatternSearchOptions
) -> None:
    """Trace the decisions and check the recorded result."""
    width = problem.bounds.width[0]
    before, after = result.history[2:4]
    assert isinstance(before, PatternSearchIteration) and isinstance(after, PatternSearchIteration)
    for poll in (before, after):
        print(
            f"Poll {poll.iteration} has frame radius {width * poll.frame_size:g} "
            f"and mesh spacing {width * poll.mesh_size:g}."
        )
    # Three failures reduce the spacing by 4 and the frame by 2 each time.
    spacing = width * options.initial_mesh_size / 4**3
    # Reflect the axes with q = (1, 2). The negative second column follows the valley.
    q = np.array([1.0, 2.0])
    basis = (q @ q) * np.eye(2) - 2 * np.outer(q, q)
    direction = -basis[:, 1]
    print("Predicted point on the valley floor", spacing * direction)
    print("Fourth poll in mesh units", after.poll_points / spacing, "Accepted", after.point)

    target = np.array([4.0, 3.0])
    print(result.status.value, result.point, "Cost", result.objective_value)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: PatternSearchResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import figure_style
    from designoptpy.point import plotting as plots

    method = "OrthoMADS"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record(
            "contour",
            plots.plot_point_optimization_contour_2d(
                result.problem.objective, result.problem.bounds
            ),
        )
        record(
            "dashboard",
            plots.plot_point_optimization_results(
                result,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
            ),
        )
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                result,
                algorithm=method,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
                animate=animate,
            ),
        )
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(11.5, 6.95))
            width = float(result.problem.bounds.width[0])
            before, after = result.history[2:4]
            assert isinstance(before, PatternSearchIteration) and isinstance(
                after, PatternSearchIteration
            )
            figure.suptitle("A finer mesh lets the orthogonal poll change direction", fontsize=19)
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
            right.set_title(r"Poll 4 reaches the minimum at (4, 3)  ($2\times$ zoom)", pad=14)
        record("decision", figure)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--static", action="store_true", help="disable animation and sliders")
    parser.add_argument("--no-gif", action="store_true", help="skip GIF export")
    args = parser.parse_args()
    run(
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
