# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does Subplex choose the next simplex?

Add z² to the familiar bowl. A Subplex cycle searches groups of variables
with Nelder-Mead. Each search holds the other variables fixed. The next
cycle orders coordinates by their absolute change divided by bound width.
For larger problems the solver can split the ordered list into groups.
It prefers a large gap between the mean movements of the first group
and the remaining variables.

Three coordinates fit in one group. A split would leave a single variable,
which the partition rule excludes here. The first cycle moves x most,
then z, then y. The next simplex starts with offsets one quarter as large,
pointing along the last movement of each variable. The console uses
indices 0, 1, 2 for x, y, z.

A separate partition check uses six squares. Six variables allow splits
after two, three or four variables. Compare the three gaps in subplex.png.
Each bar shows movement as a fraction of the bound width.

Try z = 0.2 at the start. Which variable moves to last place?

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
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    ConstrainedOptimizationResult,
    OptimizationProblem,
    SubplexIteration,
    SubplexOptions,
    subplex,
)
from designoptpy.point.benchmarks import sphere


def _objective(points: FloatArray) -> FloatArray:
    """Return one bowl value per row. All three squares vanish at (1, 2, 0)."""
    x, y, z = points.T
    return np.asarray((x - 1) ** 2 + 4 * (y - 2) ** 2 + z**2, dtype=float)


def _partition() -> tuple[SubplexIteration, SubplexIteration, dict[int, float]]:
    """Check all allowed splits on a six-variable sum of squares."""
    initial = [0.30, -0.74, 0.17, -0.22, 0.84, -0.68]
    problem = OptimizationProblem.from_bounds(sphere, initial, [-1] * 6, [1] * 6)
    result = subplex(problem)
    if not result.success or not np.allclose(result.point, 0, atol=1e-6):
        raise ArithmeticError("Subplex did not reach the origin.")
    first, second = result.history[:2]
    assert isinstance(first, SubplexIteration) and isinstance(second, SubplexIteration)

    # Compare every admissible first split with the actual next search groups.
    movement = np.abs(first.displacement)
    order = np.argsort(-movement, kind="stable")
    ranked = movement[order]
    gaps = {n: float(ranked[:n].mean() - ranked[n:].mean()) for n in (2, 3, 4)}
    split = max(gaps, key=gaps.__getitem__)
    if second.subspaces != (tuple(order[:split]), tuple(order[split:])):
        raise ArithmeticError("The recorded subspaces do not match the largest mean gap.")

    print("Gap between mean movements by split", gaps)
    print("Cycle 2 groups on the six squares", second.subspaces)
    return first, second, gaps


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
    """Run the lesson and check the returned design against the known minimum.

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
    ConstrainedOptimizationResult
        The variable groups and signed steps of every cycle.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("subplex", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [-3, 1, 1.7], [-5] * 3, [5] * 3)
        options = SubplexOptions(simplex_reduction=0.25)
        result = subplex(problem, options=options)
        explain_steps(result, problem, options)
        partition = check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures,
                keep_figures,
                partition,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(
    result: ConstrainedOptimizationResult, problem: OptimizationProblem, options: SubplexOptions
) -> None:
    """Trace the decisions and check the recorded result."""
    first, second = result.history[:2]
    assert isinstance(first, SubplexIteration) and isinstance(second, SubplexIteration)
    width = problem.bounds.upper - problem.bounds.lower
    change = (first.point - result.initial_point) / width
    order = np.argsort(-np.abs(change), kind="stable")
    # In one group the next simplex starts smaller. A stationary coordinate reverses direction.
    signs = np.where(change == 0, -first.steps, change)
    offsets = np.copysign(options.simplex_reduction * np.abs(first.steps), signs)
    print("Cycle 1 groups", first.subspaces, "Relative movement", change)
    print("Predicted order", order, "Cycle 2 groups", second.subspaces)
    print("Predicted offsets", offsets, "Recorded", second.steps)


def check_solution(
    result: ConstrainedOptimizationResult,
) -> tuple[SubplexIteration, SubplexIteration, dict[int, float]]:
    """Check the full run and return the data for the decision figure."""
    partition = _partition()
    target = np.array([1.0, 2.0, 0.0])
    cost = _objective(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")
    return partition


def plot_run(
    result: ConstrainedOptimizationResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    partition: tuple[SubplexIteration, SubplexIteration, dict[int, float]],
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.point import plotting as plots

    method = "Subplex"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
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
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(9.5, 5.7))
            _draw(figure, *partition)
        record("subplex", figure)


def _draw(
    figure: Figure, first: SubplexIteration, second: SubplexIteration, gaps: dict[int, float]
) -> None:
    """Align the first cycle's absolute changes with the next cycle's two subspaces."""
    axes = figure.subplots()
    ink = "#12283d"
    muted = "#354861"
    axes.set_title("Subplex groups variables by how far they moved", fontsize=19, pad=41)
    axes.grid(False)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, pad=9)
    axes.set_xticks([])
    axes.set_xlim(0, 0.75)
    axes.set_ylim(5.55, -0.55)
    axes.text(0, -0.79, "Absolute change in cycle 1 (% of bound width)", fontsize=14, color=muted)
    axes.text(0.54, -0.79, "Cycle 2 search order", fontsize=14, color=muted)
    axes.axvline(0, color="#a6b1c0", linewidth=1)

    movement = np.abs(first.displacement)
    order = [index for group in second.subspaces for index in group]
    axes.set_yticks(range(len(order)), [rf"$x_{i}$" for i in order], fontsize=16, color=ink)
    start = 0
    for group, label, color in zip(
        second.subspaces,
        ("First subspace", "Second subspace"),
        (TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]),
        strict=True,
    ):
        end = start + len(group)
        changes = movement[list(group)]
        bars = axes.barh(range(start, end), changes, height=0.56, color=color)
        axes.bar_label(
            bars, labels=[f"{v:.2%}" for v in changes], padding=7, fontsize=13, color=ink
        )
        top, bottom = start - 0.33, end - 0.67
        axes.plot([0.505, 0.52, 0.52, 0.505], [top, top, bottom, bottom], lw=2, color=color)
        middle = (top + bottom) / 2
        axes.text(0.54, middle - 0.22, label, fontsize=15, color=color, va="center")
        axes.text(0.54, middle + 0.24, f"Mean change {changes.mean():.2%}", color=ink, va="center")
        start = end

    split = len(second.subspaces[0])
    axes.axhline(split - 0.5, color="#a6b1c0", linewidth=1, linestyle="--")
    axes.set_xlabel(
        f"The largest gap between means occurs after {split} variables. "
        "Means use unrounded values.\n"
        + "Allowed splits and gaps in percentage points     "
        + "     ".join(
            rf"$\mathbf{{After\ {n}\quad {100 * gap:.1f}}}$"
            if n == split
            else f"After {n}   {100 * gap:.1f}"
            for n, gap in gaps.items()
        ),
        fontsize=13,
        linespacing=1.6,
        color=ink,
        labelpad=12,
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
