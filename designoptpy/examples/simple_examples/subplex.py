# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how the first Subplex cycle selects the next groups of variables.

Run ``python examples/simple_examples/subplex.py`` from ``designoptpy``.
The objective is the sum of six squares. Its minimum is at the origin.
The variables start at different distances from zero. Which ones does the solver
search together? The figure uses the same zero-based indices as the solver history.

Subplex sorts variables by the magnitude of their last change divided by the
bound width. With six variables, a first group of two, three or four leaves
enough variables for another group. The solver chooses the split that gives
the largest gap between the two mean changes. It then searches each group
with Nelder-Mead while the other variables stay fixed. See
:mod:`designoptpy.point.methods.subplex` for the general partition rule.

The script saves the console output and figure in ``RESULTS/subplex/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the next regrouping in a Python session started in ``designoptpy``::

    from examples.simple_examples.subplex import run
    result = run(results_folder=None, keep_figures=True)
    second, third = result.history[1:3]
    print(abs(second.displacement), third.subspaces)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    ConstrainedOptimizationResult,
    OptimizationProblem,
    SubplexIteration,
    subplex,
)
from designoptpy.point.benchmarks import sphere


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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Minimize six squares and show how Subplex chooses the second cycle's subspaces.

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
    ConstrainedOptimizationResult
        Solver result with each cycle's displacements and subspaces.

    Raises
    ------
    ArithmeticError
        The solve misses the origin or the recorded partition differs from the mean-gap rule.
    """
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

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("subplex", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(f"Cycle 1 searches {first.subspaces}.")
        print(f"Variable indices in decreasing order of absolute change {order.tolist()}")
        for size, gap in gaps.items():
            print(f"Split after {size} variables gives a gap of {100 * gap:.1f} percentage points.")
        print(f"Cycle 2 searches {second.subspaces}.")
        print(
            f"Subplex reaches a sum of squares of {result.objective_value:.2g} in "
            f"{result.n_iterations} cycles."
        )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(9.5, 5.7))
                try:
                    _draw(figure, first, second, gaps)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "subplex.png")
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
    parser = argparse.ArgumentParser(description="Inspect two cycles of Subplex on six variables.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
