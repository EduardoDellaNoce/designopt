# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Follow two mixed-integer designs from their parents to the integer proposals.

Run from ``designoptpy``::

    python examples/optimization_algorithms/tier_12_population_methods/mixed_integer_operators.py

Each design has a continuous coordinate x and an integer coordinate n, both in [0, 6].
The left panel shows how Laplace crossover shifts both parents by the same vector.
The children remain inside the box. They keep fractional n values for power mutation.

The right panel follows only n. Power mutation moves each coordinate a random fraction
of the distance to one bound. The operator then chooses the floor or ceiling of each
fractional n with equal probability. In this example both draws select the farther integer.
Truncation leaves x unchanged. The solver evaluates the proposals after truncation.

The example calls the operators directly. To use the same pair in the genetic algorithm,
set ``GeneticAlgorithmOptions(crossover="laplace", mutation="power")``. The generation
record stores the crossover children in ``offspring`` and the proposals in ``mutated``.
This example uses exponent 4 for both coordinates to expose the step before truncation.
Pass ``mutation_options={"exponent": 4.0}`` to use that exponent for x in the solver.

The script saves the console output and figure in ``RESULTS/mixed_integer_operators/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Compare the draws with nearest-integer rounding in a Python session started in ``designoptpy``::

    import numpy as np
    from examples.optimization_algorithms.tier_12_population_methods import (
        mixed_integer_operators as lesson,
    )

    stages = lesson.run(results_folder=None, keep_figures=True)
    print(np.rint(stages["Power step"][:, 1]))
    print(stages["Proposals"][:, 1])
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import laplace_crossover, power_mutation


def _draw(figure: Figure, stages: dict[str, FloatArray]) -> None:
    """Track both designs by color from the parent plane to the integer choices."""
    parents, children = stages["Parents"], stages["Crossover"]
    steps, proposals = stages["Power step"], stages["Proposals"]
    shift = children[0] - parents[0]
    plane, trace = figure.subplots(1, 2, width_ratios=(1, 1.15))
    figure.suptitle("Power mutation uses the fractional crossover values", fontsize=18)
    for axes, title, caption in (
        (plane, "Laplace crossover", f"Both parents move by ({shift[0]:+.2f}, {shift[1]:+.2f})."),
        (
            trace,
            "Power mutation and truncation (only $n$ shown)",
            "Each neighboring integer has probability 1/2.",
        ),
    ):
        axes.set_title(title, pad=32)
        axes.text(0.5, 1.04, caption, transform=axes.transAxes, ha="center", color="#354861")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.set(ylim=(-0.45, 6.45), yticks=range(7), ylabel="Coordinate $n$")
        axes.set_axisbelow(True)
        axes.grid(axis="y", color="#dce3eb", linewidth=0.9, alpha=1)
    plane.set(xlim=(0, 6), xticks=range(7), xlabel="Continuous coordinate $x$")
    trace.set(xlim=(-0.35, 2.4), xticks=[0, 1, 2])
    trace.set_xticklabels(["Crossover", "Power step", "Integer proposal"])

    label_background = {"fc": "white", "ec": "none", "pad": 0.6}
    trace.text(
        0.5,
        0.5,
        "Both draws select the farther integer.",
        transform=trace.transAxes,
        ha="center",
        va="center",
        color="#354861",
        bbox=label_background,
    )
    for i, color in enumerate((TOL_BRIGHT["blue"], TOL_BRIGHT["purple"])):
        parent, child = parents[i], children[i]
        plane.annotate(
            "",
            xy=(child[0], child[1]),
            xytext=(parent[0], parent[1]),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.4, "shrinkA": 5, "shrinkB": 6},
        )
        plane.plot(*parent, "o", color=color, markersize=8)
        plane.plot(*child, "D", color=color, markersize=7)
        plane.annotate(
            f"({parent[0]:g}, {parent[1]:g})",
            (parent[0], parent[1]),
            xytext=(0, -10),
            textcoords="offset points",
            color=color,
            ha="center",
            va="top",
            bbox=label_background,
        )
        plane.annotate(
            f"({child[0]:.2f}, {child[1]:.2f})",
            (child[0], child[1]),
            xytext=(0, 10),
            textcoords="offset points",
            color=color,
            ha="center",
            bbox=label_background,
        )

        start, step, proposal = child[1], steps[i, 1], proposals[i, 1]
        other = np.floor(step) + np.ceil(step) - proposal
        trace.plot([0, 1, 2], [start, step, proposal], color=color, linewidth=2.3)
        trace.plot([1, 2], [step, other], "--", color=color, linewidth=1.6)
        trace.plot(0, start, "D", color=color, markersize=7)
        trace.plot(1, step, "s", color=color, markersize=7)
        trace.plot(2, proposal, ">", color=color, markersize=8)
        trace.plot(
            2,
            other,
            ">",
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.8,
            markersize=8,
        )
        for column, value in ((0, start), (1, step)):
            above = value > (step if column == 0 else start)
            trace.annotate(
                f"{value:.2f}",
                (column, value),
                xytext=(0, 10 if above else -10),
                textcoords="offset points",
                color=color,
                ha="center",
                va="bottom" if above else "top",
                bbox=label_background,
            )
        for value in (proposal, other):
            trace.annotate(
                f"{value:g}",
                (2, value),
                xytext=(10, 0),
                textcoords="offset points",
                color=color,
                va="center",
                bbox=label_background,
            )
    ink = "#354861"
    plane.legend(
        handles=[
            Line2D([], [], color=ink, marker="o", linestyle="none", label="Parent"),
            Line2D([], [], color=ink, marker="D", linestyle="none", label="Child"),
        ],
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
    )
    trace.legend(
        handles=[
            Line2D([], [], color=ink, marker="s", linestyle="none", label="Power step"),
            Line2D([], [], color=ink, marker=">", linestyle="none", label="Chosen integer"),
            Line2D(
                [],
                [],
                color=ink,
                marker=">",
                markerfacecolor="white",
                linestyle="none",
                label="Other choice",
            ),
        ],
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, FloatArray]:
    """Apply Laplace crossover and power mutation to one fixed pair of parents.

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
    dict[str, FloatArray]
        Rows (x, n) of shape (2, 2) for Parents, Crossover, Power step and Proposals.
    """
    parents = np.array([[1.0, 1.0], [4.0, 4.0]])
    lower, upper = np.zeros(2), np.full(2, 6.0)
    pair = laplace_crossover(
        parents[:1], parents[1:], np.random.default_rng(119), integer_variables=[1], truncate=False
    )
    children = np.clip(np.vstack(pair), lower, upper)
    # Replay the same power draws with both coordinates continuous. Equal exponents
    # keep the power step identical until the integer draw.
    steps = power_mutation(children, lower, upper, np.random.default_rng(333), exponent=4.0)
    proposals = power_mutation(
        children,
        lower,
        upper,
        np.random.default_rng(333),
        exponent=4.0,
        integer_exponent=4.0,
        integer_variables=[1],
    )
    stages = {
        "Parents": parents,
        "Crossover": children,
        "Power step": steps,
        "Proposals": proposals,
    }
    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("mixed_integer_operators", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print("Each row gives the continuous coordinate x and the integer coordinate n.")
        for name, points in stages.items():
            print(name)
            print(np.array2string(points, precision=4))
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11, 5.7))
                try:
                    _draw(figure, stages)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "mixed_integer_operators.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return stages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Follow a mixed-integer parent pair.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
