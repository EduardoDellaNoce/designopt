# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a new neighbor changes a Pareto survival score.

Run ``python examples/simple_examples/adaptive_geometry.py`` from ``designoptpy``.
An integer selects one of five designs from Figure 1 of Panichella (2019),
doi:10.1145/3321707.3321839. Both objectives are minimized. The four parents
and their child D are all nondominated. The archive keeps all five designs.
Only four can enter the next population.

The adaptive geometry estimation multiobjective evolutionary algorithm
(AGE-MOEA) protects the extremes A and B. These set the objective scales.
C lies on the diagonal at (0.5, 0.5). The fitted exponent p solves
``2 * 0.5**p = 1``, so p is one. Each distance adds the absolute changes
in the two coordinates. The right angles show how to measure these lengths.

Each candidate adds its distances to the two closest designs already selected.
It divides this sum by its distance to the ideal point (0, 0).
The largest score wins. The figure reconstructs the provisional scores,
then checks each winner against the recorded survivors. A and B are equally
far from C. The right panel shows B as the second neighbor after D enters.
See :mod:`designoptpy.point.methods.pareto_search` for the general rule.

The script saves console output and a figure in ``RESULTS/adaptive_geometry/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the child and the surviving interior designs from a session in ``designoptpy``::

    from examples.simple_examples.adaptive_geometry import run
    result = run(results_folder=None, keep_figures=True)
    step = result.history[0]
    print(step.offspring_objectives, step.geometry_exponent)
    print(step.population_objectives[2:], step.survival_scores[2:])
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    MultiobjectiveOptimizationResult,
    OptimizationProblem,
    ParetoSearchOptions,
    pareto_search,
)


def _scores(candidates: FloatArray, scored: FloatArray) -> FloatArray:
    """Reconstruct the provisional scores for the fitted exponent of one."""
    distances = np.sum(np.abs(candidates[:, None] - scored), axis=2)
    nearest = np.sort(distances, axis=1)[:, :2]
    return nearest.sum(axis=1) / candidates.sum(axis=1)


def _draw(figure: Figure, front: FloatArray, before: FloatArray, after: FloatArray) -> None:
    """Compare C's two nearest selected neighbors before and after D wins a place."""
    ink, gray = "#12283d", "#42566e"
    blue, purple = "#225e99", "#95205f"
    halo = [withStroke(linewidth=4, foreground="white")]
    figure.suptitle("A closer neighbor lowers C's survival score", fontsize=20, color=ink, y=0.97)
    figure.text(
        0.5,
        0.891,
        "Add the distances to the two nearest selected designs. "
        "Divide by the distance to the ideal point.",
        ha="center",
        fontsize=14,
        color=gray,
    )
    a, d, c, f, b = front
    panels = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.055, right=0.98, bottom=0.235, top=0.79, wspace=0.11)
    for index, axes in enumerate(panels):
        axes.set_title(
            "Before D joins, C uses A and B" if index == 0 else "After D joins, C uses D and B",
            pad=12,
            fontsize=15,
            color=ink,
        )
        ticks = np.linspace(0, 1, 5)
        axes.set_aspect("equal")
        axes.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), xticks=ticks, yticks=ticks)
        axes.set_xticks(ticks, [f"{t:g}" for t in ticks])
        axes.set_yticks(ticks, [f"{t:g}" for t in ticks])
        axes.set_xlabel(r"First objective $f_1$")
        axes.set_ylabel(r"Second objective $f_2$")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray)
        axes.grid(color="#e0e5eb", linewidth=0.8, alpha=1.0)
        neighbor = a if index == 0 else d
        color = blue if index == 0 else purple
        for point, path_color in ((neighbor, color), (b, blue)):
            axes.plot(
                [c[0], c[0], point[0]],
                [c[1], point[1], point[1]],
                color=path_color,
                linewidth=2.8,
            )
        gap = np.abs(c - neighbor).sum()
        axes.text(
            0.55,
            0.8 if index == 0 else 0.65,
            f"Distance {gap:g}",
            color=color,
            va="center",
            path_effects=halo,
        )
        axes.text(0.55, 0.12, "Distance 1", color=blue, path_effects=halo)
        for point, name, marker, shade, offset in (
            (a, "A", "s", ink, (0, -17)),
            (b, "B", "s", ink, (0, 17)),
            (c, "C", "o", blue, (16, 0)),
            (d, "D", "D", purple, (0, 17)),
            (f, "F", "o", gray, (0, 15)),
        ):
            hollow = name in ("C", "F") or (name == "D" and index == 0)
            axes.plot(
                *point,
                marker=marker,
                markersize=10,
                markerfacecolor="white" if hollow else shade,
                markeredgecolor=shade if hollow else "white",
                markeredgewidth=1.8,
                zorder=4,
            )
            axes.annotate(
                name,
                xy=tuple(point),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=14,
                color=shade,
                path_effects=halo,
            )
        axes.plot(0, 0, "+", markersize=11, markeredgewidth=2, color=gray)
        axes.text(0.04, 0.045, "Ideal point", color=gray, path_effects=halo)
        axes.text(0.21, 0.41, "C's score", color=blue, ha="center", fontsize=15, path_effects=halo)
        axes.text(
            0.21,
            0.285,
            rf"$\dfrac{{{gap:g}+1}}{{1}} = {after[0] if index else before[1]:g}$",
            color=blue,
            ha="center",
            va="center",
            fontsize=15,
            path_effects=halo,
        )
        axes.text(
            0.5,
            -0.217,
            (
                f"D wins the first open place with a score of {before[0]:.2f}."
                if index == 0
                else f"C beats F, {after[0]:.1f} to {after[1]:.1f}, for the last place."
            ),
            transform=axes.transAxes,
            ha="center",
            fontsize=13,
            color=purple if index == 0 else blue,
        )
    figure.text(
        0.5,
        0.023,
        r"The fitted front shape gives $p=1$, "
        "so each distance adds the horizontal and vertical gaps."
        "\n"
        r"C is $0.5+0.5=1$ from the ideal point. Filled markers show selected designs.",
        ha="center",
        color=gray,
        linespacing=1.65,
        fontsize=12,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MultiobjectiveOptimizationResult:
    """Run one Pareto generation and illustrate two successive survival decisions.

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
    MultiobjectiveOptimizationResult
        The archive and the population after one generation.

    Raises
    ------
    ArithmeticError
        The fitted exponent, candidates or survival decisions differ from the illustration.
    """
    # Design indices follow increasing first objective. The four parents omit D.
    catalog = np.array([[0, 1], [0.2, 0.7], [0.5, 0.5], [0.9, 0.25], [1, 0]])
    problem = OptimizationProblem.from_bounds(
        lambda designs: catalog[designs[:, 0].astype(int)],
        [[0], [2], [3], [4]],
        [0],
        [4],
        integer_variables=[0],
    )
    options = ParetoSearchOptions(
        survival="adaptive-geometry", population_size=4, offspring_size=1, max_iterations=1, rng=17
    )
    result = pareto_search(problem, options=options)
    record = result.history[0]
    front = result.pareto_objectives[np.argsort(result.pareto_objectives[:, 0])]
    if not (
        np.array_equal(front, catalog)
        and np.array_equal(record.offspring_objectives, front[[1]])
        and record.geometry_exponent == 1
    ):
        raise ArithmeticError("The four parents and D must give the illustrated flat fit.")
    before = _scores(front[[1, 2, 3]], front[[0, 4]])
    after = _scores(front[[2, 3]], front[[0, 4, 1]])
    if not (
        before[0] > max(before[1:])
        and after[0] > after[1]
        and np.array_equal(record.population_objectives, front[[0, 4, 1, 2]])
        and record.survival_scores is not None
        and np.allclose(record.survival_scores[2:], [before[0], after[0]])
    ):
        raise ArithmeticError("The recorded winners and scores must agree with the distances.")

    figure: Figure | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("adaptive_geometry", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"The first front gives exponent p = {record.geometry_exponent:g}.")
            print(
                f"D scores {before[0]:.2f}, ahead of C at {before[1]:.2f} and F at {before[2]:.2f}."
            )
            print(f"With D included, C scores {after[0]:.2f} and F scores {after[1]:.2f}.")
            print("The population keeps A, B, D and C. The archive also keeps F.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                    figure = plt.figure(figsize=(10.5, 7), layout="none")
                    _draw(figure, front, before, after)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "adaptive_geometry.png")
        if show_figures:
            plt.show(block=not keep_figures)
    except BaseException:
        if figure is not None:
            plt.close(figure)
        raise
    if figure is not None and not keep_figures:
        plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect Pareto scores as each survivor enters.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
