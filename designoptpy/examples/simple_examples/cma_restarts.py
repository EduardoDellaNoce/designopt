# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare how two restart policies spend the same evaluation budget.

Run ``python examples/simple_examples/cma_restarts.py`` from ``designoptpy``.
The covariance matrix adaptation evolution strategy (CMA-ES) samples a population each
generation. The objective ``(x1**2 - 1)**2 + (x2**2 - 1)**2`` has four minima.
Each coordinate at a minimum is either -1 or 1. Both searches start at (0.3, 0.3)
with the same seed. A restart samples a new mean in the box [-2, 2] x [-2, 2].

The increasing population strategy (IPOP) doubles the population at each restart.
The bi-population strategy (BIPOP) also tries small populations with random step sizes.
It chooses a small run when small runs have used fewer evaluations than large runs.
The initial run counts toward the overall budget only. Each small run can spend up to
half the evaluations used by all large runs so far. Compare the first large run
with the next two small runs in the figure. Both small runs stop at that cap.

Each search can evaluate 4,500 designs, including the initial design. A generation must fit
in the remaining budget. The console lists each local stop and the overall stop separately.
Local convergence tests the sampling scale and objective spread. These two seeded searches
illustrate budget allocation. They cannot establish which strategy usually finds better designs.
See :mod:`designoptpy.point.methods.covariance_matrix_adaptation` for the restart rules.

The script saves the console output and figure in ``RESULTS/cma_restarts/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the starting step sizes in a Python session started in ``designoptpy``::

    from examples.simple_examples.cma_restarts import run
    results = run(results_folder=None, keep_figures=True)
    for local in results["BIPOP"].restart_summaries:
        print(local.regime, local.initial_step_size, local.status)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    CovarianceMatrixAdaptationOptions,
    CovarianceMatrixAdaptationResult,
    OptimizationProblem,
    OptimizationStatus,
    covariance_matrix_adaptation,
)


def _draw(
    figure: Figure, results: dict[str, CovarianceMatrixAdaptationResult], budget: int
) -> None:
    """Draw each run over the interval of objective evaluations it used."""
    axes = figure.subplots()
    axes.set_title(
        f"How does CMA-ES spend a budget of {budget:,} evaluations?", fontsize=18, pad=35
    )
    axes.text(
        0.5,
        1.04,
        "Each block spans one run. The number inside gives its population size.",
        transform=axes.transAxes,
        ha="center",
        fontsize=13,
        color="#354861",
    )
    colors = {"initial": "#576579", "large": TOL_BRIGHT["blue"], "small": TOL_BRIGHT["purple"]}
    axes.set(xlim=(0, budget), ylim=(-0.62, 1.39), xticks=range(0, budget + 1, 500))
    axes.xaxis.set_major_formatter("{x:,.0f}")
    axes.set_yticks([])
    axes.set_xlabel("Cumulative objective evaluations", labelpad=8)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(axis="x", color="#e1e6ed", linewidth=0.9, alpha=1)
    for y, (name, result) in zip((1, 0), results.items(), strict=True):
        axes.text(
            -0.02,
            y,
            name,
            transform=axes.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=15,
            color="#12283d",
        )
        axes.text(
            -0.02,
            y - 0.37,
            "Evaluations",
            transform=axes.get_yaxis_transform(),
            ha="right",
            va="center",
            color="#354861",
        )
        start = 0
        for local in result.restart_summaries:
            center = start + local.evaluations / 2
            limited = local.status is OptimizationStatus.MAX_EVALUATIONS
            axes.barh(
                y,
                local.evaluations,
                left=start,
                height=0.46,
                hatch="/" if limited else None,
                color=colors[local.regime],
                edgecolor="white",
                linewidth=1.6,
            )
            axes.text(
                center,
                y,
                str(local.population_size),
                ha="center",
                va="center",
                fontsize=16,
                color="white",
                bbox={"fc": colors[local.regime], "ec": "none", "pad": 1.0},
            )
            axes.text(
                center,
                y - 0.37,
                f"{local.evaluations:,}",
                ha="center",
                va="center",
                color="#354861",
                bbox={"fc": "white", "ec": "none", "pad": 1},
            )
            if local.regime == "small":
                axes.plot(
                    center,
                    y + 0.16,
                    marker="v",
                    color="white",
                    markersize=8,
                    markeredgecolor=colors["small"],
                    markeredgewidth=1.1,
                )
            start += local.evaluations
    unused = [budget - result.counts.objective for result in results.values()]
    axes.text(
        0.5,
        -0.279,
        "Each hatched small run stops at half the evaluations spent on large restarts so far.\n"
        "The final runs cannot fit another generation."
        f" IPOP leaves {unused[0]} evaluations unused and BIPOP leaves {unused[1]}.",
        transform=axes.transAxes,
        ha="center",
        va="top",
        linespacing=1.5,
        color="#354861",
        fontsize=12,
    )
    axes.legend(
        handles=[
            Patch(facecolor=colors["initial"], label="Initial run"),
            Patch(facecolor=colors["large"], label="Large-population restart"),
            Line2D(
                [],
                [],
                color=colors["small"],
                lw=8,
                solid_capstyle="butt",
                marker="v",
                markerfacecolor="white",
                markeredgecolor=colors["small"],
                markersize=7,
                label="Small-population restart",
            ),
            Patch(
                facecolor="#576579",
                hatch="///",
                edgecolor="white",
                label="Stopped at evaluation limit",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncols=4,
        frameon=False,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, CovarianceMatrixAdaptationResult]:
    """Run both restart policies on the same objective with equal evaluation limits.

    Parameters
    ----------
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figure after recording both searches.
    keep_figures : bool, default=False
        Leave the figure open for inspection and return without waiting.

    Returns
    -------
    dict[str, CovarianceMatrixAdaptationResult]
        Results under "IPOP" and "BIPOP", including every local run summary.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points**2 - 1) ** 2, axis=1),
        initial_design=[0.3, 0.3],
        lower=[-2.0, -2.0],
        upper=[2.0, 2.0],
    )
    budget = 4_500
    results: dict[str, CovarianceMatrixAdaptationResult] = {}
    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("cma_restarts", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        for policy in ("ipop", "bipop"):
            options = CovarianceMatrixAdaptationOptions(
                restarts=policy,
                max_evaluations=budget,
                max_iterations=1200,
                rng=1,
            )
            name = policy.upper()
            print(f"\n{name} has a budget of {budget:,} objective evaluations.", flush=True)
            result = covariance_matrix_adaptation(problem, options=options)
            results[name] = result
            print(
                "Run  Regime   Population  Initial sigma  Generations  "
                "Evaluations  Best value  Local stop"
            )
            for index, local in enumerate(result.restart_summaries):
                print(
                    f"{index:3}  {local.regime:7}  {local.population_size:10}  "
                    f"{local.initial_step_size:13.5g}  {local.n_iterations:11}  "
                    f"{local.evaluations:11}  {local.best_value:10.3g}  {local.status.value}"
                )
            print(
                f"{name} used {result.counts.objective:,} evaluations. "
                f"Overall stop = {result.status.value}. Best value = {result.objective_value:.3g}."
            )
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11, 5.4))
                try:
                    _draw(figure, results, budget)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "cma_restarts.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare how CMA-ES restarts spend evaluations.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
