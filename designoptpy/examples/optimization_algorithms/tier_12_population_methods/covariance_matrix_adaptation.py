# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how covariance changes the directions sampled by an evolution strategy.

The covariance matrix adaptation evolution strategy (CMA-ES) ranks samples by the
quadratic ``f(x) = (x1 + x2/2)**2 + 36*(x2 - x1/2)**2``. Both squares vanish at the
origin. The objective rises slowly along the line x2 = x1/2 and steeply across it.
Full covariance can rotate the sampling ellipse along this valley. Diagonal covariance
adapts each coordinate scale independently. It costs less per sample but cannot rotate.

The two panels show generation 12 from the same start and random seed. Each ellipse
describes the Gaussian before mirroring at the bounds. Its radii are one standard
deviation along the principal axes. Some samples naturally lie outside the ellipse.
The history stores the starting mean in design coordinates and the covariance C in
normalized coordinates. Diagonal mode stores only the diagonal of C as a vector.
With box widths on the diagonal of D, the covariance in
design coordinates is ``sigma**2 * D @ C @ D``. Use the starting values of C and sigma
because the updated values describe the next generation.

The top half of each generation shapes the next distribution. The weighted
mean favors lower costs. Compare the first update with the recorded mean.

Next, consider four wells. The objective ``(x1**2 - 1)**2 + (x2**2 - 1)**2`` has four minima.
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

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Compare the initial step sizes. Which restart uses the smallest scale?

    from examples.optimization_algorithms.tier_12_population_methods import (
        covariance_matrix_adaptation as lesson,
    )
    results = lesson.run(results_folder=None, keep_figures=True)
    for local in results["BIPOP"].restart_summaries:
        print(local.regime, local.initial_step_size, local.status)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    CovarianceMatrixAdaptationIteration,
    CovarianceMatrixAdaptationOptions,
    CovarianceMatrixAdaptationResult,
    OptimizationProblem,
    OptimizationStatus,
    covariance_matrix_adaptation,
)


def _quadratic(points: FloatArray) -> FloatArray:
    """Measure squared distance along and across the valley."""
    x, y = points[:, 0], points[:, 1]
    values: FloatArray = (x + y / 2) ** 2 + 36 * (y - x / 2) ** 2
    return values


def _design_covariance(
    record: CovarianceMatrixAdaptationIteration, widths: FloatArray
) -> FloatArray:
    """Convert the sampling covariance to design coordinates."""
    covariance = record.starting_covariance
    if covariance.ndim == 1:
        covariance = np.diag(covariance)
    scale = record.starting_step_size * widths
    return covariance * np.outer(scale, scale)


def _draw_covariance(
    figure: Figure, results: dict[str, CovarianceMatrixAdaptationResult], widths: FloatArray
) -> None:
    """Compare the two Gaussian distributions at the same scale."""
    panels = figure.subplots(1, 2)
    generation = results["full"].history[-1].iteration
    figure.suptitle(f"CMA-ES sampling in a tilted valley at generation {generation}", fontsize=18)
    x_limits = (-0.48, 0.48)
    y_limits = (-0.32, 0.32)
    x, y = np.meshgrid(np.linspace(*x_limits, 301), np.linspace(*y_limits, 241))
    objective = _quadratic(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    angles = np.linspace(0, 2 * np.pi, 361)
    circle = np.vstack((np.cos(angles), np.sin(angles)))
    contour_color = "#738296"
    for axes, mode in zip(panels, ("full", "diagonal"), strict=True):
        record = results[mode].history[-1]
        assert isinstance(record, CovarianceMatrixAdaptationIteration)
        covariance = _design_covariance(record, widths)
        # A unit circle transformed by a factor L with L L.T = covariance
        # traces the one-standard-deviation ellipse about the sampling mean.
        center = record.starting_mean
        ellipse = center[:, None] + np.linalg.cholesky(covariance) @ circle
        axes.contour(
            x,
            y,
            objective,
            levels=[0.04, 0.15, 0.4, 1, 2, 4, 8],
            colors=contour_color,
            linewidths=[1, 1, 1, 0.9, 0.8, 0.8, 0.8],
        )
        axes.fill(*ellipse, color=TOL_BRIGHT["blue"], alpha=0.1)
        (outline,) = axes.plot(
            *ellipse, color=TOL_BRIGHT["blue"], linewidth=2.6, label=r"Sampling ellipse ($1\sigma$)"
        )
        (offspring,) = axes.plot(
            *record.population.T,
            "o",
            color=TOL_BRIGHT["purple"],
            markeredgecolor="white",
            markersize=7,
            label="Offspring",
        )
        (mean,) = axes.plot(
            *center,
            "X",
            color="#182c47",
            markeredgecolor="white",
            markersize=11,
            label="Sampling mean",
        )
        title = (
            "Full covariance follows the valley"
            if mode == "full"
            else "Diagonal covariance cannot rotate the ellipse"
        )
        axes.set_title(title, pad=12)
        axes.set(
            aspect="equal",
            xlim=x_limits,
            ylim=y_limits,
            xlabel=r"Design variable $x_1$",
            ylabel=r"Design variable $x_2$",
        )
        axes.grid(False)
        axes.spines[:].set_color("#cdd5de")
        axes.tick_params(length=0, pad=5)
    contour = Line2D([], [], color=contour_color, label="Objective contours")
    figure.legend(
        handles=[outline, mean, offspring, contour],
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )


def _draw_restarts(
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


def _compare_distributions() -> dict[str, CovarianceMatrixAdaptationResult]:
    """Check how the cheapest samples determine the next mean in a tilted valley."""
    problem = OptimizationProblem.from_bounds(
        objective=_quadratic, initial_design=[1.0, 0.5], lower=[-4.0, -3.0], upper=[4.0, 3.0]
    )
    results: dict[str, CovarianceMatrixAdaptationResult] = {}
    mode: Literal["full", "diagonal"]
    for mode in ("full", "diagonal"):
        options = CovarianceMatrixAdaptationOptions(
            covariance=mode,
            max_iterations=12,
            population_size=12,
            initial_step_size=0.16,
            rng=91,
        )
        result = covariance_matrix_adaptation(problem, options=options)
        if result.n_iterations != options.max_iterations:
            raise ArithmeticError(f"{mode} stopped early. {result.message}")
        if not np.isclose(result.objective_value, _quadratic(result.point[None, :])[0]):
            raise ArithmeticError(f"{mode} returned an inconsistent objective value.")
        results[mode] = result
        record = result.history[-1]
        assert isinstance(record, CovarianceMatrixAdaptationIteration)
        print(f"{mode.capitalize()} covariance at the start of generation {record.iteration}")
        print(f"Sampling mean in design coordinates: {record.starting_mean}")
        print(_design_covariance(record, problem.bounds.width))
        print(f"Best value after sampling: {result.objective_value:.6g} ({result.status})")

        first = result.history[0]
        assert isinstance(first, CovarianceMatrixAdaptationIteration)
        best = np.argsort(_quadratic(first.population))[: len(first.population) // 2]
        mean = first.recombination_weights @ first.population[best]
        if not (np.array_equal(best, first.selected_indices) and np.allclose(mean, first.mean)):
            raise ArithmeticError("The weighted parents must reproduce the updated mean.")
        print("First parents (one-based)", best + 1, "Weighted mean", mean)
    return results


def _wells(points: FloatArray) -> FloatArray:
    """Return one cost per design. Each coordinate has a minimum at either sign of one."""
    return np.sum((points**2 - 1) ** 2, axis=1)


def run(
    *,
    budget: int = 4500,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> dict[str, CovarianceMatrixAdaptationResult]:
    """Compare sampling ellipses and check how the search spends its restart budget.

    Parameters
    ----------
    budget : int
        Positive evaluation budget.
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
    dict[str, CovarianceMatrixAdaptationResult]
        Four-well runs by restart policy. The progress views follow BIPOP.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("covariance_matrix_adaptation", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            objective=_wells,
            initial_design=[0.3, 0.3],
            lower=[-2.0, -2.0],
            upper=[2.0, 2.0],
        )
        results: dict[str, CovarianceMatrixAdaptationResult] = {}
        policy: Literal["ipop", "bipop"]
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
            cost = _wells(result.point[None, :])[0]
            if not (
                result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)
            ):
                raise ArithmeticError(
                    "The returned design must be feasible and reproduce its cost."
                )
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
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                results,
                budget,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        else:
            explain_steps(results, False, budget)
        return results


def explain_steps(
    results: dict[str, CovarianceMatrixAdaptationResult], draw: bool, budget: int
) -> tuple[Figure, Figure] | None:
    """Trace the decisions and check the recorded result."""
    distributions = _compare_distributions()

    result = results["BIPOP"]
    large, small = result.restart_summaries[1:3]
    print(f"Large restart used {large.evaluations} evaluations.")
    print(f"Small restart cap {large.evaluations // 2}. Used {small.evaluations}.")
    target_points = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    cost = _wells(result.point[None, :])[0]
    distances = np.linalg.norm(target_points - result.point, axis=1)
    nearest = target_points[np.argmin(distances)]
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Nearest known minimum {nearest}, distance {np.min(distances):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if draw:
        with plt.rc_context(figure_style(font_size=12)):
            ellipses = plt.figure(figsize=(11, 5.15))
            _draw_covariance(ellipses, distributions, distributions["full"].problem.bounds.width)
            restarts = plt.figure(figsize=(11, 5.4))
            _draw_restarts(restarts, results, budget)
            return ellipses, restarts
    return None


def plot_run(
    results: dict[str, CovarianceMatrixAdaptationResult],
    budget: int,
    folder: Path | None,
    *,
    show_figures: bool,
    keep_figures: bool,
    save_gifs: bool,
    animate: bool,
) -> None:
    """Draw the recorded run and its decision figures."""
    from designoptpy.point import plotting as plots

    with plots.plot_session(
        folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
    ) as record:
        decision = explain_steps(results, True, budget)
        assert decision is not None
        record("cma_covariance", decision[0])
        record("cma_restarts", decision[1])
        result = results["BIPOP"]
        record("summary", plots.plot_results(result))
        record(
            "contour",
            plots.plot_point_optimization_contour_2d(
                result.problem.objective, result.problem.bounds
            ),
        )
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm="CMA-ES", animate=animate),
        )
        record("population", plots.plot_population(result))
        record("movement", plots.plot_population_progress(result, stage="none", animate=animate))
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)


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
