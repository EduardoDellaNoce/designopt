# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how one set of rank weights changes two Gaussian sampling distributions.

The cost ``(x + 0.75*y)**2 + 25*(y - 0.75*x)**2`` rises slowly along the line
y = 0.75*x and steeply across it. Both natural evolution strategies start
at (0, 1) with a standard deviation of one along each axis.

The left panel shows the first eight samples. The numbers are their rank
weights, also called utilities. The least costly sample gets the largest
positive weight. A negative weight pushes the mean away from a sample.
The weights sum to zero. Both methods add the same weighted sum of sample
offsets to the old mean. The mean is a distribution parameter and can
differ from every evaluated point.

The right panel shows the distributions that generate the next samples.
Exponential natural evolution strategy (xNES) uses weighted products of
the two standard normal coordinates to learn a correlation. Separable
natural evolution strategy (SNES) uses only the squared coordinates.
Its ellipse stays aligned with the axes. Each ellipse shows one standard
deviation along the principal axes before reflection at the bounds.
See :mod:`designoptpy.point.methods.natural_evolution_strategy` for the update.

Run this file directly. Use --no-show to save the figures without windows.
Use --static for stills or --no-gif to skip replay files.
Use --no-save to skip the run folder.

Compare the final means. Did learning a correlation help on this run?

Inspect the second set of samples in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_12_population_methods import (
        natural_evolution_strategy as lesson,
    )
    results = lesson.run(results_folder=None, keep_figures=True)
    for mode, result in results.items():
        second = result.history[1]
        print(mode, second.starting_shape_factor, second.population)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import TOL_BRIGHT, darker_color
from designoptpy.point import (
    NaturalEvolutionStrategyIteration,
    NaturalEvolutionStrategyOptions,
    OptimizationProblem,
    PopulationOptimizationResult,
    natural_evolution_strategy,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return one quadratic cost per design in the tilted valley."""
    x, y = points.T
    values: FloatArray = (x + 0.75 * y) ** 2 + 25 * (y - 0.75 * x) ** 2
    return values


def _distribution(
    problem: OptimizationProblem, record: NaturalEvolutionStrategyIteration
) -> tuple[FloatArray, FloatArray]:
    """Recover the mean and sampling factor in design coordinates before the update."""
    shape = record.starting_shape_factor
    if shape.ndim == 1:
        shape = np.diag(shape)
    widths = problem.bounds.width
    mean = problem.bounds.lower + widths * record.starting_mean
    factor = record.starting_step_size * widths[:, None] * shape
    # No sample in this example needs reflection. Check the physical coordinates directly.
    if not np.allclose(mean + record.natural_samples @ factor.T, record.population):
        raise ArithmeticError("The sampling factor must reproduce the observed designs.")
    return mean, factor


def _draw(
    figure: Figure,
    first: NaturalEvolutionStrategyIteration,
    start: FloatArray,
    initial_factor: FloatArray,
    mean: FloatArray,
    factors: dict[str, FloatArray],
) -> None:
    """Show the shared first population and the two distributions that follow it."""
    ink, gray = "#12283d", "#465d75"
    blue, purple = TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    halo = [withStroke(linewidth=4, foreground="white")]
    figure.suptitle(
        "How rank weights shape a natural evolution strategy", y=0.975, color=ink, fontsize=20
    )
    figure.text(
        0.5,
        0.886,
        "Here, shared samples and rank weights give the same mean shift. "
        "Only full covariance can tilt the ellipse.",
        color=gray,
        ha="center",
        fontsize=14,
    )
    left, right = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.055, right=0.98, bottom=0.18, top=0.81, wspace=0.14)
    x, y = np.meshgrid(np.linspace(-2.2, 2.2, 301), np.linspace(-1.7, 2.7, 301))
    costs = _cost(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    for axes, title in (
        (left, "Rank weights in generation 1"),
        (right, "Sampling ellipses for generation 2"),
    ):
        axes.set_title(title, fontsize=16, color=ink, pad=10)
        axes.set(
            aspect="equal",
            xlim=(-2.2, 2.2),
            ylim=(-1.7, 2.7),
            xticks=range(-2, 3),
            yticks=range(-1, 3),
            xlabel="$x$",
        )
        axes.set_ylabel("$y$", rotation=0, labelpad=8)
        axes.grid(False)
        axes.tick_params(length=0, pad=4)
        axes.spines[:].set_color("#cdd5de")
        axes.spines[:].set_visible(True)
        axes.contour(
            x, y, costs, levels=[1, 4, 12, 35, 75, 140, 240], colors="#b8c5d1", linewidths=1
        )
        axes.plot(*start, "X", color=ink, markersize=12, markeredgecolor="white", zorder=5)

    angle = np.linspace(0, 2 * np.pi, 361)
    circle = np.vstack((np.cos(angle), np.sin(angle)))
    left.plot(*(start[:, None] + initial_factor @ circle), color=gray, ls=":", lw=2)
    left.annotate(
        "Initial sampling\ncircle",
        xy=(-0.8, 1.6),
        xytext=(-1.42, 2.1),
        linespacing=1.3,
        ha="center",
        va="center",
        color=gray,
        path_effects=halo,
        arrowprops={"arrowstyle": "-", "color": gray},
    )
    left.annotate(
        "Initial mean",
        xy=tuple(start),
        xytext=(0, 1.51),
        color=ink,
        ha="center",
        path_effects=halo,
        arrowprops={"arrowstyle": "-", "lw": 1, "color": ink, "shrinkB": 7},
    )
    for point, weight in zip(first.population, first.utilities, strict=True):
        positive = weight > 0
        color = darker_color(blue) if positive else gray
        left.plot(
            *point,
            "o" if positive else "v",
            markersize=10,
            markerfacecolor=color if positive else "white",
            markeredgecolor="white" if positive else color,
            markeredgewidth=1.6,
            zorder=4,
        )
        align = "left" if point[0] > 0 else "right"
        offset = (10, 0) if align == "left" else (-10, 0)
        if positive and point[0] > 0:
            align, offset = "center", (0, 15)
        if point[0] < -1.5:
            align, offset = "center", (0, 14)
        left.annotate(
            f"${weight:+.3f}$",
            xy=tuple(point),
            xytext=offset,
            textcoords="offset points",
            va="center",
            ha=align,
            color=color,
            path_effects=halo,
            fontsize=13,
        )

    full = mean[:, None] + factors["full"] @ circle
    separable = mean[:, None] + factors["separable"] @ circle
    right.fill(*full, color=blue, alpha=0.09)
    right.plot(*full, color=blue, lw=2.7)
    right.plot(*separable, color=purple, lw=2.5, ls="--")
    right.annotate(
        "",
        xy=tuple(mean),
        xytext=tuple(start),
        arrowprops={"arrowstyle": "-|>", "lw": 2, "color": ink, "shrinkA": 5, "shrinkB": 6},
    )
    right.annotate(
        "Initial mean",
        xy=tuple(start),
        xytext=(0.84, 1.33),
        ha="left",
        va="center",
        color=ink,
        path_effects=halo,
        arrowprops={"arrowstyle": "-", "lw": 1, "color": ink, "shrinkB": 7},
    )
    right.plot(*mean, "D", color=ink, markeredgecolor="white", markersize=10, zorder=5)
    right.annotate(
        "New mean",
        xy=tuple(mean),
        xytext=(-0.46, -0.26),
        ha="center",
        va="center",
        color=ink,
        path_effects=halo,
        arrowprops={"arrowstyle": "-", "lw": 1, "color": ink, "shrinkB": 7},
    )
    for label, tip, position, color in (
        (
            "Exponential (xNES)\nFull covariance",
            full[:, np.argmax(full[1])],
            (0.62, 2.07),
            darker_color(blue),
        ),
        (
            "Separable (SNES)\nAxis-aligned scales",
            separable[:, np.argmax(separable[0] - separable[1])],
            (1.03, -1.15),
            purple,
        ),
    ):
        right.annotate(
            label,
            xy=tuple(tip),
            xytext=position,
            ha="center",
            va="center",
            color=color,
            fontsize=14,
            linespacing=1.3,
            path_effects=halo,
            arrowprops={"arrowstyle": "-", "lw": 1.5, "color": color},
        )
    figure.text(
        0.5,
        0.041,
        "Positive weights pull the mean toward a sample. Negative weights push it away.\n"
        "Gray contours show equal cost. Ellipse radii show one standard deviation "
        "along each principal axis.",
        linespacing=1.5,
        ha="center",
        color=gray,
        fontsize=12,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> dict[str, PopulationOptimizationResult]:
    """Compare two natural evolution strategies after one distribution update.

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
    dict[str, PopulationOptimizationResult]
        Both distributions. The progress views follow the full covariance run.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("natural_evolution_strategy", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_cost, [0, 1], [-5, -5], [5, 5])
        results: dict[str, PopulationOptimizationResult] = {}
        mode: Literal["full", "separable"]
        for mode in ("full", "separable"):
            options = NaturalEvolutionStrategyOptions(
                covariance=mode,
                max_iterations=50,
                population_size=8,
                initial_step_size=0.1,
                rng=568,
            )
            result = natural_evolution_strategy(problem, options=options)
            results[mode] = result
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                results,
                folder,
                show_figures=show_figures,
                keep_figures=keep_figures,
                save_gifs=save_gifs,
                animate=animate,
            )
        else:
            explain_steps(results, False)
        return results


def explain_steps(results: dict[str, PopulationOptimizationResult], draw: bool) -> Figure | None:
    """Trace the decisions and check the recorded result."""
    problem = results["full"].problem
    factors: dict[str, FloatArray] = {}
    first = results["full"].history[0]
    comparison = results["separable"].history[0]
    assert isinstance(first, NaturalEvolutionStrategyIteration)
    assert isinstance(comparison, NaturalEvolutionStrategyIteration)
    if not (
        np.allclose(first.population, comparison.population)
        and np.allclose(first.utilities, comparison.utilities)
    ):
        raise ArithmeticError("Both runs must share the first samples and weights.")
    start, initial_factor = _distribution(problem, first)
    mean = start + first.utilities @ (first.population - start)
    for name, result in results.items():
        second = result.history[1]
        assert isinstance(second, NaturalEvolutionStrategyIteration)
        recorded_mean, factors[name] = _distribution(problem, second)
        if not np.allclose(mean, recorded_mean):
            raise ArithmeticError("The weighted offsets must reproduce both updated means.")
    print(f"Both sampling means move from {start} to {mean}.")
    for name, factor in factors.items():
        print(f"{name.capitalize()} covariance for generation 2")
        print(factor @ factor.T)
    result = results["full"]
    for mode, search in results.items():
        observed = _cost(search.point[None, :])[0]
        if not (
            search.feasible and np.isclose(observed, search.objective_value, rtol=1e-12, atol=1e-14)
        ):
            raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
        print(f"{mode.capitalize()} final cost {search.objective_value:.5g}.")
    target = np.zeros(2)
    cost = _cost(result.point[None, :])[0]
    print(f"Best observed design {result.point}, cost {cost:.6g}.")
    print(f"Known minimizer {target}, distance {np.linalg.norm(target - result.point):.4g}.")
    print("Known minimum 0. The search gives no global certificate.")
    print(
        f"{result.status.value}, {result.n_iterations} iterations, "
        f"{result.counts.objective} objective evaluations."
    )
    if draw:
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 7), layout="none")
            _draw(figure, first, start, initial_factor, mean, factors)
            return figure
    return None


def plot_run(
    results: dict[str, PopulationOptimizationResult],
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
        decision = explain_steps(results, True)
        assert decision is not None
        record("natural_evolution_strategy", decision)
        result = results["full"]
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
            plots.plot_objective_value_progress_nd(
                result, algorithm="Natural evolution strategy", animate=animate
            ),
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
