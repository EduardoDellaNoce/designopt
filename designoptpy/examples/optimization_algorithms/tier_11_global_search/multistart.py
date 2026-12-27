# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See which samples launch a local search in the first multistart batch.

The Branin function has three equal minima in this box. The nine samples
put several starts near each minimum. Each policy sees the same samples.
The paths join the supplied start and the best vertex after each Nelder-Mead
iteration. Several paths can end at the same minimum.

Multi-level single linkage (MLSL) skips a sample if a better one lies
within the critical distance. Here ``sigma=0.8`` gives a radius that separates
the three groups. The circle illustrates the test around the best sample.
Later batches can release skipped samples as the radius shrinks.

Scatter search starts at the best sample in this first batch. Later batches
combine reference points and apply merit and distance filters. The comparison
ends before the policies generate different samples. It measures the work
and coverage of this batch alone. A separate linkage run continues for four batches.
No policy certifies global optimality.
See :mod:`designoptpy.point.methods.multistart` for the selection rules.

Run this file directly. Use --no-show to save the figures without windows.
Use --no-save to skip the run folder.

Which previously skipped samples start a local search in later batches?

Inspect the local evidence in a Python session started in ``designoptpy``::

    from examples.optimization_algorithms.tier_11_global_search import (
        multistart as lesson,
    )
    mlsl = lesson.run(results_folder=None, keep_figures=True)
    print(mlsl.history[0].critical_distance)
    for local in mlsl.local_runs:
        print(local.start, local.result.point, local.result.status)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    MultistartIteration,
    MultistartOptions,
    MultistartResult,
    OptimizationProblem,
    multistart,
)
from designoptpy.point.benchmarks import branin

type Comparison = tuple[MultistartResult, MultistartResult, MultistartResult]
_POLICIES = ("All samples", "Multi-level single linkage", "Scatter search")


def _batch(result: MultistartResult) -> MultistartIteration:
    """Get the first batch and its recorded screening decisions."""
    record = result.history[0]
    assert isinstance(record, MultistartIteration)
    return record


def _check(results: Comparison, samples: FloatArray) -> None:
    """Verify the common samples, screening decisions and known Branin endpoints."""
    full, mlsl, scatter = results
    radius = _batch(mlsl).critical_distance
    if radius is None:
        raise ArithmeticError("The linkage record lacks its critical distance.")
    values = branin(samples)
    distances = np.linalg.norm(samples[:, None] - samples[None, :], axis=2)
    blockers = (distances <= radius) & (values[:, None] > values[None, :])
    blocked = np.any(blockers, axis=1)
    best = int(np.argmin(values))
    if np.count_nonzero(blockers[:, best]) != 2 or np.count_nonzero(distances[best] <= radius) != 3:
        raise ArithmeticError("The center sample must block both other samples in the circle.")
    expected = samples, samples[~blocked], samples[[best]]
    minima = np.array([[-np.pi, 12.275], [np.pi, 2.275], [3 * np.pi, 2.475]])
    for result, selected in zip(results, expected, strict=True):
        batch = _batch(result)
        if not (
            np.array_equal(batch.samples, samples)
            and np.array_equal(batch.starts, [local.start for local in result.local_runs])
            and sorted(batch.starts.tolist()) == sorted(selected.tolist())
        ):
            raise ArithmeticError("The recorded starts disagree with the selection rule.")
        reached: set[int] = set()
        for local in result.local_runs:
            distances = np.linalg.norm(minima - local.result.point, axis=1)
            if not local.result.converged or np.min(distances) > 1e-4:
                raise ArithmeticError("A local run missed the known Branin minima.")
            reached.add(int(np.argmin(distances)))
        if len(reached) != len(result.candidates):
            raise ArithmeticError("The distinct endpoints do not match the minima reached.")
    if not (
        len(mlsl.local_runs) == 3
        and len(full.candidates) == len(mlsl.candidates) == 3
        and len(scatter.candidates) == 1
    ):
        raise ArithmeticError("The first batch no longer illustrates the expected coverage.")


def _draw(figure: Figure, results: Comparison) -> None:
    """Show the same contours and encode the decision at each sample."""
    ink, gray = "#12283d", "#42566e"
    blue, purple, skipped = "#206294", "#942062", "#646f7c"
    figure.suptitle(
        "Three starts reach the same Branin minima as nine", y=0.965, fontsize=20, color=ink
    )
    figure.text(
        0.5,
        0.887,
        "Each policy sees the same nine samples. Gray contours connect points of equal cost.",
        ha="center",
        color=gray,
        fontsize=13,
    )
    figure.legend(
        handles=[
            Line2D(
                [], [], marker="o", color=blue, markersize=8, linestyle="none", label="Local start"
            ),
            Line2D(
                [],
                [],
                marker="x",
                color=skipped,
                markersize=8,
                markeredgewidth=2,
                linestyle="none",
                label="Skipped sample",
            ),
            Line2D([], [], color=blue, linewidth=1.2, alpha=0.8, label="Nelder-Mead path"),
            Line2D(
                [], [], marker="D", color=purple, markersize=7, linestyle="none", label="Endpoint"
            ),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.818),
        ncols=4,
        frameon=False,
        handletextpad=0.5,
    )
    x, y = np.meshgrid(np.linspace(-5, 10, 301), np.linspace(0, 15, 301))
    z = branin(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    explanations = (
        "Every sample starts a run.\nSeveral paths meet.",
        "A lower-cost sample within the\ncritical distance blocks a start.\n"
        "Here the center blocks two.",
        "In this first batch, only the best\nof nine samples starts a run.",
    )
    axes = figure.subplots(1, 3, sharey=True)
    figure.subplots_adjust(left=0.064, right=0.98, bottom=0.24, top=0.70, wspace=0.13)
    for ax, title, result, note in zip(axes, _POLICIES, results, explanations, strict=True):
        batch = _batch(result)
        ax.set_title(title, fontsize=15, color=ink, pad=12)
        ax.set_aspect("equal")
        ax.set(xlim=(-5, 10), ylim=(0, 15), xticks=[-5, 0, 5, 10], yticks=[0, 5, 10, 15])
        ax.spines[:].set_color("#cdd6df")
        ax.tick_params(length=0, colors=gray, labelsize=11, pad=6)
        ax.grid(False)
        ax.contour(
            x,
            y,
            z,
            levels=[2, 6, 12, 21, 33, 50, 75, 110, 160, 230],
            colors="#c6d0dc",
            linewidths=0.9,
        )
        if batch.critical_distance is not None:
            center = batch.samples[np.argmin(batch.sample_objectives)]
            radius = batch.critical_distance
            ax.add_patch(
                Circle(
                    (center[0], center[1]),
                    radius,
                    linewidth=1.6,
                    linestyle="--",
                    edgecolor=blue,
                    facecolor="#20629414",
                )
            )
            ax.annotate(
                f"Critical distance\n{radius:.2f}",
                xy=(center[0], center[1] + radius),
                xytext=(4.8, 10.6),
                ha="center",
                linespacing=1.5,
                color=blue,
                arrowprops={"arrowstyle": "-", "color": blue, "lw": 1.2},
                path_effects=[withStroke(linewidth=4, foreground="white")],
            )
        for local in result.local_runs:
            ax.plot(*local.result.point_history.T, color=blue, linewidth=1.2, alpha=0.8)
        launched = np.any(np.all(batch.samples[:, None] == batch.starts, axis=2), axis=1)
        ax.plot(
            *batch.samples[~launched].T,
            "x",
            color=skipped,
            ms=8,
            mew=2,
            zorder=3,
            path_effects=[withStroke(linewidth=3.5, foreground="white")],
        )
        ax.plot(*batch.starts.T, "o", color=blue, ms=8, mec="white", zorder=4)
        for endpoint in result.candidates:
            ax.plot(*endpoint.result.point, "D", color=purple, ms=8, mec="white", mew=1.6, zorder=5)

        starts, found = len(result.local_runs), len(result.candidates)
        calls = "1 start" if starts == 1 else f"{starts} starts"
        coverage = "1 minimum" if found == 1 else f"{found} minima"
        ax.text(
            0.5,
            -0.188,
            rf"{calls} $\rightarrow$ {coverage}",
            color=ink,
            fontsize=14,
            ha="center",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            -0.27,
            note,
            ha="center",
            va="top",
            transform=ax.transAxes,
            color=gray,
            fontsize=11.5,
            linespacing=1.4,
        )
    axes[0].set_ylabel("$y$", rotation=0, labelpad=10)
    for ax in axes:
        ax.text(0.5, -0.09, "$x$", transform=ax.transAxes, ha="center", color=gray)


def _problem() -> OptimizationProblem:
    """Supply three samples near each of the three Branin minima."""
    samples = np.array(
        [
            [-4.2, 9.3],
            [-1.3, 13.7],
            [-2.2, 10.2],
            [1.0, 2.4],
            [3.3, 4.0],
            [5.1, 1.7],
            [7.6, 2.8],
            [8.0, 1.2],
            [8.8, 4.7],
        ]
    )
    return OptimizationProblem.from_bounds(branin, samples, [-5, 0], [10, 15])


def solve(*, batches: int = 4) -> MultistartResult:
    """Run multi-level single linkage for a positive number of batches."""
    problem = _problem()
    options = MultistartOptions(
        batch_size=len(problem.initial_design),
        max_iterations=batches,
        candidate_tolerance=1e-4,
        rng=3,
        start_selection="mlsl",
        sigma=0.8,
    )
    return multistart(problem, options=options)


def _compare_starts() -> Comparison:
    """Compare all three policies on the same initial batch."""
    problem = _problem()
    samples = problem.initial_design
    options = MultistartOptions(
        batch_size=len(samples), max_iterations=1, candidate_tolerance=1e-4, rng=3
    )
    results = (
        multistart(problem, options=options),
        multistart(problem, options=replace(options, start_selection="mlsl", sigma=0.8)),
        multistart(problem, options=replace(options, start_selection="scatter-search")),
    )
    _check(results, samples)
    return results


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MultistartResult:
    """Compare first-batch screening rules and continue the linkage search on Branin.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables recording.
    show_figures : bool
        Open the figures. Close the windows to resume unless keep_figures is true.
    keep_figures : bool
        Leave the figures open for interactive work.

    Returns
    -------
    MultistartResult
        Complete multi-level single linkage run with local endpoints.

    Raises
    ------
    ArithmeticError
        A recorded decision or the returned cost disagrees with the calculation.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("multistart", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        results = _compare_starts()

        for name, result in zip(_POLICIES, results, strict=True):
            runs = len(result.local_runs)
            unit = "run" if runs == 1 else "runs"
            print(
                f"{name} used {runs} local {unit} and "
                f"{result.counts.objective} objective rows. "
                f"Distinct endpoints: {len(result.candidates)}."
            )
        result = solve()
        for batch in result.history:
            assert isinstance(batch, MultistartIteration)
            print(f"Linkage batch {batch.iteration} starts {len(batch.starts)} local searches.")
        target_points = np.array([[-np.pi, 12.275], [np.pi, 2.275], [3 * np.pi, 2.475]])
        cost = branin(result.point[None, :])[0]
        if not (
            result.feasible and np.isclose(cost, result.objective_value, rtol=1e-12, atol=1e-14)
        ):
            raise ArithmeticError("The returned design must be feasible and reproduce its cost.")
        distances = np.linalg.norm(target_points - result.point, axis=1)
        nearest = target_points[np.argmin(distances)]
        print(f"Best observed design {result.point}, cost {cost:.6g}.")
        print(f"Nearest known minimum {nearest}, distance {np.min(distances):.4g}.")
        print(f"Known minimum {10 / (8 * np.pi):.6g}. The search gives no global certificate.")
        print(
            f"{result.status.value}, {result.n_iterations} iterations, "
            f"{result.counts.objective} objective evaluations."
        )
        if folder is not None or show_figures or keep_figures:
            from designoptpy.point import plotting as plots

            existing = set(plt.get_fignums())
            try:
                with plt.ioff():
                    with plt.rc_context(figure_style(font_size=12)):
                        figure = plt.figure(figsize=(10.5, 6.7), layout="none")
                        _draw(figure, results)
                        if folder is not None:
                            save_figure(figure, folder / "multistart.png")
                    views = {
                        "summary": plots.plot_results(result),
                        "contour": plots.plot_point_optimization_contour_2d(
                            result.problem.objective, result.problem.bounds
                        ),
                        "dashboard": plots.plot_point_optimization_results(result),
                        "progress": plots.plot_objective_value_progress_nd(
                            result, algorithm="Multistart"
                        ),
                    }
                    for index, view in enumerate(
                        plots.plot_point_design_variable_summaries(result), 1
                    ):
                        views[f"variable_{index}"] = view
                    if folder is not None:
                        for label, plot in views.items():
                            save_figure(plot.figure, folder / f"{label}.png")
                if show_figures:
                    plt.show(block=not keep_figures)
            except BaseException:
                keep_figures = False
                raise
            finally:
                if not keep_figures:
                    for number in set(plt.get_fignums()) - existing:
                        plt.close(number)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
