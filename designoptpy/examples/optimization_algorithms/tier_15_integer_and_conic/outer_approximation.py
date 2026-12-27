# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a tangent cut changes the next integer choice in outer approximation.

Minimize the continuous cost y with ``y >= f(k) = 2k² - 3k + 4``.
The integer k can be 0, 1, 2 or 3. Fixing k gives a continuous problem
whose minimum is f(k). The four exact costs are 4, 3, 6 and 13.

A tangent cut requires y to lie above the tangent at a tested integer a.
The curve exceeds that line by ``2(k - a)²``. Every feasible design therefore
satisfies every cut. The master problem replaces the curve by these linear
inequalities. At each integer, the highest tangent sets the lowest allowed y.
The master chooses the integer with the smallest such value.

At k = 0 the tangent is ``4 - 3k``. It sends the master to k = 3, where
the least feasible y is 13. The new tangent ``9k - 14`` meets the first at k = 1.5.
That crossing is unavailable. The master chooses k = 1 with a lower bound
of 1. The continuous solve gives y = 3 there. The tangent ``k + 2`` raises
the master bound to 3. The feasible cost and lower bound now agree.
The certificate uses convexity and exact derivatives.
See :mod:`designoptpy.point.methods.outer_approximation` for the method.

Compare the master choices in decision.png with the feasible designs in
constraints.png. What happens if the first tangent touches the optimum?::

    from examples.optimization_algorithms.tier_15_integer_and_conic import outer_approximation
    trial = outer_approximation.run(results_folder=None,show_figures=False, start_k=1)
    for step in trial.history:
        print(step.master.point[:2], step.lower_bound, step.objective_value)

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
from designoptpy.core.plotting.style import ITEM_COLORS
from designoptpy.point import (
    NonlinearConstraints,
    OptimizationProblem,
    OptimizationStatus,
    OuterApproximationIteration,
    OuterApproximationOptions,
    OuterApproximationResult,
    outer_approximation,
)


def _cost(k: FloatArray) -> FloatArray:
    """Return the least feasible cost at each fixed k."""
    return 2 * k**2 - 3 * k + 4


def _check_masters(result: OuterApproximationResult) -> list[FloatArray]:
    """Recover the cuts from the master rows and check their four integer choices."""
    integers = np.arange(4, dtype=float)
    costs = _cost(integers)
    if not (
        result.status is OptimizationStatus.OPTIMAL
        and len(result.history) == 3
        and result.objective_value == result.lower_bound == costs.min()
        and result.feasible
        and result.absolute_gap == 0
        and result.point[0] == np.argmin(costs)
        and result.point[1] == costs.min()
    ):
        raise ArithmeticError("The final bounds must agree with the four fixed costs.")

    models: list[FloatArray] = []
    anchors: list[float] = []
    fixed_runs = [
        run for i, run in enumerate(result.local_runs) if i not in result.feasibility_runs
    ]
    for step, run in zip(result.history, fixed_runs, strict=True):
        assert isinstance(step, OuterApproximationIteration)
        rows = step.master.problem.linear_constraints
        assert rows is not None
        matrix = np.asarray(rows.inequality_matrix)
        # A row [slope, -1, 0] gives y >= slope * k - rhs.
        # The remaining row links y to the master's extra objective variable.
        mask = matrix[:, 2] == 0
        cuts = np.column_stack((matrix[mask, 0], -np.asarray(rows.inequality_rhs)[mask]))
        anchors.append(float(run.start[0]))
        expected = costs - 2 * (integers - np.asarray(anchors)[:, None]) ** 2
        allowed = cuts[:, :1] * integers + cuts[:, 1:]
        lowest = np.max(allowed, axis=0)
        if not (
            np.all(matrix[mask, 1] == -1)
            and np.allclose(allowed, expected)
            and step.master.status is OptimizationStatus.OPTIMAL
            and step.master.point[0] == np.argmin(lowest)
            and step.master.point[1] == step.lower_bound == lowest.min()
        ):
            raise ArithmeticError("The recorded cuts must reproduce the master's choice.")
        models.append(cuts)
    return models


def run(
    *,
    start_k: int = 0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> OuterApproximationResult:
    """Trace three master solves and verify their decisions by enumeration.

    Parameters
    ----------
    start_k : int
        Initial integer between 0 and 3.
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figures after recording the run.
    keep_figures : bool, default=False
        Leave the figures open for inspection and return without waiting.
    animate : bool
        False selects still figures only.
    save_gifs : bool
        Save each replay alongside its still image.

    Returns
    -------
    OuterApproximationResult
        The best design, continuous solves, master problems and verified gap.

    Raises
    ------
    ArithmeticError
        A recorded choice or bound disagrees with enumeration.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("outer_approximation", results_folder=Path(results_folder))
    ) as archive:
        start_y = _cost(np.array([start_k]))[0]
        problem = OptimizationProblem.from_bounds(
            lambda p: p[:, 1],
            [start_k, start_y],
            [0, -8],
            [3, 24],
            integer_variables=[0],
            constraints=NonlinearConstraints(
                inequality=lambda p: _cost(p[:, 0]) - p[:, 1], tolerance=0
            ),
        )
        result = outer_approximation(
            problem,
            options=OuterApproximationOptions(assume_convex=True),
            gradient_function=lambda scalar, x: np.array([0.0, 1.0]),
            jacobian_function=lambda problem, x: (np.array([[4 * x[0] - 3, -1]]), np.empty((0, 2))),
        )
        explain_steps(start_y, start_k, result)
        models = check_solution(result) if start_k == 0 else ([])
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                models,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(start_y: float, start_k: int, result: OuterApproximationResult) -> None:
    """Trace the decisions and check the recorded result."""
    integers = np.arange(4, dtype=float)
    tangent = start_y + (4 * start_k - 3) * (integers - start_k)
    print("Fixed integer costs", _cost(integers), "First tangent", tangent)
    print("Predicted first choice", np.argmin(tangent))
    for step in result.history:
        assert isinstance(step, OuterApproximationIteration)
        k, y = step.master.point[:2]
        required = _cost(np.array([k]))[0]
        print(
            f"Master {step.iteration} chooses k = {k:g}, y = {y:g}. "
            f"The curve requires y >= {required:g}. Best feasible cost {step.objective_value:g}."
        )
    print(
        result.status.value,
        result.point,
        "Lower bound",
        result.lower_bound,
        "Gap",
        result.absolute_gap,
        "Master solves",
        result.n_iterations,
        "Continuous solves",
        len(result.local_runs),
    )


def check_solution(result: OuterApproximationResult) -> list[FloatArray]:
    """Check the full run and return the data for the decision figure."""
    models = _check_masters(result)
    for i, cuts in enumerate(models, 1):
        slope, offset = cuts[-1]
        print(f"Master {i} adds y >= {slope:g} k {offset:+g}.")
    return models


def plot_run(
    result: OuterApproximationResult,
    models: list[FloatArray],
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

    method = "Outer approximation"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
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
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        record(
            "constraints",
            plots.plot_constraint_optimization_progress(
                result, optimization_method=method, animate=None if animate else False
            ),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        if models:
            with plt.rc_context(figure_style(font_size=14)):
                figure = plt.figure(figsize=(13.2, 7.3), layout="none")
                _draw(figure, result, models)
            record("decision", figure)


def _draw(figure: Figure, result: OuterApproximationResult, models: list[FloatArray]) -> None:
    """Show the active pieces of the saved tangent cuts at each master solve."""
    ink, gray = "#12283d", "#42566e"
    blue, purple = ITEM_COLORS[0], "#833978"
    figure.suptitle("How tangent cuts change the integer choice", fontsize=22, y=0.965, color=ink)
    figure.text(
        0.5,
        0.865,
        r"Minimize $y$ with $y \geq 2k^2 - 3k + 4$ and $k \in \{0,1,2,3\}$."
        r"   The master uses the highest tangent at each $k$.",
        ha="center",
        fontsize=16,
        color=gray,
    )
    grid = np.linspace(0, 3, 601)
    captions = (
        "The master picks $k = 3$ for the next cut.\nThe cut at $k = 0$ is loose at $k = 3$.",
        "The cuts cross at the noninteger $k = 1.5$.\nThe master picks $k = 1$ for the next cut.",
        "The bound meets the feasible cost.\nThe minimum is $y = 3$ at $k = 1$.",
    )
    panels = figure.subplots(1, 3, sharey=True)
    figure.subplots_adjust(left=0.065, right=0.98, bottom=0.245, top=0.665, wspace=0.13)
    for i, (axes, step, cuts) in enumerate(zip(panels, result.history, models, strict=True)):
        assert isinstance(step, OuterApproximationIteration)
        anchor = (cuts[-1, 0] + 3) / 4  # The tangent slope at k is 4k - 3.
        axes.set_title(f"Master {i + 1} with a new cut at $k = {anchor:g}$", pad=15, color=ink)
        axes.set(xlim=(-0.17, 3.17), ylim=(-6.5, 14.5), xticks=range(4), yticks=[-5, 0, 4, 9, 13])
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, colors=gray, pad=6)
        axes.grid(False)
        axes.grid(axis="y", color="#dce3eb", linewidth=1)
        if i == 0:
            axes.set_ylabel("Cost $y$", color=ink)
        axes.set_xlabel("Integer $k$", color=ink, labelpad=5)

        tangents = cuts[:, :1] * grid + cuts[:, 1:]
        active = tangents.max(axis=0)
        (curve,) = axes.plot(grid, _cost(grid), "--", lw=1.5, color=gray)
        axes.fill_between(grid, active, _cost(grid), color="#eaf1fa")
        (old,) = axes.plot(grid, active, ":", lw=3, color=blue)
        (latest,) = axes.plot(
            grid, np.where(tangents[-1] == active, active, np.nan), lw=3, color=purple
        )
        allowed = np.interp(range(4), grid, active)
        (dots,) = axes.plot(range(4), allowed, "o", ms=8, color=ink, mec="white", mew=1.2)
        k, y = step.master.point[:2]
        required = _cost(np.array([k]))[0]
        if y < required:
            axes.plot(k, required, "o", ms=9, mfc="white", mec=gray, mew=2)
            axes.annotate(
                f"Least feasible $y = {required:g}$",
                xy=(k, required),
                xytext=(-13, 0) if i == 0 else (0, 35),
                textcoords="offset points",
                va="center",
                ha="right" if i == 0 else "center",
                color=gray,
            )
        (choice,) = axes.plot(k, y, "D", color=ink, ms=13, mec="white", mew=1.5)
        axes.annotate(
            f"$({k:g}, {y:g})$",
            xy=(k, y),
            xytext=(-62, -4) if i == 0 else (0, -30),
            textcoords="offset points",
            va="center",
            ha="center",
            color=ink,
            fontsize=15,
        )
        axes.text(
            0.5,
            -0.315,
            captions[i],
            transform=axes.transAxes,
            ha="center",
            va="top",
            color=ink,
            linespacing=1.45,
        )
    figure.legend(
        (curve, old, latest, dots, choice),
        (
            "Original curve",
            "Earlier cuts",
            "New cut",
            "Lowest master $y$ at each integer",
            "Master choice $(k,y)$",
        ),
        loc="center",
        bbox_to_anchor=(0.5, 0.805),
        ncols=5,
        frameon=False,
        labelcolor=ink,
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
