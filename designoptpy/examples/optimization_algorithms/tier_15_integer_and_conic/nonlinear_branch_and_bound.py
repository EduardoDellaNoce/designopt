# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why finding the best integer design still leaves a branch to check.

Choose an integer setting x of 1 or 2 and a continuous setting y between 0 and 3.
Minimize ``(x - 1.4)² + (y - x)²``. The first term favors x near 1.4.
The second term favors matching the two settings.

The root relaxation lets x vary continuously between 1 and 2. Its minimum
at (1.4, 1.4) costs zero. Rounding x gives a feasible design. Its cost
of 0.32 is an upper bound on the minimum. The best feasible design found
so far is the incumbent. Solving the first child with x fixed at 1 lets
y adjust. The incumbent improves to (1, 1), with cost 0.16.

Both squared terms are convex. At any point the tangent plane therefore
underestimates the cost throughout the box. Its lowest corner value gives
a lower bound for that node. The solver needs the convexity assumption
and an exact gradient to use this check. A local stop alone gives no bound.

Until the second child runs, it inherits the root bound. Its own check
raises its lower bound to about 0.36. The smaller child bound then agrees
with the incumbent cost within tolerance. The difference is the global gap.
See :mod:`designoptpy.point.methods.nonlinear_branch_and_bound`.

Compare the two child bounds in decision.png. Then repeat the search without
the convexity assumption. Does the solver still have a lower bound?::

    from examples.optimization_algorithms.tier_15_integer_and_conic import (
        nonlinear_branch_and_bound as lesson,
    )
    trial = lesson.run(results_folder=None,show_figures=False, assume_convex=False)
    print(trial.status, trial.point, trial.lower_bound, trial.absolute_gap)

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
from designoptpy.core.plotting.style import GOOD_COLOR, ITEM_COLORS, darker_color
from designoptpy.point import (
    NonlinearBranchAndBoundIteration,
    NonlinearBranchAndBoundOptions,
    NonlinearBranchAndBoundResult,
    OptimizationProblem,
    OptimizationStatus,
    nonlinear_branch_and_bound,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return one cost per pair of settings."""
    x, y = points[:, 0], points[:, 1]
    return (x - 1.4) ** 2 + (y - x) ** 2


def _gradient(point: FloatArray) -> FloatArray:
    """Differentiate both squares with respect to x and y."""
    x, y = point
    return 2 * np.array([x - 1.4 + (x - y), y - x])


def _check(result: NonlinearBranchAndBoundResult) -> list[NonlinearBranchAndBoundIteration]:
    """Check the stored lower bounds against the tangent at every box corner."""
    if result.status is not OptimizationStatus.OPTIMAL or len(result.history) != 3:
        raise ArithmeticError(
            "The illustration requires a root and two children with a closed gap."
        )
    steps: list[NonlinearBranchAndBoundIteration] = []
    for local, step in zip(result.local_runs, result.history, strict=True):
        assert isinstance(step, NonlinearBranchAndBoundIteration)
        box = local.result.problem.bounds
        point = local.result.point
        corners = np.array([[x, y] for x in (box.lower[0], box.upper[0]) for y in (0, 3)])
        tangent = local.result.objective_value + (corners - point) @ _gradient(point)
        if step.node_bound is None or not np.isclose(
            step.node_bound, tangent.min(), atol=1e-12, rtol=0
        ):
            raise ArithmeticError("The checked bound must match the lowest corner of the tangent.")
        steps.append(step)

    # For each allowed x, matching y to x eliminates the second square.
    # This independent enumeration also checks the order shown in the figure.
    choices = np.array([1.0, 2.0])
    minima = (choices - 1.4) ** 2
    if not (
        np.allclose(
            [run.result.point for run in result.local_runs], [[1.4, 1.4], [1.0, 1.0], [2.0, 2.0]]
        )
        and np.allclose([step.point for step in steps], [[1.0, 1.4], [1.0, 1.0], [1.0, 1.0]])
        and np.allclose(
            np.array([step.lower_bound for step in steps], dtype=float),
            [0.0, 0.0, float(minima.min())],
            atol=1e-7,
            rtol=0,
        )
        and result.feasible
        and np.allclose(result.point, [1, 1])
        and np.isclose(result.objective_value, minima.min())
        and steps[2].node_bound is not None
        and steps[2].node_bound > steps[1].objective_value
        and result.absolute_gap is not None
        and result.absolute_gap < 1e-7
    ):
        raise ArithmeticError(
            "The observed designs or bounds disagree with the two integer minima."
        )
    return steps


def run(
    *,
    assume_convex: bool = True,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> NonlinearBranchAndBoundResult:
    """Solve both branches and check the gap against the two known minima.

    Parameters
    ----------
    assume_convex : bool
        Use convexity to certify relaxation bounds.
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
    NonlinearBranchAndBoundResult
        The incumbent, each relaxation and the checked bounds.

    Raises
    ------
    ArithmeticError
        A recorded design or bound disagrees with the independent check.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("nonlinear_branch_and_bound", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            _cost, [1, 0], [1, 0], [2, 3], integer_variables=[0]
        )
        result = nonlinear_branch_and_bound(
            problem,
            options=NonlinearBranchAndBoundOptions(
                assume_convex=assume_convex, absolute_gap=1e-7, relative_gap=0
            ),
            gradient_function=lambda scalar, point: _gradient(point),
        )
        explain_steps(result)
        steps = check_solution(result) if assume_convex else ([])
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                steps,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def explain_steps(result: NonlinearBranchAndBoundResult) -> None:
    """Trace the decisions and check the recorded result."""
    # At fixed x, y = x removes the second square. This bounds every design in that child.
    for x in (1, 2):
        print(f"At x = {x}, the least possible cost is {(x - 1.4) ** 2:.2f} at y = {x}.")
    for local, step in zip(result.local_runs, result.history, strict=True):
        assert isinstance(step, NonlinearBranchAndBoundIteration)
        print(
            "Relaxation",
            local.result.point,
            "Node bound",
            step.node_bound,
            "Incumbent",
            step.point,
            "Cost",
            step.objective_value,
            "Global bound",
            step.lower_bound,
        )
    print(
        result.status.value,
        "Gap",
        result.absolute_gap,
        "Nodes",
        result.n_iterations,
        "Objective evaluations",
        result.counts.objective,
    )


def check_solution(result: NonlinearBranchAndBoundResult) -> list[NonlinearBranchAndBoundIteration]:
    """Check the full run and return the data for the decision figure."""
    steps = _check(result)
    second = steps[2]
    assert second.node_bound is not None
    print(
        f"The x = 2 bound {second.node_bound:.3f} exceeds the incumbent cost "
        f"{steps[1].objective_value:.3f}. We can prune this branch."
    )
    return steps


def plot_run(
    result: NonlinearBranchAndBoundResult,
    steps: list[NonlinearBranchAndBoundIteration],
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

    method = "Nonlinear branch-and-bound"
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
        if steps:
            with plt.rc_context(figure_style(font_size=14)):
                figure = plt.figure(figsize=(13.2, 7.3), layout="none")
                _draw(figure, result, steps)
            record("decision", figure)


def _draw(
    figure: Figure,
    result: NonlinearBranchAndBoundResult,
    steps: list[NonlinearBranchAndBoundIteration],
) -> None:
    """Connect the cost of rounding to the remaining range of possible minimum costs."""
    ink, gray = "#12283d", "#42566e"
    blue, gold = ITEM_COLORS[0], "#956300"
    green = darker_color(GOOD_COLOR)
    root, first, second = [run.result for run in result.local_runs]
    rounded = steps[0]
    figure.suptitle("Why check the second branch?", y=0.965, fontsize=22, color=ink)
    figure.text(
        0.5,
        0.865,
        r"Minimize $(x - 1.4)^2 + (y - x)^2$ with $x = 1$ or $2$ and $0 \leq y \leq 3$.",
        ha="center",
        color=gray,
        fontsize=16,
    )
    cost = figure.add_axes((0.075, 0.305, 0.385, 0.43))
    cost.set_title("Rounding leaves room to improve", fontsize=17, pad=18, color=ink)
    cost.set(xlim=(0.6, 2.4), ylim=(-0.095, 0.64), xlabel="Continuous setting $y$", ylabel="Cost")
    cost.set_xticks([0.6, 1, 1.4, 2, 2.4])
    cost.set_yticks([0, 0.16, 0.32, 0.48, 0.64])
    cost.spines[:].set_visible(False)
    cost.tick_params(length=0, colors=gray, pad=7)
    cost.xaxis.label.set_color(ink)
    cost.yaxis.label.set_color(ink)
    cost.grid(False)
    cost.grid(axis="y", color="#e1e9f0", linewidth=1)
    y = np.linspace(0.6, 2.4, 301)
    # Minimizing over continuous x at each displayed y gives x = (1.4 + y) / 2.
    relaxed = np.column_stack(((1.4 + y) / 2, y))
    cost.plot(y, _cost(relaxed), "--", lw=2.5, color=blue)
    cost.annotate(
        "Relaxed cost",
        xy=(0.85, (1.4 - 0.85) ** 2 / 2),
        xytext=(0.84, 0.018),
        ha="center",
        color=blue,
        arrowprops={"arrowstyle": "-", "color": blue, "lw": 1.3},
    )
    for child, color in ((first, green), (second, gold)):
        x = child.point[0]
        cost.plot(y, _cost(np.column_stack((np.full_like(y, x), y))), color=color, lw=2.7)
        cost.plot(child.point[1], child.objective_value, "s", ms=12, color=color, mec="white")
        cost.text(
            child.point[1], child.objective_value + 0.065, f"$x={x:g}$", ha="center", color=color
        )
    cost.annotate(
        "",
        (rounded.point[1], rounded.objective_value),
        (root.point[1], root.objective_value),
        arrowprops={"arrowstyle": "->", "lw": 1.8, "color": ink, "shrinkA": 8, "shrinkB": 9},
    )
    cost.plot(root.point[1], root.objective_value, "v", color=blue, mec="white", ms=13)
    cost.plot(rounded.point[1], rounded.objective_value, "s", color=ink, mec="white", ms=12)
    cost.text(1.45, 0.19, "Round $x$", color=ink)
    cost.text(1.45, 0.14, "to 1", color=ink)
    cost.text(1.45, -0.024, f"Minimum at fractional $x={root.point[0]:.1f}$", color=blue, va="top")

    bounds = figure.add_axes((0.51, 0.285, 0.47, 0.45))
    bounds.set_title("Both children determine the global bound", fontsize=17, pad=18, color=ink)
    bounds.set(xlim=(-0.32, 0.4), ylim=(-1.0, 2.86))
    bounds.set_axis_off()
    for x, label in ((-0.26, "Node"), (-0.12, "Its bound"), (0.16, "Global range after this node")):
        bounds.text(x, 2.67, label, color=gray, ha="center")

    def draw_bounds(low: float, high: float, row: float) -> None:
        bounds.plot(low, row, "o", color=blue, mfc="white", mew=2.5, ms=19, zorder=3, clip_on=False)
        bounds.plot(high, row, "D", color=green, mec="white", ms=10, zorder=4, clip_on=False)

    for row, step, name in zip((2, 1, 0), steps, ("Root", "$x=1$", "$x=2$"), strict=True):
        assert step.node_bound is not None and step.lower_bound is not None
        low, high = step.lower_bound, step.objective_value
        bounds.text(-0.26, row, name, ha="center", va="center", color=ink)
        bounds.text(-0.12, row, f"{step.node_bound:z.2f}", ha="center", va="center", color=ink)
        bounds.plot([low, high], [row, row], color="#bfcede", lw=7, solid_capstyle="round")
        draw_bounds(low, high, row)
        if row:
            for x, color in ((low, blue), (high, green)):
                bounds.text(x, row - 0.36, f"{x:z.2f}", ha="center", va="center", color=color)
        else:
            bounds.text(
                high, row - 0.36, f"Bounds meet at {high:.2f}", ha="center", va="center", color=ink
            )
    draw_bounds(-0.28, 0.08, -0.9)
    bounds.text(-0.248, -0.9, "Global lower bound", va="center", color=ink)
    bounds.text(0.103, -0.9, "Best feasible cost", va="center", color=ink)

    figure.text(
        0.262,
        0.145,
        "The dashed curve uses the best continuous $x$ at each $y$.\n"
        f"At $x=1$, adjusting $y$ cuts the cost from {rounded.objective_value:.2f} "
        f"to {first.objective_value:.2f}.",
        ha="center",
        color=ink,
        linespacing=1.5,
    )
    second_bound = steps[2].node_bound
    assert second_bound is not None
    figure.text(
        0.743,
        0.145,
        "Until we check $x=2$, its bound still allows zero cost.\n"
        f"Its new bound of {second_bound:.2f} rules out a cheaper design.",
        ha="center",
        color=ink,
        linespacing=1.5,
    )
    figure.text(
        0.5,
        0.038,
        f"The smaller child bound matches the best feasible cost of {result.objective_value:.2f} "
        r"within $10^{-7}$.",
        ha="center",
        color=ink,
        fontsize=16,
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
