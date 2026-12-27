# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how one Newton correction restores a curved constraint.

The generalized reduced gradient (GRG) method minimizes ``f = y - 1.5x + 0.5``
on the parabola ``c = 2y - x² - x = 0``. At the origin, GRG chooses y as
the basic variable. It can change y to restore the constraint after moving x.

The tangent has slope 0.5 at the origin. A unit increase in x along that
tangent changes the cost by -1.5 + 0.5 = -1. This is the reduced gradient.
The first step predicts (1, 0.5), where c = -1. Holding x fixed gives
the Newton correction ``-c / (dc/dy) = 0.5``. It is exact because c is linear in y.
The accepted point (1, 1) minimizes the cost on the curve. Substitution gives
``f = (x - 1)² / 2``. See :mod:`designoptpy.point.methods.generalized_reduced_gradient`.

In run().history[0] inspect basic and superbasic. Which coordinate
moves in the correction shown in decision.png?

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
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.point import (
    ConstrainedOptimizationResult,
    GeneralizedReducedGradientIteration,
    NonlinearConstraints,
    OptimizationProblem,
    generalized_reduced_gradient,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return the linear cost plus its constant term for each design."""
    return points[:, 1] - 1.5 * points[:, 0] + 0.5


def _constraint(points: FloatArray) -> FloatArray:
    """Return the signed residual of the parabola for each design."""
    return 2 * points[:, 1] - points[:, 0] ** 2 - points[:, 0]


def _prediction(first: GeneralizedReducedGradientIteration) -> FloatArray:
    """Reconstruct the initial tangent prediction from the recorded linearization."""
    model = first.linearization
    assert model is not None
    # The tangent satisfies c_x dx + c_y dy = 0. The first inverse Hessian is one.
    cx, cy = model.equality_jacobian[0]
    tangent = np.array([1.0, -cx / cy])
    reduced = float(model.objective_gradient @ tangent)
    prediction = model.point - first.step_length * reduced * tangent
    return prediction


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> ConstrainedOptimizationResult:
    """Run the lesson and optionally draw the recorded steps.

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
        Complete run with the tangent model and correction count.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("generalized_reduced_gradient", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(
            _cost,
            [0, 0],
            [-np.inf, -np.inf],
            [np.inf, np.inf],
            constraints=NonlinearConstraints(equality=_constraint),
        )
        result = generalized_reduced_gradient(
            problem,
            gradient_function=lambda scalar, x: np.array([-1.5, 1.0]),
            jacobian_function=lambda problem, x: (
                np.empty((0, 2)),
                np.array([[-2 * x[0] - 1, 2.0]]),
            ),
        )
        explain_steps(result)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: ConstrainedOptimizationResult) -> None:
    """Trace the decisions and check the recorded result."""
    first = result.history[0]
    assert isinstance(first, GeneralizedReducedGradientIteration)
    prediction = _prediction(first)
    residual = _constraint(prediction[None, :])[0]
    print("First prediction", prediction, "Residual", residual)
    print("Predicted change in y", -residual / 2, "Recorded", first.point[1] - prediction[1])
    point = result.point[None, :]
    print("Equality residual", _constraint(point)[0], "Cost minus zero", _cost(point)[0])
    print("Distance to (1, 1)", np.linalg.norm(result.point - [1.0, 1.0]))


def check_solution(result: ConstrainedOptimizationResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    result: ConstrainedOptimizationResult,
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

    method = "Generalized reduced gradient"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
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
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(12.5, 7.5), layout="none")
            first = result.history[0]
            assert isinstance(first, GeneralizedReducedGradientIteration)
            _draw(figure, first, _prediction(first))
        record("decision", figure)


def _draw(
    figure: Figure, first: GeneralizedReducedGradientIteration, prediction: FloatArray
) -> None:
    """Show the tangent prediction and the Newton correction on the same axes."""
    assert first.linearization is not None
    start, accepted = first.linearization.point, first.point
    ink, gray = "#12283d", "#405570"
    blue, purple, green = "#185da1", "#80388b", "#106a50"
    halo = [withStroke(linewidth=4, foreground="white")]
    figure.suptitle(
        "One Newton correction restores the curved constraint", y=0.96, color=ink, fontsize=22
    )
    figure.text(
        0.5,
        0.85,
        "The generalized reduced gradient method minimizes $f=y-1.5x+0.5$ "
        "subject to $c=2y-x^2-x=0$.",
        ha="center",
        color=gray,
        fontsize=15,
    )
    axes = figure.add_axes((0.075, 0.14, 0.445, 0.62))
    axes.set(
        xlim=(-0.2, 1.5),
        ylim=(-0.18, 1.32),
        xlabel="$x$",
        ylabel="$y$",
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
        aspect="equal",
    )
    axes.spines[:].set_visible(False)
    axes.xaxis.label.set_color(ink)
    axes.yaxis.label.set_color(ink)
    axes.tick_params(length=0, colors=gray)
    axes.grid(False)
    for tick in (0, 0.5, 1):
        axes.axhline(tick, lw=0.9, color="#dce4ec", zorder=0)
        axes.axvline(tick, lw=0.9, color="#dce4ec", zorder=0)

    x = np.linspace(-0.2, 1.25, 300)
    axes.plot(x, (x**2 + x) / 2, lw=3, color=green)
    axes.annotate(
        "Feasible curve\n$c=0$",
        xy=(0.56, 0.4368),
        xytext=(0.23, 0.67),
        ha="center",
        va="center",
        color=green,
        linespacing=1.4,
        path_effects=halo,
        arrowprops={"arrowstyle": "-", "color": green, "shrinkB": 4},
    )
    for origin, target, color in ((start, prediction, blue), (prediction, accepted, purple)):
        axes.annotate(
            "",
            xy=(target[0], target[1]),
            xytext=(origin[0], origin[1]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 3,
                "shrinkA": 7,
                "shrinkB": 10,
                "mutation_scale": 17,
            },
            zorder=3,
        )
    axes.plot(*start, "o", ms=12, color=ink, mec="white", mew=1.5, zorder=4)
    axes.plot(*prediction, "o", ms=12, mfc="white", mec=blue, mew=2.5, zorder=4)
    axes.plot(*accepted, "D", ms=13, color=green, mec="white", mew=1.5, zorder=4)
    axes.text(-0.15, 0.13, "Start $(0,0)$", color=ink, path_effects=halo)
    axes.text(
        0.52,
        0.16,
        "Tangent step",
        ha="center",
        va="center",
        color=blue,
        rotation=np.degrees(np.arctan(0.5)),
        path_effects=halo,
    )
    axes.text(1.05, 0.75, r"$\Delta y=+0.5$", va="center", color=purple, path_effects=halo)
    axes.text(
        1.05,
        0.37,
        "Prediction\n$(1,0.5)$",
        ha="left",
        va="top",
        color=blue,
        linespacing=1.4,
        path_effects=halo,
    )
    axes.text(0.91, 1.07, "Accepted $(1,1)$", ha="right", color=green, path_effects=halo)

    for y, title, explanation, color in (
        (
            0.735,
            "1   Increase $x$ along the tangent",
            "At $(0,0)$, $2dy-dx=0$, so $dy/dx=0.5$.\n"
            "The reduced gradient is $-1.5+0.5=-1$.\n"
            r"The initial model curvature is 1, so $\Delta x=1$.",
            blue,
        ),
        (
            0.505,
            "2   Correct the basic variable $y$ at $x=1$",
            "The prediction gives a residual of $c=-1$.\n"
            r"Since $\partial c/\partial y=2$, Newton gives $\Delta y=-c/2=0.5$."
            "\nOne correction suffices because $c$ is linear in $y$.",
            purple,
        ),
        (
            0.275,
            "3   Check the restored point",
            "At $(1,1)$ the residual is zero. The cost falls\n"
            "from $0.5$ to $0$. This is the minimum because\n"
            r"on the curve $f=(x-1)^2/2$.",
            green,
        ),
    ):
        figure.text(0.603, y, title, fontsize=16, weight="bold", color=color, va="top")
        figure.text(
            0.603, y - 0.055, explanation, fontsize=14, color=ink, va="top", linespacing=1.5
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
