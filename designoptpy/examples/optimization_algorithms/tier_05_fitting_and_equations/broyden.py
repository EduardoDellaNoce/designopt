# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why Broyden's two updates can take different steps from the same observation.

The system has residuals F₁ = u + u² - 1 and F₂ = v - u² - 1.
Both methods start at the origin with an identity Jacobian. Both reach (1, 1).
This step s = (1, 1) changes the residual by y = (2, 0).

The direct update changes the Jacobian B as little as possible while enforcing
B s = y. The inverse update makes the smallest change to H that gives H y = s.
One pair of vectors leaves room for different predictions in other directions.
See :mod:`designoptpy.point.methods.broyden` for the two update formulas.

Both second steps follow v = 2 - u. On this line F₂ = -F₁, so one curve shows
where both residuals vanish. Each straight line shows a model's prediction for F₁
from the shared point to its next trial. Both solvers accept their full steps.
The labels "good" and "bad" are the conventional names of the two formulas.

After direct, inverse = run(), compare the two models stored at
history[1].model. Find their predictions in decision.png.
Follow the direct update in progress.png.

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
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    BroydenIteration,
    BroydenOptions,
    EquationProblem,
    EquationResult,
    broyden,
)


def _residual(points: FloatArray) -> FloatArray:
    """Return both residuals for each design row."""
    u, v = points.T
    return np.column_stack((u + u**2 - 1, v - u**2 - 1))


def _jacobian(point: FloatArray) -> FloatArray:
    """Return one row per equation at a single design."""
    u = point[0]
    return np.array([[1 + 2 * u, 0.0], [-2 * u, 1.0]])


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> tuple[EquationResult, EquationResult]:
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
    tuple[EquationResult, EquationResult]
        Solutions from the direct and inverse updates, in that order.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("broyden", results_folder=Path(results_folder))
    ) as archive:
        problem = EquationProblem(_residual, np.zeros(2), jacobian=_jacobian)
        direct = broyden(problem, options=BroydenOptions(update="good"))
        inverse = broyden(problem, options=BroydenOptions(update="bad"))
        result = (direct, inverse)
        explain_steps(direct, problem, inverse)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(
    direct: EquationResult, problem: EquationProblem, inverse: EquationResult
) -> None:
    """Trace the decisions and check the recorded result."""
    first = direct.history[0]
    step = first.point - problem.initial_design
    initial, current = _residual(np.vstack((problem.initial_design, first.point)))
    change = current - initial
    # Both models start at the identity. Each correction acts along one vector.
    matrix = np.eye(2) + np.outer(change - step, step) / (step @ step)
    inverse_matrix = np.eye(2) + np.outer(step - change, change) / (change @ change)
    print("Shared step", step, "Residual change", change)
    print("Direct prediction", first.point - np.linalg.solve(matrix, current))
    print("Inverse prediction", first.point - inverse_matrix @ current)
    # Adding the equations gives u + v = 2.
    u = (np.sqrt(5) - 1) / 2
    target = np.array([u, 2 - u])
    for name, result in (("Direct", direct), ("Inverse", inverse)):
        print(name, "Recorded second point", result.history[1].point)
        print(result.status.value, result.point, "Residuals", _residual(result.point[None, :])[0])
        print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
        print(f"{result.n_iterations} steps, {result.counts.objective} residual evaluations")


def plot_run(
    results: tuple[EquationResult, EquationResult],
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

    method = "Broyden, direct update"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        result, inverse = results
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(9.5, 6.4))
            first, second = result.history[:2]
            alternative = inverse.history[1]
            assert isinstance(first, BroydenIteration) and isinstance(second, BroydenIteration)
            assert isinstance(alternative, BroydenIteration)
            _draw(figure, first, second, alternative)
        record("decision", figure)


def _draw(
    figure: Figure, first: BroydenIteration, direct: BroydenIteration, inverse: BroydenIteration
) -> None:
    """Plot each linear prediction from the shared residual to its predicted zero."""
    axes = figure.subplots()
    axes.set_title("Broyden's two updates predict different zeros", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Step $s=(1,1)$ and residual change $y=(2,0)$ do not fix the model slope along "
        r"$(-1,1)$.",
        fontsize=13,
        color="#354861",
        transform=axes.transAxes,
        ha="center",
    )
    axes.set_xlabel(r"Coordinate $u$ along $v = 2 - u$, where $F_2 = -F_1$")
    axes.set_ylabel(r"First residual $F_1$ or model prediction")
    axes.set(xlim=(-0.1, 1.1), ylim=(-1.28, 1.28))
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.axhline(0, color="#a6b1c0", linewidth=1.2)

    ink = "#12283d"
    u = np.linspace(-0.06, first.point[0], 201)
    values = _residual(np.column_stack((u, 2 - u)))
    axes.plot(u, values[:, 0], color=ink, linewidth=2.6)
    axes.text(0.25, -1.12, r"Actual $F_1 = u + u^2 - 1$", ha="center", color=ink)
    root = (np.sqrt(5) - 1) / 2
    axes.plot(root, 0, "o", ms=10, color=ink, markeredgecolor="white", zorder=4)
    axes.annotate(
        f"Root at $u \\approx {root:.3f}$",
        xy=(root, 0),
        xytext=(0.8, -0.38),
        ha="center",
        color=ink,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 6},
    )

    # A full step ends at the zero of the corresponding linear model.
    for trial, label, style, marker, color, position in (
        (
            direct,
            r"Smallest change to Jacobian $B$" "\n" r"with $B s = y$",
            "-",
            "s",
            TOL_BRIGHT["blue"],
            (0.18, 0.82),
        ),
        (
            inverse,
            r"Smallest change to inverse Jacobian $H$" "\n" r"with $H y = s$",
            "--",
            "D",
            TOL_BRIGHT["purple"],
            (0.17, -0.30),
        ),
    ):
        prediction = trial.point[0]
        axes.plot([first.point[0], prediction], [first.residuals[0], 0], style, lw=2.6, color=color)
        axes.plot(prediction, 0, marker, ms=10, color=color, markeredgecolor="white", zorder=4)
        axes.annotate(
            f"{label}\nPredicted zero at $u = {prediction:g}$",
            xy=(prediction, 0),
            xytext=position,
            ha="center",
            va="center",
            linespacing=1.5,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "shrinkB": 7},
        )
    axes.plot(first.point[0], first.residuals[0], "o", ms=10, color=ink, markeredgecolor="white")
    axes.text(1.02, 1.12, "After the first step to $(u,v)=(1,1)$", color=ink, ha="right")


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
