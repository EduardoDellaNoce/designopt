# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why UOBYQA needs a sixth sample to determine mixed curvature.

Unconstrained optimization by quadratic approximation (UOBYQA) fits a
quadratic to objective values. In two variables, the model has six terms.
The value at the origin fixes the constant. The values one unit either
side of the origin on each axis fix the linear and squared terms.
Here the two sides agree, so the linear terms vanish.

The mixed curvature is the coefficient c of xy. It measures how the
slope in x changes with y. On either axis, xy vanishes. At (1, 1),
the product is one, so the error of the model with c = 0 gives the
missing coefficient. The view in decision.png uses these samples.
The complete run starts at (-3, -3). Its first unit square gives the
same mixed curvature. The cost equals (x^2 + y^2 + (x - y)^2)/2,
so only (0, 0) attains zero.

Set x = y = 1 in the two models in decision.png. Which prediction
matches the sixth sample? Compare it with run().history[0].model_hessian.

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
from designoptpy.point import (
    ConstrainedOptimizationResult,
    OptimizationProblem,
    UobyqaIteration,
    UobyqaOptions,
    uobyqa,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return a quadratic with a negative mixed term and a minimum at the origin."""
    x, y = points.T
    cost: FloatArray = x**2 + y**2 - x * y
    return cost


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
        Full run with the recorded decisions.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("uobyqa", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [-3, -3], [-np.inf] * 2, [np.inf] * 2)
        result = uobyqa(problem, options=UobyqaOptions(retain_model=True))
        explain_steps(result)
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
    assert isinstance(first, UobyqaIteration)
    assert first.model_hessian is not None
    # Subtract the slope in x on the lower edge from that on the upper edge.
    square = result.initial_point + np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    lower_left, lower_right, upper_left, upper_right = _objective(square)
    mixed = (upper_right - upper_left) - (lower_right - lower_left)
    print("Unit square", square, "Costs", _objective(square))
    print(f"Mixed difference {mixed:g}. Recorded mixed curvature {first.model_hessian[0, 1]:g}")
    print("Actual decrease / predicted decrease", first.reduction_ratio)

    target = np.array([0.0, 0.0])
    print(result.status.value, result.point, "Cost", result.objective_value)
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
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

    method = "UOBYQA"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record(
            "dashboard",
            plots.plot_point_optimization_results(
                result,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
            ),
        )
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(
                result,
                algorithm=method,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
                animate=animate,
            ),
        )
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)
        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(11.0, 6.1), layout="none")
            first = result.history[0]
            assert isinstance(first, UobyqaIteration) and first.model_hessian is not None
            points = np.array(
                [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0]]
            )
            _draw(figure, points, _objective(points), first.model_hessian)
        record("decision", figure)


def _draw(figure: Figure, points: FloatArray, values: FloatArray, hessian: FloatArray) -> None:
    """Compare the unit contours with and without the fitted mixed term."""
    ink, blue, purple = "#12283d", "#205d94", "#922965"
    mixed = hessian[0, 1]
    figure.suptitle("Why UOBYQA needs six samples in two variables", fontsize=21, color=ink, y=0.97)
    graph, notes = figure.subplots(1, 2, width_ratios=(1.08, 1))
    figure.subplots_adjust(left=0.045, right=0.99, top=0.82, bottom=0.04, wspace=0.08)
    graph.set_aspect("equal")
    graph.set(xlim=(-1.5, 1.5), ylim=(-1.45, 1.45), xticks=[], yticks=[])
    graph.spines[:].set_visible(False)
    graph.set_title("Both curves show $q(x,y)=1$", fontsize=16, color=ink, pad=10)
    graph.axhline(0, color="#93a6b8", lw=1.2)
    graph.axvline(0, color="#93a6b8", lw=1.2)
    graph.text(1.46, 0.055, "$x$", ha="right", fontsize=16, color=ink)
    graph.text(0.06, 1.37, "$y$", va="center", fontsize=16, color=ink)
    graph.plot([0, 1, 1], [1, 1, 0], ":", color="#6e8092", lw=1.2, zorder=0)
    for sign in (-1, 1):
        graph.text(
            1.13 * sign,
            -0.13 * sign,
            f"${sign}$",
            ha="center",
            va="center",
            color="#465a70",
            fontsize=13,
        )
        graph.text(
            -0.13 * sign,
            1.13 * sign,
            f"${sign}$",
            ha="center",
            va="center",
            color="#465a70",
            fontsize=13,
        )
    graph.text(-0.09, -0.09, "$0$", ha="right", va="top", color="#465a70", fontsize=13)

    # For these homogeneous quadratics, q(r u) = r² q(u). Each ray meets q = 1 once.
    angles = np.linspace(0, 2 * np.pi, 401)
    x, y = np.cos(angles), np.sin(angles)
    diagonal = 0.5 * (hessian[0, 0] * x**2 + hessian[1, 1] * y**2)
    radius = 1 / np.sqrt(diagonal)
    # Center a dash gap at each axis marker on the unit circle.
    graph.plot(radius * x, radius * y, linestyle=(4.38, (3.6, 1.55)), color=blue, lw=2.4)
    radius = 1 / np.sqrt(diagonal + mixed * x * y)
    graph.plot(radius * x, radius * y, color=purple, lw=2.4)
    graph.plot(*points[:5].T, "o", ms=10, color=ink, mec="white", mew=1.3, zorder=4)
    graph.plot(*points[5], "D", ms=12, color=purple, mec="white", mew=1.5, zorder=5)
    for label, point, offset, color in (
        ("$c=0$", (-np.sqrt(0.5), np.sqrt(0.5)), (-1.1, 1.08), blue),
        (f"$c={mixed:g}$", (1 / np.sqrt(3), -1 / np.sqrt(3)), (0.34, -0.29), purple),
    ):
        graph.annotate(
            label,
            xy=point,
            xytext=offset,
            color=color,
            ha="center",
            fontsize=16,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1.3},
        )

    notes.set_axis_off()
    notes.set(xlim=(0, 1), ylim=(0, 1))
    notes.plot(0.05, 0.94, "o", color=ink, ms=10)
    notes.text(0.11, 0.94, "Five samples on the axes", color=ink, fontsize=17, va="center")
    notes.text(0.11, 0.84, "The origin costs 0. The other four cost 1.", color=ink)
    notes.text(0.11, 0.76, "This fixes five of the six coefficients.", color=ink)
    notes.text(0.11, 0.65, "$q(x,y)=x^2+y^2+cxy$", color=ink, fontsize=17)
    notes.text(0.11, 0.555, "The mixed curvature $c$ is still unknown.", color=ink)
    notes.text(0.11, 0.48, "On either axis, $xy=0$, so any $c$ fits.", color=ink)
    notes.plot(0.05, 0.35, "D", color=purple, ms=11)
    notes.text(0.11, 0.35, "Sixth sample at $(1,1)$", color=purple, fontsize=17, va="center")
    notes.text(0.11, 0.24, "With $c=0$, the model predicts 2.", color=blue)
    notes.text(0.11, 0.16, f"The measured cost is ${values[5]:g}$.", color=ink)
    notes.text(
        0.11,
        0.045,
        rf"$2+c={values[5]:g} \quad\Rightarrow\quad c={mixed:g}$",
        color=purple,
        fontsize=18,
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
