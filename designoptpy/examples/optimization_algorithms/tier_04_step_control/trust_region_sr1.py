# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a rejected trial improves a symmetric rank-one (SR1) model.

The solver minimizes ``f(x) = 2 x^2`` from x = -1. The initial model has the
correct value and slope there. Its curvature is too small, so the first trial
overshoots the minimum. The objective rises and the solver keeps the starting design.

The rejected trial still gives a second slope. In one dimension an SR1 update
sets the curvature to the slope change divided by the displacement. This recovers
the exact curvature here because the slope of a quadratic is linear. For a general
smooth objective the quotient measures average curvature over the step.
See :mod:`designoptpy.point.methods.trust_region` for the general update and its limits.

The rejection also reduces the trust radius from 8 to 2. Would this alone help?
The initial model still favors a step of 4. The smaller radius would limit that
step to 2, from x = -1 to x = 1. Both designs have the same objective value.
The solver never tries x = 1. The updated model takes a step of 1 to the minimum.

Compare both models. How can the gradient stay fixed as curvature changes?

    from examples.optimization_algorithms.tier_04_step_control.trust_region_sr1 import run
    for trial in run().history:
        print(trial.starting_point, trial.gradient, trial.hessian, trial.step_accepted)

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
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, TOL_BRIGHT, darker_color
from designoptpy.point import (
    OptimizationProblem,
    TrustRegionIteration,
    TrustRegionOptions,
    TrustRegionResult,
    trust_region,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one quadratic value per row."""
    return 2 * points[:, 0] ** 2


def _model(trial: TrustRegionIteration, x: FloatArray) -> FloatArray:
    """Evaluate the recorded quadratic model at the designs x."""
    step = x - float(trial.starting_point[0])
    start_value = trial.trial_objective_value + trial.actual_reduction
    slope = float(trial.gradient[0])
    curvature = float(trial.hessian[0, 0])
    return start_value + slope * step + curvature * step**2 / 2


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> TrustRegionResult:
    """Run the lesson and check the returned design against the known minimum.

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
    TrustRegionResult
        Complete history with the rejected trial and its model update.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_sr1", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [-1], [-5], [5])
        result = trust_region(
            problem,
            options=TrustRegionOptions(hessian="sr1", initial_radius=8),
            gradient_function=lambda scalar, x: 4 * x,
        )
        first, second, trial_slope, old_model_x = check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures,
                keep_figures,
                first,
                second,
                trial_slope,
                old_model_x,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def check_solution(
    result: TrustRegionResult,
) -> tuple[TrustRegionIteration, TrustRegionIteration, float, float]:
    """Check the full run and return the data for the decision figure."""
    first, second = result.history[:2]
    assert isinstance(first, TrustRegionIteration) and isinstance(second, TrustRegionIteration)
    trial_slope = 4 * first.trial_point[0]
    curvature = (trial_slope - first.gradient[0]) / first.search_direction[0]
    # Apply the smaller radius to the original model without submitting another trial.
    old_step = -first.gradient[0] / first.hessian[0, 0]
    old_model_x = first.point[0] + np.clip(old_step, -second.trust_radius, second.trust_radius)
    print(f"Predicted decrease {first.predicted_reduction:g}. Actual {first.actual_reduction:g}.")
    print("Trial", first.trial_point, "Accepted", first.step_accepted, "Retained", first.point)
    print(f"Trial slope {trial_slope:g}. Curvature from the two slopes {curvature:g}.")
    print(f"Model curvature changes from {first.hessian[0, 0]:g} to {second.hessian[0, 0]:g}.")
    print(f"At radius {second.trust_radius:g} the original model would try x = {old_model_x:g}.")
    print("Updated model proposes", second.trial_point, "Accepted", second.step_accepted)
    target = np.array([0.0])
    cost = _objective(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")
    return first, second, trial_slope, old_model_x


def plot_run(
    result: TrustRegionResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    first: TrustRegionIteration,
    second: TrustRegionIteration,
    trial_slope: float,
    old_model_x: float,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.point import plotting as plots

    method = "SR1 trust region"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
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
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.5, 6.8))
            _draw(figure, first, second, trial_slope, old_model_x)
        record("trust_region_sr1", figure)


def _draw(
    figure: Figure,
    first: TrustRegionIteration,
    second: TrustRegionIteration,
    trial_slope: float,
    old_model_x: float,
) -> None:
    """Compare the two models at the same starting design."""
    axes = figure.subplots()
    ink, blue, purple = "#12283d", TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    axes.set_title("SR1 learns the curvature from a rejected step", fontsize=19, pad=40)
    axes.text(
        0.5,
        1.035,
        rf"Rejection keeps $x={first.point[0]:g}$ and reduces the trust radius "
        rf"from ${first.trust_radius:g}$ to ${second.trust_radius:g}$.",
        transform=axes.transAxes,
        ha="center",
        fontsize=14,
        color=ink,
    )
    axes.set(xlim=(-3.2, 3.35), ylim=(-8.8, 20.5), xlabel="Design $x$", ylabel="Value")
    axes.set_yticks(np.arange(-8, 21, 4))
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.grid(axis="y", color="#dce3eb", linewidth=0.9, alpha=0.8)
    x = np.linspace(-3, first.trial_point[0], 601)
    axes.plot(x, _model(first, x), "--", linewidth=2.6, color=purple)
    axes.plot(x, _model(second, x), linewidth=3, color=blue)
    axes.text(
        -1.88,
        9.2,
        r"Objective $f(x)=2x^2$"
        + "\n"
        + rf"The SR1 model matches it with $B={second.hessian[0, 0]:g}$",
        color=darker_color(blue, 0.85),
        fontsize=14,
        linespacing=1.5,
    )
    axes.annotate(
        rf"Initial model, $B={first.hessian[0, 0]:g}$",
        xy=(0, _model(first, np.zeros(1))[0]),
        xytext=(-0.4, -5.3),
        ha="right",
        color=purple,
        fontsize=14,
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 4},
    )
    axes.text(
        0.45,
        14,
        r"$B = \dfrac{\mathrm{change\ in\ slope}}{\mathrm{change\ in\ } x}"
        rf" = \dfrac{{{trial_slope:g} - ({first.gradient[0]:g})}}"
        rf"{{{first.trial_point[0]:g} - ({first.starting_point[0]:g})}}"
        rf" = {second.hessian[0, 0]:g}$",
        ha="center",
        va="center",
        color=ink,
        fontsize=16,
    )
    old_prediction = _model(first, np.array([old_model_x]))[0]
    actual = 2 * old_model_x**2
    axes.vlines(old_model_x, old_prediction, actual, color="#8897a9", ls=":")
    for value, color in ((old_prediction, purple), (actual, blue)):
        axes.plot(old_model_x, value, "o", ms=8, mfc="white", mec=color, mew=1.6, zorder=4)
    axes.annotate(
        rf"At radius ${second.trust_radius:g}$, the initial model"
        "\n"
        rf"would propose $x={old_model_x:g}$."
        "\n"
        rf"$f({old_model_x:g})={actual:g}$ gives no decrease.",
        xy=(old_model_x, actual),
        xytext=(2.13, 0.1),
        ha="center",
        color=darker_color(purple),
        fontsize=13,
        linespacing=1.4,
        arrowprops={"arrowstyle": "-", "color": purple, "shrinkB": 4},
    )

    # The vertical line compares the prediction and the observation at one trial design.
    trial_x = first.trial_point[0]
    prediction = first.objective_value - first.predicted_reduction
    axes.vlines(trial_x, prediction, first.trial_objective_value, color="#8897a9", ls=":")
    for x_value, value, label, slope, marker, color, offset in (
        (trial_x, first.trial_objective_value, "Rejected", trial_slope, "X", BAD_COLOR, (-22, 3)),
        (trial_x, prediction, "Predicted", None, "o", purple, (-14, -13)),
        (
            first.point[0],
            first.objective_value,
            "Kept after rejection",
            first.gradient[0],
            "o",
            ink,
            (-22, -10),
        ),
        (second.point[0], second.objective_value, "Accepted next", None, "D", GOOD_COLOR, (0, 38)),
    ):
        axes.plot(
            x_value,
            value,
            marker=marker,
            markersize=12,
            markeredgecolor="white",
            color=color,
            zorder=4,
        )
        note = rf"{label} $({x_value:g}, {{{value:g}}})$"
        if slope is not None:
            note += "\n" + rf"Slope ${slope:g}$"
        axes.annotate(
            note,
            xy=(x_value, value),
            xytext=offset,
            textcoords="offset points",
            ha="right" if offset[0] else "center",
            va="center",
            color=darker_color(color) if color in (BAD_COLOR, GOOD_COLOR) else color,
            fontsize=13,
            arrowprops={"arrowstyle": "-", "color": color, "shrinkB": 8} if marker == "D" else None,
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
