# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why the method of moving asymptotes (MMA) retries a trial design.

Minimize ``-16 x`` on [0, 1] subject to ``g(x) = 16 x**4 - 1 <= 0``. The objective favors
larger x. The constraint limits x to 0.5. At the start x = 0 the constraint slope is zero.
Its reciprocal model with asymptotes -1 and 1 therefore reduces to
``m(x) = -1 + 2 rho x**2 / (1 - x**2)``. The curvature parameter rho changes how fast
the model rises away from the start. It leaves the value and slope there unchanged.

Conservative MMA requires the model to bound the original function from above at the
trial design. The first model underestimates g there. Increasing rho moves the model
boundary to the left. The next trial passes the check. The figure compares both trials.
See :mod:`designoptpy.point.methods.method_of_moving_asymptotes` for
the curvature update and the limits of the feasibility guarantee.

Compare solve().history[0].rho with the two models in decision.png.
Which column changes? Check the final x against the limit of 0.5.

Run this file directly. Use --no-show to save the figures without windows.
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
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    ConstrainedOptimizationResult,
    MmaIteration,
    MmaOptions,
    NonlinearConstraints,
    OptimizationProblem,
    method_of_moving_asymptotes,
)


def _constraint(x: FloatArray) -> FloatArray:
    """Return the original residual at each coordinate."""
    return 16 * x**4 - 1


def _model(x: FloatArray, rho: float | FloatArray) -> FloatArray:
    """Reconstruct the reciprocal constraint model at the common start x = 0."""
    return -1 + 2 * rho * x**2 / (1 - x**2)


def solve(*, trials: list[float] | None = None) -> ConstrainedOptimizationResult:
    """Compare the first two model boundaries with the trials and finish the search.

    Parameters
    ----------
    trials : list of float or None
        An empty list collects the first two trial coordinates, including the rejected trial.

    Returns
    -------
    ConstrainedOptimizationResult
        Full run with the accepted steps and curvature updates.
    """
    observed: list[float] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the start and the trials. Exact derivatives need no objective probes."""
        observed.extend(points[:, 0])
        return -16 * points[:, 0]

    problem = OptimizationProblem.from_bounds(
        objective,
        [0.0],
        [0.0],
        [1.0],
        constraints=NonlinearConstraints(inequality=_constraint),
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(globalization="conservative", raa0=0.8),
        gradient_function=lambda _, point: np.array([-16.0]),
        jacobian_function=lambda _, point: (np.array([[64 * point[0] ** 3]]), np.empty((0, 1))),
    )
    step = result.history[0]
    assert isinstance(step, MmaIteration) and step.rho is not None
    rho = step.rho[:, 1]
    # Solving m(x) = 0 predicts where the decreasing cost meets each model.
    boundaries = 1 / np.sqrt(1 + 2 * rho)
    coordinates = np.array(observed[1:3])
    if trials is not None:
        trials.extend(coordinates)
    print("Model boundaries", boundaries, "Recorded trials", coordinates)
    print("Model residuals", _model(coordinates, rho), "Actual residuals", _constraint(coordinates))
    print("Recorded first accepted x", step.point[0], "Retries", step.inner_iterations)
    x = result.point[0]
    print("Constraint residual", 16 * x**4 - 1, "Cost minus minimum", -16 * x + 8)
    return result


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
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

    Returns
    -------
    ConstrainedOptimizationResult
        Full conservative run including the first retry.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("conservative_mma", results_folder=Path(results_folder))
    ) as archive:
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        trials: list[float] = []
        result = solve(trials=trials)
        print(result.status.value, result.point, "Cost", result.objective_value)
        print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)
        if folder is not None or show_figures or keep_figures:
            _show_run(result, np.array(trials), folder, show_figures, keep_figures)
        return result


def _show_run(
    result: ConstrainedOptimizationResult,
    trials: FloatArray,
    folder: Path | None,
    show: bool,
    keep: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting import figure_style
    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.point import plotting as plots

    method = "Conservative moving asymptotes"
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            views = {
                "summary": plots.plot_results(result),
                "dashboard": plots.plot_point_optimization_results(result),
                "progress": plots.plot_objective_value_progress_nd(result, algorithm=method),
                "constraints": plots.plot_constraint_optimization_progress(
                    result, optimization_method=method
                ),
            }
            for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
                views[f"variable_{index}"] = view
            with plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11, 5.7), layout="constrained")
                step = result.history[0]
                assert isinstance(step, MmaIteration) and step.rho is not None
                rho = step.rho[:, 1]
                _draw(figure, trials, rho)
            if folder is not None:
                save_figure(figure, folder / "decision.png")
                for label, plot in views.items():
                    save_figure(plot.figure, folder / f"{label}.png")
        if show:
            plt.show(block=not keep)
    except BaseException:
        keep = False
        raise
    finally:
        if not keep:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)


def _draw(figure: Figure, trials: FloatArray, rho: FloatArray) -> None:
    """Compare the original and modeled residuals at the rejected and accepted designs."""
    panels = figure.subplots(1, 2, sharey=True)
    figure.suptitle(r"Conservative MMA increases model curvature $\rho$ and retries", fontsize=18)
    x = np.linspace(0, 0.68, 501)
    actual = _constraint(trials)
    predicted = _model(trials, rho)
    for i, axes in enumerate(panels):
        trial = trials[i]
        decision, relation, color = (
            ("Rejected", "below", BAD_COLOR) if i == 0 else ("Accepted", "above", GOOD_COLOR)
        )
        axes.set_title(f"{decision} at $x = {trial:.4f}$", pad=32)
        gap = abs(predicted[i] - actual[i])
        axes.text(
            0.5,
            1.04,
            f"The model is {gap:.2f} {relation} $g$ at this trial.",
            transform=axes.transAxes,
            ha="center",
            color="#354861",
        )
        axes.set(xlim=(0, 0.68), ylim=(-1.18, 1.95), xlabel="Design variable $x$")
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0, pad=7)
        axes.grid(color="#e0e5eb", linewidth=0.8, alpha=1)
        axes.set_axisbelow(True)
        axes.axhline(0, color="#8291a3", linewidth=1.3)
        axes.plot(x, _constraint(x), color="#142f46", lw=2.3, label=r"$g(x) = 16x^4 - 1$")
        axes.plot(
            x,
            _model(x, rho[i]),
            color=TOL_BRIGHT["blue"],
            lw=2.3,
            ls="--",
            label=rf"Model with $\rho = {rho[i]:.2f}$",
        )
        axes.plot(0, -1, "o", ms=6, color="#142f46", clip_on=False)
        axes.annotate("Start", (0, -1), xytext=(6, 8), textcoords="offset points", color="#142f46")
        axes.legend(loc="upper left", frameon=False, handlelength=3)
        axes.vlines(trial, predicted[i], actual[i], color=color, lw=3, zorder=3)
        axes.plot(
            trial,
            predicted[i],
            "o",
            ms=8,
            markeredgewidth=2,
            markerfacecolor="white",
            color=TOL_BRIGHT["blue"],
            zorder=4,
        )
        axes.plot(trial, actual[i], "o", ms=9, markeredgecolor="white", color=color, zorder=4)
        for label, y, offset in (
            (r"$\mathrm{Model} \approx 0$", predicted[i], (0, -31) if i == 0 else (-10, 12)),
            (f"$g = {actual[i]:.2f}$", actual[i], (-10, 0) if i == 0 else (12, -9)),
        ):
            axes.annotate(
                label,
                (trial, y),
                xytext=offset,
                textcoords="offset points",
                ha="center" if offset[0] == 0 else "right" if offset[0] < 0 else "left",
                va="center",
                color="#142f46",
                bbox={"fc": "white", "ec": "none", "pad": 1.0},
            )
    figure.supxlabel(
        r"The model passes the conservative test when it is at or above $g$ at the trial.",
        fontsize=12,
        color="#354861",
    )
    panels[0].set_ylabel(r"Constraint residual   ($g \leq 0$ is feasible)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="open no windows")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    args = parser.parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
