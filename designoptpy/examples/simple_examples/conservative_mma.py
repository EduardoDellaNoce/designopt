# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why the method of moving asymptotes (MMA) retries a trial design.

Run ``python examples/simple_examples/conservative_mma.py`` from ``designoptpy``.
Minimize ``-16 x`` on [0, 1] subject to ``g(x) = 16 x**4 - 1 <= 0``. The objective favors
larger x. The constraint limits x to 0.5. At the start x = 0 the constraint slope is zero.
Its reciprocal model with asymptotes -1 and 1 therefore reduces to
``m(x) = -1 + 2 rho x**2 / (1 - x**2)``. The curvature parameter rho changes how fast
the model rises away from the start. It leaves the value and slope there unchanged.

Conservative MMA requires the model to bound the original function from above at the
trial design. The first model underestimates g there. Increasing rho moves the model
boundary to the left. The next trial passes the check. The figure compares both solves of one
outer iteration. See :mod:`designoptpy.point.methods.method_of_moving_asymptotes` for
the curvature update and the limits of the feasibility guarantee.

The script saves the console output and figure in ``RESULTS/conservative_mma/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the two rows of curvature parameters in a Python session in ``designoptpy``::

    from examples.simple_examples.conservative_mma import run
    step = run(results_folder=None, keep_figures=True)
    print(step.rho)  # Columns for the objective and constraint
    print(step.objective_change, step.feasible)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MmaIteration:
    """Compare two constraint models from one conservative MMA iteration.

    Parameters
    ----------
    results_folder : str, Path or None, default="RESULTS"
        Parent of the run folder. None writes no files.
    show_figures : bool, default=True
        Show the figure after recording the run.
    keep_figures : bool, default=False
        Leave the figure open for inspection and return without waiting.

    Returns
    -------
    MmaIteration
        Accepted step with the curvature parameters for both solves.

    Raises
    ------
    ArithmeticError
        The run does not reproduce the trial decisions shown in the figure.
    """
    # Analytic derivatives leave just the start and subproblem trials in this callback.
    observed: list[float] = []

    def objective(rows: FloatArray) -> FloatArray:
        """Record all designs, including the rejected trial absent from the outer history."""
        observed.extend(rows[:, 0])
        return -16 * rows[:, 0]

    problem = OptimizationProblem.from_bounds(
        objective, [0.0], [0.0], [1.0], constraints=NonlinearConstraints(inequality=_constraint)
    )
    result = method_of_moving_asymptotes(
        problem,
        options=MmaOptions(globalization="conservative", raa0=0.8, max_iterations=1),
        gradient_function=lambda _, point: np.array([-16.0]),
        jacobian_function=lambda _, point: (np.array([[64 * point[0] ** 3]]), np.empty((0, 1))),
    )
    if not result.history or not isinstance(result.history[0], MmaIteration):
        raise ArithmeticError(result.message)
    step = result.history[0]
    if step.inner_iterations != 1 or step.rho is None or len(observed) != 3:
        raise ArithmeticError("This example needs two subproblem solves.")
    trials = np.array(observed[1:])
    rho = step.rho[:, 1]
    predicted = _model(trials, rho)
    actual = _constraint(trials)
    if not (
        rho[1] > rho[0]
        and np.allclose(predicted, 0, atol=1e-5)
        and predicted[0] < actual[0]
        and predicted[1] > actual[1]
        and trials[1] == step.point[0]
        and step.feasible
    ):
        raise ArithmeticError("The model comparisons do not support the trial decisions.")

    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("conservative_mma", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print("Minimize -16 x with 16 x^4 - 1 <= 0. The start is x = 0.")
        for i, decision in enumerate(("Rejected", "Accepted")):
            print(
                f"{decision}  x = {trials[i]:.6f}  rho = {rho[i]:.6f}  "
                f"model = {predicted[i]:.3g}  g = {actual[i]:.6f}"
            )
        print(f"After one outer iteration the objective changed by {step.objective_change:.6f}.")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11, 5.7))
                try:
                    _draw(figure, trials, rho)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "conservative_mma.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two conservative MMA trial designs.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
