# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how a restart changes the next step after an overshoot.

Both runs minimize ``F(x) = (x - 2)**2 / 2 + abs(x)`` from zero. The squared
term pulls x toward 2. Soft thresholding for the absolute value pulls x
toward zero. The convex objective has derivative x - 1 for positive x,
so its minimum occurs at x = 1.

The fast iterative shrinkage-thresholding algorithm (FISTA) uses momentum.
It extrapolates along the last displacement before taking a proximal step.
Here the model curvature is 12. This gives a short step of size 1/12 and
makes the effect of momentum visible. A unit step would solve this example
in one iteration.

The view in decision.png focuses on the first overshoot. Both runs accept step 13 even
though it raises F. The function restart rule then drops momentum. The next
model starts at the accepted point. Without a restart, momentum carries
the next model farther past the minimum. The paths cross again, so the
restart does not give a smaller error at every step. See
:mod:`designoptpy.point.methods.proximal_gradient` for the stopping test.

Call ordinary, restarted = run(). Compare the model points at index 13.
At index 24, which accepted point lies closer to the minimum?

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

from designoptpy.core.io import RunArchive
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    CompositeProblem,
    ProximalGradientOptions,
    ProximalGradientResult,
    prox_l1,
    proximal_gradient,
)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> tuple[ProximalGradientResult, ProximalGradientResult]:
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
    tuple[ProximalGradientResult, ProximalGradientResult]
        Runs without and with function restart. The decision figure compares both.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("fista", results_folder=Path(results_folder))
    ) as archive:
        problem = CompositeProblem(
            smooth=lambda x: 0.5 * (x[:, 0] - 2.0) ** 2,
            smooth_gradient=lambda x: x - 2.0,
            prox=prox_l1,
            nonsmooth_value=lambda x: np.abs(x[:, 0]),
            initial_design=np.zeros(1),
        )
        ordinary = proximal_gradient(
            problem,
            options=ProximalGradientOptions(
                acceleration="fista", initial_lipschitz=12.0, restart="none"
            ),
        )
        restarted = proximal_gradient(
            problem,
            options=ProximalGradientOptions(
                acceleration="fista", initial_lipschitz=12.0, restart="function"
            ),
        )

        explain_steps(restarted, ordinary)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                ordinary,
                restarted,
                folder,
                show_figures,
                keep_figures,
                animate=animate,
                save_gifs=save_gifs,
            )
        return ordinary, restarted


def explain_steps(restarted: ProximalGradientResult, ordinary: ProximalGradientResult) -> None:
    """Trace the decisions and check the recorded result."""
    before, overshoot, after = restarted.history[11:14]
    # At a restart the next model drops the extrapolation term.
    x = overshoot.point[0]
    step = 1 / after.lipschitz
    forward = x - step * (x - 2)
    predicted = np.sign(forward) * max(abs(forward) - step, 0)
    print("Cost before and after the overshoot", before.objective_value, overshoot.objective_value)
    print("Restart recorded", overshoot.restarted, "Predicted next x", predicted)
    for rule, result in (("none", ordinary), ("function", restarted)):
        next_step = result.history[13]
        print(
            "Restart rule", rule, "Next model", next_step.model_point, "Accepted", next_step.point
        )
        print(result.status.value, result.point, "Distance to 1", abs(result.point[0] - 1))
        print("Iterations", result.n_iterations, "Objective evaluations", result.counts.objective)


def plot_run(
    ordinary: ProximalGradientResult,
    result: ProximalGradientResult,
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

    method = "FISTA with restart"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("summary", plots.plot_results(result))
        record("dashboard", plots.plot_point_optimization_results(result))
        record("matrix", plots.plot_design_matrix(result, animate=animate))
        record(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for number, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{number}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10.3, 5.9))
            _draw(figure, ordinary, result)
        record("decision", figure)


def _draw(
    figure: Figure, ordinary: ProximalGradientResult, restarted: ProximalGradientResult
) -> None:
    """Compare the accepted coordinates around the first restart."""
    axes = figure.subplots()
    ink = "#21364d"
    purple = TOL_BRIGHT["purple"]
    blue = TOL_BRIGHT["blue"]
    axes.set_title("After the restart, step 14 moves back toward the minimum", fontsize=18, pad=40)
    axes.text(
        0.5,
        1.035,
        r"Both accelerated proximal gradient runs minimize "
        r"$F(x) = (x-2)^2 / 2 + |x|$ from $x=0$ with step size $1/12$.",
        transform=axes.transAxes,
        ha="center",
        color="#354861",
        fontsize=13,
    )
    axes.set(
        xlabel="Step",
        ylabel=r"Accepted coordinate $x$",
        xlim=(10.6, 25.4),
        xticks=np.arange(11, 26),
        ylim=(0.944, 1.087),
        yticks=np.arange(0.96, 1.09, 0.02),
    )
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.grid(axis="y", color="#e0e5eb", linewidth=0.8, alpha=1.0)
    axes.axhline(1.0, color="#708194", linewidth=1.5)
    axes.text(14.5, 0.997, r"Exact minimum at $x = 1$", color=ink, va="top")

    steps = np.arange(13, 26)
    axes.plot(
        steps,
        ordinary.point_history[steps, 0],
        "s--",
        markevery=(1, 1),
        color=purple,
        linewidth=2.2,
        markerfacecolor="white",
        markersize=6,
        markeredgewidth=1.7,
    )
    axes.plot(
        steps,
        restarted.point_history[steps, 0],
        "o-",
        markevery=(1, 1),
        color=blue,
        linewidth=2.5,
        markersize=7,
        markeredgecolor="white",
    )
    axes.text(16, 1.074, "Momentum continues", color=purple, fontsize=14, ha="center")
    axes.text(17, 1.029, "Restart drops momentum", color=blue, fontsize=14, ha="center")
    axes.plot(
        [11, 12, 13],
        ordinary.point_history[11:14, 0],
        "o-",
        color=ink,
        linewidth=2.5,
        markersize=8,
        markeredgecolor="white",
    )
    axes.annotate(
        "Step 13 raises $F$\nBoth runs keep it",
        xy=(13, ordinary.point_history[13, 0]),
        xytext=(12.2, 1.063),
        ha="center",
        color=ink,
        linespacing=1.35,
        arrowprops={"arrowstyle": "->", "color": ink, "lw": 1.5, "shrinkB": 6},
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
