# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why polishing can increase the cost and still improve the answer.

The alternating direction method of multipliers (ADMM) minimizes
``f(x) = (x - 2)^2`` subject to ``x <= 1``. The nearest feasible point to 2
is 1, so the minimum cost is 1.

ADMM uses a design x and a copy z that respects the bound. Here z stays at 1
after the first projection. The primal residual ``|x - z|`` measures disagreement.
The dual residual ``|2(x - 2) + y|`` measures how well the bound multiplier y
balances the objective derivative. This example uses a loose residual limit
to make the remaining violation visible.

Polishing treats the projected bound as an equality. At x = 1 the multiplier
is 2. Adding the term ``2(x - 1)`` to the cost gives ``(x - 1)^2 + 1``.
This expression never exceeds the cost for feasible x and has minimum 1.
The lower bound equals the feasible cost, so the duality gap is zero.
See :mod:`designoptpy.point.methods.admm` for the method.

In decision.png find the first step where both residuals pass.
Compare run().history[-1].point with the polished design in run().point.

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
from designoptpy.core.plotting.style import BAD_COLOR, GOOD_COLOR, TOL_BRIGHT, darker_color
from designoptpy.point import (
    AdmmIteration,
    AdmmOptions,
    Bounds,
    QuadraticProgram,
    QuadraticProgrammingResult,
    solve_quadratic_program,
)


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> QuadraticProgrammingResult:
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
    QuadraticProgrammingResult
        Full run with the splitting steps and polished design.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("admm", results_folder=Path(results_folder))
    ) as archive:
        program = QuadraticProgram(
            quadratic=np.eye(1),
            linear=np.array([-4.0]),
            constant=4.0,
            bounds=Bounds(np.array([-np.inf]), np.array([1.0])),
        )
        options = AdmmOptions(
            rho=1.0, sigma=0.25, relaxation=1.25, absolute_tolerance=0.1, relative_tolerance=0.0
        )
        result = solve_quadratic_program(program, [0], method="admm", options=options)
        explain_steps(result, options)
        check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result, folder, show_figures, keep_figures, animate=animate, save_gifs=save_gifs
            )
        return result


def explain_steps(result: QuadraticProgrammingResult, options: AdmmOptions) -> None:
    """Trace the decisions and check the recorded result."""
    steps = [s for s in result.history if isinstance(s, AdmmIteration)]
    # At zero the two quadratic regularizers add rho and sigma to curvature 2.
    trial = 4 / (2 + options.rho + options.sigma)
    relaxed = options.relaxation * trial
    projected = min(1.0, relaxed)
    print("Relaxed step", relaxed, "Projected copy", projected)
    print("Predicted disagreement", abs(relaxed - projected), "Recorded", steps[0].primal_residual)
    print("Last split", steps[-1].point, "Cost", steps[-1].objective_value)
    x = result.point[0]
    print("Polished bound residual", x - 1, "Cost above 1", (x - 2) ** 2 - 1)
    print("Stationarity residual", 2 * (x - 2) + result.inequality_multipliers[0])


def check_solution(result: QuadraticProgrammingResult) -> None:
    """Compare the full run with the reference solution."""
    print(result.status.value, result.point, "Cost", result.objective_value)
    print("Iterations", result.n_iterations)


def plot_run(
    result: QuadraticProgrammingResult,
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

    method = "Alternating direction method of multipliers"
    with plots.plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:

        def record_history(name: str, view: plots.PlotResult | plots.AnimationController) -> None:
            view.figure.text(
                0.5,
                0.003,
                f"History before polishing (polished cost {result.objective_value:g})",
                ha="center",
                va="bottom",
                fontsize=9,
            )
            record(name, view)

        record_history("summary", plots.plot_results(result))
        record_history("dashboard", plots.plot_point_optimization_results(result))
        record_history("matrix", plots.plot_design_matrix(result, animate=animate))
        record_history(
            "progress",
            plots.plot_objective_value_progress_nd(result, algorithm=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record_history(f"variable_{index}", view)
        # Polishing follows the last recorded split. It is not another splitting iteration.

        with plt.rc_context(figure_style(font_size=14)):
            figure = plt.figure(figsize=(11.5, 7.5), layout="none")
            steps = [step for step in result.history if isinstance(step, AdmmIteration)]
            _draw(figure, steps, result)
        record("decision", figure)


def _draw(figure: Figure, steps: list[AdmmIteration], result: QuadraticProgrammingResult) -> None:
    """Compare the two residual tests with the cost and feasibility of the last design."""
    last = steps[-1]
    limit = last.primal_limit
    x = result.point[0]
    proof = result.optimality_certificate
    assert proof is not None and proof.dual_lower_bound is not None
    ink, gray = "#12283d", "#42566e"
    red, green = darker_color(BAD_COLOR), darker_color(GOOD_COLOR)
    figure.suptitle("ADMM polishing removes a bound violation", y=0.97, fontsize=23, color=ink)
    figure.text(
        0.5,
        0.84,
        "The alternating direction method of multipliers uses a bounded copy of $x$.\n"
        r"Minimize $f(x)=(x-2)^2$ for $x \leq 1$ with a loose residual limit of $0.10$.",
        color=gray,
        ha="center",
        fontsize=15,
        linespacing=1.35,
    )
    residuals = figure.add_axes((0.08, 0.245, 0.38, 0.51))
    cost = figure.add_axes((0.59, 0.245, 0.38, 0.51))
    for axes in (residuals, cost):
        axes.grid(False)
        axes.tick_params(length=0, colors=gray, pad=6)
        axes.spines[:].set_visible(False)
        axes.set_axisbelow(True)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)

    residuals.set_title(
        f"Both residuals pass at step {last.iteration}", color=ink, fontsize=17, pad=14
    )
    indices = np.array([s.iteration for s in steps])
    residuals.set(xticks=indices, ylim=(0, 0.61), xlabel="ADMM step", ylabel="Residual")
    residuals.hlines(
        [0.2, 0.3, 0.4, 0.5], 0.6, [5.4, 5.4, 5.4, 3.42], color="#ccd5de", lw=0.8, zorder=0
    )
    residuals.bar(
        indices - 0.17,
        [s.primal_residual for s in steps],
        width=0.30,
        color=TOL_BRIGHT["blue"],
        label="Primal",
    )
    residuals.bar(
        indices + 0.17,
        [s.dual_residual for s in steps],
        width=0.30,
        facecolor="#f5eafa",
        edgecolor=TOL_BRIGHT["purple"],
        hatch="///",
        lw=1.5,
        label="Dual",
    )
    residuals.axhline(limit, color=ink, ls="--", lw=1.8, label=f"Limit {limit:.2f}")
    residuals.legend(loc="upper right", labelcolor=ink, frameon=False, handlelength=1.6)

    cost.set_title("Polishing uses the active bound $x=1$", color=ink, fontsize=17, pad=14)
    cost.set(
        xlim=(0.90, 1.15),
        ylim=(0.70, 1.20),
        xticks=[0.95, 1, 1.05, 1.10, 1.15],
        xlabel="Design $x$",
        ylabel="Cost $f(x)$",
    )
    cost.axvspan(0.90, 1, color="#e1f1eb", lw=0, zorder=-1)
    cost.axvline(1, color=ink, lw=1.7)
    cost.text(0.95, 0.735, r"Feasible $x \leq 1$", ha="center", color=green)
    cost.hlines(proof.dual_lower_bound, 0.90, x, color=green, ls=":", lw=1.8)
    cost.text(0.945, 1.015, r"$f(x) \geq 1$", ha="center", color=green)
    cost.text(1.007, 0.735, "Bounded copy = 1", color=ink)
    grid = np.linspace(0.90, 1.15, 121)
    cost.plot(grid, (grid - 2) ** 2, color=gray, lw=2.2)
    cost.annotate(
        "",
        xy=(x, result.objective_value),
        xytext=(last.point[0], last.objective_value),
        arrowprops={
            "arrowstyle": "-|>",
            "color": ink,
            "lw": 2,
            "connectionstyle": "arc3,rad=-0.32",
            "shrinkA": 9,
            "shrinkB": 13,
            "mutation_scale": 15,
        },
    )
    cost.plot(last.point[0], last.objective_value, "X", color=red, ms=17, mec="white", mew=1.6)
    cost.plot(x, result.objective_value, "D", color=green, ms=13, mec="white", mew=1.6)
    cost.annotate(
        f"Polished\n$x={x:g}$\nCost {result.objective_value:g}",
        xy=(x, result.objective_value),
        xytext=(0.95, 0.885),
        arrowprops={"arrowstyle": "-", "color": green, "shrinkB": 10},
        color=green,
        ha="center",
        va="center",
        linespacing=1.35,
    )
    cost.annotate(
        rf"Step {last.iteration} violates $x \leq 1$"
        "\n"
        f"$x={last.point[0]:.3f}$\nCost {last.objective_value:.4f}",
        xy=(last.point[0], last.objective_value),
        xytext=(last.point[0], 1.095),
        arrowprops={"arrowstyle": "-", "color": red, "shrinkB": 10},
        color=red,
        ha="center",
        va="center",
        linespacing=1.35,
    )
    figure.text(
        0.27,
        0.029,
        f"Primal residual {last.primal_residual:.3f} is the distance from $x$ to its copy.\n"
        f"Dual residual {last.dual_residual:.3f} shows how closely\n"
        "the bound multiplier balances the cost slope.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.4,
    )
    figure.text(
        0.78,
        0.029,
        r"For $x \leq 1$, $2-x \geq 1$, so $f(x) \geq 1$."
        "\n"
        "Any cost below 1 requires $x>1$.\n"
        "The copy is at the bound, so polishing sets $x=1$.",
        ha="center",
        color=ink,
        fontsize=14,
        linespacing=1.4,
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
