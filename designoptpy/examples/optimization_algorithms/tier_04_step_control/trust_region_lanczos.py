# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare a Lanczos step with both minima of the same trust-region model.

Both methods start at the origin and use a unit trust radius for one trial.
The quadratic objective is its own model. Its gradient there is g = (1, 0)
and its Hessian is B = diag(1, -2).

The generalized Lanczos trust-region (GLTR) method builds a subspace from
g, B g, B² g, and so on. Here B g = g. No second direction appears.
This is Lanczos breakdown. Along the horizontal axis the minimum is at
(-1, 0). The gradient vanishes there. Moving vertically would leave the ball.
Can we shorten the horizontal step and use the negative vertical curvature?

The dense Moré-Sorensen method sees both directions. The shift λ = 2 makes
B + λI positive semidefinite and singular. The shifted equation fixes
p₁ = -1/3 and leaves p₂ free. In this hard case, either choice p₂ = ±√8/3
completes a unit step. On the circle the model equals 3(p₁ + 1/3)²/2 - 7/6.
Both steps therefore reach the same minimum.
The solver evaluates one of them. The figure also marks the other by symmetry.
See :mod:`designoptpy.point.methods.trust_region` for the outer stationarity test.

Now solve the elliptical bowl from (-3, 1). Its Hessian is diag(2, 8).
Here g and B g point in different directions. The first Lanczos subspace
can expand to cover the plane. The standard plots follow this full run.

Try starting the bowl at (-3, 2). How many Lanczos vectors are needed?

    from examples.optimization_algorithms.tier_04_step_control import trust_region_lanczos
    first, dense = trust_region_lanczos.compare_subspaces()
    print(first.subspace_converged, first.ball_optimal, dense.ball_optimal)
    result = trust_region_lanczos.run(results_folder=None, show_figures=False)
    print(result.history[0].gltr_iterations)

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
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    OptimizationProblem,
    TrustRegionIteration,
    TrustRegionOptions,
    TrustRegionResult,
    trust_region,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one quadratic value per row."""
    return points[:, 0] + points[:, 0] ** 2 / 2 - points[:, 1] ** 2


def bowl_cost(points: FloatArray) -> FloatArray:
    """Return one squared distance per row, with four times the weight on y."""
    x, y = points[:, 0], points[:, 1]
    return np.asarray((x - 1) ** 2 + 4 * (y - 2) ** 2, dtype=float)


def compare_subspaces() -> tuple[TrustRegionIteration, TrustRegionIteration]:
    """Return one Lanczos trial and one dense trial on the indefinite model.

    Raises
    ------
    ArithmeticError
        A trial misses the minimum in its respective domain.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-2, -2], [2, 2])
    diagonal = np.array([1.0, -2.0])
    linear = np.array([1.0, 0.0])
    gltr = trust_region(
        problem,
        options=TrustRegionOptions(subproblem="gltr", initial_radius=1, max_iterations=1),
        gradient_function=lambda scalar, x: linear + diagonal * x,
        hessian_vector_function=lambda x, v: diagonal * v,
    )
    dense = trust_region(
        problem,
        options=TrustRegionOptions(subproblem="more-sorensen", initial_radius=1, max_iterations=1),
        gradient_function=lambda scalar, x: linear + diagonal * x,
        hessian_function=lambda scalar, x: np.diag(diagonal),
    )
    first, second = gltr.history[0], dense.history[0]
    assert isinstance(first, TrustRegionIteration) and isinstance(second, TrustRegionIteration)
    if not (
        first.gltr_stop_reason == "breakdown"
        and first.subspace_converged
        and first.ball_optimal is None
        and np.allclose(first.search_direction, [-1, 0])
    ):
        raise ArithmeticError("Lanczos must stop at the minimum on the horizontal axis.")
    if not (
        second.hard_case
        and second.ball_optimal
        and second.lambda_ == 2
        and np.isclose(second.search_direction[0], -1 / 3)
        and np.isclose(abs(second.search_direction[1]), np.sqrt(8) / 3)
    ):
        raise ArithmeticError("Moré-Sorensen must recover one of the two ball minima.")
    return first, second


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
        The full Lanczos run on the bowl.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_lanczos", results_folder=Path(results_folder))
    ) as archive:
        bowl = OptimizationProblem.from_bounds(bowl_cost, [-3, 1], [-5, -5], [5, 5])
        result = trust_region(
            bowl,
            options=TrustRegionOptions(subproblem="gltr"),
            gradient_function=lambda scalar, x: (x - [1, 2]) * [2, 8],
            hessian_vector_function=lambda x, v: v * [2, 8],
        )
        first, second, mirror = check_solution(result)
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
                mirror,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def check_solution(
    result: TrustRegionResult,
) -> tuple[TrustRegionIteration, TrustRegionIteration, FloatArray]:
    """Check the full run and return the data for the decision figure."""
    first, second = compare_subspaces()
    mirror = second.search_direction * [1, -1]
    print(f"Lanczos stops after {first.gltr_iterations} vector. Reason {first.gltr_stop_reason}.")
    print("Subspace minimum", first.search_direction, f"costs {first.trial_objective_value:g}.")
    print("Subspace converged", first.subspace_converged, "Ball optimality", first.ball_optimal)
    print("Dense step", second.search_direction, "Shift", second.lambda_)
    print("Second ball minimum", mirror, f"Both cost {second.trial_objective_value:.6g}.")
    print("Ball minimum from completing the square", -7 / 6)
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    print(f"On the bowl the first trial uses {trial.gltr_iterations} Lanczos vectors.")
    target = np.array([1.0, 2.0])
    cost = bowl_cost(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")
    return first, second, mirror


def plot_run(
    result: TrustRegionResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    first: TrustRegionIteration,
    second: TrustRegionIteration,
    mirror: FloatArray,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.point import plotting as plots

    method = "Lanczos trust region"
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
            plots.plot_objective_value_progress_nd(
                result,
                algorithm=method,
                use_design_space_as_axis_limits=False,
                contour_use_design_space_limits=False,
                animate=animate,
            ),
        )
        record("gradient_norm", plots.plot_gradients(result, optimization_method=method))
        record(
            "directions",
            plots.plot_point_gradient_progress(result, optimization_method=method, animate=animate),
        )
        for index, view in enumerate(plots.plot_point_design_variable_summaries(result), 1):
            record(f"variable_{index}", view)
        with plt.rc_context(figure_style(font_size=12)):
            figure = plt.figure(figsize=(10, 7.5))
            _draw(figure, first, second, mirror)
        record("trust_region_lanczos", figure)


def _draw(
    figure: Figure, gltr: TrustRegionIteration, dense: TrustRegionIteration, mirror: FloatArray
) -> None:
    """Show both recorded steps and the reflected minimum on the same unit ball."""
    axes = figure.subplots()
    ink, blue, purple = "#12283d", TOL_BRIGHT["blue"], TOL_BRIGHT["purple"]
    axes.set_title(r"Here Lanczos misses negative curvature along $p_2$", fontsize=19, pad=39)
    axes.text(
        0.5,
        1.035,
        r"Gray contours show the model $m(p)=p_1 + p_1^2/2 - p_2^2$",
        transform=axes.transAxes,
        ha="center",
        fontsize=14,
        color=ink,
    )
    axes.set_aspect("equal")
    axes.set(xlim=(-1.85, 1.7), ylim=(-1.14, 1.14))
    axes.set_xlabel(r"Step component $p_1$")
    axes.set_ylabel(r"Step component $p_2$")
    axes.set_xticks([-1, -0.5, 0, 0.5, 1])
    axes.set_yticks([-1, -0.5, 0, 0.5, 1])
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    radius = gltr.trust_radius
    ticks = axes.get_yticks()
    axes.hlines(
        ticks,
        axes.get_xlim()[0],
        np.where(np.abs(ticks) == radius, -1.5, -np.sqrt(radius**2 - ticks**2)),
        color="#b3bfce",
        linewidth=0.9,
        zorder=0,
    )
    background = {"facecolor": "white", "edgecolor": "none", "pad": 2}
    axes.add_patch(Circle((0, 0), radius, facecolor="#edf5fb", edgecolor="none", zorder=0))
    grid = np.linspace(-radius, radius, 401)
    x, y = np.meshgrid(grid, grid)
    values = _objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    values[x**2 + y**2 > radius**2] = np.nan
    contours = axes.contour(
        x, y, values, levels=[-1, -0.5, 0, 0.5, 1], colors="#a8b7c8", linewidths=1.2
    )
    axes.clabel(
        contours,
        manual=[(-0.45, 0.81), (-0.45, 0.39), (0.28, 0.56), (0.52, 0.4), (0.8, 0.35)],
        fmt="$%g$",
        fontsize=11,
        colors="#526174",
    )
    axes.add_patch(Circle((0, 0), radius, fill=False, edgecolor=ink, linewidth=1.8))
    axes.annotate(
        rf"Trust boundary" "\n" rf"$\|p\|={radius:g}$",
        xy=(0.8, 0.6),
        xytext=(1.03, 0.76),
        linespacing=1.45,
        va="center",
        color=ink,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 4},
    )

    origin = gltr.starting_point
    step = gltr.search_direction
    axes.plot([-radius, radius], [0, 0], "--", color=purple, linewidth=2)
    axes.annotate(
        "",
        xy=(step[0], step[1]),
        xytext=(origin[0], origin[1]),
        arrowprops={"arrowstyle": "-|>", "color": purple, "lw": 3, "shrinkB": 6},
    )
    axes.annotate(
        "",
        xy=tuple(dense.search_direction),
        xytext=tuple(origin),
        arrowprops={"arrowstyle": "-|>", "color": blue, "lw": 2, "shrinkB": 8},
    )
    axes.plot(*origin, "o", markersize=9, color=ink, markeredgecolor="white", zorder=4)
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.text(
        0, -0.08, r"Start, $\nabla m=(1,0)$", ha="center", va="top", color=ink, path_effects=halo
    )
    axes.text(0.18, 0.075, r"Lanczos subspace $p_2=0$", color=purple, path_effects=halo)
    axes.plot(*step, "s", markersize=11, color=purple, markeredgecolor="white", zorder=4)
    axes.text(
        -1.1,
        0,
        f"Lanczos step\n$m={gltr.trial_objective_value:.3f}$",
        ha="right",
        va="center",
        linespacing=1.45,
        fontsize=13,
        bbox=background,
        color=purple,
    )

    for point, label, fill in (
        (dense.search_direction, r"$\mathrm{Mor\acute{e}}$-Sorensen step", blue),
        (mirror, "Other ball minimum", "white"),
    ):
        axes.plot(
            *point,
            "D",
            markersize=10,
            markerfacecolor=fill,
            markeredgecolor=blue,
            markeredgewidth=2,
            zorder=4,
        )
        axes.annotate(
            f"{label}\n$m={dense.trial_objective_value:.3f}$",
            xy=(point[0], point[1]),
            xytext=(-0.77, point[1]),
            ha="right",
            va="center",
            linespacing=1.45,
            fontsize=13,
            bbox=background,
            color=blue,
            arrowprops={"arrowstyle": "-", "color": blue, "shrinkB": 10},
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
