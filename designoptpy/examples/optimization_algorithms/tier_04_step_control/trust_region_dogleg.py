# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Follow the first dogleg step from the origin to the trust boundary.

The quadratic objective is its own trust-region model. Its Newton point minimizes
the model but lies outside the first trust region. How far can the solver go?

The dogleg path first follows the negative gradient. The Cauchy point minimizes
the model along that ray inside the trust region. Here it lies strictly inside.
The path turns toward the Newton point and stops at the circle of radius 1.5.
The solver evaluates the endpoint. The bend is part of the model calculation.
See :mod:`designoptpy.point.methods.trust_region` for the acceptance and radius rules.

Try the next step after importing this file. Does its Newton point fit?

    import numpy as np
    from examples.optimization_algorithms.tier_04_step_control.trust_region_dogleg import run
    first, second = run().history
    print(first.reduction_ratio, second.trust_radius)
    print(np.linalg.norm(np.linalg.solve(second.hessian, -second.gradient)))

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
from designoptpy.core.plotting.style import GOOD_COLOR, TOL_BRIGHT
from designoptpy.point import (
    OptimizationProblem,
    TrustRegionIteration,
    TrustRegionOptions,
    TrustRegionResult,
    trust_region,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return one quadratic value per row."""
    return (points[:, 0] - 2) ** 2 / 2 + 2 * (points[:, 1] - 0.5) ** 2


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
        Complete dogleg history with trial designs and radii.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("trust_region_dogleg", results_folder=Path(results_folder))
    ) as archive:
        problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-5, -5], [5, 5])
        result = trust_region(
            problem,
            options=TrustRegionOptions(subproblem="dogleg", initial_radius=1.5),
            gradient_function=lambda scalar, x: x * [1, 4] - 2,
            hessian_function=lambda scalar, x: np.diag([1.0, 4.0]),
        )
        trial, cauchy, newton = check_solution(result)
        folder = archive.path if archive else None
        if folder is not None:
            print(f"Run folder: {folder}", flush=True)
        if folder is not None or show_figures or keep_figures:
            plot_run(
                result,
                folder,
                show_figures,
                keep_figures,
                trial,
                cauchy,
                newton,
                animate=animate,
                save_gifs=save_gifs,
            )
        return result


def check_solution(
    result: TrustRegionResult,
) -> tuple[TrustRegionIteration, FloatArray, FloatArray]:
    """Check the full run and return the data for the decision figure."""
    trial = result.history[0]
    assert isinstance(trial, TrustRegionIteration)
    gradient, hessian = trial.gradient, trial.hessian
    # Minimize m(-t g) over t to find the bend. The Newton point solves H p = -g.
    cauchy = -(gradient @ gradient) / (gradient @ hessian @ gradient) * gradient
    newton = np.linalg.solve(hessian, -gradient)
    # Solve ||cauchy + t (newton - cauchy)||² = radius² for the positive root.
    segment = newton - cauchy
    a = segment @ segment
    b = cauchy @ segment
    c = cauchy @ cauchy - trial.trust_radius**2
    fraction = (np.sqrt(b**2 - a * c) - b) / a
    print("Cauchy point", cauchy, "Newton point", newton)
    print(f"Radius {trial.trust_radius:g} allows {fraction:.1%} of the second segment.")
    print("Predicted endpoint", cauchy + fraction * segment, "Recorded", trial.search_direction)
    print(f"Accepted {trial.step_accepted}. Actual decrease {trial.actual_reduction:.4f}.")
    target = np.array([2.0, 0.5])
    cost = _objective(result.point[None, :])[0]
    print(result.status.value, result.point, f"Cost {cost:.5g} (minimum 0)")
    print(f"Distance to {target} = {np.linalg.norm(result.point - target):.3g}")
    print(f"{result.n_iterations} iterations, {result.counts.objective} objective evaluations")
    return trial, cauchy, newton


def plot_run(
    result: TrustRegionResult,
    folder: Path | None,
    show: bool,
    keep: bool,
    trial: TrustRegionIteration,
    cauchy: FloatArray,
    newton: FloatArray,
    *,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Draw the recorded run and close only the figures created here."""
    import matplotlib.pyplot as plt

    from designoptpy.point import plotting as plots

    method = "Dogleg trust region"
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
            figure = plt.figure(figsize=(9.5, 7.3))
            _draw(figure, trial, cauchy, newton)
        record("trust_region_dogleg", figure)


def _draw(
    figure: Figure, trial: TrustRegionIteration, cauchy: FloatArray, newton: FloatArray
) -> None:
    """Draw the first trial in step coordinates with equal scales on both axes."""
    axes = figure.subplots()
    axes.set_title(
        "The trust radius cuts the dogleg path before the Newton point", fontsize=18, pad=40
    )
    axes.text(
        0.5,
        1.035,
        r"Gray contours show the model $m(p) = (p_1 - 2)^2 / 2 + 2 (p_2 - 0.5)^2$",
        fontsize=13,
        color="#354861",
        transform=axes.transAxes,
        ha="center",
    )
    axes.set_aspect("equal")
    axes.set_xlabel(r"Step component $p_1$")
    axes.set_ylabel(r"Step component $p_2$")
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(False)
    axes.axhline(0, color="#a6b1c0", linewidth=1)
    axes.axvline(0, color="#a6b1c0", linewidth=1)
    radius = trial.trust_radius
    blue = TOL_BRIGHT["blue"]
    purple = TOL_BRIGHT["purple"]
    ink = "#12283d"
    axes.add_patch(Circle((0, 0), radius, facecolor="#edf5fb", edgecolor="none", zorder=0))
    x, y = np.meshgrid(np.linspace(-0.4, 2.6, 301), np.linspace(-0.4, 1.7, 211))
    values = _objective(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    contours = axes.contour(
        x, y, values, levels=[0.1, 0.5, 1, 1.5, 2, 2.5, 3], colors="#b5bfcc", linewidths=1
    )
    axes.clabel(
        contours,
        manual=[(2.4, 1.44), (2.4, 1.15), (2.4, 0.89), (0.15, 1.15), (2.32, 0.66)],
        fmt="%g",
        colors="#526174",
        fontsize=11,
    )
    axes.add_patch(Circle((0, 0), radius, fill=False, edgecolor=blue, linewidth=2.2, zorder=2))
    axes.set(xlim=(-0.4, 2.6), ylim=(-0.4, 1.7))
    halo = [withStroke(linewidth=4, foreground="white")]
    axes.text(0.05, 1.58, rf"Trust boundary $\|p\| = {radius:g}$", color=blue, path_effects=halo)

    origin = np.zeros(2)
    step = trial.search_direction
    axes.plot(*np.column_stack((step, newton)), "--", color="#526174", linewidth=2)
    axes.text(
        1.75,
        0.655,
        "Unused segment",
        rotation=-14,
        ha="center",
        va="center",
        color="#526174",
        path_effects=halo,
    )
    for start, end in ((origin, cauchy), (cauchy, step)):
        axes.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(start[0], start[1]),
            arrowprops={"arrowstyle": "-|>", "color": purple, "lw": 3, "shrinkB": 4},
        )
    axes.text(
        0.39,
        0.39,
        "Negative gradient",
        color=purple,
        rotation=45,
        ha="center",
        path_effects=halo,
    )
    axes.text(
        1.03,
        0.63,
        "Toward Newton point",
        color=purple,
        rotation=-14,
        ha="center",
        va="center",
        path_effects=halo,
    )
    for point, label, marker, color, offset in (
        (origin, "Start", "o", ink, (26, -12)),
        (cauchy, "Cauchy point", "o", purple, (0, 13)),
        (step, "Dogleg step", "D", GOOD_COLOR, (45, 25)),
        (newton, "Newton point", "X", ink, (0, -11)),
    ):
        axes.plot(
            *point, marker=marker, markersize=10, color=color, markeredgecolor="white", zorder=4
        )
        axes.annotate(
            f"{label}\n$m = {_objective(point[None, :])[0]:.2f}$",
            xy=(point[0], point[1]),
            xytext=offset,
            linespacing=1.45,
            textcoords="offset points",
            ha="center",
            va="bottom" if offset[1] > 0 else "top",
            color=color,
            path_effects=halo,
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
