# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See which curvature NEWUOA keeps when a sample leaves the model.

Run ``python examples/simple_examples/newuoa.py`` from ``designoptpy``.
The cost is ``2(x - 1)^2 + (y - 1)^2``. The first five samples include
three costs along y = 0. They determine the second derivative in x.

After one step, every current sample has x = 0 or x = 1. Adding any
multiple of x^2 - x to the model leaves all five costs unchanged.
This changes only one Hessian entry, the second derivative in x.
NEWUOA minimizes the change in the Hessian, so it keeps the earlier
value of 4. A fresh fit minimizes the change from a zero Hessian.
It sets that entry to zero. See :mod:`designoptpy.point.methods.newuoa`.

The figure compares the models at the removed point. Here the original
model was exact. Retaining curvature need not improve every prediction.
The script saves console output and a figure in ``RESULTS/newuoa/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the samples and Hessians in Python from ``designoptpy``::

    from examples.simple_examples.newuoa import run
    result = run(results_folder=None, keep_figures=True)
    for record in result.history[:2]:
        print(record.interpolation_points, record.model_hessian)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.point import (
    ConstrainedOptimizationResult,
    NewuoaIteration,
    NewuoaOptions,
    OptimizationProblem,
    newuoa,
)


def _cost(points: FloatArray) -> FloatArray:
    """Return a quadratic cost whose curvature is 4 along x and 2 along y."""
    x, y = points.T
    cost: FloatArray = 2 * (x - 1) ** 2 + (y - 1) ** 2
    return cost


def _predictions(record: NewuoaIteration, points: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Evaluate the recorded model and the fresh fit to its five samples."""
    samples = record.interpolation_points
    values = record.interpolation_values
    assert samples is not None and values is not None
    assert record.model_gradient is not None and record.model_hessian is not None
    steps = points - record.model_center
    slopes = record.model_gradient + 0.5 * (steps @ record.model_hessian)
    retained = values.min() + np.sum(steps * slopes, axis=1)

    # At these five samples x^2 = x. The minimum-norm Hessian has no x^2
    # coefficient, so the five observations determine the five remaining terms.
    x, y = samples.T
    if not np.allclose(x**2, x):
        raise ArithmeticError("The samples must leave the curvature in x undetermined.")
    basis = np.column_stack((np.ones(len(x)), x, y, x * y, y**2))
    a, b, c, d, e = np.linalg.solve(basis, values)
    x, y = points.T
    fresh = a + b * x + c * y + d * x * y + e * y**2
    return retained, fresh


def _draw(figure: Figure, record: NewuoaIteration, removed: FloatArray, observed: float) -> None:
    """Link the sample positions to the two predictions on the same horizontal line."""
    points, values = record.interpolation_points, record.interpolation_values
    assert points is not None and values is not None
    ink, gray = "#12283d", "#465a70"
    blue, purple = "#205d94", "#922965"
    halo = [withStroke(linewidth=4, foreground="white")]
    figure.suptitle("NEWUOA keeps curvature from the previous fit", fontsize=21, color=ink, y=0.97)
    figure.text(
        0.5,
        0.87,
        "At $y=0$, the original costs give the second derivative of the quadratic "
        "model $q$ in $x$ "
        "($q_{xx}=9-2(3)+1=4$).",
        ha="center",
        color=gray,
        fontsize=14,
    )
    locations = figure.add_axes((0.075, 0.25, 0.345, 0.52))
    curves = figure.add_axes((0.535, 0.25, 0.43, 0.52))
    for axes, title in (
        (locations, "Observed cost at each design"),
        (curves, "Predictions along $y = 0$"),
    ):
        axes.set_title(title, fontsize=16, pad=13, color=ink)
        axes.set(xticks=[-1, 0, 1], xlabel="$x$")
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.tick_params(length=0, colors=gray)
        axes.spines[:].set_visible(False)
        axes.grid(color="#dce3ea", alpha=1, lw=0.9)
    locations.set(xlim=(-1.5, 1.5), ylim=(-1.34, 1.34), yticks=[-1, 0, 1], ylabel="$y$")
    locations.axhspan(-0.1, 0.1, color="#e2edf7", lw=0)
    for (x, y), cost in zip(points, values, strict=True):
        new = np.allclose((x, y), (1, 1))
        locations.plot(x, y, "s" if new else "o", ms=10, color=ink, mec="white", mew=1.2)
        locations.annotate(
            f"New cost {cost:.0f}" if new else f"{cost:.0f}",
            xy=(x, y),
            xytext=(0, 14 if y == 0 else 10),
            textcoords="offset points",
            ha="center",
            color=ink,
            fontsize=14,
            path_effects=halo,
        )
    locations.plot(*removed, "D", mfc="white", mec=blue, mew=2, ms=10, zorder=5)
    locations.annotate(
        f"Removed cost {observed:.0f}",
        xy=(removed[0], removed[1]),
        xytext=(0, 14),
        textcoords="offset points",
        ha="center",
        color=blue,
        path_effects=halo,
    )

    x_line = np.linspace(removed[0], 1.375, 301)
    recorded, fresh = _predictions(record, np.column_stack((x_line, np.zeros_like(x_line))))
    curves.set(xlim=(-1.23, 1.5), ylim=(-0.15, 9.85), yticks=[1, 3, 5, 7, 9], ylabel="Cost")
    curves.xaxis.set_label_coords(0.5, -0.085)
    curves.text(
        -1,
        -0.085,
        "Removed design",
        transform=curves.get_xaxis_transform(),
        ha="center",
        va="top",
        color=gray,
    )
    curves.plot(x_line, recorded, color=blue, lw=2.8)
    curves.plot(x_line, fresh, "--", color=purple, lw=2.5)
    curves.plot(removed[0], recorded[0], "D", mfc="white", mec=blue, mew=2, ms=10, zorder=5)
    curves.plot(removed[0], fresh[0], "^", mfc="white", mec=purple, ms=9, mew=2)
    on_line = np.isclose(points[:, 1], 0)
    curves.plot(points[on_line, 0], values[on_line], "o", color=ink, mec="white", mew=1.2, ms=10)
    for label, color, index, line, position in (
        ("NEWUOA keeps $q_{xx}=4$\n$2(x-1)^2+1$", blue, 19, recorded, (-0.4, 8.0)),
        ("Fresh fit sets $q_{xx}=0$\n$3-2x$", purple, 160, fresh, (0.09, 6.0)),
    ):
        curves.annotate(
            label,
            xy=(x_line[index], line[index]),
            xytext=position,
            color=color,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "shrinkB": 4,
                "relpos": (0.18, 0.0) if color == purple else (0, 0.5),
            },
            va="center",
            linespacing=1.25,
            fontsize=15,
            path_effects=halo,
        )
    figure.text(
        0.5,
        0.055,
        "Step 1 replaces $(-1,0)$ with $(1,1)$. "
        "Now $x^2=x$ at all five samples, so they cannot determine $q_{xx}$.\n"
        "Both fits minimize curvature change. "
        "The fresh fit starts from zero curvature. NEWUOA starts from its previous fit.",
        linespacing=1.45,
        ha="center",
        color=ink,
        fontsize=14,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Compare the second NEWUOA model with a fresh fit to the same samples.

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
    ConstrainedOptimizationResult
        The minimum and the recorded models of the two-variable solve.

    Raises
    ------
    ArithmeticError
        The solve or the model predictions differ from the illustration.
    """
    problem = OptimizationProblem.from_bounds(_cost, [0, 0], [-np.inf, -np.inf], [np.inf, np.inf])
    result = newuoa(problem, options=NewuoaOptions(retain_model=True))
    if not result.success or not np.allclose(result.point, [1, 1]) or len(result.history) < 2:
        raise ArithmeticError("The solve must reach the minimum at (1, 1).")
    first, second = result.history[:2]
    assert isinstance(first, NewuoaIteration) and isinstance(second, NewuoaIteration)
    assert first.interpolation_points is not None and first.interpolation_values is not None
    assert first.model_hessian is not None and second.model_hessian is not None
    points, values = second.interpolation_points, second.interpolation_values
    assert points is not None and values is not None
    index = first.replaced_index
    if index is None or not np.allclose(points[index], [1, 1]):
        raise ArithmeticError("The first step must put the new minimum in the interpolation set.")
    removed = first.interpolation_points[index]
    observed = first.interpolation_values[index]
    recorded, fresh = _predictions(second, np.vstack((points, removed)))
    if not (
        np.allclose(removed, [-1, 0])
        and np.allclose([first.model_hessian[0, 0], second.model_hessian[0, 0]], 4)
        and np.allclose(recorded[:-1], values)
        and np.allclose(fresh[:-1], values)
        and np.allclose([observed, recorded[-1], fresh[-1]], [9, 9, 5])
    ):
        raise ArithmeticError(
            "Both models must fit all five costs and differ at the removed point."
        )

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("newuoa", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print(f"Minimum at {result.point}, cost {result.objective_value:.3f}.")
            print(f"Curvature in x after replacement: {second.model_hessian[0, 0]:.2f}.")
            print(f"At the removed design {removed}, the observed cost was {observed:.2f}.")
            print(f"NEWUOA predicts {recorded[-1]:.2f}. The fresh fit predicts {fresh[-1]:.2f}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(11.5, 6.4), layout="none")
                    _draw(figure, second, removed, observed)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "newuoa.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two fits to the same five samples.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
