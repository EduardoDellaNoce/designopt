# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See why UOBYQA needs a sixth sample to determine mixed curvature.

Run ``python examples/simple_examples/uobyqa.py`` from ``designoptpy``.
Unconstrained optimization by quadratic approximation (UOBYQA) fits a
quadratic to objective values. In two variables, the model has six terms.
The value at the origin fixes the constant. The values one unit either
side of the origin on each axis fix the linear and squared terms.
Here the two sides agree, so the linear terms vanish.

The mixed curvature is the coefficient c of xy. It measures how the
slope in x changes with y. On either axis, xy vanishes. At (1, 1),
the product is one, so the error of the model with c = 0 gives the
missing coefficient. The figure compares this model with the first
complete fit recorded by :func:`designoptpy.point.uobyqa`.

The script saves console output and a figure in ``RESULTS/uobyqa/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Inspect the samples and the Hessian in Python from ``designoptpy``::

    from examples.simple_examples.uobyqa import run
    result = run(results_folder=None, keep_figures=True)
    first = result.history[0]
    print(first.interpolation_points, first.interpolation_values)
    print(first.model_hessian[0, 1])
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
from designoptpy.point import (
    ConstrainedOptimizationResult,
    OptimizationProblem,
    OptimizationStatus,
    UobyqaIteration,
    UobyqaOptions,
    uobyqa,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return a quadratic with a negative mixed term and a minimum at the origin."""
    x, y = points.T
    cost: FloatArray = x**2 + y**2 - x * y
    return cost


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


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ConstrainedOptimizationResult:
    """Inspect the first complete quadratic that UOBYQA fits.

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
        One iteration with the initial model and its six samples.

    Raises
    ------
    ArithmeticError
        The samples or the fitted quadratic differ from the illustration.
    """
    problem = OptimizationProblem.from_bounds(_objective, [0, 0], [-np.inf] * 2, [np.inf] * 2)
    result = uobyqa(problem, options=UobyqaOptions(max_iterations=1, retain_model=True))
    if result.status != OptimizationStatus.MAX_ITERATIONS or result.n_iterations != 1:
        raise ArithmeticError("The example needs one completed UOBYQA iteration.")
    first = result.history[0]
    assert isinstance(first, UobyqaIteration)
    points, values = first.interpolation_points, first.interpolation_values
    hessian = first.model_hessian
    if not (
        points is not None
        and values is not None
        and hessian is not None
        and first.model_gradient is not None
        and np.allclose(points, [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1]])
        and np.allclose(values, [0, 1, 1, 1, 1, 1])
        and np.allclose(first.model_center, [0, 0])
        and np.allclose(first.model_gradient, [0, 0])
        and np.allclose(hessian, [[2, -1], [-1, 2]])
    ):
        raise ArithmeticError("The sixth sample must give the mixed coefficient at (1, 1).")

    figure: Figure | None = None
    completed = False
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive("uobyqa", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}", flush=True)
            print("The five axis samples fit x^2 + y^2 + cxy for every c.")
            print(f"At (1, 1), UOBYQA observes {values[5]:g}.")
            print(f"Mixed curvature = {values[5]:g} - 2 = {hessian[0, 1]:g}.")
            if archive is not None or show_figures or keep_figures:
                with plt.ioff(), plt.rc_context(figure_style(font_size=14)):
                    figure = plt.figure(figsize=(11.0, 6.1), layout="none")
                    _draw(figure, points, values, hessian)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "uobyqa.png")
        if show_figures:
            plt.show(block=not keep_figures)
        completed = True
    finally:
        if figure is not None and (not completed or not keep_figures):
            plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the mixed term of a quadratic model.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(results_folder=None if arguments.no_save else "RESULTS", show_figures=not arguments.no_show)
