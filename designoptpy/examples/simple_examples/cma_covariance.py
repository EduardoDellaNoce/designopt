# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""See how covariance changes the directions sampled by an evolution strategy.

Run ``python examples/simple_examples/cma_covariance.py`` from ``designoptpy``.
The covariance matrix adaptation evolution strategy (CMA-ES) ranks samples by the
quadratic ``f(x) = (x1 + x2/2)**2 + 36*(x2 - x1/2)**2``. Both squares vanish at the
origin. The objective rises slowly along the line x2 = x1/2 and steeply across it.
Full covariance can rotate the sampling ellipse along this valley. Diagonal covariance
adapts each coordinate scale independently. It costs less per sample but cannot rotate.

The two panels show generation 12 from the same start and random seed. Each ellipse
describes the Gaussian before mirroring at the bounds. Its radii are one standard
deviation along the principal axes. Some samples naturally lie outside the ellipse.
The history stores the starting mean in design coordinates and the covariance C in
normalized coordinates. Diagonal mode stores only the diagonal of C as a vector.
With box widths on the diagonal of D, the covariance in
design coordinates is ``sigma**2 * D @ C @ D``. Use the starting values of C and sigma
because the updated values describe the next generation.

The script saves the console output and figure in ``RESULTS/cma_covariance/<timestamp>``.
Use ``--no-save`` to skip recording. Use ``--no-show`` to suppress the window.

Compare the first and last distributions in a Python session started in ``designoptpy``::

    from examples.simple_examples.cma_covariance import run
    results = run(results_folder=None, keep_figures=True)
    for mode, result in results.items():
        for record in (result.history[0], result.history[-1]):
            print(mode, record.iteration, record.starting_covariance)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designoptpy.core.arrays import FloatArray
from designoptpy.core.io import RunArchive
from designoptpy.core.plotting import figure_style
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import TOL_BRIGHT
from designoptpy.point import (
    CovarianceMatrixAdaptationIteration,
    CovarianceMatrixAdaptationOptions,
    CovarianceMatrixAdaptationResult,
    OptimizationProblem,
    covariance_matrix_adaptation,
)


def _quadratic(points: FloatArray) -> FloatArray:
    """Measure squared distance along and across the valley."""
    x, y = points[:, 0], points[:, 1]
    values: FloatArray = (x + y / 2) ** 2 + 36 * (y - x / 2) ** 2
    return values


def _design_covariance(
    record: CovarianceMatrixAdaptationIteration, widths: FloatArray
) -> FloatArray:
    """Convert the sampling covariance to design coordinates."""
    covariance = record.starting_covariance
    if covariance.ndim == 1:
        covariance = np.diag(covariance)
    scale = record.starting_step_size * widths
    return covariance * np.outer(scale, scale)


def _draw(
    figure: Figure, results: dict[str, CovarianceMatrixAdaptationResult], widths: FloatArray
) -> None:
    """Compare the two Gaussian distributions at the same scale."""
    panels = figure.subplots(1, 2)
    generation = results["full"].history[-1].iteration
    figure.suptitle(f"CMA-ES sampling in a tilted valley at generation {generation}", fontsize=18)
    x_limits = (-0.48, 0.48)
    y_limits = (-0.32, 0.32)
    x, y = np.meshgrid(np.linspace(*x_limits, 301), np.linspace(*y_limits, 241))
    objective = _quadratic(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    angles = np.linspace(0, 2 * np.pi, 361)
    circle = np.vstack((np.cos(angles), np.sin(angles)))
    contour_color = "#738296"
    for axes, mode in zip(panels, ("full", "diagonal"), strict=True):
        record = results[mode].history[-1]
        assert isinstance(record, CovarianceMatrixAdaptationIteration)
        covariance = _design_covariance(record, widths)
        # A unit circle transformed by a factor L with L L.T = covariance
        # traces the one-standard-deviation ellipse about the sampling mean.
        center = record.starting_mean
        ellipse = center[:, None] + np.linalg.cholesky(covariance) @ circle
        axes.contour(
            x,
            y,
            objective,
            levels=[0.04, 0.15, 0.4, 1, 2, 4, 8],
            colors=contour_color,
            linewidths=[1, 1, 1, 0.9, 0.8, 0.8, 0.8],
        )
        axes.fill(*ellipse, color=TOL_BRIGHT["blue"], alpha=0.1)
        (outline,) = axes.plot(
            *ellipse, color=TOL_BRIGHT["blue"], linewidth=2.6, label=r"Sampling ellipse ($1\sigma$)"
        )
        (offspring,) = axes.plot(
            *record.population.T,
            "o",
            color=TOL_BRIGHT["purple"],
            markeredgecolor="white",
            markersize=7,
            label="Offspring",
        )
        (mean,) = axes.plot(
            *center,
            "X",
            color="#182c47",
            markeredgecolor="white",
            markersize=11,
            label="Sampling mean",
        )
        title = (
            "Full covariance follows the valley"
            if mode == "full"
            else "Diagonal covariance cannot rotate the ellipse"
        )
        axes.set_title(title, pad=12)
        axes.set(
            aspect="equal",
            xlim=x_limits,
            ylim=y_limits,
            xlabel=r"Design variable $x_1$",
            ylabel=r"Design variable $x_2$",
        )
        axes.grid(False)
        axes.spines[:].set_color("#cdd5de")
        axes.tick_params(length=0, pad=5)
    contour = Line2D([], [], color=contour_color, label="Objective contours")
    figure.legend(
        handles=[outline, mean, offspring, contour],
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> dict[str, CovarianceMatrixAdaptationResult]:
    """Compare full and diagonal covariance after the same number of generations.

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
    dict[str, CovarianceMatrixAdaptationResult]
        Results with generation histories under "full" and "diagonal".

    Raises
    ------
    ArithmeticError
        A run stops early or its reported value disagrees with the quadratic.
    """
    problem = OptimizationProblem.from_bounds(
        objective=_quadratic, initial_design=[1.0, 0.5], lower=[-4.0, -3.0], upper=[4.0, 3.0]
    )
    results: dict[str, CovarianceMatrixAdaptationResult] = {}
    figure: Figure | None = None
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("cma_covariance", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        mode: Literal["full", "diagonal"]
        for mode in ("full", "diagonal"):
            options = CovarianceMatrixAdaptationOptions(
                covariance=mode,
                max_iterations=12,
                population_size=12,
                initial_step_size=0.16,
                rng=91,
            )
            result = covariance_matrix_adaptation(problem, options=options)
            if result.n_iterations != options.max_iterations:
                raise ArithmeticError(f"{mode} stopped early. {result.message}")
            if not np.isclose(result.objective_value, _quadratic(result.point[None, :])[0]):
                raise ArithmeticError(f"{mode} returned an inconsistent objective value.")
            results[mode] = result
            record = result.history[-1]
            assert isinstance(record, CovarianceMatrixAdaptationIteration)
            print(f"{mode.capitalize()} covariance at the start of generation {record.iteration}")
            print(f"Sampling mean in design coordinates: {record.starting_mean}")
            print(_design_covariance(record, problem.bounds.width))
            print(f"Best value after sampling: {result.objective_value:.6g} ({result.status})")
        if archive is not None or show_figures or keep_figures:
            with plt.ioff(), plt.rc_context(figure_style(font_size=12)):
                figure = plt.figure(figsize=(11, 5.15))
                try:
                    _draw(figure, results, problem.bounds.width)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "cma_covariance.png")
                except BaseException:
                    plt.close(figure)
                    raise
    try:
        if show_figures:
            plt.show(block=not keep_figures)
    finally:
        if figure is not None and not keep_figures:
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two CMA-ES sampling distributions.")
    parser.add_argument("--no-save", action="store_true", help="write no files")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
