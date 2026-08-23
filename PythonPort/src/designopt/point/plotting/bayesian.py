"""Bayesian surrogate and acquisition-function plots.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from designopt.core.plotting import color_palette_tol
from designopt.point.bayesian import GaussianProcess, expected_improvement
from designopt.point.results import (
    BayesianIteration,
    BayesianOptimizationResult,
)

from .base import (
    PlotOptions,
    PlotResult,
    _finalize_plot,
    _set_grid,
)


def plot_bayesian(
    result: BayesianOptimizationResult, *, plot_options: PlotOptions | None = None
) -> PlotResult:
    """Plot a one-dimensional Bayesian surrogate, uncertainty, and samples.

    Parameters
    ----------
    result : BayesianOptimizationResult
        One-dimensional Bayesian result containing a native ``GaussianProcess``
        and its evaluated points/objectives.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult
        Figure with posterior mean, 95-percent uncertainty band, and evaluated samples.

    """

    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian surrogate plotting currently requires one dimension.")
    model = result.surrogate
    if not isinstance(model, GaussianProcess):
        raise TypeError("result surrogate is not a GaussianProcess.")
    grid = np.linspace(result.problem.bounds.lower[0], result.problem.bounds.upper[0], 400).reshape(
        -1, 1
    )
    prediction = model.predict(grid)
    figure, axis = plt.subplots()
    axis.plot(grid[:, 0], prediction.mean, label="surrogate")
    axis.fill_between(
        grid[:, 0],
        prediction.mean - 1.96 * prediction.standard_deviation,
        prediction.mean + 1.96 * prediction.standard_deviation,
        alpha=0.25,
        label="95% interval",
    )
    axis.scatter(result.evaluated_points[:, 0], result.evaluated_objectives, label="evaluated")
    axis.legend()
    axis.grid(True)
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure=figure, axes=(axis,)), plot_options, "bayesian_surrogate.png"
    )


def _tol_color(name: str) -> tuple[float, float, float]:
    """Return one named Paul Tol bright color as a Matplotlib RGB triple."""
    channels = np.asarray(color_palette_tol(name), dtype=np.float64).reshape(-1)
    return float(channels[0]), float(channels[1]), float(channels[2])


def _bayesian_progress_frame(
    grid: np.ndarray,
    objective_values: np.ndarray,
    model: object,
    title: str,
    include_legend: bool,
) -> tuple[Figure, Axes]:
    """Draw the objective, surrogate mean, and uncertainty band of one frame."""
    if not hasattr(model, "predict"):
        raise ValueError(
            "the result does not retain a surrogate for this frame; rerun the optimization "
            "with a version that records per-iteration surrogates."
        )
    prediction = cast(GaussianProcess, model).predict(grid)
    figure, axis = plt.subplots()
    axis.plot(
        grid[:, 0],
        objective_values,
        "-",
        color=_tol_color("blue"),
        linewidth=2.0,
        label="Objective Function",
    )
    axis.plot(
        grid[:, 0],
        prediction.mean,
        "-",
        color=_tol_color("green"),
        linewidth=2.0,
        label="Model Prediction",
    )
    axis.plot(
        grid[:, 0],
        prediction.mean + prediction.standard_deviation,
        ":",
        color=_tol_color("red"),
        linewidth=2.0,
    )
    axis.plot(
        grid[:, 0],
        prediction.mean - prediction.standard_deviation,
        ":",
        color=_tol_color("red"),
        linewidth=2.0,
        label="Standard Deviation",
    )
    axis.set_xlim(float(np.min(grid)), float(np.max(grid)))
    axis.set_title(title)
    _set_grid(axis, "minor")
    if include_legend:
        axis.legend(loc="lower left")
    return figure, axis


def plot_bayesian_progress_1d(
    result: BayesianOptimizationResult,
    *,
    number_evaluation_points: int = 1000,
    save_folder: str | Path | None = None,
    close_figure_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    include_legend: bool = True,
) -> tuple[PlotResult, ...]:
    """Plot the initial and per-iteration surrogates of a one-dimensional run.

    One figure is produced for the initial design of experiments and one for
    every recorded iteration, each showing the true objective, the surrogate
    mean, its plus/minus one standard-deviation band, the previously and newly
    evaluated points, and the expected improvement of the previous surrogate.

    Parameters
    ----------
    result : BayesianOptimizationResult
        One-dimensional Bayesian result whose trace retains per-iteration
        surrogates and whose ``initial_surrogate`` is available.
    number_evaluation_points : int
        Number of grid samples used to draw every curve.
    save_folder : str | Path | None
        Folder receiving ``InitialData`` and ``Iteration-<n>`` images.
    close_figure_after_saving : bool
        Whether to close each figure once it has been saved.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to :meth:`Figure.savefig`.
    include_legend : bool
        Whether to add the legend entries of every frame.

    Returns
    -------
    tuple[PlotResult, ...]
        Initial-data figure followed by one figure per recorded iteration.

    """

    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian progress plotting requires one design variable.")
    if isinstance(number_evaluation_points, bool) or not isinstance(
        number_evaluation_points, (int, np.integer)
    ):
        raise TypeError("number_evaluation_points must be an integer.")
    if number_evaluation_points < 2:
        raise ValueError("number_evaluation_points must be at least two.")
    if save_options is not None and not isinstance(save_options, Mapping):
        raise TypeError("save_options must be a mapping when supplied.")
    iterations = tuple(item for item in result.history if isinstance(item, BayesianIteration))
    grid = np.linspace(
        float(result.problem.bounds.lower[0]),
        float(result.problem.bounds.upper[0]),
        int(number_evaluation_points),
    ).reshape(-1, 1)
    objective_values = np.asarray(result.problem.objective(grid), dtype=np.float64).reshape(-1)
    if objective_values.size != grid.shape[0]:
        raise ValueError("objective must return one scalar per evaluation point.")
    folder = None if save_folder is None else Path(save_folder)
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    keyword_save_options = {} if save_options is None else dict(save_options)
    digits = max(1, len(str(len(iterations))))
    evaluated = np.asarray(result.evaluated_points, dtype=np.float64)
    objectives = np.asarray(result.evaluated_objectives, dtype=np.float64).reshape(-1)
    offset = evaluated.shape[0] - sum(item.evaluated_points.shape[0] for item in iterations)
    if offset < 1:
        raise ValueError("the result does not retain its initial design of experiments.")
    plots: list[PlotResult] = []
    figure, axis = _bayesian_progress_frame(
        grid, objective_values, result.initial_surrogate, "Initial Data", include_legend
    )
    axis.plot(
        evaluated[:offset, 0],
        objectives[:offset],
        ".",
        color=_tol_color("cyan"),
        markersize=20.0,
        label="Evaluated Points",
    )
    if include_legend:
        axis.legend(loc="lower left")
    if folder is not None:
        figure.savefig(folder / "InitialData.png", **keyword_save_options)
        if close_figure_after_saving:
            plt.close(figure)
    plots.append(PlotResult(figure=figure, axes=(axis,)))
    for index, record in enumerate(iterations):
        previous_model = result.initial_surrogate if index == 0 else iterations[index - 1].surrogate
        previous_best = result.initial_fun if index == 0 else iterations[index - 1].best_fun
        if not hasattr(previous_model, "predict"):
            raise ValueError(
                "the result does not retain a surrogate for this frame; rerun the optimization "
                "with a version that records per-iteration surrogates."
            )
        improvement = expected_improvement(
            grid,
            cast(GaussianProcess, previous_model),
            float(previous_best),
            record.exploration,
        )
        figure, axis = _bayesian_progress_frame(
            grid,
            objective_values,
            record.surrogate,
            f"Iteration {record.iteration}",
            include_legend,
        )
        axis.plot(
            evaluated[:offset, 0],
            objectives[:offset],
            ".",
            color="black",
            markersize=20.0,
            label="Previous Points",
        )
        axis.plot(
            record.evaluated_points[:, 0],
            np.asarray(record.evaluated_objectives, dtype=np.float64).reshape(-1),
            ".",
            color=_tol_color("cyan"),
            markersize=20.0,
            label="Newly Evaluated Points",
        )
        axis.plot(
            grid[:, 0],
            improvement,
            "-",
            color=_tol_color("purple"),
            linewidth=2.0,
            label="Previous Expected Improvement",
        )
        if include_legend:
            axis.legend(loc="lower left")
        if folder is not None:
            filename = f"Iteration-{record.iteration:0{digits}d}.png"
            figure.savefig(folder / filename, **keyword_save_options)
            if close_figure_after_saving:
                plt.close(figure)
        plots.append(PlotResult(figure=figure, axes=(axis,)))
        offset += record.evaluated_points.shape[0]
    return tuple(plots)
