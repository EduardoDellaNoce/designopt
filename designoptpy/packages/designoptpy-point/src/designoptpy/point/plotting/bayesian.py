# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw Bayesian surrogate predictions, uncertainty, and acquisition curves.

The functions require one design variable and saved predictive models.
Prediction standard deviations set the displayed uncertainty intervals.
Progress figures use the previous model for acquisition and the updated model for prediction.

A surrogate is a model fitted to recorded observations.
Acquisition is the score used to select the next evaluation.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from designoptpy.core.arrays import as_float_array
from designoptpy.core.io.outputs import staged_output_files
from designoptpy.core.plotting import color_palette_tol
from designoptpy.point.methods.bayesian_optimization import (
    BayesianIteration,
    SurrogateModel,
    expected_improvement,
)
from designoptpy.point.results import BayesianOptimizationResult

from .base import (
    PlotOptions,
    PlotResult,
    _close_new_figures_on_error,
    _finalize_plot,
    _set_grid,
    _target_axes,
)


@_close_new_figures_on_error
def plot_bayesian(
    result: BayesianOptimizationResult,
    *,
    ax: Axes | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a one-dimensional Bayesian surrogate, uncertainty, and samples.

    The surrogate is a model fitted to stored observations.
    Posterior predictions use those observations to update the predicted mean and uncertainty.

    Parameters
    ----------
    result : BayesianOptimizationResult
        One-dimensional Bayesian result containing a predictive surrogate
        and its evaluated points/objectives.
    ax : Axes | None
        Axes that receive the plot. ``None`` creates a new figure with one axes.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult
        Figure with posterior mean, 95-percent response uncertainty band, and samples.

    Notes
    -----
    The function predicts on 400 equally spaced points across the design bounds.
    It draws the mean and ``mean +/- 1.96 * standard_deviation``.
    This approximates a central 95-percent interval for a Gaussian predictive response.
    It is not the one-standard-deviation display used by the progress plot.
    """

    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian surrogate plotting currently requires one dimension.")
    model = _saved_model(result.surrogate)
    grid = np.linspace(result.problem.bounds.lower[0], result.problem.bounds.upper[0], 400).reshape(
        -1, 1
    )
    prediction = model.predict(grid)
    figure, axis = _target_axes(ax)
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
    """Return a named Paul Tol bright color as three red, green, and blue component values.

    The function converts the palette's three components into a red, green, blue (RGB) tuple.

    Parameters
    ----------
    name : str
        Named color accepted by color_palette_tol in the Paul Tol palette.

    Returns
    -------
    tuple[float, float, float]
        Red, green, and blue components in the interval [0, 1].
    """
    channels = np.asarray(color_palette_tol(name), dtype=np.float64).reshape(-1)
    return float(channels[0]), float(channels[1]), float(channels[2])


def _saved_model(model: object) -> SurrogateModel:
    """Return a retained prediction model, or explain how to retain one.

    A frame needs a model with a callable ``predict`` (the :class:`SurrogateModel` contract).
    Results keep these models only on request; None marks a model that was not kept.

    Parameters
    ----------
    model : object
        Retained surrogate, or None.

    Returns
    -------
    SurrogateModel
        The same object, typed by its prediction interface.

    Raises
    ------
    ValueError
        The object has no callable ``predict``, for example None.
    """
    if not callable(getattr(model, "predict", None)):
        raise ValueError(
            "the result does not retain a surrogate for this frame; rerun the optimization "
            "with BayesianOptions(retain_surrogates=True) and retained iteration history."
        )
    return cast(SurrogateModel, model)


def _bayesian_progress_frame(
    grid: np.ndarray, objective_values: np.ndarray, model: object, title: str
) -> tuple[Figure, Axes]:
    """Draw the objective, surrogate mean, and uncertainty band of one frame.

    The function calls the saved model's ``predict`` method on the supplied grid.
    It draws dotted limits one prediction standard deviation above and below the mean.
    It rejects a frame whose model does not retain prediction support.

    Parameters
    ----------
    grid : np.ndarray
        One-variable design grid, shape (n_points, 1).
    objective_values : np.ndarray
        Objective at the grid, shape (n_points,).
    model : object
        Retained Gaussian-process model with a ``predict`` method.
    title : str
        Figure title.

    Returns
    -------
    tuple[Figure, Axes]
        New figure and its axes. The band uses the model's default response uncertainty.

    Raises
    ------
    ValueError
        The result did not retain a model for this frame.
    """
    prediction = _saved_model(model).predict(grid)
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
    return figure, axis


@_close_new_figures_on_error
def plot_bayesian_progress_1d(
    result: BayesianOptimizationResult,
    *,
    number_evaluation_points: int = 1000,
    save_folder: str | Path | None = None,
    close_figure_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    include_legend: bool = True,
    retain_figures: bool = True,
    frame_stride: int = 1,
) -> tuple[PlotResult, ...]:
    """Plot saved one-variable Bayesian models before and after selected iterations.

    The function draws objective values, prediction means, and one-standard-deviation limits.
    It shows previous and newly evaluated points separately. The record of an iteration that found
    no new candidate has no newly evaluated point, so its frame omits that series.
    Each iteration also shows the previous model's expected improvement.
    The initial figure shows the initial data and its model.

    A surrogate is a model fitted to observations.
    Acquisition is the score used to choose the next evaluation.
    Expected improvement averages possible improvement sizes under the previous prediction model.

    Parameters
    ----------
    result : BayesianOptimizationResult
        One-dimensional Bayesian result whose trace retains per-iteration
        surrogates and whose ``initial_surrogate`` is available.
    number_evaluation_points : int
        Number of grid samples used to draw every curve, at least two.
    save_folder : str | Path | None
        Folder receiving ``InitialData`` and ``Iteration-<n>`` images. An existing image with
        the same name is replaced. Each image renders into a temporary file first, so a failed
        image keeps its previous bytes; images written earlier in the call keep their new bytes.
    close_figure_after_saving : bool
        Whether to close each figure once it has been saved.
    save_options : Mapping[str, Any] | None
        Dictionary-like named options forwarded to :meth:`Figure.savefig`.
    include_legend : bool
        Whether to add the legend entries of every frame.
    retain_figures : bool
        Retain figures in the returned tuple. False saves and releases each figure.
        Each retained figure holds its artists in memory until the caller closes it.
    frame_stride : int
        Positive stride; render every stride-th recorded iteration plus the final one.

    Returns
    -------
    tuple[PlotResult, ...]
        Initial-data figure followed by selected iteration figures. Empty in
        save-only mode (retain_figures=False). Expected improvement uses its
        own labeled y-axis. frame_stride selects fewer iterations before plotting.

    Notes
    -----
    The function evaluates the objective once on the shared grid. The initial figure uses the
    initial design of experiments and its saved model. Each selected iteration uses its updated
    model for prediction. Expected improvement uses the previous model, previous best value, and
    that iteration's exploration setting. A separate y-axis prevents acquisition values from being
    interpreted as objective values. Frame stride reduces rendered iteration figures and always
    includes the final retained iteration. Enable BayesianOptions.retain_surrogates to retain the
    prediction models required by these views. Keep iteration history when per-iteration views are
    needed; its stride and cap limit the available chronology. Retaining figures here controls
    rendered figures, independently of solver evidence retention.
    """

    if (
        isinstance(frame_stride, bool)
        or not isinstance(frame_stride, (int, np.integer))
        or frame_stride < 1
    ):
        raise ValueError("frame_stride must be a positive integer.")
    if not retain_figures and save_folder is None:
        raise ValueError("save_folder is required when retain_figures is false.")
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
    objective_values = as_float_array(result.problem.objective(grid), name="objective").reshape(-1)
    if objective_values.size != grid.shape[0] or not np.all(np.isfinite(objective_values)):
        raise ValueError("objective must return one finite scalar per evaluation point.")
    folder = None if save_folder is None else Path(save_folder)
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    keyword_save_options = {} if save_options is None else dict(save_options)
    digits = max(1, len(str(len(iterations))))
    evaluated = np.asarray(result.evaluated_points, dtype=np.float64)
    objectives = np.asarray(result.evaluated_objectives, dtype=np.float64).reshape(-1)
    if result.initial_points is None:
        raise ValueError("initial DOE evidence is unavailable.")
    offset = result.initial_points.shape[0]
    if offset < 1:
        raise ValueError("the result does not retain its initial design of experiments.")
    plots: list[PlotResult] = []

    def finish(figure: Figure, axis: Axes, filename: str) -> None:
        """Add the legend, then save, retain, or release one completed frame.

        Parameters
        ----------
        figure : Figure
            Completed frame figure to save, retain, or close under the enclosing plot options.
        axis : Axes
            Frame axes receiving an optional lower-left legend.
        filename : str
            Frame filename relative to the configured output folder; unused when no folder is
            configured.

        Returns
        -------
        None
            The function optionally saves the frame through a temporary sibling file. It appends
            retained figure handles or closes the figure according to the configured policy.
        """
        if include_legend:
            axis.legend(loc="lower left")
        if folder is not None:
            # Render into a temporary sibling first; a failed frame keeps the previous bytes.
            with staged_output_files((folder / filename,)) as (staged,):
                figure.savefig(staged, **keyword_save_options)
            if close_figure_after_saving:
                plt.close(figure)
        if retain_figures:
            plots.append(PlotResult(figure=figure, axes=tuple(figure.axes)))
        else:
            plt.close(figure)

    figure, axis = _bayesian_progress_frame(
        grid, objective_values, result.initial_surrogate, "Initial Data"
    )
    axis.plot(
        evaluated[:offset, 0],
        objectives[:offset],
        ".",
        color=_tol_color("cyan"),
        markersize=20.0,
        label="Evaluated Points",
    )
    finish(figure, axis, "InitialData.png")
    for index, record in enumerate(iterations):
        if index % frame_stride and index != len(iterations) - 1:
            continue
        previous_best = record.previous_best_value
        if record.evaluation_offset is None or previous_best is None:
            raise ValueError("acquisition chronology evidence is unavailable.")
        offset = record.evaluation_offset
        improvement = expected_improvement(
            grid,
            _saved_model(record.previous_surrogate),
            float(previous_best),
            record.exploration,
        )
        figure, axis = _bayesian_progress_frame(
            grid, objective_values, record.surrogate, f"Iteration {record.iteration}"
        )
        axis.plot(
            evaluated[:offset, 0],
            objectives[:offset],
            ".",
            color="black",
            markersize=20.0,
            label="Previous Points",
        )
        # The last record of a run that found no new candidate holds no evaluated point.
        if record.evaluated_points.shape[0]:
            axis.plot(
                record.evaluated_points[:, 0],
                np.asarray(record.evaluated_objectives, dtype=np.float64).reshape(-1),
                ".",
                color=_tol_color("cyan"),
                markersize=20.0,
                label="Newly Evaluated Points",
            )
        acquisition_axis = axis.twinx()
        acquisition_axis.set_ylabel("Expected improvement")
        acquisition_axis.plot(
            grid[:, 0],
            improvement,
            "-",
            color=_tol_color("purple"),
            linewidth=2.0,
            label="Previous Expected Improvement",
        )
        finish(figure, axis, f"Iteration-{record.iteration:0{digits}d}.png")
    return tuple(plots)
