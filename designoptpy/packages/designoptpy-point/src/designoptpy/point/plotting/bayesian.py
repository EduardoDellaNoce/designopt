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
from matplotlib.ticker import FuncFormatter, MaxNLocator

from designoptpy.core.arrays import as_float_array
from designoptpy.core.io.outputs import staged_output_files
from designoptpy.core.plotting.style import NEUTRAL_COLOR, item_color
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
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _legend_above,
    _number,
    _target_axes,
)

_BAND_ALPHA = 0.2
"""Opacity of a prediction uncertainty band."""

_NEW_POINT: dict[str, object] = {
    "linestyle": "None",
    "marker": "D",
    "markersize": 8.0,
    "markerfacecolor": item_color(2),
    "markeredgecolor": NEUTRAL_COLOR,
    "markeredgewidth": 1.0,
    "zorder": 4.0,
    "clip_on": False,
}
"""Marker of a newly evaluated design: a yellow diamond with a dark edge."""

_OLD_POINT: dict[str, object] = {
    "linestyle": "None",
    "marker": "o",
    "markersize": 6.0,
    "markerfacecolor": NEUTRAL_COLOR,
    "markeredgecolor": "white",
    "markeredgewidth": 0.8,
    "zorder": 3.5,
    "clip_on": False,
}
"""Marker of an earlier evaluated design: a dark circle with a white edge."""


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
    It draws the mean as a blue line and ``mean +/- 1.96 * standard_deviation`` as a light blue
    band, with the evaluated designs as dark points on top. An open dark diamond marks the best
    evaluated design (lowest objective), and short ticks just inside the bottom edge (a rug)
    mark the position of every evaluated design, so designs that overlap in a cluster stay
    countable.
    The band approximates a central 95-percent interval for a Gaussian predictive response,
    as in the progress frames. A supplied axes keeps the font of its caller; ``None`` creates a
    figure in the package style.
    """

    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian surrogate plotting currently requires one dimension.")
    model = _saved_model(result.surrogate)
    grid = np.linspace(result.problem.bounds.lower[0], result.problem.bounds.upper[0], 400).reshape(
        -1, 1
    )
    prediction = model.predict(grid)
    with _figure_context(ax is None):
        figure, axis = _target_axes(ax)
        axis.fill_between(
            grid[:, 0],
            prediction.mean - 1.96 * prediction.standard_deviation,
            prediction.mean + 1.96 * prediction.standard_deviation,
            color=item_color(0),
            alpha=_BAND_ALPHA,
            linewidth=0.0,
            label=r"95 % interval, mean $\pm 1.96\,\sigma$",
        )
        axis.plot(
            grid[:, 0], prediction.mean, color=item_color(0), linewidth=1.6, label="surrogate mean"
        )
        axis.scatter(
            result.evaluated_points[:, 0],
            result.evaluated_objectives,
            s=30.0,
            color=NEUTRAL_COLOR,
            edgecolors="white",
            linewidths=0.6,
            zorder=3.0,
            clip_on=False,
            label="evaluated design",
        )
        objectives = np.asarray(result.evaluated_objectives, dtype=np.float64).reshape(-1)
        if objectives.size and np.any(np.isfinite(objectives)):
            best = int(np.nanargmin(objectives))
            axis.plot(
                result.evaluated_points[best : best + 1, 0],
                objectives[best : best + 1],
                linestyle="None",
                marker="D",
                markersize=10.0,
                markerfacecolor="none",
                markeredgecolor=NEUTRAL_COLOR,
                markeredgewidth=1.6,
                zorder=3.5,
                clip_on=False,
                label=f"best evaluated design, {_number(float(objectives[best]))}",
            )
        # A rug: one tick per evaluated design along the bottom edge, in axes height units.
        axis.plot(
            result.evaluated_points[:, 0],
            # Just inside the bottom edge, so the rug does not read as axis ticks.
            np.full(result.evaluated_points.shape[0], 0.04),
            linestyle="None",
            marker="|",
            markersize=8.0,
            markeredgewidth=0.9,
            color=NEUTRAL_COLOR,
            transform=axis.get_xaxis_transform(),
            clip_on=False,
            label="evaluated position (rug)",
        )
        axis.set_xlim(float(grid[0, 0]), float(grid[-1, 0]))
        axis.set_xlabel("$x_{1}$")
        axis.set_ylabel("objective")
        _legend_above(axis)
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
        figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure=figure, axes=(axis,)), plot_options, "bayesian_surrogate.png"
    )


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
    grid: np.ndarray,
    objective_values: np.ndarray,
    model: object,
    title: str,
    *,
    with_acquisition: bool,
) -> tuple[Figure, Axes, Axes]:
    """Draw the objective, surrogate mean, and uncertainty band of one frame.

    The function calls the saved model's ``predict`` method on the supplied grid.
    It draws the objective as a dark dashed line, the mean as a blue line, and a light blue
    band ``mean +/- 1.96 * standard_deviation``, the central 95-percent interval of a Gaussian
    prediction, as in :func:`plot_bayesian`.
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
    with_acquisition : bool
        True leaves the lower panel, on the same design axis, for the acquisition curve; False
        writes there that the initial designs have no acquisition.

    Returns
    -------
    tuple[Figure, Axes, Axes]
        New figure, its prediction axes, and its acquisition axes. The band uses the model's
        default response uncertainty.

    Raises
    ------
    ValueError
        The result did not retain a model for this frame.
    """
    prediction = _saved_model(model).predict(grid)
    # An iteration frame predicts with the model updated by that iteration's evaluation, while
    # its expected improvement comes from the model before it.
    mean_label = "surrogate mean (updated)" if with_acquisition else "surrogate mean"
    # Every frame has the acquisition panel, so the layout stays the same from frame to frame.
    figure, (axis, acquisition_axis) = plt.subplots(
        2, 1, sharex=True, figsize=(6.4, 6.0), height_ratios=(3.0, 1.6)
    )
    if not with_acquisition:
        acquisition_axis.text(
            0.5,
            0.5,
            "expected improvement is not evaluated during initialization",
            transform=acquisition_axis.transAxes,
            ha="center",
            va="center",
            color=NEUTRAL_COLOR,
            fontsize=0.9 * plt.rcParams["font.size"],
        )
        acquisition_axis.tick_params(left=False, labelleft=False)
        acquisition_axis.grid(False)
    axis.fill_between(
        grid[:, 0],
        prediction.mean - 1.96 * prediction.standard_deviation,
        prediction.mean + 1.96 * prediction.standard_deviation,
        color=item_color(0),
        alpha=_BAND_ALPHA,
        linewidth=0.0,
        label=r"95 % interval, mean $\pm 1.96\,\sigma$",
    )
    axis.plot(
        grid[:, 0],
        objective_values,
        "--",
        color=NEUTRAL_COLOR,
        linewidth=1.3,
        label="objective (true)",
    )
    axis.plot(
        grid[:, 0],
        prediction.mean,
        "-",
        color=item_color(0),
        linewidth=1.8,
        label=mean_label,
    )
    axis.set_xlim(float(np.min(grid)), float(np.max(grid)))
    axis.set_ylabel("objective")
    figure.suptitle(title)
    acquisition_axis.set_ylabel("expected\nimprovement")
    # Both y labels sit at one fixed distance from the spine, so they line up and do not move
    # between frames with and without tick labels.
    for labeled in (axis, acquisition_axis):
        labeled.yaxis.set_label_coords(-0.14, 0.5)
    acquisition_axis.set_title(
        "acquisition: expected improvement (EI) of the previous model\ndotted line: selected design"
        if with_acquisition
        else "acquisition",
        loc="left",
        fontsize=plt.rcParams["legend.fontsize"],
    )
    acquisition_axis.set_xlabel("$x_{1}$")
    return figure, axis, acquisition_axis


FRAME_LEFT = 0.18
"""Left edge of the panels of every progress frame, as a fraction of the figure width."""

NUMERICALLY_ZERO_EI = 1e-12
"""Expected improvement at most this fraction of the objective range counts as zero."""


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
    Each frame shows the true objective (dark dashed line), the surrogate mean (blue line), its
    one-standard-deviation band (light blue), earlier evaluated designs (dark circles), and the
    newly evaluated design (yellow diamond). A lower panel on the same design axis shows the
    expected improvement of the previous model, with a dotted line at the new design; the
    initial frame keeps that panel empty with a note, so every frame has the same layout.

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
            Frame axes receiving an optional legend above them.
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
            _legend_above(axis)
        _finish_owned_figure(figure)
        # Frames are separate figures; one left edge for every frame keeps the design axis in
        # place when a reader flips through them. The layout is computed once and then frozen,
        # with the panels starting at FRAME_LEFT of the figure width.
        figure.draw_without_rendering()
        figure.set_layout_engine("none")
        for frame_axis in figure.axes:
            box = frame_axis.get_position()
            frame_axis.set_position((FRAME_LEFT, box.y0, box.x1 - FRAME_LEFT, box.height))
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

    with _figure_context(True):
        figure, axis, _ = _bayesian_progress_frame(
            grid,
            objective_values,
            result.initial_surrogate,
            f"Bayesian optimization, initial data ({offset} designs)",
            with_acquisition=False,
        )
        axis.plot(
            evaluated[:offset, 0],
            objectives[:offset],
            label="evaluated design",
            **cast(dict[str, Any], _OLD_POINT),
        )
        finish(figure, axis, "InitialData.png")
        finite_objective = objective_values[np.isfinite(objective_values)]
        objective_scale = (float(np.ptp(finite_objective)) if finite_objective.size else 0.0) or 1.0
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
            figure, axis, acquisition_axis = _bayesian_progress_frame(
                grid,
                objective_values,
                record.surrogate,
                f"Bayesian optimization, iteration {record.iteration}",
                with_acquisition=True,
            )
            axis.plot(
                evaluated[:offset, 0],
                objectives[:offset],
                label="earlier design",
                **cast(dict[str, Any], _OLD_POINT),
            )
            # The last record of a run that found no new candidate holds no evaluated point.
            if record.evaluated_points.shape[0]:
                axis.plot(
                    record.evaluated_points[:, 0],
                    np.asarray(record.evaluated_objectives, dtype=np.float64).reshape(-1),
                    label="new design",
                    **cast(dict[str, Any], _NEW_POINT),
                )
                for design in record.evaluated_points[:, 0]:
                    acquisition_axis.axvline(
                        float(design), color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0
                    )
            top = float(np.max(improvement)) if improvement.size else 0.0
            # An expected improvement far below the objective scale is rounding noise of the
            # normal distribution tail; drawn to its own scale it would look like structure.
            if top <= NUMERICALLY_ZERO_EI * objective_scale:
                acquisition_axis.text(
                    0.5,
                    0.5,
                    "expected improvement numerically zero on the whole grid\n"
                    f"(largest {_number(top)}, objective range {_number(objective_scale)});\n"
                    "the search still returns its candidate with the largest value",
                    transform=acquisition_axis.transAxes,
                    ha="center",
                    va="center",
                    color=NEUTRAL_COLOR,
                    fontsize=0.9 * plt.rcParams["font.size"],
                    # A white box keeps the note readable where the selected-design line crosses.
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
                    zorder=3.0,
                )
                acquisition_axis.set_ylim(0.0, 1.0)
                acquisition_axis.tick_params(left=False, labelleft=False)
            else:
                acquisition_axis.fill_between(
                    grid[:, 0], 0.0, improvement, color=item_color(3), alpha=0.18, linewidth=0.0
                )
                acquisition_axis.plot(
                    grid[:, 0],
                    improvement,
                    "-",
                    color=item_color(3),
                    linewidth=1.5,
                    label="expected improvement (previous model)",
                )
                acquisition_axis.set_ylim(0.0, 1.05 * top)
                # Tick labels in the number form of the figure, without an offset text.
                acquisition_axis.yaxis.set_major_locator(MaxNLocator(3))
                acquisition_axis.yaxis.set_major_formatter(
                    FuncFormatter(lambda value, _: _number(value, trailing_zeros=False))
                )
            finish(figure, axis, f"Iteration-{record.iteration:0{digits}d}.png")
    return tuple(plots)
