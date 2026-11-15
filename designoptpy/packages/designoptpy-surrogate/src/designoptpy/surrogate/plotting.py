# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot surrogate training data, validation predictions, sections, and learning progress.

The functions use observed coordinates and public model predictions to construct each
figure.
Requirement contours or surfaces locate predicted response levels on a bounded grid.

A section varies one design coordinate while fixing the others. A contour joins points
with the same response level.
In three dimensions, points with the same response level form an isosurface.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import ArrayLike

from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate.model_protocols import (
    SurrogateModel,
    _mean_prediction,
    _real_numeric_array,
)
from designoptpy.surrogate.top_down import TopDownActiveLearningResult
from designoptpy.surrogate.validation import CrossValidationResult


def _matrix(value: ArrayLike, name: str) -> np.ndarray:
    """Normalize real numeric plotting values to a sample-major matrix.

    Parameters
    ----------
    value : array_like
        Real numeric vector or matrix. Nonfinite entries remain available for plotting.
    name : str
        Input name included in validation errors.

    Returns
    -------
    ndarray
        Two-dimensional float64 array. A vector becomes one output column.

    Raises
    ------
    ValueError
        If values are not real numeric data or are neither a vector nor a matrix.

    Notes
    -----
    Sample-major arrays store one observation per row and one quantity per column.
    The function preserves NaN and infinity so plotting can handle unavailable
    observations. Regression training uses a separate finite-data boundary.
    """
    array = _real_numeric_array(value, name)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{name} must be a one- or two-dimensional array")
    return array


def _names(values: Sequence[str] | None, count: int, prefix: str) -> tuple[str, ...]:
    """Return validated display names or indexed default names.

    Parameters
    ----------
    values : sequence of str or None
        Display names, one per column. None selects the defaults.
    count : int
        Number of columns.
    prefix : str
        Default-name prefix, such as ``"Measure"``.

    Returns
    -------
    tuple of str
        ``values`` as a tuple, or ``"<prefix> 1"`` through ``"<prefix> <count>"``. The
        defaults are deterministic (reproducible for the same inputs).

    Raises
    ------
    ValueError
        If ``values`` does not hold exactly ``count`` names.
    """
    if values is None:
        return tuple(f"{prefix} {index + 1}" for index in range(count))
    names = tuple(values)
    if len(names) != count:
        raise ValueError(f"{prefix.lower()} names must match the number of columns")
    return names


def plot_data_scatter_full(
    design_samples: ArrayLike,
    measures: ArrayLike,
    *,
    skip_lower_triangle: bool = True,
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    scatter_options: dict[str, object] | None = None,
) -> Figure:
    """Plot every design-variable/measure pair in a compact scatter matrix.

    Parameters
    ----------
    design_samples, measures : array_like
        Real numeric vectors or sample-major (one row per sample) matrices with equal
        row counts. Vectors are promoted to one-column matrices. NaN and infinite
        values pass validation and reach Matplotlib unchanged.
    skip_lower_triangle : bool, default=True
        Leave out self-comparisons and the redundant lower half when true; when
        false, leave out only self-comparisons.
    design_variable_names, measure_names : sequence of str, optional
        Display labels with one entry per corresponding data column. Indexed
        default labels are generated when omitted.
    scatter_options : dict, optional
        Keyword properties overriding the default marker size and opacity for
        every :meth:`Axes.scatter` call.

    Returns
    -------
    matplotlib.figure.Figure
        Newly created figure with a square grid layout. ``figure.axes`` holds one axes
        per plotted pair, in row-major grid order. The unused grid cells hold no axes.

    Raises
    ------
    ValueError
        If the data are not real numeric vectors or matrices, the row counts differ,
        or a name sequence has the wrong length.

    Notes
    -----
    Combine design and measure columns in one scatter grid. Leave out self-comparisons
    and the configured redundant triangle to reduce repeated views.

    A scatter matrix shows pairs of data columns as point plots. Opacity controls how
    transparent the markers appear.
    The caller receives the new figure and is responsible for closing it.

    A grid specification (GridSpec) defines the cells, and the function adds an axes only
    to a used cell. With ``k`` data columns and the default upper triangle, the grid has
    ``(k - 1)**2`` cells and ``k * (k - 1) / 2`` used cells. An empty cell draws nothing,
    so the picture is the same as with hidden axes in every cell, while the figure
    creates and lays out fewer axes. With 9 columns, the default grid creates 36 axes
    instead of 64.
    """

    designs = _matrix(design_samples, "design_samples")
    outputs = _matrix(measures, "measures")
    if designs.shape[0] != outputs.shape[0]:
        raise ValueError("design samples and measures must have matching rows")
    x_names = _names(design_variable_names, designs.shape[1], "Design variable")
    y_names = _names(measure_names, outputs.shape[1], "Measure")
    data = np.column_stack((designs, outputs))
    names = (*x_names, *y_names)
    grid_size = data.shape[1] - int(skip_lower_triangle)
    figure = plt.figure(layout="constrained")
    try:
        grid = figure.add_gridspec(grid_size, grid_size)
        options: dict[str, object] = {"s": 18, "alpha": 0.75}
        options.update(scatter_options or {})
        for y_index in range(data.shape[1]):
            for x_index in range(data.shape[1]):
                if y_index == x_index or (skip_lower_triangle and y_index > x_index):
                    continue
                row = y_index
                column = x_index - int(skip_lower_triangle)
                if row >= grid_size or column < 0 or column >= grid_size:
                    continue
                axis = figure.add_subplot(grid[row, column])
                # Matplotlib types each scatter keyword; the caller options are untyped.
                axis.scatter(data[:, x_index], data[:, y_index], **cast(dict[str, Any], options))
                axis.set_xlabel(names[x_index])
                axis.set_ylabel(names[y_index])
                axis.grid(True, alpha=0.2)
        return figure
    except BaseException:
        plt.close(figure)
        raise


def plot_cross_validation_predictions(
    result: CrossValidationResult,
    *,
    measure_names: Sequence[str] | None = None,
    show_reference_line: bool = True,
    scatter_options: dict[str, object] | None = None,
    reference_line_options: dict[str, object] | None = None,
) -> Figure:
    """Compare observed and held-out predictions for every output measure.

    Parameters
    ----------
    result : CrossValidationResult
        Validation record containing aligned true measures and held-out
        predictions.
    measure_names : sequence of str, optional
        One display label per output column. Indexed labels are generated when omitted.
    show_reference_line : bool, default=True
        True draws a dashed identity line spanning the finite observed and predicted
        values for each output.
    scatter_options : dict, optional
        Keyword properties overriding the default prediction-point style.
    reference_line_options : dict, optional
        Keyword properties overriding the default identity-line style.

    Returns
    -------
    matplotlib.figure.Figure
        Newly created figure containing one observed-versus-predicted axes per
        output measure.

    Raises
    ------
    ValueError
        If the result arrays are not real numeric data, or ``measure_names`` has the
        wrong length.

    Notes
    -----
    Pair each observation with its held-out prediction for the same output. The identity
    line marks exact prediction and makes residual deviations visible.

    A held-out prediction uses a model fitted without that observation's validation
    group.
    The identity line marks equal observed and predicted responses. The caller is
    responsible for closing the returned figure.
    """

    truth = _matrix(result.true_measures, "true_measures")
    predictions = _matrix(result.predictions, "predictions")
    names = _names(measure_names, truth.shape[1], "Measure")
    figure, axes = plt.subplots(1, truth.shape[1], squeeze=False, layout="constrained")
    try:
        point_options: dict[str, object] = {"s": 22, "alpha": 0.8}
        point_options.update(scatter_options or {})
        line_options: dict[str, object] = {"color": "black", "linestyle": "--", "linewidth": 1}
        line_options.update(reference_line_options or {})
        for index, name in enumerate(names):
            axis = axes[0, index]
            axis.scatter(truth[:, index], predictions[:, index], **point_options)
            if show_reference_line:
                finite = np.concatenate((truth[:, index], predictions[:, index]))
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    limits = (float(np.min(finite)), float(np.max(finite)))
                    axis.plot(limits, limits, **line_options)
            axis.set_xlabel(f"Observed {name}")
            axis.set_ylabel(f"Predicted {name}")
            axis.grid(True, alpha=0.2)
        return figure
    except BaseException:
        plt.close(figure)
        raise


def plot_surrogate_sections(
    model: SurrogateModel,
    *,
    interpolation_points: int = 100,
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    line_options: dict[str, object] | None = None,
) -> Figure:
    """Plot one-variable sections through the training-data centroid.

    Parameters
    ----------
    model : SurrogateModel
        Fitted model retaining sample-major (one row per sample) design and measure arrays.
    interpolation_points : int, default=100
        Number of coordinates in each one-variable section; must be at least two.
    design_variable_names, measure_names : sequence of str, optional
        Display labels with one entry per design or measure column. Indexed
        defaults are generated when omitted.
    line_options : dict, optional
        Keyword properties overriding the default width of prediction lines.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one axes for each measure/design-variable pair. Each axes
        contains the predicted centroid section and projected training data.

    Raises
    ------
    RuntimeError
        If the model has not retained fitted design and measure data.
    ValueError
        If ``interpolation_points`` is below two, or a name sequence has the wrong
        length.

    Notes
    -----
    Hold all other design coordinates at the training centroid while varying one
    coordinate across its observed range. Overlay training points projected onto that
    coordinate and output.

    The centroid is the mean training coordinate in each dimension. A section varies one
    coordinate while fixing all others.
    Projected training points show that coordinate and response while omitting the
    remaining coordinates.
    The caller is responsible for closing the returned figure.
    """

    if isinstance(interpolation_points, bool) or interpolation_points < 2:
        raise ValueError("interpolation_points must be an integer of at least two")
    if model.design_samples is None or model.measures is None:
        raise RuntimeError("the surrogate has not been fitted")
    designs = model.design_samples
    measures = model.measures
    x_names = _names(design_variable_names, designs.shape[1], "Design variable")
    y_names = _names(measure_names, measures.shape[1], "Measure")
    figure, axes = plt.subplots(
        measures.shape[1],
        designs.shape[1],
        squeeze=False,
        layout="constrained",
    )
    try:
        center = np.mean(designs, axis=0)
        options: dict[str, object] = {"linewidth": 1.5}
        options.update(line_options or {})
        for variable_index, variable_name in enumerate(x_names):
            coordinate = np.linspace(
                np.min(designs[:, variable_index]),
                np.max(designs[:, variable_index]),
                interpolation_points,
            )
            query = np.broadcast_to(center, (interpolation_points, center.size)).copy()
            query[:, variable_index] = coordinate
            prediction = _mean_prediction(model, query).mean
            for measure_index, measure_name in enumerate(y_names):
                axis = axes[measure_index, variable_index]
                axis.plot(coordinate, prediction[:, measure_index], **options)
                axis.scatter(
                    designs[:, variable_index],
                    measures[:, measure_index],
                    s=10,
                    alpha=0.35,
                )
                if measure_index == measures.shape[1] - 1:
                    axis.set_xlabel(variable_name)
                if variable_index == 0:
                    axis.set_ylabel(measure_name)
                axis.grid(True, alpha=0.2)
        return figure
    except BaseException:
        plt.close(figure)
        raise


def plot_top_down_iteration_progress(
    result: TopDownActiveLearningResult,
    *,
    interpolation_points: int = 50,
    isosurface_points: int = 21,
    training_options: dict[str, object] | None = None,
    evaluated_options: dict[str, object] | None = None,
    lower_boundary_options: dict[str, object] | None = None,
    upper_boundary_options: dict[str, object] | None = None,
    plot_domain: str = "training",
    measure_indices: Sequence[int] | None = None,
    iterations: Sequence[int] | None = None,
) -> tuple[Figure, ...]:
    """Plot every selected measure/iteration boundary from top-down active learning.

    Parameters
    ----------
    result : TopDownActiveLearningResult
        Completed result retaining a two- or three-dimensional design space,
        measures, limits, and iteration records.
    interpolation_points : int, default=50
        Number of query coordinates per design dimension used for the
        two-dimensional limit contours; must be at least two.
    isosurface_points : int, default=21
        Number of query coordinates per design dimension used for the
        three-dimensional limit isosurfaces; must be at least two. The default
        is smaller than ``interpolation_points`` because the level set is
        extracted cell by cell with marching tetrahedra.
    training_options, evaluated_options : dict, optional
        Scatter properties for model training designs and newly evaluated
        designs, respectively.
    lower_boundary_options, upper_boundary_options : dict, optional
        Artist properties used for finite lower and upper limits: contour
        properties in two dimensions and surface-collection properties in three.
    plot_domain : {"training", "design_space"}, default="training"
        Training extrema or the full design-space box, consistently in 2-D/3-D.
    measure_indices : sequence of int, optional
        Zero-based output columns to plot. None (the default) plots every output.
    iterations : sequence of int, optional
        Iteration numbers, as stored in ``TopDownIteration.iteration``, to plot. None
        (the default) plots every iteration. A selected iteration without a model
        snapshot still has no figure.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        One newly created figure per selected measure and selected iteration having a
        fitted model with retained designs. A round without a model update holds no
        snapshot, so it has no figure. The figures are ordered by measure, then by
        iteration in the order of ``result.iterations``; the order of a selection does
        not change this order, and a repeated entry adds no figure. Absent model
        snapshots raise ValueError.

    Raises
    ------
    ValueError
        If resolutions, plot_domain, design dimension, or retained snapshots are invalid.
        If a measure index lies outside the output columns, if an iteration number
        matches no record, or if no selected iteration holds a model snapshot.
    TypeError
        If a measure index or an iteration number is not an integer.

    Notes
    -----
    Both dimensional routes use the same selected plot domain. Retain full
    models or model checkpoints during training to draw progress boundaries.
    If rendering fails, close figures created here. The caller owns returned figures.
    The call creates one figure for each selected output and each selected retained
    snapshot. Each snapshot predicts ``interpolation_points**2`` or
    ``isosurface_points**3`` grid designs once, and the cache keeps these predictions
    until the call returns. Unselected snapshots are not predicted, and unselected
    outputs get no isosurface extraction. A selection therefore reduces the figure
    count, the open-figure memory, and the plotting work in proportion.

    The function uses each retained pre-update model to predict finite response limits
    over the selected plotting domain. It shows the training designs of the model and the
    new evaluations of that iteration. Sparse or missing snapshots cannot reconstruct
    every requested boundary. The function reuses each record's grid and complete
    prediction across output plots. Storing these intermediate results for reuse is
    caching; it avoids repeated predictions within this plotting call.

    An isosurface contains points with the same response value. Marching tetrahedra
    splits grid cells into four-corner solids.
    A snapshot is an independent saved model copy; checkpoints retain such copies at
    selected rounds.
    Artists are Matplotlib plot objects whose properties control appearance.
    """

    for name, value in (
        ("interpolation_points", interpolation_points),
        ("isosurface_points", isosurface_points),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer of at least two")
    if result.design_space is None:
        raise ValueError("result does not contain its design space")
    if plot_domain not in {"training", "design_space"}:
        raise ValueError("plot_domain must be training or design_space")
    if not any(record.model_before_update is not None for record in result.iterations):
        raise ValueError(
            "result does not contain model snapshots; train with a snapshot_policy in "
            "SnapshotMode.CHECKPOINTS or SnapshotMode.FULL_MODELS to plot iteration progress"
        )
    dimension = result.design_space.dimension
    if dimension not in (2, 3):
        raise ValueError("top-down progress plots require two or three design variables")
    measure_count = result.measures.shape[1]
    selected_measures = set(range(measure_count))
    if measure_indices is not None:
        selected_measures = {
            validate_integer(index, "measure_indices", minimum=0) for index in measure_indices
        }
        if any(index >= measure_count for index in selected_measures):
            raise ValueError(f"measure_indices must lie below the output count {measure_count}")
    records = result.iterations
    if iterations is not None:
        wanted = {validate_integer(number, "iterations") for number in iterations}
        missing = wanted - {record.iteration for record in records}
        if missing:
            raise ValueError(f"iterations {sorted(missing)} match no iteration record")
        records = tuple(record for record in records if record.iteration in wanted)
        if not any(record.model_before_update is not None for record in records):
            raise ValueError("the selected iterations hold no model snapshot")
    training_style: dict[str, object] = {
        "s": 28,
        "facecolors": "none",
        "edgecolors": "0.5",
    }
    training_style.update(training_options or {})
    evaluated_style: dict[str, object] = {"s": 18, "color": "black"}
    evaluated_style.update(evaluated_options or {})
    lower_style: dict[str, object] = (
        {"colors": "red", "alpha": 0.45}
        if dimension == 2
        else {"facecolor": "red", "edgecolor": "none", "alpha": 0.1}
    )
    lower_style.update(lower_boundary_options or {})
    upper_style: dict[str, object] = (
        {"colors": "blue", "alpha": 0.45}
        if dimension == 2
        else {"facecolor": "blue", "edgecolor": "none", "alpha": 0.1}
    )
    upper_style.update(upper_boundary_options or {})
    prediction_cache: dict[int, np.ndarray] = {}
    mesh_cache: dict[int, tuple[np.ndarray, ...]] = {}
    volume_cache: dict[int, tuple[tuple[np.ndarray, ...], np.ndarray]] = {}
    figures: list[Figure] = []
    try:
        for measure_index in sorted(selected_measures):
            lower_limit = result.lower_limits[measure_index]
            upper_limit = result.upper_limits[measure_index]
            for record_index, record in enumerate(records):
                model = record.model_before_update
                if model is None or model.design_samples is None:
                    continue
                figure = plt.figure(layout="constrained")
                figures.append(figure)
                if dimension == 2:
                    axis = figure.add_subplot(111)
                    plot_axis = cast(Any, axis)
                    if record_index not in prediction_cache:
                        lower = (
                            np.min(model.design_samples, axis=0)
                            if plot_domain == "training"
                            else result.design_space.lower
                        )
                        upper = (
                            np.max(model.design_samples, axis=0)
                            if plot_domain == "training"
                            else result.design_space.upper
                        )
                        coordinates = [
                            np.linspace(lo, hi, interpolation_points)
                            for lo, hi in zip(lower, upper, strict=True)
                        ]
                        mesh = tuple(np.meshgrid(*coordinates, indexing="xy"))
                        query = np.column_stack([coordinate.ravel() for coordinate in mesh])
                        mesh_cache[record_index] = mesh
                        prediction_cache[record_index] = _mean_prediction(model, query).mean
                    mesh = mesh_cache[record_index]
                    surface = prediction_cache[record_index][:, measure_index].reshape(
                        mesh[0].shape
                    )
                    if np.isfinite(lower_limit) and np.min(surface) <= lower_limit <= np.max(
                        surface
                    ):
                        plot_axis.contour(
                            mesh[0], mesh[1], surface, levels=[lower_limit], **lower_style
                        )
                    if np.isfinite(upper_limit) and np.min(surface) <= upper_limit <= np.max(
                        surface
                    ):
                        plot_axis.contour(
                            mesh[0], mesh[1], surface, levels=[upper_limit], **upper_style
                        )
                    plot_axis.scatter(
                        model.design_samples[:, 0],
                        model.design_samples[:, 1],
                        **training_style,
                    )
                    plot_axis.scatter(
                        record.selected_designs[:, 0],
                        record.selected_designs[:, 1],
                        **evaluated_style,
                    )
                    axis.set_xlabel("x_1")
                    axis.set_ylabel("x_2")
                else:
                    axis = figure.add_subplot(111, projection="3d")
                    plot_axis = cast(Any, axis)
                    if record_index not in volume_cache:
                        train = model.design_samples
                        lower = (
                            np.min(train, axis=0)
                            if plot_domain == "training"
                            else result.design_space.lower
                        )
                        upper = (
                            np.max(train, axis=0)
                            if plot_domain == "training"
                            else result.design_space.upper
                        )
                        intervals = tuple(
                            np.linspace(
                                float(lower[index]),
                                float(upper[index]),
                                isosurface_points,
                            )
                            for index in range(3)
                        )
                        grids = tuple(np.meshgrid(*intervals, indexing="ij"))
                        volume_query = np.column_stack([grid.ravel() for grid in grids])
                        prediction = _mean_prediction(model, volume_query).mean.reshape(
                            (*grids[0].shape, -1)
                        )
                        volume_cache[record_index] = grids, prediction
                    grids, prediction = volume_cache[record_index]
                    volume = prediction[..., measure_index]
                    for limit, style in ((lower_limit, lower_style), (upper_limit, upper_style)):
                        if not np.isfinite(limit):
                            continue
                        triangles = marching_tetrahedra(
                            grids[0],
                            grids[1],
                            grids[2],
                            volume,
                            float(limit),
                        )
                        collection = Poly3DCollection(triangles, **cast(dict[str, Any], style))
                        plot_axis.add_collection3d(collection)
                        del triangles
                    plot_axis.scatter(
                        model.design_samples[:, 0],
                        model.design_samples[:, 1],
                        model.design_samples[:, 2],
                        **training_style,
                    )
                    plot_axis.scatter(
                        record.selected_designs[:, 0],
                        record.selected_designs[:, 1],
                        record.selected_designs[:, 2],
                        **evaluated_style,
                    )
                    plot_axis.set_xlim(
                        float(result.design_space.lower[0]),
                        float(result.design_space.upper[0]),
                    )
                    plot_axis.set_ylim(
                        float(result.design_space.lower[1]),
                        float(result.design_space.upper[1]),
                    )
                    plot_axis.set_zlim(
                        float(result.design_space.lower[2]),
                        float(result.design_space.upper[2]),
                    )
                    axis.set_xlabel("x_1")
                    axis.set_ylabel("x_2")
                    axis.set_zlabel("x_3")
                axis.grid(True, alpha=0.2)
                axis.set_title(f"Iteration {record.iteration}; Measure {measure_index + 1}")
        return tuple(figures)
    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise
