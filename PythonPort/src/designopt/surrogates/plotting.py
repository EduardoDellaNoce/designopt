"""Visualization helpers for surrogate data and validation results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from designopt.surrogates.models import SurrogateModel
from designopt.surrogates.validation import CrossValidationResult


def _matrix(value: object, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{name} must be a one- or two-dimensional array")
    return array


def _names(values: Sequence[str] | None, count: int, prefix: str) -> tuple[str, ...]:
    if values is None:
        return tuple(f"{prefix} {index + 1}" for index in range(count))
    names = tuple(values)
    if len(names) != count:
        raise ValueError(f"{prefix.lower()} names must match the number of columns")
    return names


def plot_data_scatter_full(
    design_samples: object,
    measures: object,
    *,
    skip_lower_triangle: bool = True,
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    scatter_options: dict[str, object] | None = None,
) -> Figure:
    """Plot every design-variable/measure pair in a compact scatter matrix."""

    designs = _matrix(design_samples, "design_samples")
    outputs = _matrix(measures, "measures")
    if designs.shape[0] != outputs.shape[0]:
        raise ValueError("design samples and measures must have matching rows")
    x_names = _names(design_variable_names, designs.shape[1], "Design variable")
    y_names = _names(measure_names, outputs.shape[1], "Measure")
    data = np.column_stack((designs, outputs))
    names = (*x_names, *y_names)
    grid_size = data.shape[1] - int(skip_lower_triangle)
    figure, axes = plt.subplots(
        grid_size,
        grid_size,
        squeeze=False,
        layout="constrained",
    )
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
            axis = axes[row, column]
            axis.scatter(data[:, x_index], data[:, y_index], **options)
            axis.set_xlabel(names[x_index])
            axis.set_ylabel(names[y_index])
            axis.grid(True, alpha=0.2)
    for axis in axes.flat:
        if not axis.has_data():
            axis.set_visible(False)
    return figure


def plot_cross_validation_predictions(
    result: CrossValidationResult,
    *,
    measure_names: Sequence[str] | None = None,
    show_reference_line: bool = True,
    scatter_options: dict[str, object] | None = None,
    reference_line_options: dict[str, object] | None = None,
) -> Figure:
    """Compare observed and held-out predictions for every output measure."""

    truth = _matrix(result.true_measures, "true_measures")
    predictions = _matrix(result.predictions, "predictions")
    names = _names(measure_names, truth.shape[1], "Measure")
    figure, axes = plt.subplots(1, truth.shape[1], squeeze=False, layout="constrained")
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


def plot_surrogate_sections(
    model: SurrogateModel,
    *,
    interpolation_points: int = 100,
    design_variable_names: Sequence[str] | None = None,
    measure_names: Sequence[str] | None = None,
    line_options: dict[str, object] | None = None,
) -> Figure:
    """Plot one-variable sections through the training-data centroid."""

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
        prediction = model.predict(query).mean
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
