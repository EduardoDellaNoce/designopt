"""Matplotlib primitives for solution-space results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from designopt.plotting.boxes import plot_box as plot_box
from designopt.plotting.boxes import plot_intervals as plot_intervals

from .box import postprocess_box
from .component import postprocess_components
from .evaluation import DesignEvaluator, evaluate, label_evaluation
from .models import (
    Box,
    BoxOptimizationResult,
    BoxRunMetrics,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    FloatArray,
    RequirementSpace,
)
from .regions import CandidateRegion


def _slice_coordinates(
    region: CandidateRegion,
    plot_dimension: int,
    fixed_variables: object | None,
) -> tuple[tuple[int, ...], FloatArray]:
    dimension = region.bounds.dimension
    if fixed_variables is None:
        if dimension != plot_dimension:
            raise ValueError(
                f"a {plot_dimension}D plot of a {dimension}D region requires fixed_variables"
            )
        return tuple(range(dimension)), np.full(dimension, np.nan)
    fixed = np.asarray(fixed_variables, dtype=float).reshape(-1)
    if fixed.shape != (dimension,):
        raise ValueError("fixed_variables must have one value per region dimension")
    free = tuple(int(index) for index in np.flatnonzero(np.isnan(fixed)))
    if len(free) != plot_dimension:
        raise ValueError(f"fixed_variables must leave exactly {plot_dimension} NaN entries")
    fixed_indices = np.flatnonzero(~np.isnan(fixed))
    if np.any(~np.isfinite(fixed[fixed_indices])) or np.any(
        (fixed[fixed_indices] < region.bounds.lower[fixed_indices])
        | (fixed[fixed_indices] > region.bounds.upper[fixed_indices])
    ):
        raise ValueError("fixed variable values must be finite and inside region bounds")
    return free, fixed


def _grid_axis(lower: float, upper: float, step_size: float) -> FloatArray:
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    segments = max(1, int(np.ceil(1.0 / step_size)))
    return np.linspace(lower, upper, segments + 1)


def _complete_slice(
    coordinates: Sequence[FloatArray],
    free: tuple[int, ...],
    fixed: FloatArray,
) -> FloatArray:
    count = coordinates[0].size
    complete = np.tile(fixed, (count, 1))
    for values, index in zip(coordinates, free, strict=True):
        complete[:, index] = values
    return complete


def plot_candidate_space_1d(
    axes: Axes,
    region: CandidateRegion,
    *,
    step_size: float = 0.001,
    fixed_variables: object | None = None,
    y_value: float = 0.0,
    **kwargs: object,
) -> tuple[object, ...]:
    """Plot all connected intervals in a one-dimensional candidate-space slice."""

    free, fixed = _slice_coordinates(region, 1, fixed_variables)
    index = free[0]
    values = _grid_axis(region.bounds.lower[index], region.bounds.upper[index], step_size)
    points = _complete_slice((values,), free, fixed)
    inside = region.classify(points).is_inside
    transitions = np.diff(np.pad(inside.astype(int), (1, 1)))
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1) - 1
    style = {"color": "black", "linewidth": 2.0, **cast(dict[str, Any], kwargs)}
    return tuple(
        axes.plot(
            [values[start], values[stop]],
            [y_value, y_value],
            **style,
        )[0]
        for start, stop in zip(starts, stops, strict=True)
    )


def plot_candidate_space_2d(
    axes: Axes,
    region: CandidateRegion,
    *,
    step_size: float = 0.001,
    fixed_variables: object | None = None,
    **kwargs: object,
) -> object:
    """Plot the zero boundary of a two-dimensional candidate-space slice."""

    free, fixed = _slice_coordinates(region, 2, fixed_variables)
    x = _grid_axis(region.bounds.lower[free[0]], region.bounds.upper[free[0]], step_size)
    y = _grid_axis(region.bounds.lower[free[1]], region.bounds.upper[free[1]], step_size)
    x_grid, y_grid = np.meshgrid(x, y)
    points = _complete_slice((x_grid.ravel(), y_grid.ravel()), free, fixed)
    inside = region.classify(points).is_inside.reshape(x_grid.shape)
    style = cast(dict[str, Any], kwargs)
    if np.all(inside):
        return plot_box(
            axes,
            Box(
                region.bounds.lower[np.asarray(free)],
                region.bounds.upper[np.asarray(free)],
            ),
            **style,
        )
    return axes.contour(x_grid, y_grid, inside.astype(float), levels=[0.5], **style)


def plot_candidate_space_3d(
    axes: Axes,
    region: CandidateRegion,
    *,
    step_size: float = 0.01,
    fixed_variables: object | None = None,
    **kwargs: object,
) -> tuple[object, ...]:
    """Plot a voxelized boundary of a three-dimensional candidate-space slice."""

    free, fixed = _slice_coordinates(region, 3, fixed_variables)
    axes_values = tuple(
        _grid_axis(region.bounds.lower[index], region.bounds.upper[index], step_size)
        for index in free
    )
    centers = tuple((values[:-1] + values[1:]) / 2 for values in axes_values)
    grids = np.meshgrid(*centers, indexing="ij")
    points = _complete_slice(tuple(grid.ravel() for grid in grids), free, fixed)
    inside = region.classify(points).is_inside.reshape(grids[0].shape)

    edge_grids = np.meshgrid(*axes_values, indexing="ij")
    style = cast(dict[str, Any], kwargs)
    style.setdefault("facecolors", "C0")
    style.setdefault("edgecolor", "none")
    style.setdefault("alpha", 0.25)
    artists = cast(Any, axes).voxels(
        *edge_grids,
        inside,
        **style,
    )
    return tuple(artists.values())


def plot_region(
    axes: Axes,
    region: CandidateRegion,
    *,
    dimensions: tuple[int, ...] | None = None,
    fixed_variables: object | None = None,
    step_size: float | None = None,
    **kwargs: object,
) -> object:
    """Plot a one-, two-, or three-dimensional candidate-space slice."""

    if dimensions is not None:
        fixed = np.full(region.bounds.dimension, np.nan)
        fixed_indices = sorted(set(range(region.bounds.dimension)) - set(dimensions))
        if fixed_variables is None and fixed_indices:
            center = (region.bounds.lower + region.bounds.upper) / 2
            fixed[fixed_indices] = center[fixed_indices]
        elif fixed_variables is not None:
            supplied = np.asarray(fixed_variables, dtype=float).reshape(-1)
            if supplied.shape == (region.bounds.dimension,):
                fixed = supplied
            elif supplied.shape == (len(fixed_indices),):
                fixed[fixed_indices] = supplied
            else:
                raise ValueError("fixed_variables has an incompatible size")
        fixed_variables = fixed
        plot_dimension = len(dimensions)
    else:
        plot_dimension = (
            region.bounds.dimension
            if fixed_variables is None
            else int(np.count_nonzero(np.isnan(np.asarray(fixed_variables, dtype=float))))
        )
    if plot_dimension == 1:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_1d(
            axes,
            region,
            step_size=0.001 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            **style,
        )
    if plot_dimension == 2:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_2d(
            axes,
            region,
            step_size=0.001 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            **style,
        )
    if plot_dimension == 3:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_3d(
            axes,
            region,
            step_size=0.01 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            **style,
        )
    raise ValueError("candidate-space plotting supports one to three free dimensions")


@dataclass(frozen=True, slots=True)
class ProjectionEvaluation:
    """Evaluated samples and labels for one two-variable projection."""

    dimensions: tuple[int, int]
    samples: FloatArray
    score: FloatArray
    is_good: np.ndarray
    is_feasible: np.ndarray


def evaluate_selective_projection(
    evaluator: DesignEvaluator,
    solution_box: Box,
    design_space: Box,
    *,
    desired_pairs: tuple[tuple[int, int], ...] | None = None,
    number_samples: int = 3_000,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    rng: np.random.Generator | None = None,
) -> tuple[ProjectionEvaluation, ...]:
    """Evaluate selected two-variable projections around a solution box."""

    generator = np.random.default_rng() if rng is None else rng
    pairs = (
        tuple(combinations(range(design_space.dimension), 2))
        if desired_pairs is None
        else desired_pairs
    )
    output: list[ProjectionEvaluation] = []
    for pair in pairs:
        samples = generator.uniform(
            solution_box.lower,
            solution_box.upper,
            (number_samples, design_space.dimension),
        )
        samples[:, pair[0]] = generator.uniform(
            design_space.lower[pair[0]], design_space.upper[pair[0]], number_samples
        )
        samples[:, pair[1]] = generator.uniform(
            design_space.lower[pair[1]], design_space.upper[pair[1]], number_samples
        )
        labels = label_evaluation(evaluate(evaluator, samples), requirement_space)
        output.append(
            ProjectionEvaluation(
                pair,
                samples,
                labels.score,
                labels.is_good_performance,
                labels.is_physically_feasible,
            )
        )
    return tuple(output)


def plot_projection(axes: Axes, projection: ProjectionEvaluation) -> tuple[PathCollection, ...]:
    """Plot bad, infeasible, and acceptable samples for one projection."""

    x, y = projection.dimensions
    bad = ~projection.is_good
    infeasible = ~projection.is_feasible
    good = projection.is_good & projection.is_feasible
    return (
        axes.scatter(
            projection.samples[bad, x],
            projection.samples[bad, y],
            c="C3",
            s=8,
            label="bad",
        ),
        axes.scatter(
            projection.samples[infeasible, x],
            projection.samples[infeasible, y],
            c="0.6",
            s=8,
            label="infeasible",
        ),
        axes.scatter(
            projection.samples[good, x],
            projection.samples[good, y],
            c="C2",
            s=8,
            label="good",
        ),
    )


def plot_selective_projection(
    evaluator: DesignEvaluator,
    solution_box: Box,
    design_space: Box,
    *,
    desired_pairs: tuple[tuple[int, int], ...] | None = None,
    number_samples: int = 3_000,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    rng: np.random.Generator | None = None,
    columns: int = 2,
    figure_options: Mapping[str, Any] | None = None,
) -> tuple[Figure, tuple[ProjectionEvaluation, ...]]:
    """Evaluate and plot every requested two-variable design-space projection."""

    projections = evaluate_selective_projection(
        evaluator,
        solution_box,
        design_space,
        desired_pairs=desired_pairs,
        number_samples=number_samples,
        requirement_space=requirement_space,
        rng=rng,
    )
    if not projections:
        raise ValueError("at least one projection pair is required")
    if not isinstance(columns, int) or isinstance(columns, bool) or columns <= 0:
        raise ValueError("columns must be a positive integer")
    rows = int(np.ceil(len(projections) / columns))
    figure, axes_array = plt.subplots(
        rows,
        columns,
        squeeze=False,
        **({} if figure_options is None else figure_options),
    )
    for axes, projection in zip(axes_array.flat, projections, strict=False):
        plot_projection(axes, projection)
        first, second = projection.dimensions
        axes.set(
            xlabel=f"x{first}",
            ylabel=f"x{second}",
            xlim=(design_space.lower[first], design_space.upper[first]),
            ylim=(design_space.lower[second], design_space.upper[second]),
        )
        axes.grid(visible=True, which="both", alpha=0.25)
    for axes in axes_array.flat[len(projections) :]:
        axes.remove()
    return figure, projections


def _plot_design_box_dimension(
    axes: Axes,
    box: object,
    dimensions: tuple[int, ...],
    *,
    color: str | None,
    alpha: float,
    line_width: float,
    artist_options: Mapping[str, Any] | None,
) -> tuple[object, ...]:
    return cast(
        tuple[object, ...],
        plot_box(
            axes,
            box,
            color=color,
            alpha=alpha,
            line_width=line_width,
            dimensions=dimensions,
            **({} if artist_options is None else artist_options),
        ),
    )


def plot_design_box_1d(
    axes: Axes,
    box: object,
    *,
    color: str | None = None,
    alpha: float = 0.0,
    line_width: float = 2.0,
    artist_options: Mapping[str, Any] | None = None,
) -> tuple[object, ...]:
    """Plot a one-dimensional box through the canonical box renderer."""

    return _plot_design_box_dimension(
        axes,
        box,
        (0,),
        color=color,
        alpha=alpha,
        line_width=line_width,
        artist_options=artist_options,
    )


def plot_design_box_2d(
    axes: Axes,
    box: object,
    *,
    color: str | None = None,
    alpha: float = 0.0,
    line_width: float = 2.0,
    artist_options: Mapping[str, Any] | None = None,
) -> tuple[object, ...]:
    """Plot a two-dimensional box through the canonical box renderer."""

    return _plot_design_box_dimension(
        axes,
        box,
        (0, 1),
        color=color,
        alpha=alpha,
        line_width=line_width,
        artist_options=artist_options,
    )


def plot_design_box_3d(
    axes: Axes,
    box: object,
    *,
    color: str | None = None,
    alpha: float = 0.0,
    line_width: float = 2.0,
    artist_options: Mapping[str, Any] | None = None,
) -> tuple[object, ...]:
    """Plot a three-dimensional box through the canonical box renderer."""

    return _plot_design_box_dimension(
        axes,
        box,
        (0, 1, 2),
        color=color,
        alpha=alpha,
        line_width=line_width,
        artist_options=artist_options,
    )


def plot_box_metrics(
    result: BoxOptimizationResult | BoxRunMetrics,
    *,
    line_options: Mapping[str, Any] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a compact, reusable box-optimization metrics dashboard."""

    metrics = result if isinstance(result, BoxRunMetrics) else postprocess_box(result)
    options = {} if line_options is None else dict(line_options)
    figure, axes = plt.subplots(2, 2, squeeze=False)
    x = metrics.cumulative_evaluations
    axes[0, 0].plot(x, metrics.normalized_measure, **options)
    axes[0, 0].set_ylabel("normalized measure")
    axes[0, 1].plot(x, metrics.purity, **options)
    axes[0, 1].set_ylabel("purity")
    axes[1, 0].plot(x, metrics.growth_rate, **options)
    axes[1, 0].set_ylabel("growth rate")
    axes[1, 1].plot(x, metrics.cumulative_time, **options)
    axes[1, 1].set_ylabel("elapsed time")
    for axis in axes.flat:
        axis.set_xlabel("evaluations")
    return figure, axes


def plot_component_metrics(
    result: ComponentOptimizationResult | ComponentRunMetrics,
    *,
    line_options: Mapping[str, Any] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a compact component-optimization metrics dashboard."""

    metrics = (
        result if isinstance(result, ComponentRunMetrics) else postprocess_components(result)
    )
    options = {} if line_options is None else dict(line_options)
    figure, axes = plt.subplots(2, 3, squeeze=False)
    x = metrics.cumulative_evaluations
    axes[0, 0].plot(x, metrics.normalized_measure, **options)
    axes[0, 0].set_ylabel("normalized measure")
    axes[0, 1].plot(x, metrics.purity, **options)
    axes[0, 1].set_ylabel("purity")
    axes[0, 2].plot(x, metrics.growth_rate, **options)
    axes[0, 2].set_ylabel("growth rate")
    axes[1, 0].plot(x, metrics.padding_ratio, **options)
    axes[1, 0].set_ylabel("padding ratio")
    axes[1, 1].plot(x, metrics.shape_samples, **options)
    axes[1, 1].set_ylabel("shape samples")
    axes[1, 2].plot(x, metrics.cumulative_time, **options)
    axes[1, 2].set_ylabel("elapsed time")
    for axis in axes.flat:
        axis.set_xlabel("evaluations")
    return figure, axes


def _selected_indices(
    selected: Sequence[int] | None,
    count: int,
    name: str,
) -> tuple[int, ...]:
    indices = tuple(range(count)) if selected is None else tuple(selected)
    if len(set(indices)) != len(indices) or any(index < 0 or index >= count for index in indices):
        raise ValueError(f"{name} must contain unique valid zero-based indices")
    return indices


def plot_component_evolution(
    result: ComponentOptimizationResult,
    *,
    component_indices: Sequence[int] | None = None,
    iteration_indices: Sequence[int] | None = None,
    grid_style: str = "both",
    plot_title: bool = True,
    plot_legend: bool = True,
    variable_names: Sequence[str] | None = None,
    plot_evaluated_points: bool = True,
    acceptable_points_color: object = "C2",
    unacceptable_points_color: object = "C3",
    scatter_point_size: float = 40.0,
    scatter_options: Mapping[str, Any] | None = None,
    initial_options: Mapping[str, Any] | None = None,
    grown_options: Mapping[str, Any] | None = None,
    trimmed_options: Mapping[str, Any] | None = None,
    save_folder: str | Path | None = None,
    close_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
) -> tuple[Figure, ...]:
    """Plot retained initial, grown, and trimmed component states by iteration."""

    if grid_style not in {"major", "minor", "both"}:
        raise ValueError("grid_style must be major, minor, or both")
    if not np.isfinite(scatter_point_size) or scatter_point_size <= 0:
        raise ValueError("scatter_point_size must be finite and positive")
    components = _selected_indices(
        component_indices,
        len(result.component_indices),
        "component_indices",
    )
    iterations = _selected_indices(
        iteration_indices,
        len(result.iterations),
        "iteration_indices",
    )
    folder = None if save_folder is None else Path(save_folder)
    save_style = {} if save_options is None else dict(save_options)
    point_style = {} if scatter_options is None else dict(scatter_options)
    figures: list[Figure] = []
    for component in components:
        dimensions = result.component_indices[component]
        count = dimensions.size
        if count not in {1, 2, 3}:
            raise ValueError("component evolution plotting supports one to three dimensions")
        labels = (
            tuple(f"x{index}" for index in dimensions)
            if variable_names is None
            else tuple(variable_names[index] for index in dimensions)
        )
        for iteration in iterations:
            record = result.iterations[iteration]
            subplot = {"projection": "3d"} if count == 3 else {}
            figure, axes = plt.subplots(subplot_kw=subplot)
            states: tuple[tuple[str, object | None, Mapping[str, Any] | None], ...] = (
                (
                    "initial",
                    None
                    if iteration == 0
                    else result.iterations[iteration - 1].candidate_regions_after_trim,
                    initial_options,
                ),
                ("grown", record.candidate_regions_before_trim, grown_options),
                ("trimmed", record.candidate_regions_after_trim, trimmed_options),
            )
            for name, regions, supplied in states:
                if regions is None:
                    continue
                style = {} if supplied is None else dict(supplied)
                style.setdefault("label", name)
                plot_region(
                    axes,
                    cast(CandidateRegion, cast(tuple[object, ...], regions)[component]),
                    **style,
                )
            if (
                plot_evaluated_points
                and record.evaluated_samples is not None
                and record.labels is not None
            ):
                samples = record.evaluated_samples[:, dimensions]
                acceptable = record.labels.is_acceptable
                for mask, color, name in (
                    (acceptable, acceptable_points_color, "acceptable"),
                    (~acceptable, unacceptable_points_color, "unacceptable"),
                ):
                    values = samples[mask]
                    if values.size == 0:
                        continue
                    style = {"s": scatter_point_size, "c": color, "label": name, **point_style}
                    if count == 1:
                        axes.scatter(values[:, 0], np.zeros(values.shape[0]), **style)
                    else:
                        axes.scatter(*values.T, **style)
            bounds = result.design_space
            axes.set_xlim(bounds.lower[dimensions[0]], bounds.upper[dimensions[0]])
            axes.set_xlabel(labels[0])
            if count >= 2:
                axes.set_ylim(bounds.lower[dimensions[1]], bounds.upper[dimensions[1]])
                axes.set_ylabel(labels[1])
            if count == 3:
                cast(Any, axes).set_zlim(
                    bounds.lower[dimensions[2]],
                    bounds.upper[dimensions[2]],
                )
                cast(Any, axes).set_zlabel(labels[2])
            axes.grid(
                visible=True,
                which=cast(Literal["major", "minor", "both"], grid_style),
                alpha=0.25,
            )
            if plot_title:
                axes.set_title(
                    f"component {component} - {record.phase.value} - iteration {iteration}"
                )
            if plot_legend:
                axes.legend()
            figures.append(figure)
            if folder is not None:
                output = folder / f"Component{component}" / f"Iteration{iteration}.png"
                output.parent.mkdir(parents=True, exist_ok=True)
                figure.savefig(output, **save_style)
                if close_after_saving:
                    plt.close(figure)
    return tuple(figures)
