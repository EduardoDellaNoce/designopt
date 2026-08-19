"""Matplotlib primitives for solution-space geometry and optimization results.

Functions draw into caller-owned Matplotlib axes and do not call ``show``.
Design arrays are sample major, projection indices are zero based, and only
one-, two-, and three-dimensional views are rendered.  Labels and units remain
caller supplied because numerical design coordinates do not carry units.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from designopt.core import BottomUpMapping
from designopt.sso.box_plotting import plot_box as plot_box
from designopt.sso.box_plotting import plot_intervals as plot_intervals
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from .box import postprocess_box
from .component import postprocess_components
from .evaluation import DesignEvaluator, MappingEvaluator, evaluate, label_evaluation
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
    """Build free-coordinate indices and fixed values for a region slice."""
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
    """Return an inclusive regular grid over an interval."""
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    segments = max(1, int(np.ceil(1.0 / step_size)))
    return np.linspace(lower, upper, segments + 1)


def _complete_slice(
    coordinates: Sequence[FloatArray],
    free: tuple[int, ...],
    fixed: FloatArray,
) -> FloatArray:
    """Embed projected coordinates into full-dimensional fixed designs."""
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
    """Plot all connected intervals in a one-dimensional candidate-space slice.

    Parameters
    ----------
    axes : Axes
        Caller-owned Matplotlib axes to draw into.
    region : CandidateRegion
        Candidate region to query or update.
    step_size : float
        Nonnegative count controlling step size.
    fixed_variables : object | None
        Values held fixed for dimensions not shown on the one-dimensional axes.
    y_value : float
        Vertical coordinate used to display the one-dimensional region.
    **kwargs : object
        Matplotlib line properties for every connected interval; supplied
        values override the default black color and two-point line width.

    Returns
    -------
    tuple[object, ...]
        Matplotlib artists representing the region and its retained evidence.
    """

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
    """Plot the zero boundary of a two-dimensional candidate-space slice.

    Parameters
    ----------
    axes : Axes
        Caller-owned Matplotlib axes to draw into.
    region : CandidateRegion
        Candidate region to query or update.
    step_size : float
        Nonnegative count controlling step size.
    fixed_variables : object | None
        Values held fixed for dimensions not shown on the two-dimensional axes.
    **kwargs : object
        Matplotlib contour properties, or box-artist properties when the whole
        sampled slice lies inside the candidate region.

    Returns
    -------
    object
        Axes containing the two-dimensional candidate-region rendering.
    """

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
    """Plot a voxelized boundary of a three-dimensional candidate-space slice.

    Parameters
    ----------
    axes : Axes
        Caller-owned Matplotlib axes to draw into.
    region : CandidateRegion
        Candidate region to query or update.
    step_size : float
        Nonnegative count controlling step size.
    fixed_variables : object | None
        Values held fixed for dimensions not shown on the three-dimensional axes.
    **kwargs : object
        Matplotlib voxel properties. Supplied face color, edge color, or alpha
        overrides the translucent candidate-region defaults.

    Returns
    -------
    tuple[object, ...]
        Matplotlib artists representing the three-dimensional region and evidence.
    """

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
    """Plot a one-, two-, or three-dimensional candidate-space slice.

    Parameters
    ----------
    axes : Axes
        Caller-owned Matplotlib axes to draw into.
    region : CandidateRegion
        Candidate region to query or update.
    dimensions : tuple[int, ...] | None
        Nonnegative count controlling dimensions.
    fixed_variables : object | None
        Values held fixed for dimensions omitted from the selected projection.
    step_size : float | None
        Nonnegative count controlling step size.
    **kwargs : object
        Artist properties forwarded unchanged to the selected one-, two-, or
        three-dimensional candidate-space renderer.

    Returns
    -------
    object
        Axes containing the region projection selected by its dimension.
    """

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
    """Evaluated samples, deficits, and labels for one two-variable projection.

    ``samples`` is sample major; deficit matrices share its row count and label
    arrays have shape ``(n_samples,)``.

    Attributes
    ----------
    dimensions : tuple[int, int]
        Nonnegative count controlling dimensions.
    samples : FloatArray
        Sample-major values; rows index designs or observations.
    score : FloatArray
        Scalar or row-aligned ranking score.
    is_good : np.ndarray
        Boolean state or row-aligned classification mask.
    is_feasible : np.ndarray
        Boolean state or row-aligned classification mask.
    requirement_violated : np.ndarray
        One-based performance-requirement index assigned to each unacceptable
        sample; zero marks rows with no selected performance violation.
    design_space : Box
        Axis-aligned lower/upper design bounds.
    solution_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    """

    dimensions: tuple[int, int]
    samples: FloatArray
    score: FloatArray
    is_good: np.ndarray
    is_feasible: np.ndarray
    requirement_violated: np.ndarray
    design_space: Box
    solution_box: Box


def evaluate_selective_projection(
    evaluator: DesignEvaluator | BottomUpMapping,
    solution_box: Box,
    design_space: Box,
    *,
    desired_pairs: tuple[tuple[int, int], ...] | None = None,
    number_samples: int = 3_000,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    rng: np.random.Generator | None = None,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    performance_active: object | None = None,
    physical_feasibility_active: object | None = None,
    performance_measure_lower_limit: float | FloatArray | None = None,
    performance_measure_upper_limit: float | FloatArray | None = None,
    physical_feasibility_lower_limit: float | FloatArray = -np.inf,
    physical_feasibility_upper_limit: float | FloatArray = 0.0,
) -> tuple[ProjectionEvaluation, ...]:
    """Evaluate selected projections with configurable sampling and requirement masks.

    Parameters
    ----------
    evaluator : DesignEvaluator | BottomUpMapping
        Evaluator or callable following the sample-major evaluation contract.
    solution_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    design_space : Box
        Axis-aligned lower/upper design bounds.
    desired_pairs : tuple[tuple[int, int], ...] | None
        Zero-based design-variable pairs selected for projection plots.
    number_samples : int
        Positive number of full-dimensional designs generated independently
        for each selected variable pair.
    requirement_space : RequirementSpace
        Policy used to combine performance and feasibility labels.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations.
    sampling_method : Callable[..., object] | None
        Optional projection sampler; ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded only to the configured sampler.
    marker_colors_criterion : Literal['worst', 'random']
        Matplotlib-compatible color value or aligned color sequence.
    performance_active : object | None
        Boolean vector selecting performance-deficit columns for acceptable
        labels and violation indices; ``None`` selects every column.
    physical_feasibility_active : object | None
        Boolean vector selecting physical-deficit columns for feasibility
        labels; ``None`` selects every column.
    performance_measure_lower_limit : float | FloatArray | None
        Lower limit, scalar or broadcast-compatible array.
    performance_measure_upper_limit : float | FloatArray | None
        Upper limit, scalar or broadcast-compatible array.
    physical_feasibility_lower_limit : float | FloatArray
        Lower limit, scalar or broadcast-compatible array.
    physical_feasibility_upper_limit : float | FloatArray
        Upper limit, scalar or broadcast-compatible array.

    Returns
    -------
    tuple[ProjectionEvaluation, ...]
        Evaluated projection samples and row-aligned diagnostics.
    """

    generator = np.random.default_rng() if rng is None else rng
    pairs = (
        tuple(combinations(range(design_space.dimension), 2))
        if desired_pairs is None
        else desired_pairs
    )
    if (
        isinstance(number_samples, bool)
        or not isinstance(number_samples, int)
        or number_samples < 1
    ):
        raise ValueError("number_samples must be a positive integer")
    if marker_colors_criterion not in {"worst", "random"}:
        raise ValueError("marker_colors_criterion must be 'worst' or 'random'")
    for pair in pairs:
        if (
            len(pair) != 2
            or pair[0] == pair[1]
            or min(pair) < 0
            or max(pair) >= design_space.dimension
        ):
            raise ValueError("desired_pairs must contain distinct valid zero-based indices")
    option_values = {} if sampling_options is None else dict(sampling_options)
    effective_evaluator = cast(DesignEvaluator, evaluator)
    if hasattr(evaluator, "response"):
        if performance_measure_lower_limit is None or performance_measure_upper_limit is None:
            raise ValueError(
                "performance measure limits are required when evaluator is a bottom-up mapping"
            )
        effective_evaluator = MappingEvaluator(
            cast(BottomUpMapping, evaluator),
            performance_lower=performance_measure_lower_limit,
            performance_upper=performance_measure_upper_limit,
            physical_lower=physical_feasibility_lower_limit,
            physical_upper=physical_feasibility_upper_limit,
        )
    output: list[ProjectionEvaluation] = []
    for pair in pairs:
        lower = solution_box.lower.copy()
        upper = solution_box.upper.copy()
        lower[list(pair)] = design_space.lower[list(pair)]
        upper[list(pair)] = design_space.upper[list(pair)]
        projection_box = Box(lower, upper)
        if sampling_method is None:
            samples = generator.uniform(lower, upper, (number_samples, design_space.dimension))
        else:
            samples = np.asarray(
                sampling_method(projection_box, number_samples, rng=generator, **option_values),
                dtype=np.float64,
            )
        if samples.shape != (number_samples, design_space.dimension) or np.any(
            ~np.isfinite(samples)
        ):
            raise ValueError("sampling_method must return the requested finite sample-major array")
        evaluation = evaluate(effective_evaluator, samples)
        labels = label_evaluation(evaluation, requirement_space)
        performance = np.asarray(evaluation.performance_deficit, dtype=np.float64)
        physical = np.asarray(evaluation.physical_feasibility_deficit, dtype=np.float64)
        performance_mask = _active_requirement_mask(
            performance_active,
            performance.shape[1],
            "performance_active",
        )
        physical_mask = _active_requirement_mask(
            physical_feasibility_active,
            physical.shape[1],
            "physical_feasibility_active",
        )
        active_performance = performance.copy()
        active_performance[:, ~performance_mask] = 0.0
        active_physical = physical.copy()
        active_physical[:, ~physical_mask] = 0.0
        is_good = np.all(active_performance <= 0.0, axis=1)
        is_feasible = np.all(active_physical <= 0.0, axis=1)
        requirement_violated = np.zeros(number_samples, dtype=np.int64)
        bad_indices = np.flatnonzero(~is_good)
        if bad_indices.size:
            if marker_colors_criterion == "worst":
                requirement_violated[bad_indices] = (
                    np.argmax(active_performance[bad_indices], axis=1) + 1
                )
            else:
                for index in bad_indices:
                    violated = np.flatnonzero(active_performance[index] > 0.0)
                    requirement_violated[index] = int(generator.choice(violated)) + 1
        output.append(
            ProjectionEvaluation(
                pair,
                samples,
                labels.score,
                is_good,
                is_feasible,
                requirement_violated,
                design_space,
                solution_box,
            )
        )
    return tuple(output)


def _active_requirement_mask(value: object | None, size: int, name: str) -> np.ndarray:
    """Validate one optional active-requirement mask."""

    if value is None:
        return np.ones(size, dtype=bool)
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != (size,):
        raise ValueError(f"{name} must be a boolean vector matching the deficit columns")
    return np.asarray(mask, dtype=bool)


def plot_projection(
    axes: Axes,
    projection: ProjectionEvaluation,
    *,
    axes_labels: tuple[str, str] | None = None,
    requirement_colors: Sequence[object] | object = "C3",
    plot_intervals: bool = True,
    good_options: Mapping[str, Any] | None = None,
    bad_options: Mapping[str, Any] | None = None,
    infeasible_options: Mapping[str, Any] | None = None,
    interval_options: Mapping[str, Any] | None = None,
    box_options: Mapping[str, Any] | None = None,
    axis_label_options: Mapping[str, Any] | None = None,
    fix_navigation: bool = True,
) -> tuple[PathCollection, ...]:
    """Plot requirement-specific, infeasible, and acceptable projection samples.

    Parameters
    ----------
    axes : Axes
        Caller-owned Matplotlib axes to draw into.
    projection : ProjectionEvaluation
        Evaluated two-variable projection to render.
    axes_labels : tuple[str, str] | None
        Display labels aligned with the corresponding axes labels entries.
    requirement_colors : Sequence[object] | object
        Matplotlib-compatible color value or aligned color sequence.
    plot_intervals : bool
        Draw vertical and horizontal guides at the projected solution-box
        lower and upper limits.
    good_options : Mapping[str, Any] | None
        Matplotlib keyword options for acceptable projection points.
    bad_options : Mapping[str, Any] | None
        Matplotlib keyword options for unacceptable projection points.
    infeasible_options : Mapping[str, Any] | None
        Matplotlib keyword options for physically infeasible points.
    interval_options : Mapping[str, Any] | None
        Matplotlib keyword options for requirement-limit guides.
    box_options : Mapping[str, Any] | None
        Matplotlib keyword options applied to box geometry or metrics.
    axis_label_options : Mapping[str, Any] | None
        Matplotlib keyword options for projection axis labels.
    fix_navigation : bool
        Disable pan and zoom navigation on ``axes`` after rendering.

    Returns
    -------
    tuple[PathCollection, ...]
        Scatter collections for each plotted classification category.
    """

    x, y = projection.dimensions
    infeasible = ~projection.is_feasible
    good = projection.is_good & projection.is_feasible
    artists: list[PathCollection] = []
    infeasible_style = {"c": "0.6", "s": 24, "marker": "o", "label": "infeasible"}
    infeasible_style.update({} if infeasible_options is None else infeasible_options)
    artists.append(
        cast(Any, axes).scatter(
            projection.samples[infeasible, x],
            projection.samples[infeasible, y],
            **infeasible_style,
        )
    )
    violated = projection.requirement_violated
    number_requirements = int(np.max(violated, initial=0))
    colors = (
        tuple(requirement_colors)
        if isinstance(requirement_colors, Sequence) and not isinstance(requirement_colors, str)
        else (requirement_colors,)
    )
    bad_style = {"s": 24, "marker": "x"}
    bad_style.update({} if bad_options is None else bad_options)
    for requirement in range(1, number_requirements + 1):
        mask = violated == requirement
        style: dict[str, Any] = {
            "c": colors[min(requirement - 1, len(colors) - 1)],
            "label": f"requirement {requirement}",
            **bad_style,
        }
        artists.append(
            cast(Any, axes).scatter(
                projection.samples[mask, x],
                projection.samples[mask, y],
                **style,
            )
        )
    good_style = {"c": "C2", "s": 18, "marker": ".", "label": "good"}
    good_style.update({} if good_options is None else good_options)
    artists.append(
        cast(Any, axes).scatter(
            projection.samples[good, x],
            projection.samples[good, y],
            **good_style,
        )
    )
    axes.set_xlim(projection.design_space.lower[x], projection.design_space.upper[x])
    axes.set_ylim(projection.design_space.lower[y], projection.design_space.upper[y])
    if axes_labels is not None:
        labels_style = {} if axis_label_options is None else dict(axis_label_options)
        axes.set_xlabel(axes_labels[0], **labels_style)
        axes.set_ylabel(axes_labels[1], **labels_style)
    interval_style = {"linestyle": "--", "color": "black", "linewidth": 1.5}
    interval_style.update({} if interval_options is None else interval_options)
    if plot_intervals:
        for limit in (projection.solution_box.lower[x], projection.solution_box.upper[x]):
            cast(Any, axes).axvline(limit, **interval_style)
        for limit in (projection.solution_box.lower[y], projection.solution_box.upper[y]):
            cast(Any, axes).axhline(limit, **interval_style)
    plot_box(
        axes,
        Box(
            projection.solution_box.lower[[x, y]],
            projection.solution_box.upper[[x, y]],
        ),
        **({"color": "black", "line_width": 2.0} if box_options is None else box_options),
    )
    if fix_navigation:
        axes.set_navigate(False)
    axes.grid(False)
    return tuple(artists)


def plot_selective_projection(
    evaluator: DesignEvaluator | BottomUpMapping,
    solution_box: Box,
    design_space: Box,
    *,
    desired_pairs: tuple[tuple[int, int], ...] | None = None,
    number_samples: int = 3_000,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    rng: np.random.Generator | None = None,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    performance_active: object | None = None,
    physical_feasibility_active: object | None = None,
    performance_measure_lower_limit: float | FloatArray | None = None,
    performance_measure_upper_limit: float | FloatArray | None = None,
    physical_feasibility_lower_limit: float | FloatArray = -np.inf,
    physical_feasibility_upper_limit: float | FloatArray = 0.0,
    columns: int = 2,
    axes_labels: Sequence[str] | None = None,
    figure_options: Mapping[str, Any] | None = None,
    projection_options: Mapping[str, Any] | None = None,
    save_folder: str | Path | None = None,
    close_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    figure_formatter: Callable[[Figure], object] | None = None,
) -> tuple[Figure, tuple[ProjectionEvaluation, ...]]:
    """Evaluate and plot every requested two-variable design-space projection.

    Parameters
    ----------
    evaluator : DesignEvaluator | BottomUpMapping
        Evaluator or callable following the sample-major evaluation contract.
    solution_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    design_space : Box
        Axis-aligned lower/upper design bounds.
    desired_pairs : tuple[tuple[int, int], ...] | None
        Zero-based design-variable pairs selected for projection plots.
    number_samples : int
        Positive number of full-dimensional designs generated independently
        for each selected variable pair.
    requirement_space : RequirementSpace
        Policy used to combine performance and feasibility labels.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations.
    sampling_method : Callable[..., object] | None
        Optional projection sampler; ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded only to the configured sampler.
    marker_colors_criterion : Literal['worst', 'random']
        Matplotlib-compatible color value or aligned color sequence.
    performance_active : object | None
        Boolean vector selecting performance-deficit columns for acceptable
        labels and violation indices; ``None`` selects every column.
    physical_feasibility_active : object | None
        Boolean vector selecting physical-deficit columns for feasibility
        labels; ``None`` selects every column.
    performance_measure_lower_limit : float | FloatArray | None
        Lower limit, scalar or broadcast-compatible array.
    performance_measure_upper_limit : float | FloatArray | None
        Upper limit, scalar or broadcast-compatible array.
    physical_feasibility_lower_limit : float | FloatArray
        Lower limit, scalar or broadcast-compatible array.
    physical_feasibility_upper_limit : float | FloatArray
        Upper limit, scalar or broadcast-compatible array.
    columns : int
        Display labels aligned with the corresponding columns entries.
    axes_labels : Sequence[str] | None
        Display labels for every design variable, one per variable. For each selected pair, the
        two entries at the pair's variable indices are sliced and used as
        that subplot's ``xlabel``/``ylabel``, taking precedence over the
        generic ``x{i}`` fallback and over any ``axes_labels`` entry inside
        ``projection_options``.
    figure_options : Mapping[str, Any] | None
        Keyword options forwarded when creating projection figures.
    projection_options : Mapping[str, Any] | None
        Keyword options forwarded to each projection plot. An
        ``axes_labels`` entry here is honored as the axis labels for every
        subplot (unless overridden by the ``axes_labels`` parameter above)
        instead of being overwritten by the generic ``x{i}`` fallback.
    save_folder : str | Path | None
        Directory in which the projection figure is saved as
        ``SelectiveDesignSpaceProjection``; ``None`` disables saving.
    close_after_saving : bool
        Whether the figure is closed after a successful save.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    figure_formatter : Callable[[Figure], object] | None
        Callable applied to the figure before it is saved.

    Returns
    -------
    tuple[Figure, tuple[ProjectionEvaluation, ...]]
        Created figure and projection evaluations in variable-pair order.
    """

    projections = evaluate_selective_projection(
        evaluator,
        solution_box,
        design_space,
        desired_pairs=desired_pairs,
        number_samples=number_samples,
        requirement_space=requirement_space,
        rng=rng,
        sampling_method=sampling_method,
        sampling_options=sampling_options,
        marker_colors_criterion=marker_colors_criterion,
        performance_active=performance_active,
        physical_feasibility_active=physical_feasibility_active,
        performance_measure_lower_limit=performance_measure_lower_limit,
        performance_measure_upper_limit=performance_measure_upper_limit,
        physical_feasibility_lower_limit=physical_feasibility_lower_limit,
        physical_feasibility_upper_limit=physical_feasibility_upper_limit,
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
    projection_kwargs = dict({} if projection_options is None else projection_options)
    shared_axes_labels = projection_kwargs.pop("axes_labels", None)
    for axes, projection in zip(axes_array.flat, projections, strict=False):
        first, second = projection.dimensions
        if axes_labels is not None:
            pair_labels: tuple[str, str] | None = (axes_labels[first], axes_labels[second])
        elif shared_axes_labels is not None:
            pair_labels = shared_axes_labels
        else:
            pair_labels = None
        plot_projection(
            axes,
            projection,
            axes_labels=pair_labels,
            **projection_kwargs,
        )
        if pair_labels is None:
            axes.set(xlabel=f"x{first}", ylabel=f"x{second}")
        axes.set(
            xlim=(design_space.lower[first], design_space.upper[first]),
            ylim=(design_space.lower[second], design_space.upper[second]),
        )
        axes.grid(visible=True, which="both", alpha=0.25)
    for axes in axes_array.flat[len(projections) :]:
        axes.remove()
    _emit_metric_views(
        (("SelectiveDesignSpaceProjection", figure),),
        save_folder=save_folder,
        close_after_saving=close_after_saving,
        save_options=save_options,
        figure_formatter=figure_formatter,
    )
    return figure, projections


def _plot_box_dimension(
    axes: Axes,
    box: object,
    dimensions: tuple[int, ...],
    *,
    color: str | None,
    alpha: float,
    line_width: float,
    artist_options: Mapping[str, Any] | None,
) -> tuple[object, ...]:
    """Render the internal box dimension plot elements."""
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


def plot_box_metrics(
    result: BoxOptimizationResult | BoxRunMetrics,
    *,
    line_options: Mapping[str, Any] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a compact, reusable box-optimization metrics dashboard.

    Parameters
    ----------
    result : BoxOptimizationResult | BoxRunMetrics
        Box optimization history to postprocess, or precomputed cumulative
        evaluations, measure, purity, growth, and elapsed-time metrics.
    line_options : Mapping[str, Any] | None
        Matplotlib keyword options applied to plotted lines.

    Returns
    -------
    tuple[Figure, np.ndarray]
        Figure and axes array containing the box metric histories.
    """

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
    """Create a compact component-optimization metrics dashboard.

    Parameters
    ----------
    result : ComponentOptimizationResult | ComponentRunMetrics
        Component optimization history to postprocess, or precomputed
        cumulative evaluations, measure, purity, growth, padding, sampling,
        and elapsed-time metrics.
    line_options : Mapping[str, Any] | None
        Matplotlib keyword options applied to plotted lines.

    Returns
    -------
    tuple[Figure, np.ndarray]
        Figure and axes array containing component metric histories.
    """

    metrics = result if isinstance(result, ComponentRunMetrics) else postprocess_components(result)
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
    """Select selected indices using validated indices or policy options."""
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
    """Plot retained initial, grown, and trimmed component states by iteration.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Retained component indices, design-space bounds, and per-iteration
        region states, evaluated samples, and classification labels.
    component_indices : Sequence[int] | None
        Zero-based selector into the corresponding array or component sequence.
    iteration_indices : Sequence[int] | None
        Zero-based selector into the corresponding array or component sequence.
    grid_style : str
        Matplotlib line-style specification applied to the axes grid.
    plot_title : bool
        Add component index, optimization phase, and iteration number to each
        axes title.
    plot_legend : bool
        Add a legend identifying region states and any evaluated-point classes.
    variable_names : Sequence[str] | None
        Display labels aligned with the corresponding variable names entries.
    plot_evaluated_points : bool
        Scatter retained evaluated samples, split into acceptable and
        unacceptable classes, when both samples and labels are available.
    acceptable_points_color : object
        Matplotlib-compatible color value or aligned color sequence.
    unacceptable_points_color : object
        Matplotlib-compatible color value or aligned color sequence.
    scatter_point_size : float
        Nonnegative count controlling scatter point size.
    scatter_options : Mapping[str, Any] | None
        Matplotlib keyword options applied to scatter artists.
    initial_options : Mapping[str, Any] | None
        Scatter style for the iteration's initial sample rows.
    grown_options : Mapping[str, Any] | None
        Scatter style for rows added during candidate-region growth.
    trimmed_options : Mapping[str, Any] | None
        Scatter style for rows removed during trimming.
    save_folder : str | Path | None
        Directory in which figures are saved; ``None`` disables saving.
    close_after_saving : bool
        Whether figures are closed after a successful save.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation.

    Returns
    -------
    tuple[Figure, ...]
        One figure per selected iteration, in chronological order.
    """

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
