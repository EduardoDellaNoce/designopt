"""Draw solution space geometry and optimization results with Matplotlib.

Functions draw into supplied axes and do not call ``show``. Arrays contain one design sample per
row.
Projection indices are zero based. Views support one, two, or three dimensions.
The caller supplies labels and units because numeric design coordinates do not identify physical
units.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from designopt.core import BottomUpMapping, DeficitScoringPolicy
from designopt.core.arrays import ImmutableArrayRecord, as_float_array
from designopt.sso.box_plotting import plot_box as plot_box
from designopt.sso.box_plotting import plot_intervals as plot_intervals

from ._figure_export import _retain_figure
from .box import postprocess_box
from .component import postprocess_components
from .evaluation import (
    DesignEvaluator,
    MappingEvaluator,
    label_evaluation,
)
from .models import (
    Box,
    BoxOptimizationResult,
    BoxRunMetrics,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    DesignEvaluation,
    FloatArray,
    OptimizationPhase,
    ProjectionEvaluation,
    RequirementSpace,
)
from .regions import CandidateRegion


def _slice_coordinates(
    region: CandidateRegion,
    plot_dimension: int,
    fixed_variables: object | None,
    dimensions: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], FloatArray]:
    """Build free-coordinate indices and fixed values for a region slice.

    Some coordinates stay fixed while the remaining coordinates vary. This cross-section of the full
    region is a slice.
    """
    dimension = region.bounds.dimension
    if fixed_variables is None:
        if dimension != plot_dimension:
            raise ValueError(
                f"a {plot_dimension}D plot of a {dimension}D region requires fixed_variables"
            )
        return tuple(range(dimension)), np.full(dimension, np.nan)
    fixed = as_float_array(fixed_variables, name="fixed_variables").reshape(-1)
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
    if dimensions is not None:
        if len(set(dimensions)) != len(dimensions) or set(dimensions) != set(free):
            raise ValueError("dimensions must match the free coordinates in fixed_variables")
        free = tuple(dimensions)
    return free, fixed


@dataclass(frozen=True, slots=True)
class SlicePlotPolicy:
    """Bound slice grids, full design embeddings, and rendering buffers.

    Parameters
    ----------
    maximum_cells : int, default=1100000
        Maximum classified grid positions and rendered edge-grid positions.
    maximum_bytes : int, default=268435456
        Conservative total allocation estimate, including full-dimensional
        designs, mesh coordinates, classification masks and rendering buffers.
        Configured function and Matplotlib internal allocations are outside this estimate.
    classification_batch_size : int, default=10000
        Maximum designs passed to one region classification call.
    """

    maximum_cells: int = 1_100_000
    maximum_bytes: int = 256 * 1024**2
    classification_batch_size: int = 10_000

    def __post_init__(self) -> None:
        """Reject nonintegral, Boolean and nonpositive resource limits."""
        for name in ("maximum_cells", "maximum_bytes", "classification_batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


_DEFAULT_SLICE_PLOT_POLICY = SlicePlotPolicy()


def _slice_grid_size(
    dimension: int, plot_dimension: int, step_size: float, policy: SlicePlotPolicy
) -> int:
    """Check slice allocations before work starts. Use Python integer products to avoid fixed-width
    overflow.

    Parameters
    ----------
    dimension, plot_dimension : int
        Full design width and displayed coordinate count, respectively.
    step_size : float
        Positive fractional grid spacing within the conservative axis limit.
    policy : SlicePlotPolicy
        Cell, byte and classifier-batch limits.

    Returns
    -------
    int
        Inclusive axis coordinate count needed by the validated grid.

    Raises
    ------
    ValueError
        If spacing or any estimated allocation exceeds its policy.
    """
    if not isinstance(policy, SlicePlotPolicy):
        raise TypeError("allocation_policy must be SlicePlotPolicy")
    if not np.isfinite(step_size) or step_size <= 0 or 1.0 / step_size > 1_000_000:
        raise ValueError("step_size exceeds the plotting grid budget")
    segments = max(1, int(np.ceil(1.0 / step_size)))
    axis_size = segments + 1
    cells = (segments if plot_dimension == 3 else axis_size) ** plot_dimension
    edges = axis_size**plot_dimension
    if max(cells, edges) > policy.maximum_cells:
        raise ValueError("plotting grid exceeds maximum_cells")
    estimated = cells * (8 * dimension + 8 * plot_dimension + 32)
    estimated += edges * (8 * plot_dimension + 32) + axis_size * plot_dimension * 8
    if estimated > policy.maximum_bytes:
        raise ValueError("plotting grid exceeds maximum_bytes")
    return axis_size


def _classify_slice(
    region: CandidateRegion,
    coordinates: Sequence[FloatArray],
    free: tuple[int, ...],
    fixed: FloatArray,
    policy: SlicePlotPolicy,
) -> np.ndarray:
    """Classify grid coordinates in bounded full-dimensional batches.

    Parameters
    ----------
    region : CandidateRegion
        Geometry supplied function or object supplying row-aligned membership.
    coordinates : sequence of numpy.ndarray
        Equal-length flattened displayed coordinates.
    free : tuple of int
        Full-design indices occupied by the displayed coordinates.
    fixed : numpy.ndarray
        Fixed full-dimensional coordinate template.
    policy : SlicePlotPolicy
        Maximum rows in each classifier call.

    Returns
    -------
    numpy.ndarray
        Boolean membership aligned with the flattened grid.
    """
    inside = np.empty(coordinates[0].size, dtype=bool)
    for start in range(0, inside.size, policy.classification_batch_size):
        stop = min(inside.size, start + policy.classification_batch_size)
        points = _complete_slice(tuple(values[start:stop] for values in coordinates), free, fixed)
        inside[start:stop] = region.classify(points).is_inside
    return inside


def _grid_axis(lower: float, upper: float, step_size: float) -> FloatArray:
    """Return an inclusive regular grid over an interval."""
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    if 1.0 / step_size > 1_000_000:
        raise ValueError("step_size exceeds the plotting grid budget")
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
    allocation_policy: SlicePlotPolicy = _DEFAULT_SLICE_PLOT_POLICY,
    y_value: float = 0.0,
    **kwargs: object,
) -> tuple[object, ...]:
    """Plot sampled inside intervals in a one-dimensional candidate-space slice.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    region : CandidateRegion
        Candidate region whose membership is classified on the slice grid.
    step_size : float
        Positive fractional spacing limit within each coordinate span. The grid uses
        ``ceil(1 / step_size)`` equal segments, with at least one segment.
    fixed_variables : object | None
        One value per region coordinate. Use NaN for the one displayed
        coordinate and finite in-bounds values for all fixed coordinates.
        ``None`` displays the entire region when its dimension is 1.
    y_value : float
        Vertical coordinate used to display the one-dimensional region.
    allocation_policy : SlicePlotPolicy
        Grid, embedded-design byte and classification batch limits.
    **kwargs : object
        Matplotlib line properties for every sampled inside interval; supplied
        values override the default black color and two-point line width.

    Returns
    -------
    tuple[object, ...]
        Line artists for sampled inside intervals. The tuple is empty when
        no grid position is classified inside.

    Notes
    -----
    Classify an inclusive regular grid using the region's membership and tolerance rules.
    Draw each consecutive inside run from its first to its last sampled coordinate.
    These endpoints do not interpolate the true boundary. A single inside position gives
    coincident line endpoints. Features and gaps narrower than the spacing can be missed.
    Finer spacing can resolve smaller features and requires more classification work.
    """

    _slice_grid_size(region.bounds.dimension, 1, step_size, allocation_policy)
    free, fixed = _slice_coordinates(
        region, 1, fixed_variables, cast(tuple[int, ...] | None, kwargs.pop("_dimensions", None))
    )
    index = free[0]
    values = _grid_axis(region.bounds.lower[index], region.bounds.upper[index], step_size)
    inside = _classify_slice(region, (values,), free, fixed, allocation_policy)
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
    allocation_policy: SlicePlotPolicy = _DEFAULT_SLICE_PLOT_POLICY,
    **kwargs: object,
) -> object:
    """Plot a grid approximation of a two-dimensional candidate-space boundary.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    region : CandidateRegion
        Candidate region whose membership is classified on the slice grid.
    step_size : float
        Positive fractional spacing limit within each coordinate span. The grid uses
        ``ceil(1 / step_size)`` equal segments, with at least one segment.
    fixed_variables : object | None
        One value per region coordinate. Use NaN for the two displayed
        coordinates and finite in-bounds values for all fixed coordinates.
        ``None`` displays the entire region when its dimension is 2.
    allocation_policy : SlicePlotPolicy
        Grid, embedded-design byte and classification batch limits.
    **kwargs : object
        Matplotlib contour properties, or box-artist properties when every
        grid position is classified inside the candidate region.

    Returns
    -------
    object
        A contour set, or box artists when every grid position is inside.

    Notes
    -----
    Classify an inclusive regular grid using the region's membership and tolerance rules.
    Interpolate the binary membership values at level 0.5 to draw the sampled boundary.
    This contour approximates the region boundary; it is not an exact zero level of a
    continuous region function. Features and gaps narrower than the spacing can be missed.
    Finer spacing increases resolution, classification work, and rendering allocations.
    """

    _slice_grid_size(region.bounds.dimension, 2, step_size, allocation_policy)
    free, fixed = _slice_coordinates(
        region, 2, fixed_variables, cast(tuple[int, ...] | None, kwargs.pop("_dimensions", None))
    )
    x = _grid_axis(region.bounds.lower[free[0]], region.bounds.upper[free[0]], step_size)
    y = _grid_axis(region.bounds.lower[free[1]], region.bounds.upper[free[1]], step_size)
    x_grid, y_grid = np.meshgrid(x, y)
    inside = _classify_slice(
        region, (x_grid.ravel(), y_grid.ravel()), free, fixed, allocation_policy
    ).reshape(x_grid.shape)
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
    allocation_policy: SlicePlotPolicy = _DEFAULT_SLICE_PLOT_POLICY,
    **kwargs: object,
) -> tuple[object, ...]:
    """Plot a voxelized boundary of a three-dimensional candidate-space slice.
    A voxel is a small three-dimensional grid cell used to approximate the displayed boundary.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    region : CandidateRegion
        Candidate region whose membership is classified on the slice grid.
    step_size : float
        Positive fractional spacing limit within each coordinate span. The grid uses
        ``ceil(1 / step_size)`` equal segments, with at least one segment.
    fixed_variables : object | None
        One value per region coordinate. Use NaN for the three displayed
        coordinates and finite in-bounds values for all fixed coordinates.
        ``None`` displays the entire region when its dimension is 3.
    allocation_policy : SlicePlotPolicy
        Grid, embedded-design byte and classification batch limits.
    **kwargs : object
        Matplotlib voxel properties. Supplied face color, edge color, or alpha
        overrides the translucent candidate-region defaults.

    Returns
    -------
    tuple[object, ...]
        Voxel face artists for occupied grid cells.

    Notes
    -----
    Fill each cell when its center is classified inside under the region's membership rules.
    The displayed cell faces approximate the region boundary. Features and gaps thinner
    than the spacing can be missed. Finer spacing can resolve smaller features and uses
    more classification work and rendering memory.
    """

    _slice_grid_size(region.bounds.dimension, 3, step_size, allocation_policy)
    free, fixed = _slice_coordinates(
        region, 3, fixed_variables, cast(tuple[int, ...] | None, kwargs.pop("_dimensions", None))
    )
    axes_values = tuple(
        _grid_axis(region.bounds.lower[index], region.bounds.upper[index], step_size)
        for index in free
    )
    centers = tuple((values[:-1] + values[1:]) / 2 for values in axes_values)
    grids = np.meshgrid(*centers, indexing="ij")
    inside = _classify_slice(
        region, tuple(grid.ravel() for grid in grids), free, fixed, allocation_policy
    ).reshape(grids[0].shape)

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
    allocation_policy: SlicePlotPolicy = _DEFAULT_SLICE_PLOT_POLICY,
    **kwargs: object,
) -> object:
    """Plot a one-, two-, or three-dimensional candidate-space slice.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    region : CandidateRegion
        Candidate region whose membership is classified on the slice grid.
    dimensions : tuple[int, ...] | None
        Ordered unique zero-based coordinates shown on the axes. When supplied,
        omitted coordinates default to their bounding-box midpoints.
    fixed_variables : object | None
        Without ``dimensions``, supply one value per region coordinate: NaN for
        each displayed coordinate and finite in-bounds values for fixed coordinates.
        With ``dimensions``, supply either this full vector or only the omitted
        coordinate values, in increasing index order. ``None`` uses midpoint defaults
        when coordinates are omitted, or displays the full one-to-three-dimensional region.
    step_size : float | None
        Positive fractional spacing limit within each coordinate span. The grid uses
        ``ceil(1 / step_size)`` equal segments, with at least one segment.
    allocation_policy : SlicePlotPolicy
        Grid, full-dimensional byte and classification batch policy shared by all slice paths.
    **kwargs : object
        Artist properties forwarded unchanged to the selected one-, two-, or
        three-dimensional candidate-space renderer.

    Returns
    -------
    object
        The selected renderer's artists: a tuple of line artists in one dimension,
        a contour set or box-artist tuple in two dimensions, or a voxel-artist tuple
        in three dimensions. The function draws into the supplied axes.

    Notes
    -----
    Fixing omitted coordinates gives a cross-section of the region, called a slice.
    All renderers classify finite grids, so the displayed geometry is approximate.
    Smaller ``step_size`` can reveal smaller features and increases work and memory.
    For small spacing and k displayed coordinates, grid work grows roughly as
    ``step_size ** (-k)``. ``None`` selects 0.001 in one or two dimensions and 0.01
    in three dimensions. The allocation policy checks grid limits before classification.
    """

    if dimensions is not None:
        if (
            not dimensions
            or len(set(dimensions)) != len(dimensions)
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= region.bounds.dimension
                for index in dimensions
            )
        ):
            raise ValueError("dimensions must contain unique valid integer indices")
        kwargs["_dimensions"] = dimensions
        fixed = np.full(region.bounds.dimension, np.nan)
        fixed_indices = sorted(set(range(region.bounds.dimension)) - set(dimensions))
        if fixed_variables is None and fixed_indices:
            center = (region.bounds.lower + region.bounds.upper) / 2
            fixed[fixed_indices] = center[fixed_indices]
        elif fixed_variables is not None:
            supplied = as_float_array(fixed_variables, name="fixed_variables").reshape(-1)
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
            else int(
                np.count_nonzero(np.isnan(as_float_array(fixed_variables, name="fixed_variables")))
            )
        )
    if plot_dimension == 1:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_1d(
            axes,
            region,
            step_size=0.001 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            allocation_policy=allocation_policy,
            **style,
        )
    if plot_dimension == 2:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_2d(
            axes,
            region,
            step_size=0.001 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            allocation_policy=allocation_policy,
            **style,
        )
    if plot_dimension == 3:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_3d(
            axes,
            region,
            step_size=0.01 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            allocation_policy=allocation_policy,
            **style,
        )
    raise ValueError("candidate-space plotting supports one to three free dimensions")


@dataclass(frozen=True, slots=True, eq=False)
class SelectiveProjectionPlotResult(ImmutableArrayRecord):
    """Composed projection figure plus reproducibility and layout metadata.

    The regular plotting return remains the backward-compatible
    ``(figure, projections)`` pair.  Callers requesting ``return_result=True``
    receive this richer Python result record instead.

    Generator state and effective options describe how the plotted results arose. This descriptive
    data is metadata; its record of producing inputs is provenance.
    """

    figure: Figure
    axes: tuple[Axes, ...]
    projections: tuple[ProjectionEvaluation, ...]
    initial_rng_state: Mapping[str, object]
    evaluation_options: Mapping[str, object]
    plot_options: Mapping[str, object]


def _projection_work_plan(
    solution_box: Box,
    design_space: Box,
    desired_pairs: tuple[tuple[int, int], ...] | None,
    number_samples: int,
    maximum_evaluation_batch_size: int,
    maximum_total_samples: int,
    maximum_evidence_bytes: int,
    retain_full_evidence: bool,
) -> tuple[int, int]:
    """Validate projection work before constructing pairs, samples or figures.

    Parameters
    ----------
    solution_box, design_space : Box
        Retained solution bounds and containing full design domain.
    desired_pairs : tuple of tuple of int or None
        Explicit zero-based pairs, or all unique pairs without constructing them.
    number_samples : int
        Positive rows per pair.
    maximum_evaluation_batch_size, maximum_total_samples, maximum_evidence_bytes : int
        Positive hard evaluator batch, total row and retained allocation caps.
    retain_full_evidence : bool
        Whether each output retains full designs rather than projected coordinates.

    Returns
    -------
    pair_count, base_bytes : tuple of int
        Number of pairs and conservative known-width owned allocation estimate.
        Output column counts from configured functions are bounded after their first evaluation.

    Raises
    ------
    ValueError
        If bounds, indices, counts or resource controls are invalid or exceeded.
    """
    for name, value in (
        ("maximum_evaluation_batch_size", maximum_evaluation_batch_size),
        ("maximum_total_samples", maximum_total_samples),
        ("maximum_evidence_bytes", maximum_evidence_bytes),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(retain_full_evidence, bool):
        raise TypeError("retain_full_evidence must be bool")
    if (
        solution_box.dimension != design_space.dimension
        or np.any(solution_box.lower < design_space.lower)
        or np.any(solution_box.upper > design_space.upper)
    ):
        raise ValueError("solution_box must be contained within design_space")
    if (
        isinstance(number_samples, bool)
        or not isinstance(number_samples, int)
        or number_samples < 1
    ):
        raise ValueError("number_samples must be a positive integer")
    automatic_count = design_space.dimension * (design_space.dimension - 1) // 2
    pair_count = automatic_count if desired_pairs is None else len(desired_pairs)
    if number_samples * pair_count > maximum_total_samples:
        raise ValueError("projection work exceeds maximum_total_samples")
    retained_width = design_space.dimension if retain_full_evidence else 2
    base_bytes = number_samples * (
        8 * design_space.dimension + pair_count * (8 * retained_width + 32)
    )
    if base_bytes > maximum_evidence_bytes:
        raise ValueError("projection allocation exceeds maximum_evidence_bytes")
    if desired_pairs is not None:
        for pair in desired_pairs:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(isinstance(index, bool) or not isinstance(index, int) for index in pair)
                or pair[0] == pair[1]
                or min(pair) < 0
                or max(pair) >= design_space.dimension
            ):
                raise ValueError("desired_pairs must contain distinct valid zero-based indices")
    return pair_count, base_bytes


def evaluate_selective_projection(
    evaluator: DesignEvaluator | BottomUpMapping,
    solution_box: Box,
    design_space: Box,
    *,
    desired_pairs: tuple[tuple[int, int], ...] | None = None,
    number_samples: int = 3_000,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    maximum_evaluation_batch_size: int = 10_000,
    maximum_total_samples: int = 2_000_000,
    maximum_evidence_bytes: int = 512 * 1024 * 1024,
    retain_full_evidence: bool = True,
    rng: np.random.Generator | None = None,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    performance_active: object | None = None,
    physical_feasibility_active: object | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    physical_scoring: DeficitScoringPolicy | None = None,
    performance_measure_lower_limit: float | FloatArray | None = None,
    performance_measure_upper_limit: float | FloatArray | None = None,
    physical_feasibility_lower_limit: float | FloatArray = -np.inf,
    physical_feasibility_upper_limit: float | FloatArray = 0.0,
) -> tuple[ProjectionEvaluation, ...]:
    """Evaluate selected projections with configurable sampling and requirement masks.

    For each pair, sample its coordinates over the design space and all other coordinates
    within the solution box. Keep performance, physical feasibility, and rejection diagnostics
    separate in the returned records.

    A channel is a named numeric output array, such as raw measures or deficits.
    Each channel must keep one result row per design sample. Inactive deficit columns receive
    neutral values.

    Parameters
    ----------
    evaluator : DesignEvaluator | BottomUpMapping
        Evaluator or function or object that can be called following the evaluation input and result
        rules with one sample per row.
    solution_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    desired_pairs : tuple[tuple[int, int], ...] | None
        Zero-based design-variable pairs selected for projection plots.
    number_samples : int
        Positive number of full-dimensional designs generated independently
        for each selected variable pair.
    requirement_space : RequirementSpace
        Rule used for intermediate acceptance and usefulness labels. Projection
        records retain separate performance/feasibility masks and performance scores.
        For the same evaluated samples, this rule does not change those masks,
        scores, or rendered diagnostic categories.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state.
    sampling_method : Callable[..., object] | None
        Optional projection sampler; ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded only to the configured sampler.
    marker_colors_criterion : Literal['worst', 'random']
        Assign the worst active performance violation or a randomly selected
        active violation to each performance-bad row. Model-rejected rows receive
        no ordinary violation index. This marker does not encode Omega acceptance.
    performance_active : object | None
        Boolean vector selecting performance-deficit columns for good-performance
        labels and violation indices; ``None`` selects every column.
        Explicit positive-infinity rejection remains active regardless of this mask.
    performance_scoring, physical_scoring : DeficitScoringPolicy or None
        Independent ranking policies; disabled requirements are neutral negative infinity.
    physical_feasibility_active : object | None
        Boolean vector selecting physical-deficit columns for feasibility
        labels; ``None`` selects every column. Explicit positive-infinity rejection remains active.
    performance_measure_lower_limit : float | FloatArray | None
        One lower limit or an array that broadcasts to the data shape.
    performance_measure_upper_limit : float | FloatArray | None
        One upper limit or an array that broadcasts to the data shape.
    physical_feasibility_lower_limit : float | FloatArray
        One lower limit or an array that broadcasts to the data shape.
    physical_feasibility_upper_limit : float | FloatArray
        One upper limit or an array that broadcasts to the data shape.

    maximum_evaluation_batch_size : int
        Hard rows per evaluator call; configured functions must return one row per input design.
    maximum_total_samples : int
        Hard total across selected pairs, checked before sampling.
    maximum_evidence_bytes : int
        Conservative memory limit for samples and output arrays created by this operation, excluding
        configured function internals.
    retain_full_evidence : bool
        False keeps only projected coordinates, labels and violation diagnostics;
        raw evaluation channels and unrelated coordinates are explicitly unavailable.

    Returns
    -------
    tuple[ProjectionEvaluation, ...]
        Evaluated samples, separate performance/feasibility masks, performance
        scores, and row-aligned violation and model-rejection diagnostics.

    Notes
    -----
    Each displayed point represents one sampled full-design completion of its coordinates.
    It does not establish that every completion satisfies the requirements or certify an
    exact projected boundary. Increasing ``number_samples`` supplies more sample evidence
    and uses more model work. Explicit rejection remains distinct from an ordinary violation.
    """

    from ._xray_evaluator import evaluate_projection_batches

    pair_count, base_bytes = _projection_work_plan(
        solution_box,
        design_space,
        desired_pairs,
        number_samples,
        maximum_evaluation_batch_size,
        maximum_total_samples,
        maximum_evidence_bytes,
        retain_full_evidence,
    )
    for name, policy in (
        ("performance_scoring", performance_scoring),
        ("physical_scoring", physical_scoring),
    ):
        if policy is not None and not isinstance(policy, DeficitScoringPolicy):
            raise TypeError(f"{name} must be DeficitScoringPolicy or None")
    generator = np.random.default_rng() if rng is None else rng
    pairs = (
        tuple(combinations(range(design_space.dimension), 2))
        if desired_pairs is None
        else desired_pairs
    )
    if marker_colors_criterion not in {"worst", "random"}:
        raise ValueError("marker_colors_criterion must be 'worst' or 'random'")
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
            samples = as_float_array(
                sampling_method(projection_box, number_samples, rng=generator, **option_values),
                name="sampling_method samples",
                ndim=2,
            )
        if samples.shape != (number_samples, design_space.dimension) or np.any(
            ~np.isfinite(samples)
        ):
            raise ValueError("sampling_method must return the requested finite sample-major array")
        if np.any(samples < projection_box.lower) or np.any(samples > projection_box.upper):
            raise ValueError("sampling_method samples must lie within projection bounds")
        evaluation = evaluate_projection_batches(
            effective_evaluator, samples, batch_size=maximum_evaluation_batch_size
        )
        raw_channels = {
            name: (
                evaluation.metadata.get(name)
                if isinstance(evaluation.metadata, Mapping)
                else getattr(evaluation.metadata, name, None)
            )
            for name in (
                "performance_measure",
                "physical_feasibility_measure",
                "raw_performance_deficit",
                "raw_physical_feasibility_deficit",
                "performance_normalization_factor",
                "physical_feasibility_normalization_factor",
                "performance_prediction_range_valid",
                "physical_prediction_range_valid",
            )
        }
        owned_bytes = (
            evaluation.performance_deficit.nbytes + evaluation.physical_feasibility_deficit.nbytes
        )
        if isinstance(evaluation.metadata, Mapping):
            owned_bytes += sum(
                value.nbytes
                for value in evaluation.metadata.values()
                if isinstance(value, np.ndarray)
            )
        else:
            owned_bytes += sum(
                value.nbytes for value in raw_channels.values() if isinstance(value, np.ndarray)
            )
        if (
            base_bytes + owned_bytes * (pair_count if retain_full_evidence else 1)
            > maximum_evidence_bytes
        ):
            raise ValueError("projection evidence exceeds maximum_evidence_bytes")
        performance = np.asarray(evaluation.performance_deficit, dtype=np.float64)
        physical = np.asarray(evaluation.physical_feasibility_deficit, dtype=np.float64)
        projection_performance_active = performance_active
        raw_performance = raw_channels["raw_performance_deficit"]
        if performance_active is not None and raw_performance is not None:
            raw_width = np.asarray(raw_performance).shape[1]
            if (
                np.asarray(performance_active).size == raw_width
                and raw_width < performance.shape[1]
            ):
                checked_mask = _active_requirement_mask(
                    performance_active, raw_width, "performance_active"
                )
                projection_performance_active = np.r_[
                    checked_mask, np.ones(performance.shape[1] - raw_width, dtype=bool)
                ]
        projection_physical_active = physical_feasibility_active
        raw_physical = raw_channels["raw_physical_feasibility_deficit"]
        if physical_feasibility_active is not None and raw_physical is not None:
            raw_width = np.asarray(raw_physical).shape[1]
            if (
                np.asarray(physical_feasibility_active).size == raw_width
                and raw_width < physical.shape[1]
            ):
                checked_mask = _active_requirement_mask(
                    physical_feasibility_active, raw_width, "physical_feasibility_active"
                )
                projection_physical_active = np.r_[
                    checked_mask, np.ones(physical.shape[1] - raw_width, dtype=bool)
                ]
        performance_mask = _active_requirement_mask(
            projection_performance_active,
            performance.shape[1],
            "performance_active",
        )
        physical_mask = _active_requirement_mask(
            projection_physical_active,
            physical.shape[1],
            "physical_feasibility_active",
        )
        active_performance = performance.copy()
        active_performance[(~performance_mask) & (performance != np.inf)] = -np.inf
        active_physical = physical.copy()
        active_physical[(~physical_mask) & (physical != np.inf)] = -np.inf
        model_rejected = evaluation.model_rejected.copy()
        for deficits, raw in ((performance, raw_performance), (physical, raw_physical)):
            if raw is not None:
                raw_width = np.asarray(raw).shape[1]
                model_rejected |= np.any(deficits[:, raw_width:] > 0.0, axis=1)
        labels = label_evaluation(
            DesignEvaluation(active_performance, active_physical),
            requirement_space,
            performance_scoring=performance_scoring,
            physical_scoring=physical_scoring,
        )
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
        requirement_violated[model_rejected] = 0
        output.append(
            ProjectionEvaluation(
                pair,
                samples if retain_full_evidence else samples[:, pair],
                labels.score,
                is_good,
                is_feasible,
                requirement_violated,
                design_space,
                solution_box,
                (raw_channels["performance_measure"] if retain_full_evidence else None),
                (raw_channels["physical_feasibility_measure"] if retain_full_evidence else None),
                performance if retain_full_evidence else None,
                physical if retain_full_evidence else None,
                evaluation.metadata if retain_full_evidence else None,
                performance_mask,
                physical_mask,
                not retain_full_evidence,
                model_rejected,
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
    """Plot separate performance, physical-feasibility, and model-rejection diagnostics.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    projection : ProjectionEvaluation
        Evaluated two-variable projection to render.
    axes_labels : tuple[str, str] | None
        Display labels aligned with the corresponding axes labels entries.
    requirement_colors : Sequence[object] | object
        A Matplotlib color or a color sequence aligned with the plotted series.
    plot_intervals : bool
        Draw vertical and horizontal guides at the projected solution-box
        lower and upper limits.
    good_options : Mapping[str, Any] | None
        Matplotlib options for rows with good performance, physical feasibility,
        and no model rejection.
    bad_options : Mapping[str, Any] | None
        Matplotlib options for rows with an assigned performance-violation index.
    infeasible_options : Mapping[str, Any] | None
        Matplotlib options for physically infeasible or model-rejected rows.
        The default label names both diagnostics. A supplied ``label`` overrides it.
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
        Scatter collections for each plotted diagnostic category.

    Notes
    -----
    Default green points require good performance, physical feasibility, and no rejection.
    Default gray points combine physical infeasibility and model rejection. A model rejection
    does not itself establish physical infeasibility. Requirement-colored points show assigned
    performance violations. A physically infeasible row can also have a violation marker.

    These categories expose independent diagnostics rather than the selected Omega acceptance set.
    Under default Omega2, a performance-good but infeasible row is acceptable and not useful;
    this renderer groups it with the gray points. Requirement-space rules combine labels,
    while this plot preserves their separate performance and physical-feasibility meanings.
    """

    x, y = projection.dimensions
    sample_x, sample_y = (0, 1) if projection.samples_are_projected else (x, y)
    rejected = (
        np.zeros(len(projection.samples), dtype=bool)
        if projection.model_rejected is None
        else projection.model_rejected
    )
    infeasible = ~projection.is_feasible | rejected
    good = projection.is_good & projection.is_feasible & ~rejected
    artists: list[PathCollection] = []
    infeasible_style = {
        "c": "0.6",
        "s": 24,
        "marker": "o",
        "label": "physically infeasible or model rejected",
    }
    infeasible_style.update({} if infeasible_options is None else infeasible_options)
    artists.append(
        cast(Any, axes).scatter(
            projection.samples[infeasible, sample_x],
            projection.samples[infeasible, sample_y],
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
                projection.samples[mask, sample_x],
                projection.samples[mask, sample_y],
                **style,
            )
        )
    good_style = {"c": "C2", "s": 18, "marker": ".", "label": "good"}
    good_style.update({} if good_options is None else good_options)
    artists.append(
        cast(Any, axes).scatter(
            projection.samples[good, sample_x],
            projection.samples[good, sample_y],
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
    maximum_evaluation_batch_size: int = 10_000,
    maximum_total_samples: int = 2_000_000,
    maximum_evidence_bytes: int = 512 * 1024**2,
    maximum_axes: int = 256,
    retain_full_evidence: bool = True,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    rng: np.random.Generator | None = None,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    performance_active: object | None = None,
    physical_feasibility_active: object | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    physical_scoring: DeficitScoringPolicy | None = None,
    performance_measure_lower_limit: float | FloatArray | None = None,
    performance_measure_upper_limit: float | FloatArray | None = None,
    physical_feasibility_lower_limit: float | FloatArray = -np.inf,
    physical_feasibility_upper_limit: float | FloatArray = 0.0,
    columns: int = 2,
    plot_grid: tuple[int, int] | None = None,
    figure: Figure | None = None,
    axes: Axes | Sequence[Axes] | np.ndarray | None = None,
    axes_labels: Sequence[str] | None = None,
    figure_options: Mapping[str, Any] | None = None,
    projection_options: Mapping[str, Any] | None = None,
    save_folder: str | Path | None = None,
    close_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    figure_formatter: Callable[[Figure], object] | None = None,
    return_result: bool = False,
) -> tuple[Figure, tuple[ProjectionEvaluation, ...]] | SelectiveProjectionPlotResult:
    """Evaluate and plot every requested two-variable design-space projection.
    A projection varies two displayed coordinates while sampling other coordinates within the
    solution box.
    Matplotlib Artist objects are plotted lines, points, or patches. The caller retains control of
    supplied figures.

    Displaying selected coordinates of full designs is coordinate projection. An array axis of
    length one is a singleton dimension. NumPy expands compatible singleton dimensions during limit
    arithmetic; this is broadcasting.

    Parameters
    ----------
    evaluator : DesignEvaluator | BottomUpMapping
        Evaluator or function or object that can be called following the evaluation input and result
        rules with one sample per row.
    solution_box : Box
        Axis-aligned lower and upper limits in design-variable order.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    desired_pairs : tuple[tuple[int, int], ...] | None
        Zero-based design-variable pairs selected for projection plots.
    number_samples : int
        Positive number of full-dimensional designs generated independently
        for each selected variable pair.
    maximum_evaluation_batch_size : int
        Maximum sample rows passed to an evaluator that processes one design per row per call.
    maximum_total_samples : int
        Total sample-work cap across all requested pairs.
    maximum_axes : int
        Hard limit on requested views and axes grid cells before figure creation.
    maximum_evidence_bytes : int
        Bound on owned numeric sample and evaluation evidence.
    retain_full_evidence : bool
        False retains only projected coordinates, labels and scores; raw
        arrays, deficits and configured function metadata are explicitly unavailable.
    requirement_space : RequirementSpace
        Rule used for intermediate acceptance and usefulness labels. Projection
        records retain separate performance/feasibility masks and performance scores.
        For the same evaluated samples, this rule does not change those masks,
        scores, or rendered diagnostic categories.
    rng : np.random.Generator | None
        Random generator used for sampling. Sampling advances its state.
    sampling_method : Callable[..., object] | None
        Optional projection sampler; ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded only to the configured sampler.
    marker_colors_criterion : Literal['worst', 'random']
        Assign the worst active performance violation or a randomly selected
        active violation to each performance-bad row. Model-rejected rows receive
        no ordinary violation index. This marker does not encode Omega acceptance.
    performance_active : object | None
        Boolean vector selecting performance-deficit columns for good-performance
        labels and violation indices; ``None`` selects every column.
    performance_scoring, physical_scoring : DeficitScoringPolicy or None
        Independent ranking policies; disabled requirements are neutral negative infinity.
    physical_feasibility_active : object | None
        Boolean vector selecting physical-deficit columns for feasibility
        labels; ``None`` selects every column.
    performance_measure_lower_limit : float | FloatArray | None
        One lower limit or an array that broadcasts to the data shape.
    performance_measure_upper_limit : float | FloatArray | None
        One upper limit or an array that broadcasts to the data shape.
    physical_feasibility_lower_limit : float | FloatArray
        One lower limit or an array that broadcasts to the data shape.
    physical_feasibility_upper_limit : float | FloatArray
        One upper limit or an array that broadcasts to the data shape.
    columns : int
        Number of subplot columns when ``plot_grid`` is omitted.
    plot_grid : tuple[int, int] | None
        Explicit positive ``(rows, columns)`` subplot layout.  Its capacity
        must accommodate every selected projection.
    figure : Figure | None
        Existing caller-owned figure in which subplots are created.  It is
        mutually exclusive with ``axes`` and ``figure_options``.
    axes : Axes or sequence of Axes or ndarray, optional
        Existing caller-owned axes.  At least one axes per projection is
        required; surplus axes are left untouched.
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
        Close the figure after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to the figure before it is saved.
    return_result : bool, default=False
        Return :class:`SelectiveProjectionPlotResult`, including axes, the
        generator's initial state, and effective option recorded inputs and source.  The
        default preserves the historical ``(figure, projections)`` pair.

    Returns
    -------
    tuple or SelectiveProjectionPlotResult
        Figure and projection evaluations, optionally with layout and
        reproducibility metadata.

    Notes
    -----
    Each point shows one sampled full-design completion. Other completions of its displayed
    coordinates can have different labels. The finite point cloud does not certify an exact
    boundary or satisfaction for every completion. More samples provide more evidence and
    use more model work. Colors show the independent diagnostics defined by :func:`plot_projection`.
    """

    generator = np.random.default_rng() if rng is None else rng
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    pair_count, _ = _projection_work_plan(
        solution_box,
        design_space,
        desired_pairs,
        number_samples,
        maximum_evaluation_batch_size,
        maximum_total_samples,
        maximum_evidence_bytes,
        retain_full_evidence,
    )
    if isinstance(maximum_axes, bool) or not isinstance(maximum_axes, int) or maximum_axes < 1:
        raise ValueError("maximum_axes must be a positive integer")
    if pair_count > maximum_axes:
        raise ValueError("projection layout exceeds maximum_axes")
    if not pair_count:
        raise ValueError("at least one projection pair is required")
    if figure is not None and axes is not None:
        raise ValueError("figure and axes are mutually exclusive")
    if figure is not None and figure_options is not None:
        raise ValueError("figure_options cannot be used with an existing figure")
    if axes is not None and figure_options is not None:
        raise ValueError("figure_options cannot be used with existing axes")
    if plot_grid is None:
        if not isinstance(columns, int) or isinstance(columns, bool) or columns <= 0:
            raise ValueError("columns must be a positive integer")
        rows = (pair_count + columns - 1) // columns
        grid_columns = columns
    else:
        if len(plot_grid) != 2 or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in plot_grid
        ):
            raise ValueError("plot_grid must contain positive integer rows and columns")
        rows, grid_columns = plot_grid
        if rows * grid_columns < pair_count:
            raise ValueError("plot_grid does not have room for every projection")

    if rows * grid_columns > maximum_axes:
        raise ValueError("projection layout exceeds maximum_axes")

    owns_figure = figure is None and axes is None
    target_figure = None
    try:
        remove_unused_axes = axes is None
        if axes is not None:
            if isinstance(axes, Axes):
                axes_flat = (axes,)
            else:
                axes_flat = tuple(np.asarray(axes, dtype=object).reshape(-1))
            if len(axes_flat) < pair_count or not all(isinstance(item, Axes) for item in axes_flat):
                raise ValueError("axes must provide one Matplotlib Axes per projection")
            target_figure = cast(Figure, axes_flat[0].figure)
            if any(item.figure is not target_figure for item in axes_flat):
                raise ValueError("all supplied axes must belong to the same figure")
        else:
            if figure is None:
                target_figure, axes_array = plt.subplots(
                    rows,
                    grid_columns,
                    squeeze=False,
                    **({} if figure_options is None else figure_options),
                )
            else:
                target_figure = figure
                axes_array = np.asarray(
                    target_figure.subplots(rows, grid_columns, squeeze=False),
                    dtype=object,
                )
            axes_flat = tuple(axes_array.flat)
        projection_kwargs = dict({} if projection_options is None else projection_options)
        shared_axes_labels = projection_kwargs.pop("axes_labels", None)
        if axes_labels is not None and len(axes_labels) != design_space.dimension:
            raise ValueError("axes_labels must contain one label per design variable")
        if shared_axes_labels is not None and len(shared_axes_labels) != 2:
            raise ValueError("projection axes_labels must contain two labels")
        projections = evaluate_selective_projection(
            evaluator,
            solution_box,
            design_space,
            desired_pairs=desired_pairs,
            number_samples=number_samples,
            maximum_evaluation_batch_size=maximum_evaluation_batch_size,
            maximum_total_samples=maximum_total_samples,
            maximum_evidence_bytes=maximum_evidence_bytes,
            retain_full_evidence=retain_full_evidence,
            requirement_space=requirement_space,
            rng=generator,
            sampling_method=sampling_method,
            sampling_options=sampling_options,
            marker_colors_criterion=marker_colors_criterion,
            performance_active=performance_active,
            physical_feasibility_active=physical_feasibility_active,
            performance_scoring=performance_scoring,
            physical_scoring=physical_scoring,
            performance_measure_lower_limit=performance_measure_lower_limit,
            performance_measure_upper_limit=performance_measure_upper_limit,
            physical_feasibility_lower_limit=physical_feasibility_lower_limit,
            physical_feasibility_upper_limit=physical_feasibility_upper_limit,
        )
        for subplot, projection in zip(axes_flat, projections, strict=False):
            first, second = projection.dimensions
            if axes_labels is not None:
                pair_labels: tuple[str, str] | None = (axes_labels[first], axes_labels[second])
            elif shared_axes_labels is not None:
                pair_labels = shared_axes_labels
            else:
                pair_labels = None
            plot_projection(
                subplot,
                projection,
                axes_labels=pair_labels,
                **projection_kwargs,
            )
            if pair_labels is None:
                subplot.set(xlabel=f"x{first}", ylabel=f"x{second}")
            subplot.set(
                xlim=(design_space.lower[first], design_space.upper[first]),
                ylim=(design_space.lower[second], design_space.upper[second]),
            )
            subplot.grid(visible=True, which="both", alpha=0.25)
        if remove_unused_axes:
            for unused_axes in axes_flat[len(projections) :]:
                unused_axes.remove()
        _emit_metric_views(
            (("SelectiveDesignSpaceProjection", target_figure),),
            save_folder=save_folder,
            close_after_saving=close_after_saving,
            save_options=save_options,
            figure_formatter=figure_formatter,
        )
        if not return_result:
            return target_figure, projections
        evaluation_options: dict[str, object] = {
            "desired_pairs": desired_pairs,
            "number_samples": number_samples,
            "maximum_evaluation_batch_size": maximum_evaluation_batch_size,
            "maximum_total_samples": maximum_total_samples,
            "maximum_evidence_bytes": maximum_evidence_bytes,
            "retain_full_evidence": retain_full_evidence,
            "requirement_space": requirement_space,
            "sampling_method": sampling_method,
            "sampling_options": {} if sampling_options is None else dict(sampling_options),
            "marker_colors_criterion": marker_colors_criterion,
            "performance_active": performance_active,
            "physical_feasibility_active": physical_feasibility_active,
            "performance_scoring": performance_scoring,
            "physical_scoring": physical_scoring,
            "performance_measure_lower_limit": performance_measure_lower_limit,
            "performance_measure_upper_limit": performance_measure_upper_limit,
            "physical_feasibility_lower_limit": physical_feasibility_lower_limit,
            "physical_feasibility_upper_limit": physical_feasibility_upper_limit,
        }
        plot_provenance: dict[str, object] = {
            "plot_grid": (rows, grid_columns),
            "maximum_axes": maximum_axes,
            "axes_labels": axes_labels,
            "projection_options": {} if projection_options is None else dict(projection_options),
        }
        return SelectiveProjectionPlotResult(
            target_figure,
            axes_flat[: len(projections)],
            projections,
            initial_rng_state,
            evaluation_options,
            plot_provenance,
        )
    except BaseException:
        if owns_figure and target_figure is not None:
            plt.close(target_figure)
        raise


_BOX_TIME_STAGES: tuple[tuple[str, str], ...] = (
    ("adapt_growth_rate", "adapt growth rate"),
    ("grow", "grow"),
    ("generate", "generate"),
    ("evaluate", "evaluate"),
    ("label", "label"),
    ("count", "count"),
    ("measure", "measure"),
    ("trim", "trim"),
    ("convergence", "convergence"),
    ("iteration", "iteration"),
)

_COMPONENT_TIME_STAGES: tuple[tuple[str, str], ...] = (
    ("adapt_growth_rate", "adapt growth rate"),
    ("grow", "grow"),
    ("generate", "generate"),
    ("evaluate", "evaluate"),
    ("label", "label"),
    ("count", "count"),
    ("shape", "shape"),
    ("prepare", "prepare"),
    ("trimming_order", "trimming order"),
    ("trim", "trim"),
    ("leanness", "leanness"),
    ("measure", "measure"),
    ("convergence", "convergence"),
    ("iteration", "iteration"),
)


def _metric_series(metrics: object, *names: str) -> FloatArray | None:
    """Return the first populated optional metric series as a float array."""
    for name in names:
        value = getattr(metrics, name, None)
        if value is None:
            continue
        array = np.asarray(value, dtype=float)
        if array.size:
            return array
    return None


def _stage_time_series(metrics: object, stage: str) -> FloatArray | None:
    """Return one optional per-stage elapsed-time series."""
    mapping = getattr(metrics, "stage_times", None)
    if isinstance(mapping, Mapping) and stage in mapping:
        values = np.asarray(mapping[stage], dtype=float)
        return values if values.size else None
    return _metric_series(
        metrics,
        f"time_{stage}",
        f"time_elapsed_{stage}",
        f"{stage}_time",
    )


def _exploration_end(metrics: BoxRunMetrics) -> int | None:
    """Return the one-based iteration index that ends the exploration phase."""
    recorded = getattr(metrics, "index_exploration_end", None)
    if isinstance(recorded, int) and not isinstance(recorded, bool):
        return recorded + 1
    indices = [
        index
        for index, value in enumerate(metrics.phase)
        if OptimizationPhase(value) is OptimizationPhase.EXPLORATION
    ]
    return None if not indices else indices[-1] + 1


def _normalized_before_trim(metrics: BoxRunMetrics) -> FloatArray | None:
    """Return the design-space-normalized pre-trim measure when recoverable.

    ``BoxRunMetrics.normalized_measure`` divides the post-trim measure by the
    design-space measure, so the same constant scale recovers the pre-trim
    series whenever the metrics do not expose it directly.
    """
    explicit = _metric_series(
        metrics,
        "measure_before_trim_normalized",
        "normalized_measure_before_trim",
        "total_measure_before_trim_normalized",
    )
    if explicit is not None:
        return explicit
    after = np.asarray(metrics.measure_after_trim, dtype=float)
    normalized = np.asarray(metrics.normalized_measure, dtype=float)
    if after.shape != normalized.shape:
        return None
    valid = np.isfinite(after) & np.isfinite(normalized) & (after != 0.0)
    if not np.any(valid):
        return None
    scale = float(np.median(normalized[valid] / after[valid]))
    if not np.isfinite(scale) or scale <= 0.0:
        return None
    return np.asarray(metrics.measure_before_trim, dtype=float) * scale


def _labeled_sample_counts(
    metrics: BoxRunMetrics,
) -> tuple[tuple[str, FloatArray], ...]:
    """Return the labeled sample-count series available for one run."""
    requirement_spaces = bool(getattr(metrics, "is_using_requirement_spaces", False))
    series: list[tuple[str, FloatArray]] = []
    acceptable_useful = _metric_series(
        metrics,
        "number_acceptable_and_useful_designs",
        "acceptable_and_useful_designs",
    )
    if acceptable_useful is None:
        evaluations = np.asarray(metrics.evaluations, dtype=float)
        purity = np.asarray(metrics.purity, dtype=float)
        if evaluations.shape == purity.shape and np.all(np.isfinite(purity)):
            acceptable_useful = evaluations * purity
    if acceptable_useful is not None:
        series.append(
            (
                "number of acceptable & useful samples"
                if requirement_spaces
                else "number of good samples",
                acceptable_useful,
            )
        )
    if requirement_spaces:
        acceptable = _metric_series(metrics, "number_acceptable_designs", "acceptable_designs")
        if acceptable is not None:
            series.append(("number of acceptable samples", acceptable))
        useful = _metric_series(metrics, "number_useful_designs", "useful_designs")
        if useful is not None:
            series.append(("number of useful samples", useful))
    series.append(("sample size", np.asarray(metrics.evaluations, dtype=float)))
    return tuple(series)


def _measure_change_ratio(metrics: BoxRunMetrics) -> tuple[FloatArray, FloatArray]:
    """Return iteration steps and the pre-trim measure ratio of consecutive steps."""
    explicit = _metric_series(
        metrics,
        "ratio_measure_change_before_trim",
        "ratio_total_measure_change_before_trim",
        "measure_change_ratio",
    )
    measure = np.asarray(metrics.measure_before_trim, dtype=float)
    if explicit is not None and explicit.size == measure.size:
        return np.arange(1, measure.size + 1, dtype=float), explicit
    ratio = np.divide(
        measure[1:],
        measure[:-1],
        out=np.full(max(0, measure.size - 1), np.nan),
        where=measure[:-1] != 0.0,
    )
    return np.arange(2, measure.size + 1, dtype=float), ratio


def _metric_views(
    metrics: BoxRunMetrics,
    *,
    component: bool,
    line_options: Mapping[str, Any] | None,
) -> tuple[tuple[str, Figure], ...]:
    """Render the available numerical histories for one optimization run.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Aligned per-iteration metrics. Component metrics also supply component
        measures, padding counts, and boundary-sample counts.
    component : bool
        Include the available component-specific histories.
    line_options : mapping or None
        Caller-supplied Matplotlib line settings, copied before use.

    Returns
    -------
    tuple of (str, Figure)
        Named views for the available metric series. The caller owns saving and
        requested closing; this function closes its figures if construction fails.

    Notes
    -----
    Separate views expose growth, retained measure, purity, work, and timing.
    The exploration boundary connects each history to the algorithm's two phases.
    Missing optional series produce no view, rather than a fabricated zero history.
    Timing views describe recorded work; they impose no performance threshold.
    """
    options = {} if line_options is None else dict(line_options)
    steps = np.arange(1, np.asarray(metrics.measure_before_trim).size + 1, dtype=float)
    exploration_end = _exploration_end(metrics)
    measure_label = "total measure" if component else "box measure"
    normalized_label = (
        "normalized total measure ($V/V_{ds}$)"
        if component
        else "normalized box measure ($V/V_{ds}$)"
    )
    views: list[tuple[str, Figure]] = []
    owned: list[Figure] = []

    def start(ylabel: str | None = None, xlabel: str = "iteration step") -> tuple[Figure, Axes]:
        """Create one metric axes with the shared iteration-step horizontal coordinate.

        Parameters
        ----------
        ylabel : str or None, optional
            Label for the vertical coordinate; omitted when the view sets it itself.
        xlabel : str, optional
            Label for the horizontal coordinate, defaulting to ``"iteration step"``.

        Returns
        -------
        tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
            The newly created figure and its single axes.
        """
        figure, axis = plt.subplots()
        owned.append(figure)
        axis.set_xlabel(xlabel)
        if ylabel is not None:
            axis.set_ylabel(ylabel)
        return figure, axis

    def finish(name: str, figure: Figure, axis: Axes, *, phase_marker: bool = True) -> None:
        """Add the phase marker, grid, and legend, then retain the figure.

        Parameters
        ----------
        name : str
            View name used as the file name when the figure is saved.
        figure : matplotlib.figure.Figure
            Figure holding the view.
        axis : matplotlib.axes.Axes
            Axes that received the plotted series.
        phase_marker : bool, optional
            Draw the exploration/consolidation transition marker when available.
        """
        if phase_marker and exploration_end is not None:
            axis.axvline(float(exploration_end), color="black", linestyle="-.")
        axis.grid(visible=True, which="both", alpha=0.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend()
        views.append((name, figure))

    try:
        figure, axis = start(measure_label)
        axis.plot(steps, metrics.measure_before_trim, label="before trimming operation", **options)
        axis.plot(steps, metrics.measure_after_trim, label="after trimming operation", **options)
        finish("TotalMeasure", figure, axis)

        normalized_before = _normalized_before_trim(metrics)
        figure, axis = start(normalized_label)
        if normalized_before is not None:
            axis.plot(steps, normalized_before, label="before trimming operation", **options)
        axis.plot(steps, metrics.normalized_measure, label="after trimming operation", **options)
        finish("TotalMeasureNormalized", figure, axis)

        if component:
            before = _metric_series(
                metrics,
                "component_measure_before_trim_normalized",
                "normalized_component_measure_before_trim",
            )
            after = _metric_series(
                metrics,
                "component_measure_after_trim_normalized",
                "normalized_component_measure_after_trim",
            )
            normalized_components = before is not None or after is not None
            if before is None:
                before = _metric_series(metrics, "component_measure_before_trim")
            if after is None:
                after = _metric_series(metrics, "component_measure_after_trim")
            if before is not None or after is not None:
                figure, axis = start(
                    "normalized component measures ($V_i/V_{i,ds}$)"
                    if normalized_components
                    else "component measures"
                )
                for label, values in (("before", before), ("after", after)):
                    if values is None:
                        continue
                    columns = np.atleast_2d(values)
                    if columns.shape[0] == steps.size and columns.ndim == 2:
                        for index in range(columns.shape[1]):
                            axis.plot(
                                steps,
                                columns[:, index],
                                label=f"component {index + 1} {label} trimming",
                                **options,
                            )
                finish("ComponentMeasures", figure, axis)
        else:
            before = _metric_series(
                metrics,
                "design_variable_interval_size_before_trim_normalized",
                "normalized_interval_size_before_trim",
                "interval_size_before_trim_normalized",
            )
            after = _metric_series(
                metrics,
                "design_variable_interval_size_after_trim_normalized",
                "normalized_interval_size_after_trim",
                "interval_size_after_trim_normalized",
            )
            if before is not None or after is not None:
                figure, axis = start("normalized design variable interval sizes ($I_i/I_{i,ds}$)")
                for label, values in (("before", before), ("after", after)):
                    if values is None:
                        continue
                    columns = np.atleast_2d(values)
                    if columns.shape[0] == steps.size and columns.ndim == 2:
                        for index in range(columns.shape[1]):
                            axis.plot(
                                steps,
                                columns[:, index],
                                label=f"design variable {index + 1} {label} trimming",
                                **options,
                            )
                finish("IntervalSizeNormalized", figure, axis)

        figure, axis = start("growth rate")
        axis.plot(steps, metrics.growth_rate, **options)
        finish("GrowthRate", figure, axis)

        figure, axis = start("number of sample points")
        for label, values in _labeled_sample_counts(metrics):
            axis.plot(steps[: values.size], values, label=label, **options)
        finish("NumberLabelSamplePoints", figure, axis)

        ratio_steps, ratio = _measure_change_ratio(metrics)
        figure, axis = start(None)
        axis.plot(ratio_steps, ratio, label="$V_i/V_{i-1}$", **options)
        axis.plot(steps, metrics.purity, label="sample purity", **options)
        axis.axhline(1.0, color="black", linestyle="--")
        axis.set_ylim(0.0, 2.0)
        finish("TotalMeasureRelativeRatio", figure, axis)

        figure, axis = start(normalized_label, xlabel="sample purity")
        axis.plot(
            metrics.purity,
            metrics.normalized_measure if normalized_before is None else normalized_before,
            **{"linestyle": "-", "marker": ".", **options},
        )
        finish("NormalizedMeasureSample", figure, axis, phase_marker=False)

        figure = plt.figure()
        owned.append(figure)
        axes_3d = cast(Any, figure.add_subplot(projection="3d"))
        axes_3d.plot(
            metrics.cumulative_evaluations,
            metrics.purity,
            metrics.normalized_measure if normalized_before is None else normalized_before,
            **{"linestyle": "-", "marker": ".", **options},
        )
        axes_3d.set(
            xlabel="total number of function evaluations",
            ylabel="sample purity",
            zlabel=normalized_label,
        )
        views.append(("TotalEvaluationsPurityNormalizedMeasure", figure))

        if component:
            padding = _metric_series(metrics, "padding_ratio", "ratio_padding")
            if padding is not None:
                figure, axis = start("ratio of padding samples")
                axis.plot(steps[: padding.size], padding, **options)
                finish("PaddingRatio", figure, axis)

        stages = _COMPONENT_TIME_STAGES if component else _BOX_TIME_STAGES
        stage_series = tuple(
            (label, values)
            for stage, label in stages
            if (values := _stage_time_series(metrics, stage)) is not None
        )
        if stage_series:
            figure, axis = start("time elapsed (s)")
            for label, values in stage_series:
                axis.plot(steps[: values.size], values, label=label, **options)
            finish("TimeElapsed", figure, axis, phase_marker=False)

        figure, axis = start("total time elapsed (s)")
        axis.plot(steps, metrics.cumulative_time, **options)
        finish("TotalTimeElapsed", figure, axis, phase_marker=False)
        return tuple(views)

    except BaseException:
        for figure in owned:
            plt.close(figure)
        raise


def _emit_metric_views(
    views: Sequence[tuple[str, Figure]],
    *,
    save_folder: str | Path | None,
    close_after_saving: bool,
    save_options: Mapping[str, Any] | None,
    figure_formatter: Callable[[Figure], object] | None,
    owns_figures: bool = False,
) -> tuple[Figure, ...]:
    """Format, save and return metric figures, closing figures created by this operation on failure.

    Closing figures created by this operation is resource cleanup. Caller-supplied figures remain
    the caller's cleanup responsibility, called resource ownership.

    Parameters
    ----------
    views : sequence of tuple of str and Figure
        Ordered export names and existing view figures.
    save_folder : path_like or None
        Trusted export root; None disables saving.
    close_after_saving : bool
        Close a figure after all its requested formats save successfully.
    save_options : mapping or None
        Save options accepted by the shared figure exporter.
    figure_formatter : callable or None
        Configured function invoked before saving each view.
    owns_figures : bool, default=False
        True closes every supplied view if formatting or saving raises. False
        preserves caller-supplied figures; the caller owns any failure cleanup.

    Returns
    -------
    tuple of Figure
        Completed figure suite in input order, which the caller can use and later close.
    """
    folder = None if save_folder is None else Path(save_folder)
    style = {} if save_options is None else dict(save_options)
    figures: list[Figure] = []
    try:
        for name, figure in views:
            if figure_formatter is not None:
                figure_formatter(figure)
            _retain_figure(figures, figure, folder, name, close_after_saving, style)
        return tuple(figures)

    except BaseException:
        if owns_figures:
            for _, figure in views:
                plt.close(figure)
        raise


def plot_box_metrics(
    result: BoxOptimizationResult | BoxRunMetrics,
    *,
    line_options: Mapping[str, Any] | None = None,
    save_folder: str | Path | None = None,
    close_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    figure_formatter: Callable[[Figure], object] | None = None,
) -> tuple[Figure, ...]:
    """Create the single-run box-optimization metric figure set.

    The function creates one figure per view, in this order: ``TotalMeasure``,
    ``TotalMeasureNormalized``, ``IntervalSizeNormalized``, ``GrowthRate``,
    ``NumberLabelSamplePoints``, ``TotalMeasureRelativeRatio``,
    ``NormalizedMeasureSample``, ``TotalEvaluationsPurityNormalizedMeasure``,
    ``TimeElapsed``, and ``TotalTimeElapsed``.  Views whose series are absent
    from the supplied metrics are skipped instead of drawn empty.

    Parameters
    ----------
    result : BoxOptimizationResult | BoxRunMetrics
        Box optimization history to postprocess, or precomputed cumulative
        evaluations, measure, purity, growth, and elapsed-time metrics.
    line_options : Mapping[str, Any] | None
        Matplotlib keyword options for the plotted lines.
    save_folder : str | Path | None
        Directory in which figures are saved under their view names;
        ``None`` disables saving.
    close_after_saving : bool
        Close the figures after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.

    Returns
    -------
    tuple[Figure, ...]
        Created figures in view order.
    """

    metrics = result if isinstance(result, BoxRunMetrics) else postprocess_box(result)
    return _emit_metric_views(
        _metric_views(metrics, component=False, line_options=line_options),
        save_folder=save_folder,
        close_after_saving=close_after_saving,
        save_options=save_options,
        figure_formatter=figure_formatter,
        owns_figures=True,
    )


def plot_component_metrics(
    result: ComponentOptimizationResult | ComponentRunMetrics,
    *,
    line_options: Mapping[str, Any] | None = None,
    save_folder: str | Path | None = None,
    close_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    figure_formatter: Callable[[Figure], object] | None = None,
) -> tuple[Figure, ...]:
    """Create the single-run component-optimization metric figure set.

    The function creates one figure per view, in this order: ``TotalMeasure``,
    ``TotalMeasureNormalized``, ``ComponentMeasures``, ``GrowthRate``,
    ``NumberLabelSamplePoints``, ``TotalMeasureRelativeRatio``,
    ``NormalizedMeasureSample``, ``TotalEvaluationsPurityNormalizedMeasure``,
    ``PaddingRatio``, ``TimeElapsed``, and ``TotalTimeElapsed``.  Views whose
    series are absent from the supplied metrics are skipped.

    Parameters
    ----------
    result : ComponentOptimizationResult | ComponentRunMetrics
        Component optimization history to postprocess, or precomputed
        cumulative evaluations, measure, purity, growth, padding, sampling,
        and elapsed-time metrics.
    line_options : Mapping[str, Any] | None
        Matplotlib keyword options for the plotted lines.
    save_folder : str | Path | None
        Directory in which figures are saved under their view names;
        ``None`` disables saving.
    close_after_saving : bool
        Close the figures after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.

    Returns
    -------
    tuple[Figure, ...]
        Created figures in view order.
    """

    metrics = result if isinstance(result, ComponentRunMetrics) else postprocess_components(result)
    return _emit_metric_views(
        _metric_views(metrics, component=True, line_options=line_options),
        save_folder=save_folder,
        close_after_saving=close_after_saving,
        save_options=save_options,
        figure_formatter=figure_formatter,
        owns_figures=True,
    )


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
    missing_evidence_policy: Literal["error", "partial"] = "error",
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
    figure_formatter: Callable[[Figure], object] | None = None,
) -> tuple[Figure, ...]:
    """Plot retained component states and classified samples by iteration.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Retained component indices, design-space bounds, and per-iteration
        region states, evaluated samples, and classification labels.
    component_indices : Sequence[int] | None
        Zero-based component indices. Each selected component must have one,
        two, or three coordinates. ``None`` selects every component.
    iteration_indices : Sequence[int] | None
        Zero-based iteration indices. ``None`` selects every retained iteration.
    grid_style : str
        Grid selection: ``"major"``, ``"minor"``, or ``"both"``.
    plot_title : bool
        Add component index, optimization phase, and iteration number to each
        axes title.
    plot_legend : bool
        Add a legend identifying region states and any evaluated-point classes.
    variable_names : Sequence[str] | None
        Display labels aligned with the corresponding variable names entries.
    plot_evaluated_points : bool
        Scatter retained evaluated samples, split into acceptable and
        unacceptable classes using grouped labels or the independent retained
        acceptable mask.
    missing_evidence_policy : {"error", "partial"}
        Validate every selected record before creating figures. The default
        rejects missing requested region or sample evidence. ``"partial"``
        warns and plots the available evidence. Initial geometry is shown
        from the previous iteration when there is one; consolidation geometry
        before trimming is identified without claiming it was grown.
    acceptable_points_color : object
        A Matplotlib color or a color sequence aligned with the plotted series.
    unacceptable_points_color : object
        A Matplotlib color or a color sequence aligned with the plotted series.
    scatter_point_size : float
        Scatter marker area in square points.
    scatter_options : Mapping[str, Any] | None
        Matplotlib keyword options for the scatter graphics.
    initial_options : Mapping[str, Any] | None
        Graphics properties for the initial candidate region.
    grown_options : Mapping[str, Any] | None
        Graphics properties for the grown candidate region.
    trimmed_options : Mapping[str, Any] | None
        Graphics properties for the trimmed candidate region.
    save_folder : str | Path | None
        Directory in which figures are saved; ``None`` disables saving.
    close_after_saving : bool
        Close the figures after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.

    Returns
    -------
    tuple[Figure, ...]
        One figure per selected component and iteration, ordered first by
        component and then by iteration.

    Notes
    -----
    Enable region retention before optimization with ``ComponentSsoOptions(save_spaces=True)``.
    For evaluated points, also enable ``save_evaluated_samples`` and ``save_is_acceptable``
    or their grouped alternatives ``save_samples`` and ``save_labels``.
    Standard compact traces omit this evidence. The plot cannot reconstruct discarded states.
    Retained regions and sample arrays use additional history storage.
    For geometry alone, retain spaces and set ``plot_evaluated_points=False``.
    The default missing-evidence policy checks all selected records before figure creation.

    Examples
    --------
    Prepare the inputs for :func:`designopt.sso.optimize_components`, then retain plot evidence::

        from designopt.sso import ComponentSsoOptions, optimize_components, plot_component_evolution

        options = ComponentSsoOptions(
            save_spaces=True,
            save_evaluated_samples=True,
            save_is_acceptable=True,
        )
        result = optimize_components(
            evaluator, initial_design, design_space, component_layout, options=options
        )
        figures = plot_component_evolution(result)

    For a geometry-only history, use ``ComponentSsoOptions(save_spaces=True)`` when running
    optimization, then call ``plot_component_evolution(result, plot_evaluated_points=False)``.
    """

    if grid_style not in {"major", "minor", "both"}:
        raise ValueError("grid_style must be major, minor, or both")
    if not np.isfinite(scatter_point_size) or scatter_point_size <= 0:
        raise ValueError("scatter_point_size must be finite and positive")
    if missing_evidence_policy not in {"error", "partial"}:
        raise ValueError("missing_evidence_policy must be error or partial")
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
    missing: list[str] = []
    for component in components:
        dimensions = result.component_indices[component]
        if dimensions.size not in {1, 2, 3}:
            raise ValueError("component evolution plotting supports one to three dimensions")
        if variable_names is not None and any(index >= len(variable_names) for index in dimensions):
            raise ValueError("variable_names must cover the selected component dimensions")
    for iteration in iterations:
        record = result.iterations[iteration]
        region_evidence = [
            record.candidate_regions_before_trim,
            record.candidate_regions_after_trim,
        ]
        if iteration > 0:
            region_evidence.append(result.iterations[iteration - 1].candidate_regions_after_trim)
        if any(regions is None for regions in region_evidence):
            missing.append(f"iteration {iteration}: candidate regions")
        for regions in region_evidence:
            if regions is not None and len(regions) != len(result.component_indices):
                raise ValueError("candidate regions must align with component_indices")
        if plot_evaluated_points:
            samples = record.evaluated_samples
            acceptable = (
                record.labels.is_acceptable if record.labels is not None else record.is_acceptable
            )
            if samples is None or acceptable is None:
                missing.append(f"iteration {iteration}: evaluated_samples and is_acceptable")
            if samples is not None:
                if samples.ndim != 2 or samples.shape[1] != result.design_space.lower.size:
                    raise ValueError("evaluated_samples must align with design_space")
                if acceptable is not None:
                    mask = np.asarray(acceptable)
                    if mask.dtype.kind != "b" or mask.shape != (samples.shape[0],):
                        raise ValueError(
                            "is_acceptable must be a boolean mask aligned with evaluated_samples"
                        )
    if missing and components:
        message = "missing retained evidence: " + "; ".join(missing)
        if missing_evidence_policy == "error":
            raise ValueError(message)
        import warnings

        warnings.warn(message, UserWarning, stacklevel=2)
    folder = None if save_folder is None else Path(save_folder)
    save_style = {} if save_options is None else dict(save_options)
    point_style = {} if scatter_options is None else dict(scatter_options)
    figures: list[Figure] = []
    owned_figures: list[Figure] = []
    try:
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
                owned_figures.append(figure)
                states: tuple[
                    tuple[str, tuple[object, ...] | None, Mapping[str, Any] | None], ...
                ] = (
                    (
                        "initial",
                        None
                        if iteration == 0
                        else result.iterations[iteration - 1].candidate_regions_after_trim,
                        initial_options,
                    ),
                    (
                        "grown" if record.phase is OptimizationPhase.EXPLORATION else "before trim",
                        record.candidate_regions_before_trim,
                        grown_options,
                    ),
                    ("trimmed", record.candidate_regions_after_trim, trimmed_options),
                )
                for name, regions, supplied in states:
                    if regions is None:
                        continue
                    style = {} if supplied is None else dict(supplied)
                    style.setdefault("label", name)
                    plot_region(
                        axes,
                        cast(CandidateRegion, regions[component]),
                        **style,
                    )
                acceptable = (
                    record.labels.is_acceptable
                    if record.labels is not None
                    else record.is_acceptable
                )
                if (
                    plot_evaluated_points
                    and record.evaluated_samples is not None
                    and acceptable is not None
                ):
                    samples = record.evaluated_samples[:, dimensions]
                    acceptable = np.asarray(acceptable)
                    if acceptable.dtype.kind != "b" or acceptable.shape != (samples.shape[0],):
                        plt.close(figure)
                        raise ValueError(
                            "is_acceptable must be a boolean mask aligned with evaluated_samples"
                        )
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
                if plot_legend and axes.get_legend_handles_labels()[0]:
                    axes.legend()
                if figure_formatter is not None:
                    figure_formatter(figure)
                _retain_figure(
                    figures,
                    figure,
                    folder,
                    f"Component{component}/Iteration{iteration}",
                    close_after_saving,
                    save_style,
                )
    except BaseException:
        for owned in owned_figures:
            plt.close(owned)
        raise
    return tuple(figures)
