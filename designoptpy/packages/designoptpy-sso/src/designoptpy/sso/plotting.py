# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw solution space geometry and optimization results with Matplotlib.

Functions draw into supplied axes and do not call ``show``. Arrays contain one design sample per
row.
Projection indices are zero based. Views support one, two, or three dimensions.
The caller supplies labels and units because numeric design coordinates do not identify physical
units.
"""

from __future__ import annotations

import copy
import math
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import combinations, product
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import LinearSegmentedColormap, is_color_like, to_hex, to_rgba
from matplotlib.container import Container
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from matplotlib.transforms import offset_copy
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import ArrayLike, NDArray

from designoptpy.core import (
    BottomUpMapping,
    DeficitScoringPolicy,
    DesignEvaluator,
    RequirementSpace,
)
from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
from designoptpy.core.geometry import Box
from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    COLUMN_LAYOUTS,
    GOOD_COLOR,
    ITEM_COLORS,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    column_layout,
    darker_color,
    figure_size,
    figure_style,
)
from designoptpy.core.validation import is_binary_label_array, validate_integer
from designoptpy.sso.box_plotting import _component_targets
from designoptpy.sso.box_plotting import plot_box as plot_box
from designoptpy.sso.box_plotting import plot_component_boxes as plot_component_boxes
from designoptpy.sso.box_plotting import plot_intervals as plot_intervals

from ._component_orchestration import postprocess_components
from ._figure_export import _retain_figure
from .box import postprocess_box
from .evaluation import MappingEvaluator
from .models import (
    BoxOptimizationResult,
    BoxRunMetrics,
    CommonSsoOptions,
    ComponentIterationRecord,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    OptimizationPhase,
    ProjectionEvaluation,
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

    Parameters
    ----------
    region : CandidateRegion
        Region whose bounds define the coordinate count and the admissible fixed values.
    plot_dimension : int
        Number of displayed coordinates, 1, 2, or 3.
    fixed_variables : object | None
        One value per region coordinate: NaN for a displayed coordinate, a finite in-bounds
        value for a fixed one. ``None`` displays every coordinate of a region whose
        dimension equals ``plot_dimension``.
    dimensions : tuple[int, ...] | None
        Order of the displayed coordinates on the plot axes. It must contain exactly the
        displayed coordinates. ``None`` uses increasing index order.

    Returns
    -------
    tuple[tuple[int, ...], FloatArray]
        The displayed coordinate indices in axis order, and the full-length template of
        fixed values with NaN at the displayed coordinates.
    """
    dimension = region.bounds.dimension
    if fixed_variables is None:
        if dimension != plot_dimension:
            raise ValueError(
                f"a {plot_dimension}D plot of a {dimension}D region requires fixed_variables"
            )
        free = tuple(range(dimension))
        fixed = np.full(dimension, np.nan)
    else:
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
        if (
            any(isinstance(index, bool) or not isinstance(index, int) for index in dimensions)
            or len(set(dimensions)) != len(dimensions)
            or set(dimensions) != set(free)
        ):
            raise ValueError("dimensions must list the displayed coordinates once each")
        free = tuple(dimensions)
    return free, fixed


def _classify_slice(
    region: CandidateRegion,
    coordinates: Sequence[FloatArray],
    free: tuple[int, ...],
    fixed: FloatArray,
    membership_batch_size: int | None,
) -> tuple[BoolArray, FloatArray]:
    """Classify grid coordinates in full-dimensional batches.

    Each batch embeds at most ``membership_batch_size`` grid positions into complete
    designs. The batch size bounds the embedded design matrix. It does not change the
    membership result.

    Parameters
    ----------
    region : CandidateRegion
        Region whose ``classify`` returns row-aligned labels ``is_inside`` and scores
        ``score``.
    coordinates : sequence of numpy.ndarray
        Equal-length flattened displayed coordinates.
    free : tuple of int
        Full-design indices occupied by the displayed coordinates.
    fixed : numpy.ndarray
        Fixed full-dimensional coordinate template.
    membership_batch_size : int | None
        Positive maximum number of rows of one ``classify`` call, validated by the caller.
        ``None`` classifies every grid node in one call.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Membership labels and signed scores aligned with the flattened grid. A score
        matrix contributes its first column. The labels are authoritative;
        a score only locates the boundary between nodes of different labels.
    """
    count = coordinates[0].size
    inside = np.empty(count, dtype=bool)
    score = np.empty(count, dtype=float)
    batch_rows = max(1, count) if membership_batch_size is None else membership_batch_size
    for start in range(0, count, batch_rows):
        stop = min(count, start + batch_rows)
        points = _complete_slice(tuple(values[start:stop] for values in coordinates), free, fixed)
        classification = region.classify(points)
        inside[start:stop] = classification.is_inside
        score[start:stop] = np.asarray(classification.score, dtype=float).reshape(stop - start, -1)[
            :, 0
        ]
    return inside, score


def _classify_coarse_to_fine(
    region: CandidateRegion,
    axis_values: Sequence[FloatArray],
    free: tuple[int, ...],
    fixed: FloatArray,
    membership_batch_size: int | None,
    coarse_factor: int,
) -> tuple[BoolArray, FloatArray]:
    """Classify a regular grid from a coarse grid and refine only near label changes.

    The function returns labels for every node of the full grid, but it classifies only a
    part of the nodes. It works in four steps:

    1. Classify every ``coarse_factor``-th node on each axis, and the last node.
    2. Mark each coarse cell whose corner labels differ, and every coarse cell next to it.
    3. Classify the fine nodes of the marked cells.
    4. Give every other fine node the common label of its coarse cells and a NaN score.

    Parameters
    ----------
    region : CandidateRegion
        Region whose ``classify`` returns labels ``is_inside`` and scores ``score``.
    axis_values : sequence of FloatArray
        Node values of each displayed coordinate, in the order of ``free``. Each axis has at
        least two nodes.
    free : tuple of int
        Full-design indices of the displayed coordinates.
    fixed : FloatArray
        Fixed full-dimensional coordinate template.
    membership_batch_size : int | None
        Positive maximum rows of one ``classify`` call, or ``None`` for one call per step.
    coarse_factor : int
        Positive node spacing of the coarse grid, in fine grid steps.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Labels and scores of the full grid, flattened in ``indexing="ij"`` order of
        ``axis_values``. A filled node has a NaN score.

    Notes
    -----
    A filled node lies only in coarse cells whose corners have one label. Two such cells
    that hold the same node share a face with coarse corners, so they have the same label,
    and the fill is well defined.

    A NaN score is correct for a filled node, because the plotters treat the label as the
    membership and the score only as a boundary locator: :func:`_contour_scores` gives a
    NaN score a tiny score of the label's sign. Inside a filled cell every node has one
    label, so no boundary is drawn there.

    The method is an approximation. It misses a hole, an island, or a thin part of the region
    that changes no coarse corner label, and a region that holds no coarse node. The full
    grid has the same limit at one fine step; here the limit is ``coarse_factor`` fine
    steps. The marked neighbor cells catch a boundary that bends just past a coarse corner.
    """
    shape = tuple(values.size for values in axis_values)
    inside = np.zeros(shape, dtype=bool)
    score = np.full(shape, np.nan)
    known = np.zeros(shape, dtype=bool)

    def classify_nodes(indices: tuple[IntArray, ...]) -> None:
        """Classify the grid nodes at the given index arrays and store their results.

        Parameters
        ----------
        indices : tuple of IntArray
            One equal-length index array per axis.

        Returns
        -------
        None
            No return value.
        """
        coordinates = tuple(
            values[index] for values, index in zip(axis_values, indices, strict=True)
        )
        node_inside, node_score = _classify_slice(
            region, coordinates, free, fixed, membership_batch_size
        )
        inside[indices], score[indices], known[indices] = node_inside, node_score, True

    # Step 1: the coarse grid, with the last node of each axis.
    coarse = [np.unique(np.r_[np.arange(0, size, coarse_factor), size - 1]) for size in shape]
    classify_nodes(tuple(grid.ravel() for grid in np.meshgrid(*coarse, indexing="ij")))
    coarse_inside = inside[np.ix_(*coarse)]
    # Step 2: coarse cells with differing corner labels, grown by one cell in every direction.
    cells = tuple(size - 1 for size in coarse_inside.shape)
    corners = [
        coarse_inside[
            tuple(slice(start, start + size) for start, size in zip(offset, cells, strict=True))
        ]
        for offset in product((0, 1), repeat=len(shape))
    ]
    all_inside = np.logical_and.reduce(corners)
    mixed = np.logical_or.reduce(corners) & ~all_inside
    padded = np.pad(mixed, 1)
    marked = np.zeros(cells, dtype=bool)
    for offset in product((0, 1, 2), repeat=len(shape)):
        marked |= padded[
            tuple(slice(start, start + size) for start, size in zip(offset, cells, strict=True))
        ]
    # The cells of each fine node, per axis. A node inside a cell has one cell; a coarse node
    # between two cells belongs to both, its left and its right cell.
    right_cell = [
        np.clip(np.searchsorted(edges, np.arange(size), side="right") - 1, 0, edges.size - 2)
        for edges, size in zip(coarse, shape, strict=True)
    ]
    left_cell = [
        np.clip(np.searchsorted(edges, np.arange(size), side="left") - 1, 0, edges.size - 2)
        for edges, size in zip(coarse, shape, strict=True)
    ]

    def spread(cell_mask: BoolArray) -> BoolArray:
        """Return the fine nodes that lie in at least one selected coarse cell.

        Parameters
        ----------
        cell_mask : BoolArray
            Selected coarse cells.

        Returns
        -------
        BoolArray
            Mask with the full grid shape.
        """
        result = np.zeros(shape, dtype=bool)
        for choice in product((0, 1), repeat=len(shape)):
            cells_of_node = [
                (left_cell if side else right_cell)[axis] for axis, side in enumerate(choice)
            ]
            result |= cell_mask[np.ix_(*cells_of_node)]
        return result

    # Step 3: the fine nodes of the marked cells.
    classify_nodes(tuple(np.nonzero(spread(marked) & ~known)))
    # Step 4: every other node takes the common label of its cells, with a NaN score.
    filled = ~known
    inside[filled] = spread(all_inside)[filled]
    return inside.ravel(), score.ravel()


def _grid_fractions(
    step_size: float, displayed: int, maximum_grid_points: int | None
) -> FloatArray:
    """Return the unit grid fractions of one plotted interval after the grid-node check.

    ``step_size`` is a fraction of the interval length in ``(0, 1]``, so the grid has
    ``ceil(1 / step_size)`` equal segments and always includes both endpoints. Every
    spacing is therefore at most ``step_size``. Each displayed coordinate uses these
    fractions, so a slice queries ``(ceil(1 / step_size) + 1) ** displayed`` grid nodes.
    The check of that count runs before any grid array is allocated.

    Parameters
    ----------
    step_size : float
        Fraction of the interval length per segment, in ``(0, 1]``.
    displayed : int
        Number of displayed coordinates, 1, 2, or 3.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes. ``None`` removes the cap.

    Returns
    -------
    FloatArray, shape (n_segments + 1,)
        Equally spaced fractions from 0 to 1.

    Raises
    ------
    TypeError
        If ``maximum_grid_points`` is neither ``None`` nor an integer.
    ValueError
        If ``step_size`` is not a finite value in ``(0, 1]``, ``maximum_grid_points`` is
        not positive, or the queried grid nodes exceed ``maximum_grid_points``.

    Notes
    -----
    A step above one has no meaning beyond one segment. It most likely comes from a step in
    physical units, so the function raises instead of drawing one segment. Python integers
    count the nodes without overflow.
    """
    if not np.isfinite(step_size) or not 0 < step_size <= 1:
        raise ValueError("step_size must lie in (0, 1]")
    nodes = int(np.ceil(1.0 / step_size)) + 1
    if maximum_grid_points is not None:
        cap = validate_integer(maximum_grid_points, "maximum_grid_points", minimum=1)
        if nodes**displayed > cap:
            raise ValueError(
                f"the requested grid of {nodes**displayed:,} nodes exceeds "
                f"maximum_grid_points={cap:,}; increase step_size"
            )
    return np.linspace(0.0, 1.0, nodes)


def _membership_batch_rows(membership_batch_size: int | None) -> int | None:
    """Return the validated rows per membership query, or ``None`` for one query.

    Parameters
    ----------
    membership_batch_size : int | None
        Positive integer, or ``None`` for one query of every grid node.

    Returns
    -------
    int | None
        ``membership_batch_size`` as a built-in integer, or ``None``.

    Raises
    ------
    TypeError
        If the value is neither ``None`` nor an integer.
    ValueError
        If the value is an integer below one.
    """
    if membership_batch_size is None:
        return None
    return validate_integer(membership_batch_size, "membership_batch_size", minimum=1)


def _slice_envelope(region: CandidateRegion, free: tuple[int, ...]) -> Box:
    """Return the region's plot envelope at the displayed coordinates, in axis order.

    Parameters
    ----------
    region : CandidateRegion
        Region whose ``plot_envelope`` gives the plotted box.
    free : tuple[int, ...]
        Zero-based displayed coordinates in axis order.

    Returns
    -------
    Box
        Lower and upper limits of the displayed coordinates. An interval can have zero width.

    Raises
    ------
    TypeError
        If ``plot_envelope`` is not a :class:`~designoptpy.core.geometry.Box`.
    ValueError
        If its dimension differs from the region bounds.
    """
    envelope = region.plot_envelope
    if not isinstance(envelope, Box):
        raise TypeError("region plot_envelope must be a Box")
    if envelope.dimension != region.bounds.dimension:
        raise ValueError("region plot_envelope must have the region dimension")
    indices = np.asarray(free)
    return Box(envelope.lower[indices], envelope.upper[indices])


def _label_consistent_scores(
    inside: BoolArray, score: FloatArray, tiny: float
) -> tuple[FloatArray, BoolArray]:
    """Make plot scores agree in sign with the membership labels.

    An inside node keeps a score that is at most zero. An outside node keeps a positive
    score. Every other node gets a tiny score of the label's sign: ``-tiny`` inside and
    ``+tiny`` outside. A NaN score never agrees with a label, so it always gets the
    replacement.

    Parameters
    ----------
    inside : BoolArray
        Authoritative membership label of each grid node.
    score : FloatArray
        Signed score of each node, with the shape of ``inside``. NaN and signed infinity
        are allowed.
    tiny : float
        Positive finite replacement magnitude.

    Returns
    -------
    tuple[FloatArray, BoolArray]
        A new array of label-consistent scores, and the mask of the nodes whose input score
        already agreed with its label.

    Notes
    -----
    The label from ``classify`` is the membership. The score only locates the boundary
    between nodes of different labels. A score of the wrong sign, or NaN, has no usable
    magnitude. A tiny score of the label's sign keeps the zero level on the correct side of
    that node. The drawn region then equals the membership at every grid node.

    Linear interpolation between a tiny-score node and a node with score ``s`` of the other
    label puts the crossing at the fraction ``tiny / (tiny + |s|)`` of the grid edge. This
    is practically the tiny-score node. Between two tiny-score nodes, the crossing is the
    edge midpoint. When no score carries a magnitude, the plot therefore uses this midpoint
    rule.
    """
    consistent = (inside & (score <= 0.0)) | (~inside & (score > 0.0))
    result = np.array(score, dtype=float, copy=True)
    result[inside & ~consistent] = -tiny
    result[~inside & ~consistent] = tiny
    return result, consistent


def _contour_scores(inside: BoolArray, score: FloatArray) -> tuple[FloatArray, float]:
    """Prepare finite label-consistent scores whose zero level is the plotted boundary.

    Parameters
    ----------
    inside : BoolArray
        Authoritative membership label of each grid node.
    score : FloatArray
        Signed score of each node, with the shape of ``inside``.

    Returns
    -------
    tuple[FloatArray, float]
        The prepared scores and the border value ``max(1, max |finite score|)``. Inside nodes
        hold values in ``[-border, 0)``; outside nodes hold values in ``(0, border]``.

    Notes
    -----
    1. The function applies :func:`_label_consistent_scores` with
       ``tiny = numpy.spacing(border)``, the gap from ``border`` to the next float64 number.
    2. It replaces ``+inf`` by ``border`` and ``-inf`` by ``-border``. Signed infinity is a
       membership signal; it has no distance magnitude for interpolation.
    3. It replaces an exact zero by ``-tiny`` (the zero-score replacement). A zero-score
       node belongs to the inclusive region. The tiny negative value gives the zero level
       an interior side there.

    On an edge from a zero-score node to a neighbor with score ``s > 0``, the crossing lies
    at the fraction ``tiny / (tiny + s)`` of the edge from the node, not at the node. This
    shift is a rounding error when ``s`` is much larger than ``tiny``. It approaches one
    grid step when ``s`` is near ``tiny`` or smaller, for example for an affine score whose
    values are all far below one. The node labels do not change.

    The plotters also pad the grid with the value ``border`` on the outside, so that a
    region that reaches the envelope gets a closed boundary there.
    """
    finite = np.abs(score[np.isfinite(score)])
    border = float(max(1.0, float(np.max(finite, initial=0.0))))
    tiny = float(np.spacing(border))
    prepared, _ = _label_consistent_scores(inside, score, tiny)
    prepared[prepared == np.inf] = border
    prepared[prepared == -np.inf] = -border
    prepared[prepared == 0.0] = -tiny
    return prepared, border


def _closed_surface(
    envelope: Box, fractions: FloatArray, inside: BoolArray, score: FloatArray
) -> tuple[FloatArray, IntArray]:
    """Return the closed zero-score surface of a labeled three-dimensional grid.

    Parameters
    ----------
    envelope : Box
        Plotted envelope at the three displayed coordinates. An interval can have zero width.
    fractions : FloatArray, shape (n,)
        Increasing unit grid fractions from 0 to 1, shared by the three axes, ``n >= 2``.
    inside, score : ndarray, shape (n, n, n)
        Labels and signed scores at the grid nodes, in ``indexing="ij"`` order.

    Returns
    -------
    tuple[FloatArray, IntArray]
        Distinct physical vertices, shape ``(n_vertices, 3)``, and triangle vertex indices,
        shape ``(n_faces, 3)``. Both are empty when no node is inside or when fewer than two
        envelope intervals have positive width.

    Notes
    -----
    1. The function prepares the scores with :func:`_contour_scores`.
    2. It adds an outside layer of value ``border`` one grid step beyond each envelope face.
    3. It extracts the zero level with :func:`designoptpy.core.plotting.marching_tetrahedra` on
       the unit fraction grid. The fraction grid stays strictly increasing when a physical
       interval has zero width.
    4. It clips the vertices to ``[0, 1]``. The outside layer then closes a region that
       reaches the envelope with caps on the envelope faces.
    5. A zero-width interval makes the two opposite caps coincide, so the function keeps
       only the lower cap. The result is one sheet at the fixed coordinate. A line or point
       envelope has no drawable triangle, and the envelope is never widened to make one.
    6. It maps the vertices to physical coordinates with :meth:`Box.interpolate`. It then
       merges repeated vertices and removes collapsed and duplicate triangles.

    The extraction interpolates linearly along grid edges. It is therefore exact for an
    affine score that step 1 keeps unchanged: no exact zero score and no score of the wrong
    sign. The zero-score replacement of :func:`_contour_scores` can move a crossing by up to
    one grid step.
    """
    empty = (np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=np.int64))
    fixed_axes = envelope.lower == envelope.upper
    if np.count_nonzero(~fixed_axes) < 2 or not np.any(inside):
        return empty
    prepared, border = _contour_scores(inside, score)
    padded = np.full(tuple(size + 2 for size in prepared.shape), border)
    padded[1:-1, 1:-1, 1:-1] = prepared
    padded_fractions = np.r_[
        fractions[0] - (fractions[1] - fractions[0]),
        fractions,
        fractions[-1] + (fractions[-1] - fractions[-2]),
    ]
    grids = np.meshgrid(padded_fractions, padded_fractions, padded_fractions, indexing="ij")
    triangles = marching_tetrahedra(grids[0], grids[1], grids[2], padded, 0.0)
    if not triangles:
        return empty
    unit = np.clip(np.asarray(triangles, dtype=float), 0.0, 1.0)
    if np.any(fixed_axes):
        fixed_axis = int(np.flatnonzero(fixed_axes)[0])
        unit = unit[np.all(unit[:, :, fixed_axis] == 0.0, axis=1)]
        if unit.shape[0] == 0:
            return empty
    physical = envelope.interpolate(unit.reshape(-1, 3))
    vertices, inverse = np.unique(physical, axis=0, return_inverse=True)
    faces = np.asarray(inverse, dtype=np.int64).reshape(-1, 3)
    faces = faces[
        (faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])
    ]
    # Clipping can produce the same triangle twice at an envelope edge.
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return vertices, faces[np.sort(first)]


def _complete_slice(
    coordinates: Sequence[FloatArray],
    free: tuple[int, ...],
    fixed: FloatArray,
) -> FloatArray:
    """Embed projected coordinates into full-dimensional fixed designs.

    Parameters
    ----------
    coordinates : Sequence[FloatArray]
        One vector per free coordinate, all with ``n_points`` entries.
    free : tuple[int, ...]
        Zero-based indices of the free coordinates, in the order of ``coordinates``.
    fixed : FloatArray, shape (n_variables,)
        Values of the fixed coordinates; entries at ``free`` are replaced.

    Returns
    -------
    FloatArray, shape (n_points, n_variables)
        Full designs.
    """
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
    dimensions: tuple[int, ...] | None = None,
    y_value: float = 0.0,
    maximum_grid_points: int | None = 2_000_000,
    membership_batch_size: int | None = 10_000,
    **kwargs: object,
) -> tuple[object, ...]:
    """Plot the inside intervals of a one-dimensional candidate-space slice.

    The function classifies membership labels and signed scores on a regular grid over the
    region's ``plot_envelope`` at the displayed coordinate. It draws one line per connected
    run of inside grid nodes. It moves each run endpoint to the zero crossing of the score
    line between the inside node and its outside neighbor, when both scores can locate that
    crossing.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    region : CandidateRegion
        Candidate region that supplies labels and signed scores (``classify``) and the
        plotted interval (``plot_envelope``).
    step_size : float
        Fraction of the plotted interval, in ``(0, 1]``. The grid uses ``ceil(1 / step_size)``
        equal segments, so every spacing is at most ``step_size`` times the interval length
        and both endpoints are nodes.
    fixed_variables : object | None
        One value per region coordinate. Use NaN for the one displayed
        coordinate and finite in-bounds values for all fixed coordinates.
        ``None`` displays the entire region when its dimension is 1.
    dimensions : tuple[int, ...] | None
        The displayed coordinate as a one-element tuple. It must be the NaN coordinate of
        ``fixed_variables``. ``None`` takes it from ``fixed_variables``.
    y_value : float
        Vertical coordinate used to display the one-dimensional region.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes, ``ceil(1 / step_size) + 1``, default
        2,000,000. A larger count raises ``ValueError`` before any allocation; increase
        ``step_size``. ``None`` removes the cap.
    membership_batch_size : int | None
        Positive maximum number of rows of one membership query, default 10,000. ``None``
        classifies every grid node in one query. The batch size changes only time and
        memory, not the drawn intervals.
    **kwargs : object
        Matplotlib line properties for every inside interval; supplied values override the
        defaults: the blue of the Paul Tol palette, three-point width, and flat line ends.

    Returns
    -------
    tuple[object, ...]
        Line artists for the inside intervals. The tuple is empty when
        no grid node is classified inside.

    Raises
    ------
    ValueError
        If ``step_size`` lies outside ``(0, 1]``, the queried grid nodes exceed
        ``maximum_grid_points``, an integer option is below one, or ``fixed_variables`` or
        ``dimensions`` is invalid.
    TypeError
        If ``maximum_grid_points`` or ``membership_batch_size`` is neither ``None`` nor an
        integer.

    Notes
    -----
    The labels decide the runs. Joining two neighboring node scores with a straight line is
    linear interpolation. Its zero crossing lies at the fraction ``s_out / (s_out - s_in)``
    of the grid edge, measured from the outside node. The plotter interpolates an endpoint
    only when both scores are finite and agree in sign with their labels (inside at most
    zero, outside positive). Otherwise it keeps the inside node, because the scores give no
    usable crossing. A run that reaches an end of the envelope keeps that end.

    The crossing is exact for an affine score, a weighted sum of the coordinates plus a
    constant. A single inside node without usable neighbor scores gives coincident line
    endpoints. Features and gaps narrower than the spacing can be missed. Finer spacing can
    resolve smaller features and requires more classification work.
    """

    free, fixed = _slice_coordinates(region, 1, fixed_variables, dimensions)
    # The grid-node cap rejects a request before the envelope and the grid exist.
    fractions = _grid_fractions(step_size, 1, maximum_grid_points)
    batch_rows = _membership_batch_rows(membership_batch_size)
    envelope = _slice_envelope(region, free)
    values = envelope.interpolate(fractions[:, None])[:, 0]
    inside, score = _classify_slice(region, (values,), free, fixed, batch_rows)
    transitions = np.diff(np.pad(inside.astype(int), (1, 1)))
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1) - 1
    # Only the consistency mask is used here, so the replacement magnitude has no effect.
    _, consistent = _label_consistent_scores(inside, score, 1.0)
    usable = consistent & np.isfinite(score)

    def crossing(outside: int, inside_node: int) -> float:
        """Return the zero of the score line from an outside node to an inside node.

        Parameters
        ----------
        outside : int
            Index of an outside grid node with positive signed score.
        inside_node : int
            Adjacent inside grid node with nonpositive signed score.

        Returns
        -------
        float
            Coordinate of the linearly interpolated zero score between the two nodes.
            Scaling both endpoint scores by their maximum magnitude preserves the
            crossing fraction while reducing overflow risk. This is a linear boundary
            approximation within one sampled interval.
        """
        scale = max(abs(score[outside]), abs(score[inside_node]))
        outside_score, inside_score = score[outside] / scale, score[inside_node] / scale
        fraction = outside_score / (outside_score - inside_score)
        return float((1.0 - fraction) * values[outside] + fraction * values[inside_node])

    intervals: list[tuple[float, float]] = []
    # tolist gives Python int indices, which match the int parameters of crossing.
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        lower, upper = float(values[start]), float(values[stop])
        if start > 0 and usable[start - 1] and usable[start]:
            lower = crossing(start - 1, start)
        if stop < values.size - 1 and usable[stop] and usable[stop + 1]:
            upper = crossing(stop + 1, stop)
        intervals.append((lower, upper))
    style = {
        "color": ITEM_COLORS[0],
        "linewidth": 3.0,
        "solid_capstyle": "butt",
        **cast(dict[str, Any], kwargs),
    }
    return tuple(
        axes.plot([lower, upper], [y_value, y_value], **style)[0] for lower, upper in intervals
    )


def plot_candidate_space_2d(
    axes: Axes,
    region: CandidateRegion,
    *,
    step_size: float = 0.001,
    fixed_variables: object | None = None,
    dimensions: tuple[int, ...] | None = None,
    maximum_grid_points: int | None = 2_000_000,
    membership_batch_size: int | None = 10_000,
    coarse_factor: int | None = None,
    **kwargs: object,
) -> object:
    """Plot the filled region of a two-dimensional candidate-space slice.

    The function classifies membership labels and signed scores on a regular grid over the
    region's ``plot_envelope`` at the displayed coordinates. It fills the area where the
    interpolated label-consistent score is at most zero.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    region : CandidateRegion
        Candidate region that supplies labels and signed scores (``classify``) and the
        plotted box (``plot_envelope``).
    step_size : float
        Fraction of each plotted interval, in ``(0, 1]``. The grid uses
        ``ceil(1 / step_size)`` equal segments per axis, so every spacing is at most
        ``step_size`` times the interval length and both endpoints are nodes.
    fixed_variables : object | None
        One value per region coordinate. Use NaN for the two displayed
        coordinates and finite in-bounds values for all fixed coordinates.
        ``None`` displays the entire region when its dimension is 2.
    dimensions : tuple[int, ...] | None
        The displayed coordinates in axis order: horizontal, then vertical. They must be
        the NaN coordinates of ``fixed_variables``. ``None`` uses increasing index order.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes, ``(ceil(1 / step_size) + 1) ** 2``, default
        2,000,000. A larger count raises ``ValueError`` before any allocation; increase
        ``step_size``. The outside layer of the contour step is not queried and does not
        count. ``None`` removes the cap.
    membership_batch_size : int | None
        Positive maximum number of rows of one membership query, default 10,000. ``None``
        classifies every grid node in one query. The batch size changes only time and
        memory, not the drawn region.
    coarse_factor : int | None
        Optional coarse-to-fine classification, default ``None``: every grid node is
        classified. A positive integer ``f`` classifies every ``f``-th node on each axis
        first, then only the fine nodes of the coarse cells whose corner labels differ and
        of the cells next to them; every other node takes the common label of its coarse
        cell. The classified rows drop from about ``n ** k`` to ``(n / f) ** k`` plus the
        nodes near the boundary, for ``n`` nodes per axis and ``k`` displayed coordinates.
        Tradeoff: the picture can change. A hole, an island, or a thin part of the region
        that changes no coarse corner label is missed, and so is a region that holds no
        coarse node. Without the option the same limit holds at one fine step. Labels,
        result signals, and random streams do not change.
    **kwargs : object
        Matplotlib ``contourf`` properties. Without ``colors``, ``color``, or ``cmap``, the
        fill uses the blue of the Paul Tol palette with a thin darker outline on the region
        boundary. Without ``alpha``, the fill opacity is 0.25.

    Returns
    -------
    object
        The filled contour set (:class:`matplotlib.contour.QuadContourSet`), or an empty
        tuple when no grid node is inside.

    Raises
    ------
    ValueError
        If ``step_size`` lies outside ``(0, 1]``, the queried grid nodes exceed
        ``maximum_grid_points``, an integer option is below one, or ``fixed_variables`` or
        ``dimensions`` is invalid.
    TypeError
        If ``maximum_grid_points`` or ``membership_batch_size`` is neither ``None`` nor an
        integer.

    Notes
    -----
    1. The labels decide the side of each grid node. The scores locate the boundary between
       nodes of different labels (:func:`_contour_scores`). A NaN score, or a score whose
       sign disagrees with its label, gets a tiny score of the label's sign. The filled
       region then equals the membership at every grid node.
    2. The function pads the score grid with one outside layer of value ``border``. Its
       zero level closes a region that reaches the envelope. The layer sits on the envelope
       boundary, so the closing edges lie exactly on it.
    3. It fills between the levels ``-border`` and ``0``. Linear interpolation along the
       grid edges (marching squares) locates the zero crossings. The crossing is exact for
       an affine score, except next to an exact zero score. The zero-score replacement of
       :func:`_contour_scores` can move such a crossing by up to one grid step. When the
       scores carry no magnitude, the boundary falls at the midpoints between nodes of
       different labels.

    A zero-width envelope interval gives a zero-area fill. Features and gaps narrower than
    the spacing can be missed. Finer spacing increases resolution, classification work, and
    rendering allocations. The default ``maximum_grid_points`` admits the default step 0.001
    (1,002,001 nodes) and rejects a step below 1/1413, about 0.00071.
    """

    sampled = _sample_slice_2d(
        region,
        step_size,
        fixed_variables,
        dimensions,
        maximum_grid_points,
        membership_batch_size,
        coarse_factor,
    )
    return _draw_slice_2d(axes, sampled, kwargs)


_SampledSlice2D = tuple[FloatArray, FloatArray, FloatArray, float] | None


def _sample_slice_2d(
    region: CandidateRegion,
    step_size: float,
    fixed_variables: object | None,
    dimensions: tuple[int, ...] | None,
    maximum_grid_points: int | None,
    membership_batch_size: int | None,
    coarse_factor: int | None = None,
) -> _SampledSlice2D:
    """Classify the grid of a two-dimensional slice and prepare its padded contour scores.

    This is the sampling step of :func:`plot_candidate_space_2d`; the parameters have the
    meaning stated there. The step draws nothing, so its record can be drawn again.

    Parameters
    ----------
    region : CandidateRegion
        Region that supplies labels, scores, and the plot envelope.
    step_size : float
        Grid step as a fraction of each plotted interval, in ``(0, 1]``.
    fixed_variables : object | None
        Fixed coordinate values with NaN at the two displayed coordinates, or ``None``.
    dimensions : tuple[int, ...] | None
        Displayed coordinates in axis order, or ``None``.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes, or ``None``.
    membership_batch_size : int | None
        Positive rows per membership query, or ``None`` for one query.
    coarse_factor : int | None
        Positive coarse-grid spacing in fine steps, or ``None`` to classify every node.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, float] or None
        Padded horizontal and vertical node values, the padded score grid of shape
        ``(n_y + 2, n_x + 2)``, and the border value. ``None`` when no grid node is inside.

    Raises
    ------
    ValueError
        As :func:`plot_candidate_space_2d`.
    TypeError
        As :func:`plot_candidate_space_2d`.
    """
    free, fixed = _slice_coordinates(region, 2, fixed_variables, dimensions)
    # The grid-node cap rejects a request before the envelope and the grid exist.
    fractions = _grid_fractions(step_size, 2, maximum_grid_points)
    batch_rows = _membership_batch_rows(membership_batch_size)
    envelope = _slice_envelope(region, free)
    x, y = envelope.interpolate(np.column_stack((fractions, fractions))).T
    if coarse_factor is None:
        x_grid, y_grid = np.meshgrid(x, y)
        inside, score = _classify_slice(
            region, (x_grid.ravel(), y_grid.ravel()), free, fixed, batch_rows
        )
    else:
        factor = validate_integer(coarse_factor, "coarse_factor", minimum=1)
        inside, score = _classify_coarse_to_fine(region, (x, y), free, fixed, batch_rows, factor)
        # The refined grid has (x, y) index order; the contour grid has rows of y.
        inside = inside.reshape(x.size, y.size).T.ravel()
        score = score.reshape(x.size, y.size).T.ravel()
    if not np.any(inside):
        return None
    prepared, border = _contour_scores(inside, score)
    padded = np.full((y.size + 2, x.size + 2), border)
    padded[1:-1, 1:-1] = prepared.reshape(y.size, x.size)
    # The outside layer repeats the envelope limits, so its cells have zero width.
    x_padded = np.r_[x[0], x, x[-1]]
    y_padded = np.r_[y[0], y, y[-1]]
    return x_padded, y_padded, padded, border


def _draw_slice_2d(axes: Axes, sampled: _SampledSlice2D, kwargs: Mapping[str, object]) -> object:
    """Fill the zero-level region of a sampled two-dimensional slice.

    This is the drawing step of :func:`plot_candidate_space_2d`.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes that receive the fill.
    sampled : tuple or None
        Record of :func:`_sample_slice_2d`.
    kwargs : Mapping[str, object]
        Matplotlib ``contourf`` properties, with the defaults of
        :func:`plot_candidate_space_2d`.

    Returns
    -------
    object
        The filled contour set, or an empty tuple when ``sampled`` is ``None``.
    """
    if sampled is None:
        return ()
    x_padded, y_padded, padded, border = sampled
    style = dict(cast(dict[str, Any], kwargs))
    default_color = not any(name in style for name in ("colors", "color", "cmap"))
    if default_color:
        style["colors"] = ITEM_COLORS[0]
    style.setdefault("alpha", 0.25)
    filled = axes.contourf(x_padded, y_padded, padded, levels=[-border, 0.0], **style)
    if default_color:
        # A thin darker outline marks the boundary, also where translucent fills overlap.
        axes.contour(
            x_padded,
            y_padded,
            padded,
            levels=[0.0],
            colors=[to_hex(darker_color(ITEM_COLORS[0]))],
            linewidths=1.0,
        )
    return filled


def plot_candidate_space_3d(
    axes: Axes,
    region: CandidateRegion,
    *,
    step_size: float = 0.01,
    fixed_variables: object | None = None,
    dimensions: tuple[int, ...] | None = None,
    maximum_grid_points: int | None = 2_000_000,
    membership_batch_size: int | None = 10_000,
    coarse_factor: int | None = None,
    **kwargs: object,
) -> Poly3DCollection:
    """Plot the closed boundary surface of a three-dimensional candidate-space slice.

    The function classifies membership labels and signed scores on a regular grid over the
    region's ``plot_envelope`` at the displayed coordinates. It draws the zero-level surface
    of the label-consistent scores as one triangle collection.

    Parameters
    ----------
    axes : Axes
        Matplotlib three-dimensional axes supplied by the caller. The function draws into
        these axes.
    region : CandidateRegion
        Candidate region that supplies labels and signed scores (``classify``) and the
        plotted box (``plot_envelope``).
    step_size : float
        Fraction of each plotted interval, in ``(0, 1]``. The grid uses
        ``ceil(1 / step_size)`` equal segments per axis, so every spacing is at most
        ``step_size`` times the interval length and both endpoints are nodes.
    fixed_variables : object | None
        One value per region coordinate. Use NaN for the three displayed
        coordinates and finite in-bounds values for all fixed coordinates.
        ``None`` displays the entire region when its dimension is 3.
    dimensions : tuple[int, ...] | None
        The displayed coordinates in axis order: x, y, then z. They must be the NaN
        coordinates of ``fixed_variables``. ``None`` uses increasing index order.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes, ``(ceil(1 / step_size) + 1) ** 3``, default
        2,000,000. A larger count raises ``ValueError`` before any allocation; increase
        ``step_size``. The outside layer of the surface step is not queried and does not
        count; it gives ``(ceil(1 / step_size) + 3) ** 3`` padded nodes. ``None`` removes
        the cap.
    membership_batch_size : int | None
        Positive maximum number of rows of one membership query, default 10,000. ``None``
        classifies every grid node in one query. The batch size changes only time and
        memory, not the drawn surface.
    coarse_factor : int | None
        Optional coarse-to-fine classification, default ``None``: every grid node is
        classified. A positive integer ``f`` classifies every ``f``-th node on each axis
        first, then only the fine nodes of the coarse cells whose corner labels differ and
        of the cells next to them; every other node takes the common label of its coarse
        cell. The classified rows drop from about ``n ** k`` to ``(n / f) ** k`` plus the
        nodes near the boundary, for ``n`` nodes per axis and ``k`` displayed coordinates.
        Tradeoff: the picture can change. A hole, an island, or a thin part of the region
        that changes no coarse corner label is missed, and so is a region that holds no
        coarse node. Without the option the same limit holds at one fine step. Labels,
        result signals, and random streams do not change.
        With the option, the one-grid-step vertex bound of the Notes holds only inside the
        refined cells.
    **kwargs : object
        Matplotlib ``Poly3DCollection`` properties. Supplied face color, edge color, or
        alpha overrides the translucent defaults: face color the blue of the Paul Tol
        palette, shaded by the direction of each triangle, and opaque. Without a supplied
        alpha, the edges take the face colors, which closes the hairline seams between
        triangles; with a supplied alpha, the triangles have no edges.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        One triangle collection added to ``axes``. It holds no triangle when no grid node is
        inside, or when fewer than two displayed envelope intervals have positive width.
        A planar envelope, with one zero-width interval, gives one sheet at its fixed
        coordinate.

    Raises
    ------
    ValueError
        If ``step_size`` lies outside ``(0, 1]``, the queried grid nodes exceed
        ``maximum_grid_points``, an integer option is below one, or ``fixed_variables`` or
        ``dimensions`` is invalid.
    TypeError
        If ``maximum_grid_points`` or ``membership_batch_size`` is neither ``None`` nor an
        integer.

    Notes
    -----
    The labels decide the side of each grid node. The scores locate the boundary between
    nodes of different labels (:func:`_contour_scores`), so the drawn region equals the
    membership at every grid node. An outside layer around the grid closes a region that
    reaches the envelope with caps on the envelope faces (:func:`_closed_surface`). Marching
    tetrahedra interpolates linearly along grid edges, so the surface is exact for an affine
    score, except next to an exact zero score (see Accuracy). When the scores carry no
    magnitude, the surface passes through the midpoints between nodes of different labels.

    Accuracy. The drawn surface is exact for an affine score when the score preprocessing
    keeps the affine values. An affine score is a weighted sum of the coordinates plus a
    constant. The preprocessing keeps the values when every score agrees in sign with its
    label and no grid node has an exact zero score.

    For any score, each vertex lies within one grid step of a membership change in each
    coordinate. One grid step is the node spacing of a coordinate, at most ``step_size``
    times its envelope interval. Both statements also hold for the cut edges on the envelope
    faces, the curves where the boundary meets a face of ``plot_envelope``. Each boundary
    vertex lies on a tetrahedron edge (a cell edge or a cell diagonal). The two end nodes of
    that edge have different labels, so the membership changes on that edge. The
    interpolated crossing is exact for an affine score. Otherwise it can lie anywhere on the
    edge, which spans at most one grid step in each coordinate.

    Zero-score exception. The preprocessing replaces an accepted zero score by ``-e``, with
    ``e = numpy.spacing(max(1, max |finite score|))``, the zero-score replacement. On an
    edge from that node to a neighbor with score ``s > 0``, the crossing then lies at the
    fraction ``e / (e + s)`` of the edge from the node, not at the node. This shift is a
    rounding error when ``s`` is much larger than ``e``. It approaches one grid step when
    ``s`` is near ``e`` or smaller, for example for an affine score whose values are all far
    below one. The one-grid-step bound still holds, because the replacement keeps the node
    labels.

    The triangles between the vertices are not checked against the membership, so the bound
    applies to the vertices. A cap vertex on an envelope face starts on an edge to the
    outside layer, and clipping moves it back to its inside face node. The cut edge
    therefore joins the crossings on the face edges only. It has the same accuracy as the
    other boundary vertices.

    Features and gaps thinner than the spacing can be missed. The work is the classification
    of ``(ceil(1 / step_size) + 1) ** 3`` grid nodes plus a loop over the grid cells that the
    surface crosses. The default ``maximum_grid_points`` admits the default step 0.01
    (1,030,301 nodes) and rejects a step below 1/124, about 0.0081.
    """

    sampled = _sample_slice_3d(
        region,
        step_size,
        fixed_variables,
        dimensions,
        maximum_grid_points,
        membership_batch_size,
        coarse_factor,
    )
    return _draw_slice_3d(axes, sampled, kwargs)


def _sample_slice_3d(
    region: CandidateRegion,
    step_size: float,
    fixed_variables: object | None,
    dimensions: tuple[int, ...] | None,
    maximum_grid_points: int | None,
    membership_batch_size: int | None,
    coarse_factor: int | None = None,
) -> tuple[FloatArray, IntArray]:
    """Classify the grid of a three-dimensional slice and extract its closed surface.

    This is the sampling step of :func:`plot_candidate_space_3d`; the parameters have the
    meaning stated there. The step draws nothing, so its record can be drawn again.

    Parameters
    ----------
    region : CandidateRegion
        Region that supplies labels, scores, and the plot envelope.
    step_size : float
        Grid step as a fraction of each plotted interval, in ``(0, 1]``.
    fixed_variables : object | None
        Fixed coordinate values with NaN at the three displayed coordinates, or ``None``.
    dimensions : tuple[int, ...] | None
        Displayed coordinates in axis order, or ``None``.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes, or ``None``.
    membership_batch_size : int | None
        Positive rows per membership query, or ``None`` for one query.
    coarse_factor : int | None
        Positive coarse-grid spacing in fine steps, or ``None`` to classify every node.

    Returns
    -------
    tuple[FloatArray, IntArray]
        Surface vertices, shape ``(n_vertices, 3)``, and triangle vertex indices, shape
        ``(n_faces, 3)``, as :func:`_closed_surface` returns them.

    Raises
    ------
    ValueError
        As :func:`plot_candidate_space_3d`.
    TypeError
        As :func:`plot_candidate_space_3d`.
    """
    free, fixed = _slice_coordinates(region, 3, fixed_variables, dimensions)
    # The grid-node cap rejects a request before the envelope and the grid exist.
    fractions = _grid_fractions(step_size, 3, maximum_grid_points)
    batch_rows = _membership_batch_rows(membership_batch_size)
    envelope = _slice_envelope(region, free)
    axis_values = envelope.interpolate(np.column_stack((fractions, fractions, fractions))).T
    if coarse_factor is None:
        grids = np.meshgrid(*axis_values, indexing="ij")
        inside, score = _classify_slice(
            region, tuple(grid.ravel() for grid in grids), free, fixed, batch_rows
        )
    else:
        factor = validate_integer(coarse_factor, "coarse_factor", minimum=1)
        inside, score = _classify_coarse_to_fine(
            region, tuple(axis_values), free, fixed, batch_rows, factor
        )
    shape = (fractions.size,) * 3
    return _closed_surface(envelope, fractions, inside.reshape(shape), score.reshape(shape))


def _draw_slice_3d(
    axes: Axes, sampled: tuple[FloatArray, IntArray], kwargs: Mapping[str, object]
) -> Poly3DCollection:
    """Add the triangle surface of a sampled three-dimensional slice to the axes.

    This is the drawing step of :func:`plot_candidate_space_3d`.

    Parameters
    ----------
    axes : Axes
        Matplotlib three-dimensional axes that receive the surface.
    sampled : tuple[FloatArray, IntArray]
        Record of :func:`_sample_slice_3d`.
    kwargs : Mapping[str, object]
        Matplotlib ``Poly3DCollection`` properties, with the defaults of
        :func:`plot_candidate_space_3d`.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        The triangle collection added to ``axes``.
    """
    vertices, faces = sampled
    triangles = vertices[faces]
    style = dict(cast(dict[str, Any], kwargs))
    default_faces = "facecolor" not in style and "facecolors" not in style
    if default_faces:
        # Two-sided Lambert shading: a triangle is brighter the more it faces the light, from
        # either side, so the surface reads in depth whatever the triangle orientation.
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        light = np.array([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
        facing = np.abs(normals @ light) / np.where(lengths > 0.0, lengths, 1.0)
        base = np.asarray(to_rgba(ITEM_COLORS[0])[:3])
        style["facecolors"] = np.clip(base * (0.55 + 0.6 * facing[:, np.newaxis]), 0.0, 1.0)
    if "edgecolor" not in style and "edgecolors" not in style:
        # An opaque surface closes its seams with edges in the face colors. Edges on a
        # translucent surface would draw each seam twice as dark.
        opaque = default_faces and "alpha" not in style
        style["edgecolors"] = style["facecolors"] if opaque else "none"
        if opaque:
            style.setdefault("linewidths", 0.3)
    collection = Poly3DCollection(list(triangles), **style)
    cast(Any, axes).add_collection3d(collection, autolim=bool(faces.shape[0]))
    return collection


def plot_region(
    axes: Axes,
    region: CandidateRegion,
    *,
    dimensions: tuple[int, ...] | None = None,
    fixed_variables: object | None = None,
    step_size: float | None = None,
    maximum_grid_points: int | None = 2_000_000,
    membership_batch_size: int | None = 10_000,
    coarse_factor: int | None = None,
    **kwargs: object,
) -> object:
    """Plot a one-, two-, or three-dimensional candidate-space slice.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    region : CandidateRegion
        Candidate region that supplies labels and signed scores (``classify``) and the
        plotted box (``plot_envelope``).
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
        Fraction of each plotted interval of ``region.plot_envelope``, in ``(0, 1]``. The
        grid uses ``ceil(1 / step_size)`` equal segments per axis.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes, ``(ceil(1 / step_size) + 1) ** k`` for k
        displayed coordinates, default 2,000,000. A larger count raises ``ValueError``
        before any allocation; increase ``step_size``. ``None`` removes the cap.
    membership_batch_size : int | None
        Positive maximum number of rows of one membership query, default 10,000. ``None``
        classifies every grid node in one query. The batch size changes only time and
        memory.
    coarse_factor : int | None
        Optional coarse-to-fine classification of two- and three-dimensional slices, default
        ``None`` (every node). See :func:`plot_candidate_space_2d`. It can miss features
        narrower than ``coarse_factor`` grid steps. A one-dimensional slice ignores it.
    **kwargs : object
        Artist properties forwarded unchanged to the selected one-, two-, or
        three-dimensional candidate-space renderer.

    Returns
    -------
    object
        The selected renderer's artists. This is a tuple of line artists in one dimension,
        a filled contour set or an empty tuple in two dimensions, or one triangle collection
        in three dimensions. The function draws into the supplied axes.

    Raises
    ------
    ValueError
        If the slice selection is invalid, ``step_size`` lies outside ``(0, 1]``, or the
        queried grid nodes exceed ``maximum_grid_points``.
    TypeError
        If ``maximum_grid_points`` or ``membership_batch_size`` is neither ``None`` nor an
        integer.

    Notes
    -----
    Fixing omitted coordinates gives a cross-section of the region, called a slice.
    All renderers classify finite grids. The labels decide the side of each grid node. The
    scores locate the boundary between nodes by linear interpolation. The displayed
    geometry is therefore approximate except for affine scores.
    Smaller ``step_size`` can reveal smaller features and increases work and memory.
    For small spacing and k displayed coordinates, grid work grows roughly as
    ``step_size ** (-k)``. ``None`` selects 0.001 in one or two dimensions and 0.01
    in three dimensions.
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
            dimensions=dimensions,
            maximum_grid_points=maximum_grid_points,
            membership_batch_size=membership_batch_size,
            **style,
        )
    if plot_dimension == 2:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_2d(
            axes,
            region,
            step_size=0.001 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            dimensions=dimensions,
            maximum_grid_points=maximum_grid_points,
            membership_batch_size=membership_batch_size,
            coarse_factor=coarse_factor,
            **style,
        )
    if plot_dimension == 3:
        style = cast(dict[str, Any], kwargs)
        return plot_candidate_space_3d(
            axes,
            region,
            step_size=0.01 if step_size is None else step_size,
            fixed_variables=fixed_variables,
            dimensions=dimensions,
            maximum_grid_points=maximum_grid_points,
            membership_batch_size=membership_batch_size,
            coarse_factor=coarse_factor,
            **style,
        )
    raise ValueError("candidate-space plotting supports one to three free dimensions")


def plot_component_regions(
    axes: Axes | Sequence[Axes] | NDArray[np.object_],
    regions: Sequence[CandidateRegion],
    *,
    step_size: float | None = None,
    maximum_grid_points: int | None = 2_000_000,
    membership_batch_size: int | None = 10_000,
    coarse_factor: int | None = None,
    **kwargs: object,
) -> tuple[object, ...]:
    """Plot the candidate region of each component in that component's own coordinates.

    A component is a group of design variables, such as the thickness and the modulus of one
    truss element, or the coordinates of one movable node. Component optimization returns one
    candidate region per component, in the component's own coordinates
    (``ComponentOptimizationResult.candidate_regions``). The function draws each region whole
    with :func:`plot_region`: one panel per component (tiles), or all regions on one axes
    (overlay).

    Parameters
    ----------
    axes : Axes, sequence of Axes, or ndarray of Axes
        One ``Axes`` overlays every region on it. A sequence or NumPy array holds one ``Axes``
        per region, in region order; an array is read in row-major order. A three-coordinate
        region needs ``Axes3D``; a one- or two-coordinate region needs two-dimensional axes.
    regions : sequence of CandidateRegion
        One region per component, each with ``region.bounds.dimension`` of one to three. An
        empty sequence draws nothing.
    step_size, maximum_grid_points, membership_batch_size, coarse_factor
        Grid controls of :func:`plot_region`, with its defaults and tradeoffs, applied to every
        region.
    **kwargs : object
        Artist properties forwarded to :func:`plot_region` for every region.

    Returns
    -------
    tuple of object
        The artists that :func:`plot_region` returns for each region, in region order. An empty
        tuple for no regions.

    Raises
    ------
    TypeError
        If ``kwargs`` holds ``dimensions`` or ``fixed_variables`` (each region is drawn whole),
        ``axes`` holds an object that is not an ``Axes``, or a three-coordinate region meets
        two-dimensional axes.
    ValueError
        If a region has more than three coordinates, the number of axes differs from the
        number of regions, an overlay mixes coordinate counts or has one-coordinate regions,
        or a one- or two-coordinate region meets ``Axes3D``. These checks run before anything
        is drawn. :func:`plot_region` raises its own errors, for example for a grid above
        ``maximum_grid_points``.

    Notes
    -----
    A component solution space is a Cartesian product of component regions: each component
    may take any value in its own region, whatever the other components take. Each region can
    therefore be shown in its own variables without a slice through the others. The caller
    labels the axes, sets the titles, and creates the figure.

    Limit: the structure checks run before drawing, but :func:`plot_region` classifies the
    grid of each region only when it draws that region. A failure for a later region, such as
    a grid above ``maximum_grid_points`` for a three-coordinate region, propagates and leaves
    the earlier regions drawn.
    """
    if "dimensions" in kwargs or "fixed_variables" in kwargs:
        raise TypeError("each region is drawn whole; do not pass dimensions or fixed_variables")
    if not regions:
        return ()
    targets = _component_targets(axes, [region.bounds.dimension for region in regions])
    # Artist properties, checked by the renderer that plot_region selects.
    style = cast(dict[str, Any], kwargs)
    return tuple(
        plot_region(
            target,
            region,
            step_size=step_size,
            maximum_grid_points=maximum_grid_points,
            membership_batch_size=membership_batch_size,
            coarse_factor=coarse_factor,
            **style,
        )
        for target, region in zip(targets, regions, strict=True)
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ComponentProductMesh(ImmutableArrayRecord):
    """Store the display surface of an xy component region times a z component interval.

    :func:`component_product_mesh` returns this record.

    Attributes
    ----------
    vertices : FloatArray
        Two rows per accepted xy sample, in input order: row ``2k`` holds the xy sample ``k``
        at the smallest accepted z value, and row ``2k + 1`` holds it at the largest. Shape
        ``(2 * n_accepted_xy, 3)``, or ``(0, 3)`` without a definition.
    faces : IntArray
        Outward-oriented triangles as zero-based rows of ``vertices``, ``int64`` with shape
        ``(n_faces, 3)``. The shape is ``(0, 3)`` unless ``product_dimension == 3``.
    projection_defined : tuple[bool, bool]
        ``(xy has an accepted sample, z has an accepted sample)``. Each flag is independent
        of the other.
    product_dimension : int | None
        Affine dimension of the sampled product: 0 a point, 1 a line, 2 a plane, 3 a solid.
        ``None`` without a definition, or when the orientation arithmetic leaves the float64
        range (unavailable). It is never 0 for "unavailable".

    Notes
    -----
    A product is defined only when both projections have accepted evidence, so
    :attr:`has_definition` is derived from ``projection_defined`` and cannot disagree with it.
    """

    vertices: FloatArray
    faces: IntArray
    projection_defined: tuple[bool, bool]
    product_dimension: int | None

    @property
    def has_definition(self) -> bool:
        """Return whether both projections are defined, so a product exists.

        No call-time inputs.

        Returns
        -------
        bool
            ``projection_defined[0] and projection_defined[1]``.
        """
        return self.projection_defined[0] and self.projection_defined[1]


def _product_sample_matrix(value: ArrayLike, columns: int, message: str) -> FloatArray:
    """Convert component definition samples to a finite real matrix with fixed columns.

    Parameters
    ----------
    value : array_like
        Sample rows. With ``columns == 1``, a vector ``(m,)`` is read as one column.
    columns : int
        Required column count, 2 for the xy component and 1 for the z component.
    message : str
        Text of the ``ValueError`` for malformed samples.

    Returns
    -------
    FloatArray
        ``(n, columns)`` float64 matrix; zero rows are allowed.

    Raises
    ------
    ValueError
        With ``message`` if the values are not real numbers, the shape is wrong, or any value
        is NaN or infinite, also in a rejected row.
    """
    try:
        samples = as_float_array(value, name="samples")
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if columns == 1 and samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    if samples.ndim != 2 or samples.shape[1] != columns or not np.all(np.isfinite(samples)):
        raise ValueError(message)
    return samples


def _product_label_mask(value: ArrayLike, count: int, message: str) -> BoolArray:
    """Convert one binary label per sample row to a Boolean row mask.

    Parameters
    ----------
    value : array_like
        Labels of shape ``(count,)``: Booleans, or finite numeric zeros and ones.
    count : int
        Number of sample rows.
    message : str
        Text of the ``ValueError`` for malformed labels.

    Returns
    -------
    BoolArray
        ``(count,)`` Boolean mask.

    Raises
    ------
    ValueError
        With ``message`` if the shape differs from ``(count,)`` or an entry is not a binary
        label.

    Notes
    -----
    The conversion to Boolean comes before the labels select rows. NumPy reads an integer
    array such as ``[1, 1, 0]`` as row indices (rows 1, 1, and 0), not as a mask, so numeric
    labels would otherwise select the wrong rows without an error.
    """
    try:
        labels = np.asarray(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if labels.shape != (count,) or not is_binary_label_array(labels):
        raise ValueError(message)
    return np.asarray(labels, dtype=bool)


def component_product_mesh(
    xy_samples: ArrayLike,
    xy_inside: ArrayLike,
    z_samples: ArrayLike,
    z_inside: ArrayLike,
) -> ComponentProductMesh:
    """Build a closed display surface of an xy component region times a z component interval.

    The function keeps the accepted xy samples of a two-variable component (the xy plane) and
    the accepted z samples of a one-variable component (the z axis). It extrudes every accepted
    xy sample between the smallest and the largest accepted z value, and closes the extruded
    points with the triangles of a prism over their two-dimensional convex hull. The inputs are
    the definition samples of the two candidate regions (``region.definition.samples`` and
    ``region.definition.is_inside``).

    Parameters
    ----------
    xy_samples : array_like
        Finite real matrix ``(n, 2)``, one xy sample per row. Zero rows are allowed. Every value
        must be finite, also in a rejected row.
    xy_inside : array_like
        One binary label per xy row, shape ``(n,)``: Booleans, or finite numeric zeros and
        ones. A true label accepts the row.
    z_samples : array_like
        Finite real matrix ``(m, 1)``, or a vector ``(m,)`` read as one column. Zero rows are
        allowed.
    z_inside : array_like
        One binary label per z row, shape ``(m,)``.

    Returns
    -------
    ComponentProductMesh
        ``vertices`` has two rows per accepted xy sample in input order: row ``2k`` at the
        smallest accepted z value and row ``2k + 1`` at the largest. Duplicate and interior
        samples keep their rows. ``faces`` holds outward-oriented triangles in this order: the
        bottom cap (normal ``-z``), the top cap (normal ``+z``), then two side triangles per
        hull edge. ``projection_defined`` holds the two independent flags,
        ``has_definition`` is true when both hold, and ``product_dimension`` names the
        outcome.

    Raises
    ------
    ValueError
        ``xy_samples must be a finite matrix with two columns`` if ``xy_samples`` is not a
        finite real ``(n, 2)`` matrix. ``xy_inside must hold one binary label per xy sample``
        if ``xy_inside`` is not one binary label per xy row.
        ``z_samples must be a finite matrix with one column`` if ``z_samples`` is not a finite
        real ``(m, 1)`` matrix or ``(m,)`` vector. ``z_inside must hold one binary label per z
        sample`` if ``z_inside`` is not one binary label per z row.

    Notes
    -----
    The four outcomes:

    - No definition: one of the two components has no accepted sample. ``vertices`` and
      ``faces`` are empty ``(0, 3)`` and ``product_dimension`` is ``None``. The flag of the
      other component keeps its value: one missing component does not erase the other
      projection.
    - Lower dimension: the accepted xy samples are one point or lie on one line, or all
      accepted z values are equal. The product is a point (0), a line (1), or a plane (2).
      ``vertices`` holds the extruded samples and ``faces`` is empty.
    - Unavailable orientation: an orientation value of the hull computation is not finite.
      ``product_dimension`` is ``None``, ``faces`` is empty, and ``vertices`` is kept.
    - Closed surface: ``product_dimension`` is 3 and ``faces`` holds ``4 h - 4`` triangles for
      ``h`` hull vertices.

    Algorithm. Andrew's monotone chain finds the convex hull, the smallest convex polygon
    that holds the accepted xy samples (A. M. Andrew, 1979). It sorts the accepted rows by
    ``(x, y, row index)`` and keeps the first row of each run of equal points (``-0.0`` equals
    ``0.0``). It then builds a lower and an upper chain. Each chain drops its last point while
    the orientation value ``cross(o, a, b) = (a_x - o_x) (b_y - o_y) - (a_y - o_y) (b_x - o_x)``
    of the last two chain points and the next point is not positive. The hull lists its
    vertices counterclockwise (seen from ``+z``) from the lexicographically smallest point.
    Points on a hull edge and interior points are not hull vertices. The xy dimension is 0 or
    1 for fewer than three distinct points, 1 for a hull of fewer than three vertices, and 2
    otherwise. ``product_dimension`` adds 1 when the largest accepted z value exceeds the
    smallest.

    Theory. The product of a convex polygon and an interval is a prism. The convex hull of
    the extruded vertices equals the convex hull of the accepted xy samples times
    ``[z_low, z_high]``, so the prism faces enclose it. Every directed face edge occurs once
    and its reverse once, so the surface is closed and consistently oriented. By the
    divergence theorem, the sum of ``a . (b x c) / 6`` over the outward triangles ``(a, b, c)``
    is the enclosed volume: the hull area times ``z_high - z_low``. A point, a line, or a plane
    spans no volume, so it has no closed surface; its affine dimension names that case.

    Numeric domain: finite coordinates. The orientation value uses Python float arithmetic in
    the order written above, without fused multiply-add, and raises no overflow warning.
    Coordinates with absolute values up to ``1e153`` always give finite orientation values:
    each difference is at most ``2e153``, each product at most ``4e306``, and their difference
    at most ``8e306``, below the float64 maximum of about ``1.8e308``. Larger coordinates can
    give ``product_dimension = None``; the function reports that case as unavailable and
    never guesses a dimension. The orientation test has no tolerance: it is the sign of one
    float64 expression. Nearly collinear samples therefore form a polygon when their computed
    orientation value is positive, and the surface is then a thin prism. The dimension is the
    dimension of the computed hull, not a rank with a tolerance.

    Limits. The surface is a sample envelope for display. It does not certify that a design
    inside it is good. For a convex xy region, such as a planar-trimming region, the hull of
    its accepted samples lies inside the region, so the surface covers no point outside it,
    but it can cover less than the region. For a nonconvex region, the hull can cover more
    than the region, for example the removed corners of a corner-removal region. The
    two-dimensional view :func:`plot_region` shows the region shape from its membership test on
    a fine grid. The vertices hold every accepted sample, so memory grows with the accepted xy
    count.

    Rendering: ``designoptpy.core.plotting.plot_convex_hull_3d(axes, mesh.vertices,
    mesh.faces, color=..., alpha=...)`` draws the faces when ``mesh.faces`` has rows. It draws
    the supplied triangles and computes no hull.
    """
    xy = _product_sample_matrix(
        xy_samples, 2, "xy_samples must be a finite matrix with two columns"
    )
    xy_mask = _product_label_mask(
        xy_inside, xy.shape[0], "xy_inside must hold one binary label per xy sample"
    )
    z = _product_sample_matrix(z_samples, 1, "z_samples must be a finite matrix with one column")
    z_mask = _product_label_mask(
        z_inside, z.shape[0], "z_inside must hold one binary label per z sample"
    )

    # Step 1: keep the accepted rows in input order (Boolean masks, never row indices).
    accepted_xy = xy[xy_mask]
    accepted_z = z[z_mask, 0]

    # Step 2: each projection is defined by its own accepted evidence.
    projection_defined = (bool(accepted_xy.shape[0] > 0), bool(accepted_z.shape[0] > 0))
    empty_faces = np.empty((0, 3), dtype=np.int64)

    # Step 3: without both projections, no product exists.
    if not all(projection_defined):
        return ComponentProductMesh(
            vertices=np.empty((0, 3)),
            faces=empty_faces,
            projection_defined=projection_defined,
            product_dimension=None,
        )

    # Step 4: extrude every accepted xy sample to the two ends of the accepted z range.
    z_low = float(np.min(accepted_z))
    z_high = float(np.max(accepted_z))
    vertices = np.empty((2 * accepted_xy.shape[0], 3))
    vertices[0::2, :2] = accepted_xy
    vertices[0::2, 2] = z_low
    vertices[1::2, :2] = accepted_xy
    vertices[1::2, 2] = z_high

    # Step 5: two-dimensional convex hull by Andrew's monotone chain, in Python floats.
    points: list[tuple[float, float]] = [(float(x), float(y)) for x, y in accepted_xy.tolist()]
    ordered = sorted(range(len(points)), key=lambda k: (points[k][0], points[k][1], k))
    distinct: list[int] = []
    for k in ordered:
        # Equal points sort next to each other; the first accepted row represents them.
        if not distinct or points[k] != points[distinct[-1]]:
            distinct.append(k)
    hull: list[int] = []
    if len(distinct) < 3:
        xy_dimension = len(distinct) - 1
    else:

        def cross(o: int, a: int, b: int) -> float:
            """Return the orientation value of the accepted xy rows ``o``, ``a``, ``b``.

            Parameters
            ----------
            o, a, b : int
                Rows of the accepted xy samples.

            Returns
            -------
            float
                Twice the signed area of the triangle ``(o, a, b)``: positive for a
                counterclockwise turn, zero for collinear points, and possibly not finite
                after overflow.
            """
            return (points[a][0] - points[o][0]) * (points[b][1] - points[o][1]) - (
                points[a][1] - points[o][1]
            ) * (points[b][0] - points[o][0])

        chains: list[list[int]] = []
        for sequence in (distinct, distinct[::-1]):
            chain: list[int] = []
            for k in sequence:
                while len(chain) >= 2:
                    turn = cross(chain[-2], chain[-1], k)
                    if not math.isfinite(turn):
                        # Overflowed orientation: the hull and the dimension are unavailable.
                        return ComponentProductMesh(
                            vertices=vertices,
                            faces=empty_faces,
                            projection_defined=projection_defined,
                            product_dimension=None,
                        )
                    if turn > 0:
                        break
                    chain.pop()
                chain.append(k)
            chains.append(chain)
        lower, upper = chains
        hull = lower[:-1] + upper[:-1]
        xy_dimension = 1 if len(hull) < 3 else 2

    # Step 6: the z range adds one dimension when it has a positive length.
    product_dimension = xy_dimension + (1 if z_high > z_low else 0)

    # Step 7: a solid gets the closed prism surface, every triangle oriented outward.
    faces: list[tuple[int, int, int]] = []
    if product_dimension == 3:
        count = len(hull)
        for i in range(1, count - 1):
            faces.append((2 * hull[0], 2 * hull[i + 1], 2 * hull[i]))  # bottom cap, normal -z
        for i in range(1, count - 1):
            faces.append((2 * hull[0] + 1, 2 * hull[i] + 1, 2 * hull[i + 1] + 1))  # top, +z
        for i in range(count):
            j = (i + 1) % count
            faces.append((2 * hull[i], 2 * hull[j], 2 * hull[j] + 1))  # side wall
            faces.append((2 * hull[i], 2 * hull[j] + 1, 2 * hull[i] + 1))
    return ComponentProductMesh(
        vertices=vertices,
        faces=np.array(faces, dtype=np.int64).reshape(-1, 3),
        projection_defined=projection_defined,
        product_dimension=product_dimension,
    )


@dataclass(frozen=True, slots=True, eq=False)
class SelectiveProjectionPlotResult(ImmutableArrayRecord):
    """Store the projection figure, its axes, the evaluated projections, and their inputs.

    :func:`plot_selective_projection` returns this record.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
        Figure that holds the projection axes.
    axes : tuple[matplotlib.axes.Axes, ...]
        One axes per projection, in projection order.
    projections : tuple[ProjectionEvaluation, ...]
        Evaluated samples, labels, and diagnostics of each projection.
    initial_rng_state : Mapping[str, object]
        State of the random generator before sampling. Restoring it repeats the samples.
    evaluation_options : Mapping[str, object]
        Effective sampling and classification options.
    plot_options : Mapping[str, object]
        Effective layout options: the subplot grid, the axis labels, and the projection
        options.

    Notes
    -----
    The generator state and the effective options describe how the plotted results arose.
    This record of producing inputs is called provenance. It lets a reader reproduce or
    audit a figure without the code that made it.
    """

    figure: Figure
    axes: tuple[Axes, ...]
    projections: tuple[ProjectionEvaluation, ...]
    initial_rng_state: Mapping[str, object]
    evaluation_options: Mapping[str, object]
    plot_options: Mapping[str, object]


def _projection_pair_count(
    solution_box: Box,
    design_space: Box,
    desired_pairs: tuple[tuple[int, int], ...] | None,
    number_samples: int,
    maximum_evaluation_batch_size: int,
    retain_full_evidence: bool,
    maximum_total_samples: int | None,
) -> int:
    """Validate a projection request before constructing pairs, samples or figures.

    Parameters
    ----------
    solution_box, design_space : Box
        Retained solution bounds and containing full design domain.
    desired_pairs : tuple of tuple of int or None
        Explicit zero-based pairs, or all unique pairs without constructing them.
    number_samples : int
        Positive rows per pair.
    maximum_evaluation_batch_size : int
        Positive number of rows passed to one evaluator call.
    retain_full_evidence : bool
        Whether each output retains full designs rather than projected coordinates.
    maximum_total_samples : int or None
        Positive cap on the pair count times ``number_samples``, or ``None`` for no cap.

    Returns
    -------
    int
        Number of projection pairs.

    Raises
    ------
    TypeError
        If ``retain_full_evidence`` is not a bool.
    ValueError
        If bounds, indices, or counts are invalid, or the total sample count exceeds
        ``maximum_total_samples``.

    Notes
    -----
    The total sample count, pairs times samples per pair, is the one admission rule of
    projection work. It bounds the rows that the evaluator receives and the arrays that the
    results retain. The check runs before any pair is formed or any sample is drawn, so a
    rejected request costs no model work.
    """
    if (
        isinstance(maximum_evaluation_batch_size, bool)
        or not isinstance(maximum_evaluation_batch_size, int)
        or maximum_evaluation_batch_size < 1
    ):
        raise ValueError("maximum_evaluation_batch_size must be a positive integer")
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
    if maximum_total_samples is not None:
        if (
            isinstance(maximum_total_samples, bool)
            or not isinstance(maximum_total_samples, int)
            or maximum_total_samples < 1
        ):
            raise ValueError("maximum_total_samples must be a positive integer or None")
        if pair_count * number_samples > maximum_total_samples:
            raise ValueError(
                f"{pair_count:,} projection pairs with {number_samples:,} samples each exceed "
                f"maximum_total_samples ({maximum_total_samples:,}); select fewer pairs or "
                "fewer samples, or pass a larger cap or None"
            )
    return pair_count


def evaluate_selective_projection(
    evaluator: DesignEvaluator | BottomUpMapping,
    solution_box: Box,
    design_space: Box,
    *,
    desired_pairs: tuple[tuple[int, int], ...] | None = None,
    number_samples: int = 3_000,
    maximum_total_samples: int | None = 2_000_000,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    maximum_evaluation_batch_size: int = 10_000,
    retain_full_evidence: bool = True,
    rng: np.random.Generator | int | None = None,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    design_samples: ArrayLike | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    performance_active: ArrayLike | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    performance_measure_lower_limit: float | FloatArray | None = None,
    performance_measure_upper_limit: float | FloatArray | None = None,
    physical_feasibility_lower_limit: float | FloatArray = -np.inf,
    physical_feasibility_upper_limit: float | FloatArray = 0.0,
    batch_across_pairs: bool = False,
) -> tuple[ProjectionEvaluation, ...]:
    """Evaluate selected projections with configurable sampling and a performance mask.

    For each pair, the function samples its coordinates over the design space and all other
    coordinates within the solution box. The returned records keep performance, physical
    feasibility, and rejection diagnostics separate.

    Raw measures and deficits are numeric arrays.
    Each array must keep one result row per design sample. The returned deficits are the
    raw evaluator deficits; the performance mask applies only to labels, scores, and
    violation indices.

    Parameters
    ----------
    evaluator : DesignEvaluator | BottomUpMapping
        Evaluator object, or a function that accepts a design matrix with one sample per row
        and returns deficits.
    solution_box : Box
        Box that bounds every coordinate outside the displayed pair.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    desired_pairs : tuple[tuple[int, int], ...] | None
        Zero-based design-variable pairs selected for projection plots.
    number_samples : int
        Positive number of full-dimensional designs generated independently
        for each selected variable pair.
    maximum_total_samples : int | None, default=2_000_000
        Positive cap on the pair count times ``number_samples``. A larger request raises
        ``ValueError`` before any pair is formed or sampled. ``None`` removes the cap.
        Supplied ``design_samples`` bypass this generated-sample cap.
    requirement_space : RequirementSpace
        Rule used for intermediate acceptance and usefulness labels. Projection
        records retain separate performance/feasibility masks and performance scores.
        For the same evaluated samples, this rule does not change those masks,
        scores, or rendered diagnostic categories.
    rng : numpy.random.Generator | int | None
        Random generator used for sampling. Sampling advances its state.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
        The marker stream of the ``"random"`` marker criterion derives from the state of
        this generator before the first draw, without advancing it
        (:func:`designoptpy.sso._projection.marker_generator`).
    sampling_method : Callable[..., object] | None
        Optional projection sampler, called as
        ``sampling_method(projection_box, number_samples, rng, **sampling_options)``.
        It must return a finite real ``(number_samples, n_variables)`` array inside
        ``projection_box``. ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded only to the configured sampler. Nonempty options without
        ``sampling_method`` raise ``ValueError`` when samples are drawn.
    design_samples : array-like, shape (n_rows, n_variables), optional
        Finite input designs to evaluate once instead of sampling each panel. Each panel
        selects rows whose displayed coordinates lie inside the design space and whose other
        coordinates lie inside the solution box. Panel sizes can differ and can be zero.
        ``number_samples`` and the sampler do not select or generate rows in this mode.
        Metadata ``source_row_indices`` identifies input rows, including in compact results.
    marker_colors_criterion : Literal['worst', 'random']
        Selects whether each performance-bad row receives its worst active performance
        violation or a randomly selected active violation. Model-rejected rows receive
        no ordinary violation index. This marker does not encode Omega acceptance.
        The random selection draws from a marker stream, not from the sampling generator,
        so the samples do not depend on this criterion.
    performance_active : object | None
        Boolean vector selecting performance-deficit columns for good-performance
        labels, scores, and violation indices; ``None`` selects every column.
        Explicit positive-infinity rejection remains active regardless of this mask.
        Every physical feasibility column always takes part in the feasibility label.
    performance_scoring : DeficitScoringPolicy or None
        Performance ranking policy; disabled requirements are neutral negative infinity.
        The physical feasibility label needs no score, so it takes no policy.
    performance_measure_lower_limit : float | FloatArray | None
        One lower limit or an array that broadcasts to the data shape.
    performance_measure_upper_limit : float | FloatArray | None
        One upper limit or an array that broadcasts to the data shape.
    physical_feasibility_lower_limit : float | FloatArray
        One lower limit or an array that broadcasts to the data shape.
    physical_feasibility_upper_limit : float | FloatArray
        One upper limit or an array that broadcasts to the data shape.
    batch_across_pairs : bool, default=False
        Whether evaluator batches can span pairs. The default samples, evaluates, and
        classifies one pair at a time, so every pair needs at least one evaluator call. True
        draws the rows of all pairs first, in pair order, evaluates them in batches of
        ``maximum_evaluation_batch_size`` rows across pairs, splits the evaluated rows by
        pair, and then classifies each pair by itself. A scoring policy therefore receives
        the rows of one pair, as in the default. The evaluator calls drop from at least one
        per pair to ``ceil(pairs * number_samples / maximum_evaluation_batch_size)``, which
        helps an evaluator with a fixed cost per call. The option requires a row-independent
        evaluator: the deficits of a row must not depend on the other rows of its batch.
        With a sampler that draws only from ``rng``, the samples and the markers equal
        those of the default for both marker criteria, because the random markers come
        from a separate marker stream in pair order.
        Tradeoffs: the retained metadata of a pair is a row slice of the combined
        evaluation: known numeric arrays are sliced, and ``source_row_indices`` gives the
        rows of the combined batch. ``source_evaluation_metadata`` is one read-only record
        whose ``metadata`` field holds the combined metadata. Every pair refers to the same
        record, so the combined metadata is retained once. The rows of all pairs are in
        memory at once.
        Supplied ``design_samples`` ignore this option.

    maximum_evaluation_batch_size : int
        Hard rows per evaluator call; configured functions must return one row per input design.
    retain_full_evidence : bool
        False keeps only projected coordinates, labels and violation diagnostics;
        raw evaluation measures and deficits and unrelated coordinates are explicitly unavailable.
        True retains complete designs and raw measures and deficits for every pair. Memory then
        grows with ``number_samples`` times the number of pairs.

    Returns
    -------
    tuple[ProjectionEvaluation, ...]
        Evaluated samples, separate performance/feasibility masks, performance
        scores, and row-aligned violation and model-rejection diagnostics.

    Raises
    ------
    TypeError
        If ``retain_full_evidence`` or ``batch_across_pairs`` is not a bool, or a scoring
        policy is neither a ``DeficitScoringPolicy`` nor ``None``.
    ValueError
        If ``solution_box`` is not inside ``design_space``, a pair or count is invalid, or
        the total sample count exceeds ``maximum_total_samples``. Also if
        ``marker_colors_criterion`` is not ``"worst"`` or ``"random"``, or a bottom-up
        mapping lacks performance measure limits.

    Notes
    -----
    Each displayed point represents one sampled full-design completion of its coordinates.
    It does not establish that every completion satisfies the requirements or certify an
    exact projected boundary. Increasing ``number_samples`` supplies more sample evidence
    and uses more model work. Explicit rejection remains distinct from an ordinary violation.

    Physical feasibility is a mandatory condition, so no mask disables a physical column. A
    caller who wants to ignore a physical quantity removes that column in the evaluator, where
    the choice is explicit.

    A row is model rejected when any of its deficits is positive infinity, the evaluator
    rejection signal. For example, ``FastForwardEvaluator`` rejects a surrogate prediction
    outside its trusted range this way. The X-Ray session applies the same sampling and
    classification.
    """

    from ._projection import (
        SharedEvaluationMetadata,
        classify_projection_evaluation,
        evaluate_projection_batches,
        evaluate_projection_pair,
        marker_generator,
        projection_row_indices_by_pair,
        projection_samples,
        select_evaluation_rows,
        select_projection_evidence,
    )

    _projection_pair_count(
        solution_box,
        design_space,
        desired_pairs,
        number_samples,
        maximum_evaluation_batch_size,
        retain_full_evidence,
        maximum_total_samples if design_samples is None else None,
    )
    if performance_scoring is not None and not isinstance(
        performance_scoring, DeficitScoringPolicy
    ):
        raise TypeError("performance_scoring must be DeficitScoringPolicy or None")
    if not isinstance(batch_across_pairs, bool):
        raise TypeError("batch_across_pairs must be bool")
    generator = np.random.default_rng(rng)
    # The random markers draw from their own stream, derived before the first sample draw, so
    # the samples do not depend on the marker criterion or on batch_across_pairs.
    markers = marker_generator(generator)
    pairs = (
        tuple(combinations(range(design_space.dimension), 2))
        if desired_pairs is None
        else desired_pairs
    )
    if marker_colors_criterion not in {"worst", "random"}:
        raise ValueError("marker_colors_criterion must be 'worst' or 'random'")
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
    source = None
    source_indices: tuple[IntArray, ...] = ()
    if design_samples is not None:
        supplied = as_float_array(design_samples, name="design_samples", ndim=2)
        if supplied.shape[1] != design_space.dimension or np.any(~np.isfinite(supplied)):
            raise ValueError("design_samples must contain finite full-dimensional input rows")
        source_indices = projection_row_indices_by_pair(supplied, solution_box, design_space, pairs)
        if len(supplied) == 0:
            raise ValueError("design_samples must contain at least one input row")
        source_evaluation = evaluate_projection_batches(
            effective_evaluator, supplied, batch_size=maximum_evaluation_batch_size
        )
        source = classify_projection_evaluation(
            supplied,
            source_evaluation,
            markers,
            requirement_space=requirement_space,
            performance_active=performance_active,
            performance_scoring=performance_scoring,
            marker_colors_criterion=marker_colors_criterion,
        )
    combined = None
    drawn: list[FloatArray] = []
    shared_metadata: SharedEvaluationMetadata | None = None
    if design_samples is None and batch_across_pairs and pairs:
        # Draw every pair first, then evaluate the rows in batches that span pairs.
        drawn = [
            projection_samples(
                solution_box,
                design_space,
                pair,
                number_samples,
                generator,
                sampling_method=sampling_method,
                sampling_options=sampling_options,
            )
            for pair in pairs
        ]
        combined = evaluate_projection_batches(
            effective_evaluator, np.vstack(drawn), batch_size=maximum_evaluation_batch_size
        )
        # Every pair refers to one snapshot of the combined metadata instead of its own copy.
        shared_metadata = SharedEvaluationMetadata(combined.metadata)
    output: list[ProjectionEvaluation] = []
    for pair_index, pair in enumerate(pairs):
        if combined is not None:
            # Classify each pair by itself, as the per-pair path does, so a scoring policy
            # receives only the rows of one pair.
            rows = np.arange(pair_index * number_samples, (pair_index + 1) * number_samples)
            projection = classify_projection_evaluation(
                drawn[pair_index],
                select_evaluation_rows(combined, rows, source_metadata=shared_metadata),
                markers,
                requirement_space=requirement_space,
                performance_active=performance_active,
                performance_scoring=performance_scoring,
                marker_colors_criterion=marker_colors_criterion,
            )
        elif source is None:
            projection = evaluate_projection_pair(
                effective_evaluator,
                solution_box,
                design_space,
                pair,
                number_samples,
                generator,
                marker_rng=markers,
                batch_size=maximum_evaluation_batch_size,
                sampling_method=sampling_method,
                sampling_options=sampling_options,
                requirement_space=requirement_space,
                performance_active=performance_active,
                performance_scoring=performance_scoring,
                marker_colors_criterion=marker_colors_criterion,
            )
        else:
            projection = select_projection_evidence(source, source_indices[pair_index])
        evaluation = projection.evaluation
        metadata = evaluation.metadata
        measures = [
            metadata.get(name) if isinstance(metadata, Mapping) else getattr(metadata, name, None)
            for name in ("performance_measure", "physical_feasibility_measure")
        ]
        output.append(
            ProjectionEvaluation(
                pair,
                projection.samples if retain_full_evidence else projection.samples[:, pair],
                projection.score,
                projection.is_good,
                projection.is_feasible,
                projection.requirement_violated,
                design_space,
                solution_box,
                measures[0] if retain_full_evidence else None,
                measures[1] if retain_full_evidence else None,
                evaluation.performance_deficit if retain_full_evidence else None,
                evaluation.physical_feasibility_deficit if retain_full_evidence else None,
                metadata
                if retain_full_evidence
                else {"source_row_indices": source_indices[pair_index]}
                if source is not None
                else None,
                projection.performance_active,
                not retain_full_evidence,
                projection.model_rejected,
                evaluation.physical_feasibility_deficit.shape[1] > 0,
            )
        )
    return tuple(output)


_REQUIREMENT_MARKERS = ("x", "^", "s", "D", "v")
"""Marks of the violated requirements 1, 2, ... in :func:`plot_projection`, repeated in order."""


def _fitted_figure_legend(
    figure: Figure,
    handles: Sequence[Artist],
    labels: Sequence[str],
    *,
    maximum_columns: int,
    title: str | None = None,
    title_fontsize: float | None = None,
) -> Legend:
    """Add a figure legend above the axes with the most columns that fit the figure width.

    Parameters
    ----------
    figure : Figure
        Figure that receives the legend.
    handles : Sequence[Artist]
        Legend keys.
    labels : Sequence[str]
        Legend texts, one per key.
    maximum_columns : int
        Largest number of legend columns to try, at least 1.
    title : str or None, default=None
        Legend title; ``None`` draws none.
    title_fontsize : float or None, default=None
        Size of the title in points; ``None`` uses the legend text size.

    Returns
    -------
    Legend
        The legend, placed with ``loc="outside upper center"`` and without a frame.

    Notes
    -----
    The function tries fewer columns until the measured legend width fits 97 % of the
    figure width. A canvas that cannot measure text keeps the first layout. Scatter keys
    are drawn at a fixed readable area of 30 square points, whatever the density of the
    panels.
    """
    get_renderer = getattr(figure.canvas, "get_renderer", None)
    columns = max(1, min(len(handles), maximum_columns))
    while True:
        legend = figure.legend(
            list(handles),
            list(labels),
            loc="outside upper center",
            ncols=columns,
            frameon=False,
            title=title,
            # The style can give titles a larger size; the entry size is set explicitly.
            title_fontsize=(
                plt.rcParams["legend.fontsize"] if title_fontsize is None else title_fontsize
            ),
            alignment="left",
        )
        for legend_handle in legend.legend_handles:
            if isinstance(legend_handle, PathCollection):
                legend_handle.set_sizes([30.0])
                legend_handle.set_linewidth(max(1.0, *np.atleast_1d(legend_handle.get_linewidth())))
        if (
            columns == 1
            or get_renderer is None
            or legend.get_window_extent(get_renderer()).width <= 0.97 * figure.bbox.width
        ):
            return legend
        legend.remove()
        columns -= 1


def _scatter_category_style(
    defaults: Mapping[str, Any], options: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Merge caller scatter options over the default style of one sample category.

    Parameters
    ----------
    defaults : Mapping[str, Any]
        Default ``Axes.scatter`` options of the category, including its color ``c``.
    options : Mapping[str, Any] or None
        Caller options. They replace defaults with the same name.

    Returns
    -------
    dict[str, Any]
        Options for one ``Axes.scatter`` call.

    Notes
    -----
    Matplotlib rejects ``c`` together with ``color`` and ignores ``facecolor`` or
    ``facecolors`` when ``c`` is given. A caller color option (``c``, ``color``,
    ``facecolor(s)``, or ``edgecolor(s)``) therefore removes every default color option
    that the caller does not give, so that the caller's colors apply as a whole.

    An open default mark (``facecolors="none"`` and a color in ``edgecolors``) draws nothing
    when a caller marker without a face replaces it, such as ``"x"`` or ``"+"``: Matplotlib
    draws such a marker with the face color only. The edge color then moves to ``c``, so the
    category keeps its color and stays visible.
    """
    color_keys = ("c", "color", "facecolor", "facecolors", "edgecolor", "edgecolors")
    caller = {} if options is None else dict(options)
    style = dict(defaults)
    caller_colors = any(name in caller for name in color_keys)
    if caller_colors:
        for name in color_keys:
            style.pop(name, None)
    style.update(caller)
    if (
        not caller_colors
        and isinstance(style.get("facecolors"), str)
        and style["facecolors"] == "none"
        and "edgecolors" in style
        and "marker" in style
        # ``None`` is the scatter default marker of the settings.
        and not MarkerStyle(
            plt.rcParams["scatter.marker"] if style["marker"] is None else style["marker"]
        ).is_filled()
    ):
        style["c"] = style.pop("edgecolors")
        style.pop("facecolors")
    return style


def plot_projection(
    axes: Axes,
    projection: ProjectionEvaluation,
    *,
    axes_labels: tuple[str, str] | None = None,
    requirement_colors: Sequence[object] | object = BAD_COLOR,
    requirement_labels: Sequence[str] | None = None,
    rejected_color: object = NEUTRAL_COLOR,
    plot_intervals: bool = True,
    plot_solution_box: bool = True,
    valid_options: Mapping[str, Any] | None = None,
    bad_options: Mapping[str, Any] | None = None,
    infeasible_options: Mapping[str, Any] | None = None,
    interval_options: Mapping[str, Any] | None = None,
    box_options: Mapping[str, Any] | None = None,
    axis_label_options: Mapping[str, Any] | None = None,
    fix_navigation: bool = True,
) -> tuple[PathCollection, ...]:
    """Plot separate performance, physical feasibility, and model-rejection diagnostics.

    The function draws the samples of one projection in four categories: physically
    infeasible, violated requirement, model rejected, and valid. Then it draws the projected
    solution box.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes supplied by the caller. The function draws into these axes.
    projection : ProjectionEvaluation
        Evaluated two-variable projection to render.
    axes_labels : tuple[str, str] | None
        Display labels aligned with the corresponding axes labels entries.
    requirement_colors : Sequence[object] | object, default=BAD_COLOR
        One Matplotlib color for every violated requirement, or one color per requirement
        in one-based index order. An index beyond the sequence uses its last color. The
        default is the red that marks bad designs in every DesignOptPy figure.
    requirement_labels : Sequence[str] | None
        Legend labels in one-based requirement index order. ``None``, or an index beyond
        the sequence, uses ``"violates requirement <index>"``.
    rejected_color : object, default=NEUTRAL_COLOR
        Matplotlib color of model-rejected rows, drawn as plus signs (dark grey by default).
    plot_intervals : bool
        Whether to draw vertical and horizontal guides at the projected solution-box
        lower and upper limits.
    plot_solution_box : bool, default=True
        Whether to draw the outline of the projected solution box. A caller that draws its
        own bound lines, such as the X-Ray application, sets False.
    valid_options : Mapping[str, Any] | None
        Matplotlib options for valid rows, with good performance, physical feasibility,
        and no model rejection.
    bad_options : Mapping[str, Any] | None
        Matplotlib options for rows with an assigned performance-violation index and for
        model-rejected rows. A color option here replaces the category colors.
    infeasible_options : Mapping[str, Any] | None
        Matplotlib options for physically infeasible rows. A supplied ``label`` overrides
        the default label. A supplied color option (``c``, ``color``, ``facecolor(s)``, or
        ``edgecolor(s)``) replaces all default colors of the class, as in the other option
        mappings.
    interval_options : Mapping[str, Any] | None
        Matplotlib keyword options for requirement-limit guides.
    box_options : Mapping[str, Any] | None
        Keyword options of :func:`plot_box` for the solution box. ``None`` draws it in a
        dark shade of the blue of a computed result, 1.8 points wide, on a white under-stroke.
    axis_label_options : Mapping[str, Any] | None
        Matplotlib keyword options for projection axis labels.
    fix_navigation : bool
        Whether to disable pan and zoom navigation on ``axes`` after rendering.

    Returns
    -------
    tuple[PathCollection, ...]
        Scatter collections in drawing order. The order is physically infeasible, one per
        requirement index from 1 to the largest assigned index, model rejected (only when a
        row is rejected), and valid.

    Raises
    ------
    ValueError
        If ``requirement_colors`` is an empty sequence or a color is invalid.

    Notes
    -----
    The categories are separate diagnostics:

    1. Dark-red open rings are physically infeasible rows: their physical feasibility label is
       False.
    2. Requirement-colored marks (red by default) are rows whose ``requirement_violated``
       index is k: a cross for requirement 1, then an open triangle, square, diamond, and
       downward triangle, repeated after the fifth. A model-rejected row has index 0, so it
       never appears here.
    3. Plus signs in ``rejected_color`` are model-rejected rows. An evaluator rejects a row
       with a positive-infinity deficit when its model result is unavailable, for example
       outside the trusted range of a surrogate. A rejection is not a finite requirement
       violation and does not itself establish physical infeasibility.
    4. Green dots are valid rows: good performance, physical feasibility, and no rejection.

    Markers shrink and crosses get thinner as the number of rows grows (above 400 rows), so a
    dense projection does not turn into a solid block of crosses.

    A row can carry two markers: a physically infeasible row can also be violated or
    rejected. A row with a positive-infinity physical deficit is both rejected and
    physically infeasible by its label.

    These categories expose independent diagnostics rather than the selected Omega acceptance
    set. The legend reads "valid design" when the problem has physical feasibility requirements,
    and "good design" when no physical feasibility requirements exist. Compact storage
    retains this requirement layout even when it drops raw deficit arrays. An unknown
    layout uses "valid design" because the category always requires both labels. A violated
    requirement without a supplied label reads "violates requirement k" (one-based ``k``).
    Under default Omega2, a performance-good but infeasible row is acceptable and not
    useful; this renderer shows it with the red rings. Requirement-space rules combine
    labels, while this plot preserves their separate performance and physical feasibility
    meanings.

    A color sequence such as ``(1, 0, 0)`` is ambiguous: it can be one red color or three
    gray levels. A value that Matplotlib accepts as one color is read as one color. The
    function passes each category color to ``Axes.scatter`` as a one-element color list.
    Otherwise Matplotlib maps a bare three-number ``c`` onto its colormap when a category
    has exactly three rows.
    """

    x, y = projection.dimensions
    sample_x, sample_y = (0, 1) if projection.samples_are_projected else (x, y)
    rejected = (
        np.zeros(len(projection.samples), dtype=bool)
        if projection.model_rejected is None
        else projection.model_rejected
    )
    infeasible = ~projection.is_feasible
    valid = projection.is_good & projection.is_feasible & ~rejected
    physical_required = projection.physical_feasibility_required
    if physical_required is None:
        physical_required = (
            projection.physical_feasibility_deficit is None
            or projection.physical_feasibility_deficit.shape[1] > 0
        )
    valid_label = "valid design" if physical_required else "good design"
    colors = (
        (requirement_colors,)
        if is_color_like(requirement_colors)
        else tuple(cast(Sequence[object], requirement_colors))
    )
    if not colors:
        raise ValueError("requirement_colors must contain at least one color")
    labels = () if requirement_labels is None else tuple(requirement_labels)
    # Above 400 rows the markers shrink with the row count (down to 30 % of their area),
    # so dense projections stay readable.
    density = max(0.3, min(1.0, 400.0 / max(len(projection.samples), 1)))
    # Bad marks stay a little smaller and thinner than the good dots, so a dense red field
    # does not dominate the good region and the solution box.
    bad_defaults = {"s": 18 * density, "marker": "x", "linewidths": 0.4 + 0.4 * density}
    artists: list[PathCollection] = []

    def scatter(mask: BoolArray, style: Mapping[str, object]) -> None:
        """Draw the rows selected by ``mask`` as one scatter collection.

        Parameters
        ----------
        mask : ndarray of bool, shape (n_projection_rows,)
            Projection rows to draw in this collection.
        style : Mapping[str, object]
            Matplotlib scatter keywords for the selected classification.

        Returns
        -------
        None
            The function returns no value. It appends the created collection to the
            enclosing artists list. Coordinates use the selected sample_x and sample_y
            columns.
        """
        artists.append(
            cast(Any, axes).scatter(
                projection.samples[mask, sample_x], projection.samples[mask, sample_y], **style
            )
        )

    # Physically infeasible rows are red open rings: red marks every rejected design, and the
    # ring keeps them apart from the requirement crosses also without color. A row can carry
    # a ring and a cross.
    scatter(
        infeasible,
        _scatter_category_style(
            {
                "facecolors": "none",
                # A darker red than the crosses: the rings stay apart in a dense red cloud.
                "edgecolors": [(*darker_color(BAD_COLOR, 0.75), 1.0)],
                "s": 22 * density,
                "marker": "o",
                "linewidths": 0.5 + 0.4 * density,
                "label": "physically infeasible",
            },
            infeasible_options,
        ),
    )
    violated = projection.requirement_violated
    for requirement in range(1, int(np.max(violated, initial=0)) + 1):
        color = colors[min(requirement - 1, len(colors) - 1)]
        label = (
            labels[requirement - 1]
            if requirement <= len(labels)
            else f"violates requirement {requirement}"
        )
        # Each requirement has its own mark, so the classes stay apart when they share the
        # red of bad designs: a cross for the first, then open shapes (the open circle is
        # physical infeasibility). The marks repeat after the fifth requirement.
        marker = _REQUIREMENT_MARKERS[(requirement - 1) % len(_REQUIREMENT_MARKERS)]
        style: dict[str, object] = {**bad_defaults, "marker": marker, "label": label}
        if marker == "x":
            style["c"] = [to_rgba(cast(Any, color))]
        else:
            style.update(
                {"facecolors": "none", "edgecolors": [to_rgba(cast(Any, color))], "s": 20 * density}
            )
        scatter(violated == requirement, _scatter_category_style(style, bad_options))
    if np.any(rejected):
        scatter(
            rejected,
            _scatter_category_style(
                {
                    "c": [to_rgba(cast(Any, rejected_color))],
                    "label": "model rejected",
                    **bad_defaults,
                    "marker": "+",
                },
                bad_options,
            ),
        )
    scatter(
        valid,
        _scatter_category_style(
            {"c": GOOD_COLOR, "s": 30 * density, "marker": ".", "label": valid_label},
            valid_options,
        ),
    )
    axes.set_xlim(projection.design_space.lower[x], projection.design_space.upper[x])
    axes.set_ylim(projection.design_space.lower[y], projection.design_space.upper[y])
    if axes_labels is not None:
        labels_style = {} if axis_label_options is None else dict(axis_label_options)
        axes.set_xlabel(axes_labels[0], **labels_style)
        axes.set_ylabel(axes_labels[1], **labels_style)
    # The box-interval guides are a lighter grey than the box, so the box stands out.
    interval_style = {"linestyle": "--", "color": "#888888", "linewidth": 1.2}
    interval_style.update({} if interval_options is None else interval_options)
    if plot_intervals:
        # The first guide names the four in a legend.
        for number, (draw, limit) in enumerate(
            (
                (cast(Any, axes).axvline, projection.solution_box.lower[x]),
                (cast(Any, axes).axvline, projection.solution_box.upper[x]),
                (cast(Any, axes).axhline, projection.solution_box.lower[y]),
                (cast(Any, axes).axhline, projection.solution_box.upper[y]),
            )
        ):
            draw(
                limit,
                **{"label": "box intervals" if number == 0 else "_nolegend_", **interval_style},
            )
    if plot_solution_box:
        plot_box(
            axes,
            Box(
                projection.solution_box.lower[[x, y]],
                projection.solution_box.upper[[x, y]],
            ),
            # The label names the box in a legend; supplied options can replace it.
            **{
                "label": "solution box",
                **(
                    {
                        "color": to_hex(darker_color(ITEM_COLORS[0])),
                        "line_width": 1.8,
                        # A white under-stroke keeps the box apart from dense samples.
                        "path_effects": [patheffects.withStroke(linewidth=3.6, foreground="white")],
                        # Above the dashed interval guides (lines, drawn at 2), which would
                        # stripe it.
                        "zorder": 2.5,
                    }
                    if box_options is None
                    else box_options
                ),
            },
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
    maximum_total_samples: int | None = 2_000_000,
    maximum_evaluation_batch_size: int = 10_000,
    retain_full_evidence: bool = True,
    requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
    rng: np.random.Generator | int | None = None,
    sampling_method: Callable[..., object] | None = None,
    sampling_options: Mapping[str, object] | None = None,
    marker_colors_criterion: Literal["worst", "random"] = "worst",
    performance_active: ArrayLike | None = None,
    performance_scoring: DeficitScoringPolicy | None = None,
    performance_measure_lower_limit: float | FloatArray | None = None,
    performance_measure_upper_limit: float | FloatArray | None = None,
    physical_feasibility_lower_limit: float | FloatArray = -np.inf,
    physical_feasibility_upper_limit: float | FloatArray = 0.0,
    batch_across_pairs: bool = False,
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
) -> SelectiveProjectionPlotResult:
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
        Evaluator object, or a function that accepts a design matrix with one sample per row
        and returns deficits.
    solution_box : Box
        Box that bounds every coordinate outside the displayed pair.
    design_space : Box
        Lower and upper bounds for each design coordinate.
    desired_pairs : tuple[tuple[int, int], ...] | None
        Zero-based design-variable pairs selected for projection plots.
    number_samples : int
        Positive number of full-dimensional designs generated independently
        for each selected variable pair.
    maximum_total_samples : int | None, default=2_000_000
        Positive cap on the pair count times ``number_samples``, checked before any figure,
        pair, or sample is made. ``None`` removes the cap.
    maximum_evaluation_batch_size : int
        Maximum sample rows passed to an evaluator that processes one design per row per call.
    batch_across_pairs : bool, default=False
        Whether evaluator batches can span pairs; see :func:`evaluate_selective_projection`.
        The option requires a row-independent evaluator.
    retain_full_evidence : bool
        False retains only projected coordinates, labels and scores; raw
        arrays, deficits and configured function metadata are explicitly unavailable.
        True retains them for every pair; memory then grows with ``number_samples``
        times the number of pairs.
    requirement_space : RequirementSpace
        Rule used for intermediate acceptance and usefulness labels. Projection
        records retain separate performance/feasibility masks and performance scores.
        For the same evaluated samples, this rule does not change those masks,
        scores, or rendered diagnostic categories.
    rng : numpy.random.Generator | int | None
        Random generator used for sampling. Sampling advances its state.
        An integer seed creates a new generator through ``numpy.random.default_rng``.
    sampling_method : Callable[..., object] | None
        Optional projection sampler with the call form of
        :func:`evaluate_selective_projection`; ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded only to the configured sampler. Nonempty options without
        ``sampling_method`` raise ``ValueError`` when samples are drawn.
    marker_colors_criterion : Literal['worst', 'random']
        Selects whether each performance-bad row receives its worst active performance
        violation or a randomly selected active violation. Model-rejected rows receive
        no ordinary violation index. This marker does not encode Omega acceptance.
    performance_active : object | None
        Boolean vector selecting performance-deficit columns for good-performance
        labels, scores, and violation indices; ``None`` selects every column. Every
        physical feasibility column always takes part in the feasibility label.
    performance_scoring : DeficitScoringPolicy or None
        Performance ranking policy; disabled requirements are neutral negative infinity.
        The physical feasibility label needs no score, so it takes no policy.
    performance_measure_lower_limit : float | FloatArray | None
        One lower limit or an array that broadcasts to the data shape.
    performance_measure_upper_limit : float | FloatArray | None
        One upper limit or an array that broadcasts to the data shape.
    physical_feasibility_lower_limit : float | FloatArray
        One lower limit or an array that broadcasts to the data shape.
    physical_feasibility_upper_limit : float | FloatArray
        One upper limit or an array that broadcasts to the data shape.
    columns : int
        Most subplot columns when ``plot_grid`` is omitted. Fewer projections than
        ``columns`` take one column each, so no empty panel is left.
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
        Display labels for every design variable, one per variable. For each selected
        pair, the two entries at the pair's variable indices become that subplot's
        ``xlabel`` and ``ylabel``. They take precedence over the generic ``x{i}`` fallback
        and over any ``axes_labels`` entry inside ``projection_options``.
    figure_options : Mapping[str, Any] | None
        Keyword options forwarded when creating projection figures.
    projection_options : Mapping[str, Any] | None
        Keyword options forwarded to each projection plot. An ``axes_labels`` entry here
        becomes the axis labels of every subplot. The ``axes_labels`` parameter above
        overrides it. The generic ``x{i}`` fallback does not overwrite it.
    save_folder : str | Path | None
        Directory in which the projection figure is saved as
        ``SelectiveDesignSpaceProjection``; ``None`` disables saving.
    close_after_saving : bool
        Whether to close the figure after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`. Raster images have 200 dots
        per inch unless a ``"dpi"`` entry is given. Each figure also gets the
        editable figure file ``<name>.pickle.gz``
        (:func:`designoptpy.core.plotting.load_figure` opens it); a
        ``"pickle_file"`` entry set to False leaves it out.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to the figure before it is saved.

    Returns
    -------
    SelectiveProjectionPlotResult
        The figure, one axes per projection, the projection evaluations, the generator's
        initial state, and the effective evaluation and layout options.

    Raises
    ------
    ValueError
        If no projection pair is selected, or ``figure``, ``axes``, and ``figure_options``
        are combined in a forbidden way. Also if supplied ``axes`` are too few or belong to
        different figures, ``columns`` or ``plot_grid`` is invalid or too small, or
        :func:`evaluate_selective_projection` rejects the request.
    TypeError
        If :func:`evaluate_selective_projection` rejects an argument type.

    Notes
    -----
    Each point shows one sampled full-design completion. Other completions of its displayed
    coordinates can have different labels. The finite point cloud does not certify an exact
    boundary or satisfaction for every completion. More samples provide more evidence and
    use more model work. Colors show the independent diagnostics defined by
    :func:`plot_projection`.
    """

    generator = np.random.default_rng(rng)
    initial_rng_state = copy.deepcopy(generator.bit_generator.state)
    pair_count = _projection_pair_count(
        solution_box,
        design_space,
        desired_pairs,
        number_samples,
        maximum_evaluation_batch_size,
        retain_full_evidence,
        maximum_total_samples,
    )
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
        grid_columns = min(columns, pair_count)
        rows = (pair_count + grid_columns - 1) // grid_columns
    else:
        if len(plot_grid) != 2 or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in plot_grid
        ):
            raise ValueError("plot_grid must contain positive integer rows and columns")
        rows, grid_columns = plot_grid
        if rows * grid_columns < pair_count:
            raise ValueError("plot_grid does not have room for every projection")

    owns_figure = figure is None and axes is None
    target_figure = None
    # A figure this function creates takes the shared DesignOptPy style (font, sizes,
    # layout); supplied figures and axes keep the caller's.
    style_context = ExitStack()
    if owns_figure:
        style_context.enter_context(plt.rc_context(cast(Any, figure_style())))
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
                # About 3.3 inches per square panel, plus room for the legend above; one
                # panel gets a wider figure, so the legend fits.
                sizing = {"figsize": (max(3.3 * grid_columns, 4.8), 3.3 * rows + 0.9)}
                target_figure, axes_array = plt.subplots(
                    rows,
                    grid_columns,
                    squeeze=False,
                    **{**sizing, **({} if figure_options is None else figure_options)},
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
            maximum_total_samples=maximum_total_samples,
            maximum_evaluation_batch_size=maximum_evaluation_batch_size,
            retain_full_evidence=retain_full_evidence,
            requirement_space=requirement_space,
            rng=generator,
            sampling_method=sampling_method,
            sampling_options=sampling_options,
            marker_colors_criterion=marker_colors_criterion,
            performance_active=performance_active,
            performance_scoring=performance_scoring,
            performance_measure_lower_limit=performance_measure_lower_limit,
            performance_measure_upper_limit=performance_measure_upper_limit,
            physical_feasibility_lower_limit=physical_feasibility_lower_limit,
            physical_feasibility_upper_limit=physical_feasibility_upper_limit,
            batch_across_pairs=batch_across_pairs,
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
                # One-based variable names, as in the other DesignOptPy figures.
                subplot.set(xlabel=f"$x_{{{first + 1}}}$", ylabel=f"$x_{{{second + 1}}}$")
            subplot.set(
                xlim=(design_space.lower[first], design_space.upper[first]),
                ylim=(design_space.lower[second], design_space.upper[second]),
            )
            # Square panels: both variables get the same scale when their ranges are equal,
            # and both axes the same tick rule.
            subplot.set_box_aspect(1.0)
            for coordinate_axis in (subplot.xaxis, subplot.yaxis):
                coordinate_axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            subplot.grid(visible=True, which="both", alpha=0.25)
        if remove_unused_axes:
            for unused_axes in axes_flat[len(projections) :]:
                unused_axes.remove()
        if axes is None:
            # One legend above all panels names every category that any panel draws. A
            # category without points in every panel is left out.
            named: dict[str, Artist] = {}
            for subplot in axes_flat[: len(projections)]:
                for handle, label in zip(*subplot.get_legend_handles_labels(), strict=True):
                    if (
                        isinstance(handle, PathCollection)
                        and np.asarray(handle.get_offsets()).size == 0
                    ):
                        continue
                    named.setdefault(label, handle)
            # The good (or valid) designs come first, as in the other figures, and the box
            # and its interval guides (drawn, labelled artists, also with supplied labels)
            # last.
            geometry_labels = {
                str(
                    cast(Mapping[str, Any], projection_kwargs.get(options) or {}).get(
                        "label", default
                    )
                )
                for options, default in (
                    ("box_options", "solution box"),
                    ("interval_options", "box intervals"),
                )
            }
            texts = sorted(
                named,
                key=lambda label: (
                    0
                    if label in ("valid design", "good design")
                    else 2
                    if label in geometry_labels
                    else 1
                ),
            )
            keys: list[Artist] = [named[label] for label in texts]

            # The title gives the number of sampled designs per panel. Each panel varies
            # two variables; the others are sampled inside the solution box.
            sizes = sorted({len(projection.samples) for projection in projections})
            legend_title = (
                f"{sizes[0]} samples per panel"
                if len(sizes) == 1
                else f"{sizes[0]} to {sizes[-1]} samples per panel"
            )
            if design_space.dimension > 2:
                legend_title += "; other variables sampled inside the solution box"
            notes: list[str] = []
            # A bad row can violate several requirements but shows one mark. With two or
            # more requirement classes drawn, the title says which requirement the mark names.
            if (
                max(
                    (
                        int(np.max(projection.requirement_violated, initial=0))
                        for projection in projections
                    ),
                    default=0,
                )
                > 1
            ):
                notes.append(
                    "a bad sample shows its most violated requirement"
                    if marker_colors_criterion == "worst"
                    else "a bad sample shows one violated requirement, chosen at random"
                )
            # A physically infeasible row that is also bad or rejected carries two marks: the
            # ring around the mark of its other class. The title says so when it happens.
            if any(
                np.any(
                    ~projection.is_feasible
                    & (
                        (projection.requirement_violated > 0)
                        | (
                            np.zeros(len(projection.samples), dtype=bool)
                            if projection.model_rejected is None
                            else projection.model_rejected
                        )
                    )
                )
                for projection in projections
            ):
                notes.append("a ring around another mark: physically infeasible as well")
            if notes:
                legend_title += "".join(f"\n{note}" for note in notes)
                if owns_figure and "figsize" not in (figure_options or {}):
                    # A figure this function sized gets room for each added title line, so
                    # the panels keep their size.
                    width, height = target_figure.get_size_inches()
                    target_figure.set_size_inches(width, height + 0.25 * len(notes))
            if keys:
                # The widest legend that fits the figure, with readable markers.
                _fitted_figure_legend(
                    target_figure,
                    keys,
                    texts,
                    maximum_columns=4 if grid_columns > 1 else 2,
                    title=legend_title,
                )
        _emit_metric_views(
            (("SelectiveDesignSpaceProjection", target_figure),),
            save_folder=save_folder,
            close_after_saving=close_after_saving,
            save_options=save_options,
            figure_formatter=figure_formatter,
        )
        evaluation_options: dict[str, object] = {
            "desired_pairs": desired_pairs,
            "number_samples": number_samples,
            "maximum_total_samples": maximum_total_samples,
            "maximum_evaluation_batch_size": maximum_evaluation_batch_size,
            "batch_across_pairs": batch_across_pairs,
            "retain_full_evidence": retain_full_evidence,
            "requirement_space": requirement_space,
            "sampling_method": sampling_method,
            "sampling_options": {} if sampling_options is None else dict(sampling_options),
            "marker_colors_criterion": marker_colors_criterion,
            "performance_active": performance_active,
            "performance_scoring": performance_scoring,
            "performance_measure_lower_limit": performance_measure_lower_limit,
            "performance_measure_upper_limit": performance_measure_upper_limit,
            "physical_feasibility_lower_limit": physical_feasibility_lower_limit,
            "physical_feasibility_upper_limit": physical_feasibility_upper_limit,
        }
        plot_provenance: dict[str, object] = {
            "plot_grid": (rows, grid_columns),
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
    finally:
        style_context.close()


# Stage keys (the ``time_elapsed_<key>`` metric fields) and display labels of the timing views,
# in drawing order. Box runs record every stage of their table, including the trimming order
# and leanness, so no recorded stage time reads as "not attributed to a stage".
_BOX_TIME_STAGES: tuple[tuple[str, str], ...] = (
    ("adapt_growth_rate", "adapt growth rate"),
    ("grow", "grow"),
    ("generate", "generate samples"),
    ("evaluate", "evaluate"),
    ("label", "label"),
    ("count", "count labels"),
    ("measure", "measure"),
    ("trimming_order", "trimming order"),
    ("trim", "trim"),
    ("leanness", "leanness"),
    ("convergence", "convergence check"),
    ("iteration", "iteration"),
)

_COMPONENT_TIME_STAGES: tuple[tuple[str, str], ...] = (
    ("adapt_growth_rate", "adapt growth rate"),
    ("grow", "grow"),
    ("generate", "generate samples"),
    ("evaluate", "evaluate"),
    ("label", "label"),
    ("count", "count labels"),
    ("shape", "shape"),
    ("prepare", "prepare"),
    ("trimming_order", "trimming order"),
    ("trim", "trim"),
    ("leanness", "leanness"),
    ("measure", "measure"),
    ("convergence", "convergence check"),
    ("iteration", "iteration"),
)


def _metric_series(metrics: object, name: str) -> FloatArray | None:
    """Return one recorded metric series as a float array, or ``None`` when it is empty.

    Parameters
    ----------
    metrics : object
        Run-metrics record.
    name : str
        Attribute name of the series.

    Returns
    -------
    FloatArray | None
        The series, or ``None`` for an empty series (not recorded) or an unavailable metric.
    """
    values = getattr(metrics, name)
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    return array if array.size else None


def _exploration_end(metrics: BoxRunMetrics) -> int | None:
    """Return the one-based iteration index that ends the exploration phase.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Run metrics with phase labels and, optionally, ``index_exploration_end``.

    Returns
    -------
    int | None
        One-based index of the last exploration iteration, or ``None`` without exploration.
    """
    recorded = getattr(metrics, "index_exploration_end", None)
    if isinstance(recorded, int) and not isinstance(recorded, bool):
        return recorded + 1
    indices = [
        index
        for index, value in enumerate(metrics.phase)
        if OptimizationPhase(value) is OptimizationPhase.EXPLORATION
    ]
    return None if not indices else indices[-1] + 1


def _normalization_scale(metrics: BoxRunMetrics) -> float | None:
    """Return the factor ``1 / V_ds`` that turns a measure into a normalized measure.

    ``BoxRunMetrics.normalized_measure`` divides the post-trim measure by the design-space
    measure ``V_ds``. The same constant factor applies to every measure of the run.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Run metrics.

    Returns
    -------
    float | None
        The median ratio ``normalized_measure / measure_after_trim`` over the finite nonzero
        entries, or ``None`` when no positive finite factor can be recovered.
    """
    if metrics.normalized_measure is None:
        return None
    after = np.asarray(metrics.measure_after_trim, dtype=float)
    normalized = np.asarray(metrics.normalized_measure, dtype=float)
    if after.shape != normalized.shape:
        return None
    valid = np.isfinite(after) & np.isfinite(normalized) & (after != 0.0)
    if not np.any(valid):
        return None
    scale = float(np.median(normalized[valid] / after[valid]))
    return scale if np.isfinite(scale) and scale > 0.0 else None


def _normalized_before_trim(metrics: BoxRunMetrics) -> FloatArray | None:
    """Return the design-space-normalized pre-trim measure when recoverable.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Run metrics.

    Returns
    -------
    FloatArray | None
        The recorded normalized pre-trim series. Otherwise the raw pre-trim measures times
        the normalization factor of :func:`_normalization_scale`. ``None`` when no positive
        finite factor can be recovered.
    """
    explicit = _metric_series(metrics, "normalized_measure_before_trim")
    if explicit is not None:
        return explicit
    scale = _normalization_scale(metrics)
    if scale is None:
        return None
    return np.asarray(metrics.measure_before_trim, dtype=float) * scale


def _labeled_sample_counts(
    metrics: BoxRunMetrics,
) -> tuple[tuple[str, FloatArray], ...]:
    """Return the recorded labeled sample-count series of one run.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Per-iteration metrics of one run.

    Returns
    -------
    tuple[tuple[str, FloatArray], ...]
        ``(label, counts)`` pairs: the recorded acceptable-and-useful counts and, under
        requirement spaces, the acceptable and the useful counts. The sample size is
        not part of the result; the count view draws it separately.

    Notes
    -----
    Only recorded series appear. No count is derived from another quantity. For example,
    purity is the acceptable fraction. The product ``evaluations * purity`` would be the
    acceptable count, not the acceptable-and-useful count that the label names.
    """
    requirement_spaces = bool(getattr(metrics, "is_using_requirement_spaces", False))
    series: list[tuple[str, FloatArray]] = []
    acceptable_useful = _metric_series(metrics, "number_acceptable_and_useful_designs")
    if acceptable_useful is not None:
        # Acceptable and useful is not the same as good: a good design can be physically
        # infeasible. The series keeps its own name.
        series.append(("acceptable and useful samples", acceptable_useful))
    if requirement_spaces:
        acceptable = _metric_series(metrics, "number_acceptable_designs")
        if acceptable is not None:
            series.append(("acceptable samples", acceptable))
        useful = _metric_series(metrics, "number_useful_designs")
        if useful is not None:
            series.append(("useful samples", useful))
    return tuple(series)


def _per_item_columns(values: FloatArray | None, count: int) -> FloatArray | None:
    """Return a per-iteration matrix with one column per item, or ``None`` when misaligned.

    Parameters
    ----------
    values : FloatArray | None
        Recorded per-iteration values with one column per design variable or component.
    count : int
        Number of iterations of the run.

    Returns
    -------
    FloatArray | None
        Matrix of shape ``(count, items)``, or ``None`` when the series is absent or its
        rows do not match the iterations.
    """
    if values is None:
        return None
    columns = np.atleast_2d(np.asarray(values, dtype=float))
    return columns if columns.ndim == 2 and columns.shape[0] == count else None


def _time_unit(longest: float) -> tuple[float, str]:
    """Return the display factor and unit for durations up to ``longest`` seconds.

    Parameters
    ----------
    longest : float
        Largest duration of the view, in seconds.

    Returns
    -------
    tuple[float, str]
        Factor that converts seconds into the display unit, and the unit name: microseconds
        below one millisecond, milliseconds below one second, minutes from two minutes on, and
        seconds otherwise.
    """
    if np.isfinite(longest) and 0.0 < longest < 1e-3:
        return 1e6, r"$\mu$s"
    if np.isfinite(longest) and 0.0 < longest < 1.0:
        return 1000.0, "ms"
    if np.isfinite(longest) and longest >= 120.0:
        return 1.0 / 60.0, "min"
    return 1.0, "s"


def _percent_text(share: float) -> str:
    """Return a share of the run time in percent, written the same way in every view.

    Parameters
    ----------
    share : float
        Share in percent, at least 0.

    Returns
    -------
    str
        Three significant digits with at most two decimals, such as "96.8 %", "2.78 %", or
        "0.45 %", so a share such as 1.98 % stays below a 2 % threshold. A positive share below
        0.005 % reads "<0.01 %" (not "0.00 %"), and zero reads "0 %".

    Notes
    -----
    The "<" sign is mathematical text, because the Computer Modern text font has no glyph
    for it. Negative thin spaces remove the spacing that mathtext gives a relation sign.
    """
    if share <= 0.0:
        return "0 %"
    if share < 0.005:
        return r"$\!<\!0.01$ %"
    decimals = min(2, max(0, 2 - int(np.floor(np.log10(share)))))
    return f"{share:.{decimals}f} %"


def _edge_exit(values: FloatArray, index: int, top: float) -> float:
    """Return the iteration where the line from an off-scale value comes back below the top.

    Parameters
    ----------
    values : FloatArray
        Series values in iteration order (iteration ``k`` at index ``k - 1``).
    index : int
        Zero-based index of a value above ``top``.
    top : float
        Upper limit of the axes.

    Returns
    -------
    float
        The one-based iteration where the segment to the next value crosses ``top`` (linear
        interpolation), or the iteration of the value itself when the next value is missing
        or also above ``top``. A label of the off-scale value starts there, so the line does
        not run through it.
    """
    position = float(index + 1)
    following = index + 1
    if following < values.size and np.isfinite(values[following]) and values[following] < top:
        value = float(values[index])
        position += (value - top) / (value - float(values[following]))
    return position


def _wrapped(note: str, width: int) -> str:
    """Return a note broken into lines of at most ``width`` characters, outside math text.

    Parameters
    ----------
    note : str
        Text that can hold mathematical text between dollar signs.
    width : int
        Largest number of characters per line, at least 10.

    Returns
    -------
    str
        The note with line breaks at spaces. A space inside ``$...$`` is never a break, so
        each mathematical expression stays on one line.
    """
    words: list[str] = []
    for part_index, part in enumerate(note.split("$")):
        # Odd parts lie between dollar signs: math text, kept whole.
        chunk = part.replace(" ", "\u00a0") if part_index % 2 else part
        words.append(chunk)
    joined = "$".join(words)
    lines = textwrap.wrap(joined, width=max(10, width), break_long_words=False)
    return "\n".join(line.replace("\u00a0", " ") for line in lines)


def _scaled_tick_formatter(axis: Axis, factor: float) -> FuncFormatter:
    """Return a tick formatter that scales values and gives every tick the same decimals.

    Parameters
    ----------
    axis : Axis
        Axis whose major ticks the formatter labels.
    factor : float
        Positive factor that converts the data values into the display unit, for example
        1000 for seconds shown in milliseconds.

    Returns
    -------
    FuncFormatter
        Formatter that writes ``value * factor`` with as many decimals as the tick step
        needs: steps of 0.25 give 0.00, 0.25, 0.50, and steps of 5 give 0, 5, 10.

    Notes
    -----
    The decimals come from the tick step when the axis draws, so one axis never mixes "1"
    with "1.75". The step is written in positional notation, without ``e``. The formatter
    holds a :func:`functools.partial` of the module-level :func:`_scaled_tick_text`, not a
    local function, so the figure can be pickled into an editable figure file.
    """
    return FuncFormatter(partial(_scaled_tick_text, axis=axis, factor=factor))


def _scaled_tick_text(value: float, _position: int | None, *, axis: Axis, factor: float) -> str:
    """Return the label of one tick, scaled, with the decimals of the tick step.

    Parameters
    ----------
    value : float
        Tick value in data units.
    _position : int or None
        Tick index from Matplotlib; not needed.
    axis : Axis
        Axis whose major tick locations give the tick step.
    factor : float
        Positive factor from the data values to the display unit.

    Returns
    -------
    str
        ``value * factor`` with the decimals of the smallest positive scaled tick step.
    """
    steps = np.abs(np.diff(np.asarray(axis.get_majorticklocs(), dtype=float))) * factor
    steps = steps[steps > 0.0]
    step = float(np.min(steps)) if steps.size else 0.0
    decimals = (
        len(np.format_float_positional(step, precision=6, trim="-").partition(".")[2])
        if step > 0.0
        else 0
    )
    return f"{value * factor:.{decimals}f}"


def _identity(value: ArrayLike) -> ArrayLike:
    """Return the values unchanged: the conversion of a secondary axis on the same scale.

    Parameters
    ----------
    value : array_like
        Coordinates.

    Returns
    -------
    array_like
        ``value``.

    Notes
    -----
    Without explicit functions, Matplotlib gives a secondary axis local identity functions,
    which cannot be pickled; this module-level function can.
    """
    return value


def _times(value: FloatArray, *, factor: float) -> FloatArray:
    """Return the values multiplied by a factor (a picklable secondary-axis conversion).

    Parameters
    ----------
    value : FloatArray
        Coordinates.
    factor : float
        Finite factor.

    Returns
    -------
    FloatArray
        ``value * factor`` as floats.
    """
    return np.asarray(value, dtype=float) * factor


def _divided_by(value: FloatArray, *, divisor: float) -> FloatArray:
    """Return the values divided by a divisor (the inverse of :func:`_times`).

    Parameters
    ----------
    value : FloatArray
        Coordinates.
    divisor : float
        Finite nonzero divisor.

    Returns
    -------
    FloatArray
        ``value / divisor`` as floats.
    """
    return np.asarray(value, dtype=float) / divisor


def _is_light(color: str) -> bool:
    """Return whether a color is light enough to need extra weight on white.

    Parameters
    ----------
    color : str
        Matplotlib color.

    Returns
    -------
    bool
        ``True`` when the luminance estimate exceeds 0.6 (cyan and yellow of the Tol bright
        palette), ``False`` otherwise.
    """
    red, green, blue, _ = to_rgba(color)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.6


def _darker(color: str, factor: float = 0.7) -> tuple[float, float, float]:
    """Return a darker shade of a color for marker edges.

    Parameters
    ----------
    color : str
        Matplotlib color.
    factor : float, default=0.7
        Scale of the red, green, and blue channels, in ``[0, 1]``; smaller is darker.

    Returns
    -------
    tuple of float
        The red, green, and blue channels scaled by ``factor``.
    """
    red, green, blue, _ = to_rgba(color)
    return (factor * red, factor * green, factor * blue)


def _three_digits(value: float) -> str:
    """Return a number with three significant digits, keeping trailing zeros.

    Parameters
    ----------
    value : float
        Finite number to format, for example a duration in the display unit.

    Returns
    -------
    str
        Text such as ``"0.970"``, ``"4.25"``, or ``"195"``, so neighbouring labels show the same
        precision. A value below 10 000 in magnitude that rounds to 1000 or more reads as a
        whole number: ``"1230"`` for 1234.5, ``"1000"`` for 999.7. From 10 000 on, the text is
        e notation, such as ``"1.23e+04"``.

    Notes
    -----
    The ``g`` format switches to e notation when the rounded value reaches 1000, also for a
    value from 999.5 to below 1000. The rounded value therefore decides the form. Its trailing
    zeros (``"1230"``) hold places; the text keeps three significant digits.
    """
    rounded = float(f"{value:.3g}")
    if abs(value) < 1e4 and abs(rounded) >= 1e3:
        # Three significant digits of a value that rounds to 1000 or more, written without e
        # notation.
        return f"{rounded:.0f}"
    return f"{value:#.3g}".rstrip(".")


def _math_number(value: float) -> str:
    """Return a number with three significant digits as mathtext, without ``e`` notation.

    Parameters
    ----------
    value : float
        Finite number to show inside ``$...$``.

    Returns
    -------
    str
        Text such as ``"0.466"``, ``"1230"``, ``"1000"`` (for 999.5), or
        ``"2.37 \\times 10^{-5}"``. Magnitudes from 0.001 to below 10 000 (and zero) keep the
        plain form; others use a power of ten, because Python's ``"2.37e-05"`` reads poorly in
        a figure.

    Notes
    -----
    The ``g`` format switches to e notation when the rounded value reaches 1000, also for a
    value from 999.5 to below 1000. The rounded value therefore decides the form: a plain value
    that rounds to 1000 or more is written as that whole number.
    """
    if value == 0.0 or 1e-3 <= abs(value) < 1e4:
        rounded = float(f"{value:.3g}")
        if abs(rounded) >= 1e3:
            # Three significant digits of a value that rounds to 1000 or more, written without
            # e notation.
            return f"{rounded:.0f}"
        return f"{value:.3g}"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def _axes_points(axis: Axes) -> tuple[float, float]:
    """Return the size of an axes in points, from its position and the figure size.

    Parameters
    ----------
    axis : Axes
        Axes of a figure.

    Returns
    -------
    tuple of float
        Width and height in points (1/72 inch). Before the figure is drawn, the position is
        the one of the figure's subplot grid; the layout can still change it a little, so
        the size serves placement estimates, not exact geometry.
    """
    position = axis.get_position()
    width, height = cast(Figure, axis.figure).get_size_inches()
    return 72.0 * position.width * width, 72.0 * position.height * height


def _to_points(
    axis: Axes,
    x: FloatArray,
    y: FloatArray,
    size: tuple[float, float] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return approximate display positions in points for data coordinates of an axes.

    Parameters
    ----------
    axis : Axes
        Axes with final data limits.
    x, y : FloatArray
        Data coordinates.
    size : tuple of float or None, default=None
        Final width and height of the axes in points, when known; ``None`` estimates them
        with :func:`_axes_points`.

    Returns
    -------
    tuple of FloatArray
        Horizontal and vertical positions in points from the lower-left axes corner,
        estimated from the axes size (see :func:`_axes_points`), so no drawn canvas is needed.

    Notes
    -----
    The axis scales (linear or log) and the data limits map data coordinates to fractions
    of the axes, ``axis.transScale + axis.transLimits``; the fractions are then scaled to
    the estimated axes size.
    """
    shape = np.broadcast(np.asarray(x), np.asarray(y)).shape
    pairs = np.column_stack(
        (
            np.broadcast_to(np.asarray(x, dtype=float), shape).ravel(),
            np.broadcast_to(np.asarray(y, dtype=float), shape).ravel(),
        )
    )
    fractions = (axis.transScale + axis.transLimits).transform(pairs)
    width, height = _axes_points(axis) if size is None else size
    return (
        (fractions[:, 0] * width).reshape(shape),
        (fractions[:, 1] * height).reshape(shape),
    )


def _clearance(
    point_x: float, point_y: float, x: FloatArray, y: FloatArray, skip: Sequence[int] = ()
) -> float:
    """Return the distance from a point to the nearest vertex or segment of a path.

    Parameters
    ----------
    point_x, point_y : float
        Point position in points.
    x, y : FloatArray
        Path vertices in points, in order; segments join consecutive finite vertices.
    skip : sequence of int, default=()
        Zero-based indices of segments to ignore, for example the segment that carries an
        arrow.

    Returns
    -------
    float
        The smallest point-to-segment distance in points, or infinity for an empty path.

    Notes
    -----
    The distance to a segment is the distance to the closest point of the segment: the
    projection of the point onto the segment, clipped to its two ends.
    """
    start_x, start_y, end_x, end_y = x[:-1], y[:-1], x[1:], y[1:]
    delta_x, delta_y = end_x - start_x, end_y - start_y
    length_squared = delta_x**2 + delta_y**2
    position = np.divide(
        (point_x - start_x) * delta_x + (point_y - start_y) * delta_y,
        length_squared,
        out=np.zeros_like(length_squared),
        where=length_squared > 0.0,
    )
    position = np.clip(position, 0.0, 1.0)
    distance = np.hypot(
        start_x + position * delta_x - point_x, start_y + position * delta_y - point_y
    )
    keep = np.isfinite(distance)
    keep[list(skip)] = False
    return float(distance[keep].min()) if np.any(keep) else float("inf")


def _segments_cross_box(
    center_x: float,
    center_y: float,
    half_width: float,
    half_height: float,
    x: FloatArray,
    y: FloatArray,
) -> bool:
    """Return whether any segment of a path passes through an axis-aligned box.

    Parameters
    ----------
    center_x, center_y : float
        Box center in points.
    half_width, half_height : float
        Half sizes of the box in points.
    x, y : FloatArray
        Path vertices in points, in order; segments join consecutive finite vertices.

    Returns
    -------
    bool
        True when a segment has a part inside the box.

    Notes
    -----
    Each segment is clipped against the four box edges (the Liang-Barsky method): the part
    of the segment between parameters ``t`` in ``[0, 1]`` that lies on the inner side of
    every edge is inside the box. The segment crosses the box when that part is not empty.
    A test at a few sample points of the box can miss a line that passes between them.
    """
    start_x, start_y = x[:-1], y[:-1]
    delta_x, delta_y = x[1:] - start_x, y[1:] - start_y
    finite = np.isfinite(start_x + start_y + delta_x + delta_y)
    low = np.zeros(start_x.size)
    high = np.ones(start_x.size)
    for direction, distance in (
        (-delta_x, start_x - (center_x - half_width)),
        (delta_x, (center_x + half_width) - start_x),
        (-delta_y, start_y - (center_y - half_height)),
        (delta_y, (center_y + half_height) - start_y),
    ):
        parallel = direction == 0.0
        # A segment parallel to this edge and outside it never enters the box.
        finite &= ~(parallel & (distance < 0.0))
        ratio = np.divide(distance, direction, out=np.zeros_like(distance), where=~parallel)
        entering = direction < 0.0
        low = np.where(~parallel & entering, np.maximum(low, ratio), low)
        high = np.where(~parallel & ~entering, np.minimum(high, ratio), high)
    return bool(np.any(finite & (low <= high)))


def _segment_crosses_path(
    start: tuple[float, float],
    end: tuple[float, float],
    x: FloatArray,
    y: FloatArray,
    skip: Sequence[int] = (),
) -> bool:
    """Return whether a line segment crosses a segment of a path.

    Parameters
    ----------
    start, end : tuple of float
        End points of the line segment in points.
    x, y : FloatArray
        Path vertices in points, in order; segment ``i`` joins vertices ``i`` and ``i + 1``.
    skip : sequence of int, default=()
        Indices of path segments that are not tested, such as the two that end at the point
        of a leader.

    Returns
    -------
    bool
        True when the line segment and a tested path segment intersect.

    Notes
    -----
    Two segments intersect when the end points of each lie on opposite sides of the line
    through the other (the orientation test): the signs of two cross products differ for both
    segments. Collinear touching segments count as no crossing, which is safe for leader
    lines, since a leader along a path segment is not a likely position.
    """
    first_x, first_y = x[:-1], y[:-1]
    second_x, second_y = x[1:], y[1:]

    def side(
        ax: float | FloatArray,
        ay: float | FloatArray,
        bx: float | FloatArray,
        by: float | FloatArray,
        px: float | FloatArray,
        py: float | FloatArray,
    ) -> FloatArray:
        # Sign of the cross product (b - a) x (p - a): the side of p relative to a to b.
        return np.sign((bx - ax) * (py - ay) - (by - ay) * (px - ax))

    path_sides = side(start[0], start[1], end[0], end[1], first_x, first_y) * side(
        start[0], start[1], end[0], end[1], second_x, second_y
    )
    line_sides = side(first_x, first_y, second_x, second_y, start[0], start[1]) * side(
        first_x, first_y, second_x, second_y, end[0], end[1]
    )
    crossing = (path_sides < 0.0) & (line_sides < 0.0)
    crossing[list(skip)] = False
    return bool(np.any(crossing))


def _add_direction_arrows(
    axis: Axes,
    x: FloatArray,
    y: FloatArray,
    exploration_end: int | None,
    shades: Sequence[float],
    head_scale: float = 1.0,
) -> int | None:
    """Draw up to four arrowheads that show the direction of a path through its points.

    Parameters
    ----------
    axis : Axes
        Axes of the path, with final data limits.
    x, y : FloatArray
        Path coordinates in iteration order.
    exploration_end : int or None
        One-based index of the last exploration iteration, or ``None``.
    shades : sequence of float
        Grey level of each path segment, in ``[0, 1]``.
    head_scale : float, default=1.0
        Factor on the arrowhead size, for figures whose markers are scaled.

    Returns
    -------
    int or None
        Zero-based index of the late-exploration step that has an arrowhead (the step from
        point ``index`` to point ``index + 1``), or ``None`` when no such step has one.

    Notes
    -----
    One arrowhead sits on the first segment that spans at least 10 % of the data range,
    one on the step from the last exploration to the first consolidation iteration, and
    one on the step into the largest value. The fourth sits on the longest step in the later
    half of the exploration after the largest value, where the path often loops back over
    itself. On its segment, each head takes the position
    (from 30 % to 70 % of the segment) farthest from every other segment, so it does not
    sit on a crossing. Only the head is drawn, in the grey of its segment, so the arrow
    keeps the light-to-dark order of the path.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(finite) < 2:
        return None
    # Lengths are measured as drawn (after a log scale, if any), relative to the data range.
    points_x, points_y = _to_points(axis, x, y)
    span_x = float(np.ptp(points_x[finite])) or 1.0
    span_y = float(np.ptp(points_y[finite])) or 1.0
    lengths = np.hypot(np.diff(points_x) / span_x, np.diff(points_y) / span_y)
    chosen: list[int] = []
    late_step: int | None = None
    long_segments = np.flatnonzero(np.isfinite(lengths) & (lengths >= 0.10))
    if long_segments.size:
        chosen.append(int(long_segments[0]))
    if exploration_end is not None and 0 < exploration_end < x.size:
        segment = exploration_end - 1
        if np.isfinite(lengths[segment]) and lengths[segment] >= 0.05 and segment not in chosen:
            chosen.append(segment)
    if np.any(np.isfinite(y)):
        # The step into the largest value, where the path turns back.
        segment = int(np.nanargmax(y)) - 1
        if (
            segment >= 0
            and np.isfinite(lengths[segment])
            and lengths[segment] >= 0.05
            and segment not in chosen
        ):
            chosen.append(segment)
        if exploration_end is not None:
            turn = int(np.nanargmax(y))
            late = [
                segment
                for segment in range(turn + (exploration_end - 1 - turn) // 2, exploration_end - 1)
                if np.isfinite(lengths[segment])
                and lengths[segment] >= 0.05
                and segment not in chosen
            ]
            if late:
                late_step = max(late, key=lambda segment: float(lengths[segment]))
                chosen.append(late_step)
    to_axes = axis.transScale + axis.transLimits
    for index in chosen:
        best_fraction, best_clearance = 0.5, -1.0
        segment_length = float(
            np.hypot(points_x[index + 1] - points_x[index], points_y[index + 1] - points_y[index])
        )
        for fraction in (0.3, 0.4, 0.5, 0.6, 0.7):
            # The head keeps 12 points from both ends, clear of the markers there.
            if min(fraction, 1.0 - fraction) * segment_length < 12.0 and fraction != 0.5:
                continue
            head_x = points_x[index] + fraction * (points_x[index + 1] - points_x[index])
            head_y = points_y[index] + fraction * (points_y[index + 1] - points_y[index])
            clearance = _clearance(head_x, head_y, points_x, points_y, skip=(index,))
            if clearance > best_clearance:
                best_fraction, best_clearance = fraction, clearance
        shade = float(shades[index]) if index < len(shades) else _PATH_DARKEST
        # The head lies on the drawn segment: interpolate in axes fractions, then map back.
        start, end = to_axes.transform([(x[index], y[index]), (x[index + 1], y[index + 1])])
        tip, tail = to_axes.inverted().transform(
            [
                start + (best_fraction + 0.02) * (end - start),
                start + (best_fraction - 0.02) * (end - start),
            ]
        )
        axis.annotate(
            "",
            xy=(float(tip[0]), float(tip[1])),
            xytext=(float(tail[0]), float(tail[1])),
            arrowprops={
                "arrowstyle": "-|>",
                "color": (shade, shade, shade),
                "linewidth": 1.2,
                "mutation_scale": 16 * head_scale,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            zorder=1.5,
        )
    return late_step


def _label_iterations(
    axis: Axes,
    x: FloatArray,
    y: FloatArray,
    indices: Sequence[int],
    callouts: Sequence[tuple[int, str]] = (),
    font_scale: float = 1.0,
    axes_size: tuple[float, float] | None = None,
    ring_radius: float = 3.0,
) -> None:
    """Write iteration numbers and callouts next to selected points, where there is most room.

    Parameters
    ----------
    axis : Axes
        Axes of the points, with final data limits.
    x, y : FloatArray
        Point coordinates in iteration order; points with NaN coordinates get no label.
    indices : sequence of int
        Zero-based indices of the points that get their one-based iteration number, in
        priority order.
    callouts : sequence of (int, str), default=()
        Zero-based point index and text of each callout, such as ``"last, $k = 20$"``. A
        callout sits farther from its point and has a thin leader line to it. Callouts are
        placed before the numbers.
    font_scale : float, default=1.0
        Factor on the text sizes (10 and 10.5 points), for figures of another width.
    axes_size : tuple of float or None, default=None
        Final width and height of the axes in points, when the figure size changes after the
        labels are placed; ``None`` estimates them with :func:`_axes_points`.
    ring_radius : float, default=3.0
        Radius in points of the ring around each callout point. A leader starts at the ring
        edge, and markers under the ring do not count against it.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A number tries six positions around its point (the four diagonal ones and the two
    beside it, slightly lower); a callout tries twelve directions at six leader lengths from
    26 to 110 points. Positions are ranked first by their weighted hard violations. Text on a
    path segment, on another label or leader, or on a marker weighs 3, because it hides
    words. A leader that crosses a segment not ending at its point or another leader weighs
    2, because it can point to the wrong place. A leader that touches markers weighs 1 per
    marker, at most 3, and text that only touches a marker weighs 1. Among positions of equal
    weight, the label takes the one whose box lies farthest from the path (its points and
    segments) and from the placed labels; a callout also prefers a short leader that is
    not on a major gridline. A leader has a white edge, so a crossing that no position
    avoids reads as one line over the other. Distances are estimated in
    points from the axes size (see :func:`_axes_points`), so the choice does not depend on a
    drawn canvas. A position whose box leaves the axes is chosen only when no position fits
    inside. Each label has a white halo.
    """
    width, height = _axes_points(axis) if axes_size is None else axes_size
    finite = np.isfinite(x) & np.isfinite(y)
    points_x, points_y = _to_points(axis, x[finite], y[finite], axes_size)
    # Major gridlines in points: a vertical or horizontal leader on one would look like a
    # highlighted gridline.
    x_low, x_high = sorted(axis.get_xlim())
    y_low, y_high = sorted(axis.get_ylim())
    x_ticks = np.asarray([tick for tick in axis.get_xticks() if x_low <= tick <= x_high])
    y_ticks = np.asarray([tick for tick in axis.get_yticks() if y_low <= tick <= y_high])
    grid_x = _to_points(axis, x_ticks, np.full(x_ticks.size, y_low), axes_size)[0]
    grid_y = _to_points(axis, np.full(y_ticks.size, x_low), y_ticks, axes_size)[1]
    # Boxes of the placed labels: center and half sizes, in points.
    placed: list[tuple[float, float, float, float]] = []
    # Leaders of the placed callouts: start (the point) and end (the text anchor), in points.
    placed_leaders: list[tuple[FloatArray, FloatArray]] = []
    near = (
        (6.0, 4.0, "left", "bottom"),
        (6.0, -4.0, "left", "top"),
        (-6.0, 4.0, "right", "bottom"),
        (-6.0, -4.0, "right", "top"),
        (8.0, -5.0, "left", "bottom"),
        (-8.0, -5.0, "right", "bottom"),
    )
    # Callouts: twelve directions at six leader lengths. A steep or vertical leader can
    # start at the middle or at either end of its text, so the text can stay inside the
    # axes near an edge.
    far = tuple(
        (reach * step_x, reach * step_y, horizontal, vertical)
        for reach in (26.0, 42.0, 58.0, 74.0, 90.0, 110.0)
        for step_x, step_y, horizontals, vertical in (
            (1.0, 0.7, ("left",), "bottom"),
            (-1.0, 0.7, ("right",), "bottom"),
            (1.0, -0.7, ("left",), "top"),
            (-1.0, -0.7, ("right",), "top"),
            (1.2, 0.0, ("left",), "center"),
            (-1.2, 0.0, ("right",), "center"),
            (0.35, 1.0, ("left", "center"), "bottom"),
            (-0.35, 1.0, ("right", "center"), "bottom"),
            (0.35, -1.0, ("left", "center"), "top"),
            (-0.35, -1.0, ("right", "center"), "top"),
            (0.0, 1.0, ("left", "center", "right"), "bottom"),
            (0.0, -1.0, ("left", "center", "right"), "top"),
        )
        for horizontal in horizontals
    )
    labels = [(index, text, True) for index, text in callouts] + [
        (index, str(index + 1), False) for index in indices
    ]
    for index, text, leader in labels:
        if not finite[index]:
            continue
        anchor_x, anchor_y = _to_points(axis, np.asarray(x[index]), np.asarray(y[index]), axes_size)
        # The label box: about 4.6 points per visible character at 10.5 points (measured with
        # the shared font) and 2 points of halo on each side; 9 or 10 points high.
        characters = sum(character not in "$\\{}" for character in text)
        half_width = (2.3 * characters + 2.0) * font_scale
        half_height = (5.0 if leader else 4.5) * font_scale
        # Position of the point among the finite points, and the two segments that end at it.
        target = int(np.count_nonzero(finite[:index]))
        adjacent = [segment for segment in (target - 1, target) if 0 <= segment < points_x.size - 1]
        others = np.arange(points_x.size) != target
        # A leader starts at the ring edge. Markers under the ring do not count against it.
        # A marker whose disk (about 3.5 points in radius) overlaps the ring lies under it.
        outside_ring = others & (
            np.hypot(points_x - float(anchor_x), points_y - float(anchor_y)) > ring_radius + 3.5
        )
        # Score of the best position: (outside the axes, weighted hard violations, minus the
        # clearance). Tuples compare in order, so a position with a smaller violation weight
        # always wins, and the clearance only decides between equal weights. The weights
        # rank the harm: a line through text or text on text hides words (3), a leader across
        # a line or another leader can point to the wrong place (2), and a leader or text that
        # only touches a marker is a near miss (1). Where every position violates something
        # (a point boxed in by its neighbors), the label then stays readable.
        best: tuple[tuple[bool, int, float], float, float, str, str, float, float] | None = None
        for offset_x, offset_y, horizontal, vertical in far if leader else near:
            center_x = float(anchor_x) + offset_x
            center_x += {"left": half_width, "right": -half_width}.get(horizontal, 0.0)
            center_y = float(anchor_y) + offset_y
            center_y += {"bottom": half_height, "top": -half_height}.get(vertical, 0.0)
            # Weighted hard violations of this position.
            violations = 0
            # The box keeps clear of the path at its center, corners, and edge midpoints.
            samples = [
                (center_x + step_x * half_width, center_y + step_y * half_height)
                for step_x in (-1, 0, 1)
                for step_y in (-1, 0, 1)
            ]
            box_gaps = [
                # The gap between two boxes (negative when they overlap).
                max(
                    abs(center_x - other_x) - half_width - other_half_width,
                    abs(center_y - other_y) - half_height - other_half_height,
                )
                for other_x, other_y, other_half_width, other_half_height in placed
            ]
            clearance = min(
                [
                    _clearance(sample_x, sample_y, points_x, points_y)
                    for sample_x, sample_y in samples
                ]
                + box_gaps
            )
            # A line through the text is much worse than a line near it. The segment test
            # (Liang-Barsky) cannot miss a line that passes between the sample points.
            violations += 3 * _segments_cross_box(
                center_x, center_y, half_width, half_height, points_x, points_y
            )
            # Two labels closer than 3 points read as one block of text.
            violations += 3 * any(gap < 3.0 for gap in box_gaps)
            # A leader through another label hides its text, in both orders of placement: the
            # new box must not lie on a placed leader, and a new leader must not cross a
            # placed box.
            violations += 3 * any(
                _segments_cross_box(center_x, center_y, half_width, half_height, *line)
                for line in placed_leaders
            )
            if leader:
                length = float(np.hypot(offset_x, offset_y))
                start = (
                    float(anchor_x) + ring_radius * offset_x / length,
                    float(anchor_y) + ring_radius * offset_y / length,
                )
                finish = (float(anchor_x) + offset_x, float(anchor_y) + offset_y)
                leader_line = (
                    np.asarray([start[0], finish[0]]),
                    np.asarray([start[1], finish[1]]),
                )
                violations += 3 * any(_segments_cross_box(*box, *leader_line) for box in placed)
                # Two crossing leaders make it unclear which text names which point.
                violations += 2 * any(
                    _segment_crosses_path(start, finish, *line) for line in placed_leaders
                )
                if np.any(others):
                    # A callout box is wide: it also keeps clear of every other marker disk
                    # (about 3.5 points in radius), not only of the lines.
                    box_gap = float(
                        np.min(
                            np.maximum(
                                np.abs(points_x[others] - center_x) - half_width,
                                np.abs(points_y[others] - center_y) - half_height,
                            )
                        )
                    )
                    clearance = min(clearance, box_gap - 3.5)
                    # Text on a marker hides it; text that only touches it is a near miss.
                    violations += 3 if box_gap < 0.0 else 1 if box_gap < 3.5 else 0
                # The leader must not cross a segment that does not end at the point, or pass
                # close to another marker outside the ring, or it would seem to point there.
                leader_clearance = float("inf")
                for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                    sample_x = start[0] + fraction * (finish[0] - start[0])
                    sample_y = start[1] + fraction * (finish[1] - start[1])
                    leader_clearance = min(
                        leader_clearance,
                        _clearance(sample_x, sample_y, points_x, points_y, skip=adjacent),
                    )
                    if np.any(outside_ring):
                        marker_gap = np.hypot(
                            points_x[outside_ring] - sample_x, points_y[outside_ring] - sample_y
                        )
                        leader_clearance = min(leader_clearance, float(marker_gap.min()) - 3.5)
                # Five samples along the leader can miss a segment between them; the
                # orientation test cannot.
                # Markers outside the ring that the leader touches: their center lies within
                # 5.5 points (marker radius 3.5 and 2 points of room) of the leader segment.
                touched = 0
                if np.any(outside_ring):
                    along_x, along_y = finish[0] - start[0], finish[1] - start[1]
                    fraction = np.clip(
                        (
                            (points_x[outside_ring] - start[0]) * along_x
                            + (points_y[outside_ring] - start[1]) * along_y
                        )
                        / (along_x**2 + along_y**2),
                        0.0,
                        1.0,
                    )
                    distance = np.hypot(
                        points_x[outside_ring] - (start[0] + fraction * along_x),
                        points_y[outside_ring] - (start[1] + fraction * along_y),
                    )
                    # A leader through a marker disk hides the marker under its white edge;
                    # one that only passes close to it is a near miss.
                    through = int(np.count_nonzero(distance < 3.5))
                    touched = 3 * through + int(np.count_nonzero(distance < 5.5)) - through
                if _segment_crosses_path(start, finish, points_x, points_y, skip=adjacent):
                    violations += 2
                elif leader_clearance < 2.0 and touched == 0:
                    # Close to a segment without crossing it.
                    violations += 1
                # A near miss weighs 1 per marker. A leader through a marker, or past a
                # cluster of markers, weighs as much as a line through text.
                violations += min(touched, 3)
                # Beyond 10 points, more room does not help a callout; a longer leader then
                # loses a little, so the shortest clear one wins.
                clearance = min(clearance, leader_clearance, 10.0) - 0.05 * (length - 26.0)
                # A leader on a major gridline looks like a highlighted gridline.
                on_grid = (offset_x == 0.0 and bool(np.any(np.abs(grid_x - anchor_x) < 1.5))) or (
                    offset_y == 0.0 and bool(np.any(np.abs(grid_y - anchor_y) < 1.5))
                )
                if on_grid:
                    clearance -= 5.0
            inside = (
                half_width <= center_x <= width - half_width
                and half_height <= center_y <= height - half_height
            )
            score = (not inside, int(violations), -clearance)
            if best is None or score < best[0]:
                best = (score, offset_x, offset_y, horizontal, vertical, center_x, center_y)
        assert best is not None
        _, offset_x, offset_y, horizontal, vertical, center_x, center_y = best
        label = axis.annotate(
            text,
            xy=(float(x[index]), float(y[index])),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha=horizontal,
            va=vertical,
            fontsize=(10.5 if leader else 10.0) * font_scale,
            color="#222222",
            zorder=5,
            # A white halo keeps the label readable where it meets a line.
            path_effects=[patheffects.withStroke(linewidth=3.0, foreground="white")],
            # The leader starts at the text anchor and ends near the marker edge, about 3
            # points from its center.
            arrowprops=(
                {
                    "relpos": (
                        {"left": 0.0, "right": 1.0}.get(horizontal, 0.5),
                        {"bottom": 0.0, "top": 1.0}.get(vertical, 0.5),
                    ),
                    "arrowstyle": "-",
                    "color": "#555555",
                    "linewidth": 0.7,
                    "shrinkA": 1.0,
                    # The leader ends at the ring.
                    "shrinkB": ring_radius,
                }
                if leader
                else None
            ),
        )
        if label.arrow_patch is not None:
            # Where no position is free of crossings (a point in a corner of the path), the
            # leader passes over the path. A white edge then breaks the path at the crossing,
            # so the leader reads as lying on top, not as a junction of two lines.
            label.arrow_patch.set_path_effects(
                [patheffects.withStroke(linewidth=1.8, foreground="white")]
            )
        placed.append((center_x, center_y, half_width, half_height))
        if leader:
            placed_leaders.append(
                (
                    np.asarray([float(anchor_x), float(anchor_x) + offset_x]),
                    np.asarray([float(anchor_y), float(anchor_y) + offset_y]),
                )
            )


class _OverlayKey(Container):
    """Legend key whose artists are drawn on top of each other, such as an outline under a line."""


LegendHandle = Artist | Container
"""A legend handle: an artist, or a container such as the bars of one bar series."""


def _legend_layouts(
    groups: Sequence[Sequence[LegendHandle]],
    *,
    balanced_columns: int = 0,
) -> list[tuple[list[LegendHandle], list[str], int]]:
    """Return candidate legend layouts, from the fewest rows to a single column.

    Parameters
    ----------
    groups : sequence of sequence of LegendHandle
        Labeled legend handles in display order, grouped by meaning (for example the series,
        then the line-style key and the phase shading). Empty groups are ignored.
    balanced_columns : int, default=0
        Largest column count of the balanced candidates (see Notes). Values below 2 add
        none.

    Returns
    -------
    list of tuple of (list of LegendHandle, list of str, int)
        For each candidate: handles and labels in the column-major order of a Matplotlib
        legend, padded with invisible entries, and the number of columns. The candidates are
        ordered by their number of rows.

    Notes
    -----
    A Matplotlib legend fills its columns from top to bottom. Padding each group to whole
    columns keeps related entries in the same column, for example "before trimming" above
    "after trimming". The grouped candidates first use more rows with the groups kept apart;
    after that, the groups share columns, down to one column. The caller keeps the first
    candidate whose drawn width fits the figure.

    A long legend of few groups can be tall in the grouped layout: one total line in its own
    column beside nine stage entries takes nine rows. A balanced candidate puts all entries,
    in order, into 2 to ``balanced_columns`` columns and spreads them evenly, so the column
    lengths differ by at most one entry (ten entries in three columns: 4, 3, and 3). Among
    candidates with the same number of rows, the grouped candidate comes first, so a balanced
    candidate replaces a grouped one only where it makes the legend lower.
    """
    used = [list(group) for group in groups if group]
    if not used:
        return []

    def arrange(
        arranged: list[list[LegendHandle]], rows: int
    ) -> tuple[list[LegendHandle], list[str], int]:
        """Return one column-major layout with ``rows`` rows.

        Parameters
        ----------
        arranged : list of list of LegendHandle
            Groups, each padded to whole columns.
        rows : int
            Number of legend rows.

        Returns
        -------
        tuple of (list of LegendHandle, list of str, int)
            Handles, labels, and the number of columns.
        """
        handles: list[LegendHandle] = []
        labels: list[str] = []
        for group in arranged:
            span = -(-len(group) // rows)
            for handle in group:
                handles.append(handle)
                labels.append(str(handle.get_label()))
            for _ in range(span * rows - len(group)):
                handles.append(Line2D([], [], linestyle="none"))
                labels.append("")
        return handles, labels, sum(-(-len(group) // rows) for group in arranged)

    def balance(columns: int) -> tuple[list[LegendHandle], list[str], int]:
        """Return all entries, in order, in columns whose lengths differ by at most one.

        Parameters
        ----------
        columns : int
            Number of legend columns, smaller than the number of entries.

        Returns
        -------
        tuple of (list of LegendHandle, list of str, int)
            Handles, labels, and the number of columns.
        """
        rows = -(-len(merged) // columns)
        # The first ``longer`` columns hold ``rows`` entries, the others one entry less.
        longer = len(merged) - (rows - 1) * columns
        handles: list[LegendHandle] = []
        labels: list[str] = []
        start = 0
        for column in range(columns):
            stop = start + (rows if column < longer else rows - 1)
            for handle in merged[start:stop]:
                handles.append(handle)
                labels.append(str(handle.get_label()))
            for _ in range(rows - (stop - start)):
                handles.append(Line2D([], [], linestyle="none"))
                labels.append("")
            start = stop
        return handles, labels, columns

    tallest = max(len(group) for group in used)
    layouts = [arrange(used, rows) for rows in range(1, tallest + 1)]
    merged = [handle for group in used for handle in group]
    if len(used) > 1:
        layouts.extend(arrange([merged], rows) for rows in range(tallest + 1, len(merged) + 1))
    layouts.extend(
        balance(columns) for columns in range(2, balanced_columns + 1) if len(merged) > columns
    )
    # A stable sort by the number of rows keeps a grouped candidate before a balanced one of
    # the same height.
    layouts.sort(key=lambda layout: len(layout[0]) // layout[2])
    return layouts


def _estimated_legend_width(labels: Sequence[str], columns: int) -> float:
    """Return a generous estimate of a legend's width in inches.

    Parameters
    ----------
    labels : sequence of str
        Labels in the column-major order of the legend.
    columns : int
        Number of legend columns.

    Returns
    -------
    float
        Sum over the columns of the widest entry: handle, padding, and visible label text.

    Notes
    -----
    The estimate serves only canvases that cannot measure drawn text; it counts the visible
    characters of each label, and mathematical text renders wider than its source.
    """
    rows = -(-len(labels) // columns)
    total = 0.0
    for column in range(columns):
        texts = labels[column * rows : (column + 1) * rows]
        visible = max(len(re.sub(r"\\[A-Za-z]+|[${}_^\\]", "", text)) for text in texts)
        total += 0.9 + 0.085 * visible
    return total


# Neutral elements: the consolidation shading and its boundary, reference lines, the
# line-style key, the size-purity path, and merged minor stages.
_PHASE_ALPHA = 0.25
_PHASE_EDGE_COLOR = "#8c8c8c"
_NEUTRAL_COLOR = "#444444"
_CONSOLIDATION_POINT_COLOR = to_hex(darker_color(ITEM_COLORS[0]))
_PATH_LIGHTEST = 0.65
_PATH_DARKEST = 0.15
# The grey of the Paul Tol "bright" palette. It is much lighter than the stage colors, so
# the merged minor stages stay apart from them also in grayscale.
_OTHER_STAGES_COLOR = "#bbbbbb"
# Edge of the hatched bars and of the light-grey bars, so they stand out on white and on
# the phase shading.
_GREY_EDGE_COLOR = "#8c8c8c"
# Fill under the hatch of the time not attributed to a stage: a light grey keeps the
# hatched area solid on white and on the phase shading, so it does not read as loose lines.
_UNATTRIBUTED_COLOR = "#eeeeee"
_LEGEND_WIDTH = 6.1
_ITEM_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
_STAGE_HATCHES = ("", "//", "..", "xx")
_STAGE_LINESTYLES = ("-", "--", ":", "-.")
_FRACTION_TICKS = (0.0, 0.5, 1.0)
# Above this many iterations, a marker or a bar per iteration hides the data: lines lose their
# markers and get thinner, and bars become step areas.
_DENSE_ITERATIONS = 40
# Height in inches of the axes of a view with one axes over the iterations (or one path view).
# At one column, every such view has this height, whatever its legend and caption need. At the
# full width, it is the floor: a view whose legend and caption would leave a lower axes grows.
_PLOT_HEIGHT = 1.92
# Most columns of a balanced legend at the full width (see _legend_layouts).
_BALANCED_LEGEND_COLUMNS = 3


def _metric_views(
    metrics: BoxRunMetrics,
    *,
    component: bool,
    line_options: Mapping[str, Any] | None,
    target_purity: float | None = None,
    reference_measure: float | None = None,
    reference_label: str = "reference",
    bounds: BoxBounds | None = None,
    column: Literal["full", "single"] = "full",
) -> tuple[tuple[str, Figure], ...]:
    """Render the available numerical histories for one optimization run.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Aligned per-iteration metrics. Component metrics also supply component
        measures, padding counts, and boundary-sample counts.
    component : bool
        Whether to include the available component-specific histories.
    line_options : mapping or None
        Caller-supplied Matplotlib line settings, copied before use. They take precedence
        over the view's own line settings.
    target_purity : float or None, default=None
        Target purity of the growth adaptation, in ``(0, 1]``, drawn as a reference line in
        the purity panel of ``GrowthRate``; ``None`` draws no target.
    reference_measure : float or None, default=None
        Known positive reference measure, drawn as a dotted line in ``TotalMeasure``;
        ``None`` draws no reference.
    reference_label : str, default="reference"
        Name of the reference measure in the legend, followed by a comma and its value.
    bounds : BoxBounds or None, default=None
        Normalized candidate-box bounds of every iteration (see :func:`_box_bounds`), drawn
        in ``IntervalBounds``; ``None`` draws no bounds view.
    column : {"full", "single"}, default="full"
        ``"full"`` sizes the figures for a full text width (6.4 inches, 12-point text);
        ``"single"`` for one column of a paper (3.4 inches, 9-point text), so the text keeps
        its size in print without scaling.

    Returns
    -------
    tuple of (str, Figure)
        Named views for the available metric series. The caller owns saving and
        requested closing; this function closes its figures if construction fails.

    Notes
    -----
    Separate views expose measure, shape, growth, sample counts and cost, convergence
    ratios, the size-purity path, and timing. Every view over the iterations shades the
    consolidation phase, so each history connects to the algorithm's two phases. The
    encodings keep one meaning across the set: dashed lines with open markers mean "before
    trimming", grey means the consolidation phase, green and red mean good and bad samples,
    and color otherwise identifies the quantity, design variable, component, or stage.
    Missing optional series produce no view, rather than a fabricated zero history. Timing
    views describe recorded work; they impose no performance threshold. A run without
    iterations gives no views.
    """
    options = {} if line_options is None else dict(line_options)
    # The shared print widths (designoptpy.core.plotting.style.COLUMN_LAYOUTS): one column of
    # a paper is about 3.4 inches wide. The figures shrink by that ratio and the text by less,
    # to 9 points, so a figure printed at its own size stays readable; the legends and
    # captions reflow to the narrower width.
    layout = column_layout(column)
    size_scale = layout.width / COLUMN_LAYOUTS["full"].width
    text_scale = layout.text_scale
    # Stacked panels and rows of bars keep more of their height: their text lines and panel
    # labels need about the same room as at full width.
    panel_scale = 0.8 if column == "single" else 1.0
    # Marks and lines keep their full-width size poorly on half the width: markers would touch
    # along a line, so they shrink to 0.7 and lines to 0.85 of their size.
    mark_scale = layout.mark_scale
    line_scale = layout.line_scale
    before = np.asarray(metrics.measure_before_trim, dtype=float)
    if before.size == 0:
        # A run without iterations has no history to draw.
        return ()
    # An infinite value is unavailable, as NaN is; as NaN it leaves gaps and no arithmetic
    # warning (inf - inf) in the derived series.
    before = np.where(np.isfinite(before), before, np.nan)
    after = np.asarray(metrics.measure_after_trim, dtype=float)
    after = np.where(np.isfinite(after), after, np.nan)
    purity = np.asarray(metrics.purity, dtype=float)
    purity = np.where(np.isfinite(purity), purity, np.nan)
    count = before.size
    steps = np.arange(1, count + 1, dtype=float)
    # Unit-wide steps centered on the iterations, for step areas over many iterations.
    edges = np.arange(0.5, count + 1.0, dtype=float)
    dense = count > _DENSE_ITERATIONS
    # Room beside the first and the last iteration: 0.8 of an iteration, or 2.5 % of the run,
    # so the end points of a long run, the final ring, and an off-scale arrow do not sit on
    # the axis lines.
    x_pad = max(0.8, 0.025 * count)
    x_low, x_high = 1.0 - x_pad, count + x_pad
    exploration_end = _exploration_end(metrics)
    if exploration_end is None:
        # Without exploration, every recorded iteration is a consolidation iteration.
        consolidating = any(
            OptimizationPhase(value) is OptimizationPhase.CONSOLIDATION for value in metrics.phase
        )
        consolidation_start = 0.5 if consolidating and count else None
    else:
        consolidation_start = exploration_end + 0.5 if exploration_end < count else None
    # The color roles of every DesignOptPy figure (designoptpy.core.plotting.style). Green and
    # red keep one meaning in every view: good and bad samples. Items (variables, components,
    # stages) therefore take the item colors; more items repeat the colors with other markers
    # or hatches. Grey stays reserved for the phase shading and other neutral elements.
    green, red, grey = GOOD_COLOR, BAD_COLOR, PHASE_COLOR
    blue, _, yellow, purple = ITEM_COLORS
    identity = list(ITEM_COLORS)
    region = "total" if component else "box"
    scale = _normalization_scale(metrics)
    normalized_before = _normalized_before_trim(metrics)
    if normalized_before is not None:
        normalized_before = np.where(np.isfinite(normalized_before), normalized_before, np.nan)
    phases = [OptimizationPhase(value) for value in metrics.phase]
    exploring = (
        np.array([phase is OptimizationPhase.EXPLORATION for phase in phases], dtype=bool)
        if len(phases) == count
        else np.ones(count, dtype=bool)
    )
    views: list[tuple[str, Figure]] = []
    owned: list[Figure] = []

    def styled(**defaults: object) -> dict[str, Any]:
        """Return line settings of the view, with the caller's ``line_options`` taking precedence.

        Parameters
        ----------
        **defaults : object
            Line settings of the view.

        Returns
        -------
        dict[str, Any]
            Merged Matplotlib line settings.

        Notes
        -----
        Over more than ``_DENSE_ITERATIONS`` iterations, a marker per point hides the line, so
        the view's markers are dropped and its lines are at most 1.1 points wide. The
        caller's ``line_options`` still take precedence.
        """
        if dense:
            defaults = {
                key: value for key, value in defaults.items() if not key.startswith("marker")
            }
            defaults["linewidth"] = min(float(cast(float, defaults.get("linewidth", 1.8))), 1.1)
        if mark_scale != 1.0 or line_scale != 1.0:
            # The one-column layout scales the view's own sizes; caller options stay as given.
            defaults["linewidth"] = float(cast(float, defaults.get("linewidth", 1.8))) * line_scale
            for key in ("markersize", "markeredgewidth"):
                if key in defaults:
                    defaults[key] = float(cast(float, defaults[key])) * mark_scale
            if "marker" in defaults and "markersize" not in defaults:
                defaults["markersize"] = 4.5 * mark_scale
        return {**defaults, **options}

    def columns(
        axis: Axes,
        bottom: FloatArray,
        height: FloatArray,
        *,
        label: str,
        color: str,
        edgecolor: str | None = None,
        hatch: str | None = None,
        linewidth: float = 0.0,
    ) -> LegendHandle:
        """Draw one stacked layer with a value per iteration: bars, or a step area.

        Parameters
        ----------
        axis : Axes
            Axes whose horizontal coordinate is the iteration.
        bottom, height : FloatArray
            Lower edge and height of the layer at each iteration, one value per iteration.
        label : str
            Legend text of the layer.
        color : str
            Fill color.
        edgecolor : str or None, default=None
            Edge and hatch color; ``None`` keeps the Matplotlib default.
        hatch : str or None, default=None
            Hatch pattern, for example ``"//"``; ``None`` draws none.
        linewidth : float, default=0.0
            Edge width in points.

        Returns
        -------
        LegendHandle
            The bar container, or the step patch; either is a legend handle.

        Notes
        -----
        Up to ``_DENSE_ITERATIONS`` iterations, each iteration gets a bar 0.7 wide. Beyond,
        bars turn into slivers with gaps, so the layer becomes one step area whose steps are
        one iteration wide (``Axes.stairs``).
        """
        if dense:
            # Outlines of hundreds of steps only add noise; the hatch keeps its edge color.
            return axis.stairs(
                bottom + height,
                edges,
                baseline=bottom,
                fill=True,
                facecolor=color,
                edgecolor=edgecolor,
                hatch=hatch,
                linewidth=0.0,
                label=label,
            )
        return axis.bar(
            steps[: height.size],
            height,
            bottom=bottom,
            width=0.7,
            color=color,
            edgecolor=edgecolor,
            hatch=hatch,
            linewidth=linewidth,
            label=label,
        )

    def new_figure(
        rows: int = 1, heights: Sequence[float] | None = None, *, share_x: bool = True
    ) -> tuple[Figure, list[Axes]]:
        """Create one figure with ``rows`` stacked axes.

        Parameters
        ----------
        rows : int, default=1
            Number of stacked axes.
        heights : sequence of float or None, default=None
            Relative axes heights from top to bottom; ``None`` gives equal heights.
        share_x : bool, default=True
            Whether the axes share the horizontal coordinate (the iteration). False gives
            each axes its own horizontal scale.

        Returns
        -------
        tuple of (Figure, list of Axes)
            The new figure and its axes from top to bottom.
        """
        # At the full width, a golden landscape (designoptpy.core.plotting.style.figure_size):
        # the saved image keeps this shape, and the legend and the caption take their room
        # from the axes, down to the floor _PLOT_HEIGHT (see finish). At one column, that
        # frame is 2.1 inches high, and the legend and the caption, which take more lines
        # there, would leave the axes almost no height; the figure starts at 3.4 by 2.55
        # inches (two rows: 3.84) and grows with them instead.
        figure = plt.figure(
            figsize=figure_size("landscape")
            if column == "full"
            else (layout.width, 2.55 if rows == 1 else 4.8 * panel_scale)
        )
        owned.append(figure)
        grid = figure.subplots(
            rows,
            1,
            sharex=share_x,
            squeeze=False,
            gridspec_kw=None if heights is None else {"height_ratios": list(heights)},
        )
        axes = [cast(Axes, grid[row, 0]) for row in range(rows)]
        for axis in axes:
            # Tick labels made after this context ends copy these settings.
            axis.tick_params(labelfontfamily="cmr10", labelsize=12.0 * text_scale)
            axis.grid(visible=True, alpha=0.3, linewidth=0.6)
            axis.set_axisbelow(True)
        return figure, axes

    def shade_consolidation(axis: Axes, start: float, end: float) -> None:
        """Shade the consolidation phase of the run behind the data and mark its start.

        Parameters
        ----------
        axis : Axes
            Axes to shade.
        start, end : float
            Horizontal limits of the consolidation phase.

        Returns
        -------
        None
            No return value.
        """
        axis.axvspan(start, end, color=grey, alpha=_PHASE_ALPHA, linewidth=0.0, zorder=0)
        # A thin boundary keeps the phase change visible in grayscale print.
        axis.axvline(start, color=_PHASE_EDGE_COLOR, linewidth=0.8, zorder=0.5)

    def phase_key(label: str = "consolidation phase") -> Patch:
        """Return the legend entry of the consolidation shading.

        Parameters
        ----------
        label : str, default="consolidation phase"
            Legend text.

        Returns
        -------
        Patch
            Legend handle that matches the shading and its boundary.
        """
        return Patch(
            facecolor=to_rgba(grey, _PHASE_ALPHA),
            edgecolor=_PHASE_EDGE_COLOR,
            linewidth=0.8,
            label=label,
        )

    def cost_axis(axis: Axes, *, only_if_varying: bool = False) -> None:
        """Label the bottom iteration ticks on a top axis with the cumulative evaluations.

        Parameters
        ----------
        axis : Axes
            Axes whose horizontal coordinate is the iteration, with final ticks.
        only_if_varying : bool, default=False
            Draw the axis only when the evaluations per iteration vary; with a constant count
            the top axis only rescales the iterations.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Each top label gives the evaluations spent up to the end of the iteration below it,
        so both labels of a tick belong to the same point. The axis is drawn only when the
        cumulative evaluations are finite and increase strictly.
        """
        spent = np.asarray(metrics.cumulative_evaluations, dtype=float)
        if not (
            spent.size == count
            and count > 1
            and bool(np.all(np.isfinite(spent)))
            and bool(np.all(np.diff(spent) > 0.0))
        ):
            return
        if only_if_varying and np.ptp(np.diff(np.concatenate(([0.0], spent)))) == 0.0:
            return
        top = axis.secondary_xaxis("top", functions=(_identity, _identity))
        ticks = [
            float(tick)
            for tick in axis.get_xticks()
            if 1.0 <= tick <= count and float(tick).is_integer()
        ]
        labels = [f"{round(float(spent[int(tick) - 1])):,}" for tick in ticks]
        # About 6 points per digit: numbers that would fill more than half the axes width
        # crowd it, so only every other tick (ending at the last) is labeled.
        if 6.0 * text_scale * sum(len(label) for label in labels) > 0.5 * _axes_points(axis)[0]:
            labels = [
                label if (len(labels) - 1 - position) % 2 == 0 else ""
                for position, label in enumerate(labels)
            ]
        top.set_xticks(ticks, labels)
        top.set_xlabel("cumulative evaluations after iteration $k$")
        top.tick_params(labelfontfamily="cmr10", labelsize=12.0 * text_scale)

    def phase_strip(axis: Axes, tops: FloatArray) -> None:
        """Mark the consolidation phase with a strip along the top edge, if bars hide it.

        Parameters
        ----------
        axis : Axes
            Bar axes with final limits; the top 3.5 % of its height must be free of data.
        tops : FloatArray
            Top of the bar stack of each iteration, in data units.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The strip is drawn only when every consolidation bar reaches above half the axes
        height. Then the bars hide most of the shading. Lower bars leave the shading visible
        above them, and a strip would only mark the same phase a second time.
        """
        if consolidation_start is None:
            return
        # Opaque bars cover the boundary line drawn under the data, so it is drawn again on top.
        axis.axvline(consolidation_start, color=_PHASE_EDGE_COLOR, linewidth=0.8, zorder=3)
        values = np.asarray(tops, dtype=float)[:count]
        late = values[steps[: values.size] > consolidation_start]
        if (
            late.size
            and bool(np.all(np.isfinite(late)))
            and float(late.min()) >= 0.5 * axis.get_ylim()[1]
        ):
            # The strip looks like the legend key of the phase: shading fill with a grey edge.
            axis.axvspan(
                consolidation_start,
                x_high,
                ymin=0.965,
                ymax=1.0,
                facecolor=to_rgba(grey, _PHASE_ALPHA),
                edgecolor=_PHASE_EDGE_COLOR,
                linewidth=0.5,
                zorder=3,
            )

    def background(x: float) -> tuple[float, float, float]:
        """Return the background color at a horizontal iteration coordinate.

        Parameters
        ----------
        x : float
            Iteration coordinate.

        Returns
        -------
        tuple of float
            The shading color (grey blended over white) inside the consolidation phase,
            white elsewhere. Text halos use it, so a halo does not glow on the shading.
        """
        if consolidation_start is not None and x > consolidation_start:
            red, green, blue_channel = to_rgba(grey)[:3]
            return (
                1.0 - _PHASE_ALPHA * (1.0 - red),
                1.0 - _PHASE_ALPHA * (1.0 - green),
                1.0 - _PHASE_ALPHA * (1.0 - blue_channel),
            )
        return (1.0, 1.0, 1.0)

    def iteration_axis(axis: Axes, *, label: bool = True) -> None:
        """Set integer iteration ticks, the shared iteration range, and the phase shading.

        Parameters
        ----------
        axis : Axes
            Axes whose horizontal coordinate is the iteration.
        label : bool, default=True
            Whether to write the axis label (the bottom axes of a stacked figure only).

        Returns
        -------
        None
            No return value.
        """
        axis.set_xlim(x_low, x_high)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if label:
            axis.set_xlabel("iteration $k$")
        if consolidation_start is not None:
            shade_consolidation(axis, consolidation_start, x_high)

    def style_key() -> list[Artist]:
        """Return the legend entries that explain the line styles of the trimming states.

        No inputs.

        Returns
        -------
        list of Artist
            Neutral dashed and solid entries for "before trimming" and "after trimming". They
            have no marker, because marker shapes identify the series.
        """
        # Over many iterations the drawn lines are thinner and the before-trimming line is
        # faded; the keys copy that.
        before_width, after_width = (0.8, 1.0) if dense else (1.4, 1.8)
        return [
            Line2D(
                [],
                [],
                color=_NEUTRAL_COLOR,
                linestyle="--",
                linewidth=before_width,
                alpha=0.7 if dense else 1.0,
                label="before trimming",
            ),
            Line2D(
                [],
                [],
                color=_NEUTRAL_COLOR,
                linestyle="-",
                linewidth=after_width,
                label="after trimming",
            ),
        ]

    def finish(
        name: str,
        figure: Figure,
        groups: Sequence[Sequence[LegendHandle]],
        *,
        phase_label: str | None = "consolidation phase",
        phase_alone: bool = False,
        fixed_height: bool = True,
    ) -> None:
        """Add the figure legend above the axes, then retain the figure.

        Parameters
        ----------
        name : str
            View name, used as the file name when saved and as the window title.
        figure : Figure
            Figure holding the view.
        groups : sequence of sequence of LegendHandle
            Labeled legend handles, grouped by meaning; each group fills whole columns.
        phase_label : str or None, default="consolidation phase"
            Legend text of the phase shading, added to the last group; ``None`` when the view
            has no shading.
        phase_alone : bool, default=False
            Put the phase entry in its own legend column instead of the last group.
        fixed_height : bool, default=True
            At one column, set the figure height so that the first axes is ``_PLOT_HEIGHT``
            inches high, whatever the legend and caption need. At the full width, keep the
            figure size, unless the first axes would be lower than ``_PLOT_HEIGHT``: then the
            figure grows until the axes has that height. Views with several stacked axes or
            with rows of bars pass False and keep their own height.

        Returns
        -------
        None
            No return value.
        """

        # Notes (entries without a line or a marker) are definitions, not keys: they go to a
        # caption block below the axes, so the key above stays short.
        def is_note(handle: LegendHandle) -> bool:
            """Return whether a legend entry is a note: a line without a line or a marker.

            Parameters
            ----------
            handle : LegendHandle
                Legend entry.

            Returns
            -------
            bool
                True for an invisible line, whose label is a note.
            """
            return (
                isinstance(handle, Line2D)
                and str(handle.get_linestyle()).lower() in ("none", "")
                and str(handle.get_marker()).lower() in ("none", "")
            )

        notes = [handle for group in groups for handle in group if is_note(handle)]
        grouped: list[list[LegendHandle]] = [
            kept
            for group in groups
            if (kept := [handle for handle in group if not is_note(handle)])
        ]
        if notes:
            # A note longer than the figure width wraps onto further lines.
            note_width = int(72.0 * figure.get_figwidth() / (0.5 * 10.0 * text_scale))
            figure.legend(
                handles=notes,
                labels=[
                    _wrapped(str(cast(Artist, note).get_label()), note_width) for note in notes
                ],
                loc="outside lower left",
                ncols=1,
                frameon=False,
                borderpad=0.1,
                handlelength=0.0,
                handletextpad=0.0,
                labelspacing=0.25,
                fontsize=10.0 * text_scale,
                labelcolor=_NEUTRAL_COLOR,
            )
        if phase_label is not None and consolidation_start is not None:
            if grouped and not phase_alone:
                grouped[-1].append(phase_key(phase_label))
            else:
                grouped.append([phase_key(phase_label)])
        # The first layout whose drawn width fits the figure is kept: the legend is measured
        # with the canvas renderer, or estimated when the canvas cannot measure text. At the
        # full width, balanced columns may replace a taller grouped layout.
        layouts = _legend_layouts(
            grouped, balanced_columns=_BALANCED_LEGEND_COLUMNS if column == "full" else 0
        )
        get_renderer = getattr(figure.canvas, "get_renderer", None)
        for position, (handles, labels, columns) in enumerate(layouts):
            legend = figure.legend(
                handles=handles,
                labels=labels,
                loc="outside upper center",
                ncols=columns,
                frameon=False,
                # Without a frame, the frame padding is only empty space above the axes.
                borderpad=0.1,
                # A plain container of lines (the path key) draws its lines side by side.
                handler_map={
                    Container: HandlerTuple(ndivide=None, pad=0.0),
                    _OverlayKey: HandlerTuple(ndivide=1),
                },
            )
            if position == len(layouts) - 1:
                break
            if get_renderer is not None:
                fits = legend.get_window_extent(get_renderer()).width <= 0.94 * figure.bbox.width
            else:
                fits = _estimated_legend_width(labels, columns) <= _LEGEND_WIDTH * size_scale
            if fits:
                break
            legend.remove()
        # Stacked panels share one label column.
        figure.align_ylabels()
        # At one column, a view with one axes over the iterations keeps the same plot height in
        # every view: the figure grows or shrinks with its legend and caption rows instead of
        # the axes. At the full width, the figure keeps its size, so the saved image keeps its
        # golden shape: the legend and the caption rows take their room from the axes. Only
        # when the axes would be lower than _PLOT_HEIGHT, which a long legend can cause, does
        # the figure grow to keep that height, as at one column. It also grows when a vertical
        # axis label, centered on the axes and longer than it, reaches past the canvas: each
        # inch of growth moves both label ends half an inch away from the canvas edges. The
        # layout is computed, the axes measured, and the figure height corrected, twice,
        # because the layout depends a little on the figure height.
        engine = figure.get_layout_engine()
        if fixed_height and engine is not None and get_renderer is not None:
            main_axis = figure.axes[0]
            for _ in range(2):
                engine.execute(figure)
                drawn_height = main_axis.get_position().height * figure.get_figheight()
                if column == "single":
                    figure.set_figheight(figure.get_figheight() + _PLOT_HEIGHT - drawn_height)
                    continue
                boxes = [axis.yaxis.get_tightbbox(get_renderer()) for axis in figure.axes]
                label_overflow = max(
                    0.0,
                    *(
                        max(-box.y0, box.y1 - figure.bbox.height) / figure.dpi
                        for box in boxes
                        if box is not None
                    ),
                )
                growth = max(_PLOT_HEIGHT - drawn_height, 2.0 * label_overflow)
                if growth <= 0.0:
                    break
                figure.set_figheight(figure.get_figheight() + growth)
        manager = figure.canvas.manager
        if manager is not None:
            manager.set_window_title(name)
        views.append((name, figure))

    def item_view(
        name: str,
        before_values: FloatArray | None,
        after_values: FloatArray | None,
        ylabel: str,
        item_label: Callable[[int], str],
        normalized: bool,
    ) -> None:
        """Draw one line per design variable or component: dashed before, solid after trimming.

        Parameters
        ----------
        name : str
            View name.
        before_values, after_values : FloatArray or None
            Per-iteration values with one column per item.
        ylabel : str
            Vertical axis label.
        item_label : callable
            Function that returns the legend text of the item with a zero-based index.
        normalized : bool
            Whether the values are fractions of the design space, which fixes the axis at
            ``[0, 1.05]`` unless a value is larger.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Each item has its own color and marker shape, so items stay apart in grayscale.
        """
        before_columns = _per_item_columns(before_values, count)
        after_columns = _per_item_columns(after_values, count)
        present = [columns for columns in (before_columns, after_columns) if columns is not None]
        if not present:
            return
        figure, (axis,) = new_figure()
        items = max(columns.shape[1] for columns in present)
        entries: list[LegendHandle] = []
        for index in range(items):
            color = identity[index % len(identity)]
            marker = _ITEM_MARKERS[index % len(_ITEM_MARKERS)]
            # Markers of equal area, so no item looks heavier: a square, a diamond, or a
            # triangle of the same area as a 6-point circle is drawn at the size below.
            size = {"o": 6.0, "s": 5.3, "D": 5.0, "^": 6.6, "v": 6.6}.get(marker, 6.0)
            # Light colors (cyan, yellow) get heavier lines and darker marker edges, so they
            # keep their contrast on white and on the phase shading.
            light = _is_light(color)
            edge = _darker(color) if light else color
            # Small light markers need a still darker outline to keep their shape in print.
            marker_edge = _darker(color, 0.55) if light else color
            # Line widths: a light line is thinner, on top of a darker underlay 0.9 points
            # wider, so a dark edge outlines it on white and on the shading.
            before_width, after_width = (1.3, 1.5) if light else (1.4, 1.8)
            outline = 0.5
            if dense:
                # Thin lines of many iterations keep the same encoding at a smaller weight.
                before_width, after_width, outline = 0.8, 1.0, 0.4
            if light:
                # A wider, darker line without markers underlies each light line, so its
                # dashes keep an outline on white and on the shading. Dash lengths scale with
                # the line width, so the underlay dashes are shortened to stay in phase.
                for columns, width, dashes in (
                    (before_columns, before_width, (3.7, 1.6)),
                    (after_columns, after_width, None),
                ):
                    # Long runs outline only the after-trimming line; the faint before line
                    # needs none.
                    if dense and dashes is not None:
                        continue
                    if columns is not None and index < columns.shape[1]:
                        under = width + outline
                        axis.plot(
                            steps,
                            columns[:, index],
                            color=edge,
                            linestyle="-"
                            if dashes is None
                            else (0, tuple(length * width / under for length in dashes)),
                            linewidth=under,
                            zorder=1.9,
                            label="_nolegend_",
                        )
            if before_columns is not None and index < before_columns.shape[1]:
                (line,) = axis.plot(
                    steps,
                    before_columns[:, index],
                    **styled(
                        # A light item draws its dashed line in its darker shade, which keeps
                        # contrast on white and in print; the solid line keeps the light hue.
                        color=edge if light else color,
                        linestyle="--",
                        linewidth=before_width,
                        alpha=0.7 if dense else 1.0,
                        marker=marker,
                        markersize=size - 0.4,
                        markerfacecolor="white",
                        markeredgecolor=marker_edge,
                        markeredgewidth=1.2,
                        label=item_label(index),
                    ),
                )
                if after_columns is None:
                    entries.append(line)
            if after_columns is not None and index < after_columns.shape[1]:
                (line,) = axis.plot(
                    steps,
                    after_columns[:, index],
                    **styled(
                        color=color,
                        linestyle="-",
                        linewidth=after_width,
                        marker=marker,
                        markersize=size,
                        markeredgecolor=marker_edge,
                        markeredgewidth=1.0,
                        label=item_label(index),
                        # Later items lie on top of the larger markers of earlier ones.
                        zorder=2.5 + 0.01 * index,
                    ),
                )
                if dense and not any(key.startswith("marker") for key in options):
                    # Over many iterations a marker on every point hides the line, but lines
                    # told apart by color alone fail in grayscale. A few markers, about ten per
                    # line and staggered between items, keep the shape of each item.
                    spacing = max(1, count // 10)
                    line.set_marker(marker)
                    # A caller "markevery" (not a "marker..." option) keeps its spacing.
                    if "markevery" not in options:
                        line.set_markevery((index * spacing // max(items, 1), spacing))
                    line.set_markersize(0.8 * size)
                    line.set_markeredgecolor(marker_edge)
                    line.set_markeredgewidth(0.8)
                # The legend key of a light item shows its outline under the line.
                entries.append(
                    _OverlayKey(
                        (Line2D([], [], color=edge, linewidth=after_width + outline), line),
                        label=item_label(index),
                    )
                    if light
                    else line
                )
        finite = np.concatenate([columns[np.isfinite(columns)] for columns in present])
        largest = float(finite.max()) if finite.size else 0.0
        top = max(1.0, largest) if normalized else largest
        if top > 0.0:
            axis.set_ylim(0.0, 1.05 * top)
        else:
            axis.set_ylim(bottom=0.0)
        axis.set_ylabel(ylabel)
        iteration_axis(axis)
        # Direct labels where the lines end name the items there, also where lines cross, so
        # a reader need not match colors with the legend. Close labels are spread apart.
        # Each entry: last recorded value, item, and the iteration of that value.
        ends: list[list[float]] = []
        for index in range(items):
            for columns in (after_columns, before_columns):
                if columns is not None and index < columns.shape[1]:
                    rows = np.flatnonzero(np.isfinite(columns[:, index]))
                    if rows.size:
                        ends.append(
                            [float(columns[rows[-1], index]), float(index), float(steps[rows[-1]])]
                        )
                        break
        if ends:
            bottom, top_value = axis.get_ylim()
            # The legend and the caption, added later, take height from the axes down to
            # _PLOT_HEIGHT (see finish). Spacing the labels for that height keeps them apart
            # in the finished figure.
            points_per_unit = 72.0 * _PLOT_HEIGHT / (top_value - bottom)
            gap = 12.0 * text_scale / points_per_unit
            # Each entry: line-end value, label position, item, iteration of the end.
            placed_ends = sorted([value, value, item, end] for value, item, end in ends)
            # Labels move up until each lies one gap above the label below it, then down until
            # the top label lies at most at the top of the axes and each lies one gap below the
            # label above it.
            for position in range(1, len(placed_ends)):
                placed_ends[position][1] = max(
                    placed_ends[position][1], placed_ends[position - 1][1] + gap
                )
            placed_ends[-1][1] = min(placed_ends[-1][1], top_value)
            for position in range(len(placed_ends) - 2, -1, -1):
                placed_ends[position][1] = min(
                    placed_ends[position][1], placed_ends[position + 1][1] - gap
                )
            # Labels that do not fit beside the axes are left out: the legend names every item.
            if placed_ends[0][1] < bottom:
                placed_ends = []
            for value, label_value, item, end in placed_ends:
                item_color = identity[int(item) % len(identity)]
                text_color = to_hex(_darker(item_color)) if _is_light(item_color) else item_color
                shift = (label_value - value) * points_per_unit
                # The label sits right of the axes; a leader joins it to the last recorded
                # value when it moved up or down or when that value lies before the last iteration.
                leader = abs(shift) > 2.0 or end < float(count)
                axis.annotate(
                    item_label(int(item)),
                    xy=(end, value),
                    xytext=(1.012, label_value),
                    textcoords=("axes fraction", "data"),
                    ha="left",
                    va="center",
                    fontsize=11.0 * text_scale,
                    color=text_color,
                    annotation_clip=False,
                    # A moved label keeps a short leader to the end of its line, so its height
                    # does not suggest another value.
                    arrowprops=(
                        {
                            "arrowstyle": "-",
                            "color": text_color,
                            "linewidth": 0.6,
                            "shrinkA": 1.0,
                            "shrinkB": 0.0,
                        }
                        if leader
                        else None
                    ),
                )
        key = style_key()
        if before_columns is None:
            key = key[1:]
        if after_columns is None:
            key = key[:1]
        finish(name, figure, [entries, key])

    # Each figure and axes takes its font, sizes, layout, and color cycle from the settings
    # active when it is created, so the settings stay with the figure after this context.
    with plt.rc_context(cast(Any, figure_style(column=column))):
        try:
            # Measure: the band between the dashed and the solid line is the part of each
            # grown box that trimming removed.
            figure, (axis,) = new_figure()
            # An early grown measure far above every later one (a growth step that trimming
            # then undoes) would squeeze the rest of the run to the floor of the axes. Above
            # five times the largest measure after trimming, the axis stops at 2.5 times that
            # measure, and the values above it are marked on the top edge with their value. The
            # line and the band keep their geometry, clipped
            # at the top edge, so the values next to it are drawn as they are.
            finite_after = after[np.isfinite(after)]
            finite_before = before[np.isfinite(before)]
            measure_cap: float | None = None
            if (
                finite_after.size
                and finite_before.size
                and float(finite_after.max()) > 0.0
                and float(finite_before.max()) > 5.0 * float(finite_after.max())
            ):
                measure_cap = 2.5 * float(finite_after.max())
                if reference_measure is not None:
                    measure_cap = max(measure_cap, 1.08 * reference_measure)
            off_scale = (
                np.isfinite(before) & (before > measure_cap)
                if measure_cap is not None
                else np.zeros(count, dtype=bool)
            )
            # Over many iterations, a dashed jagged line is noise; the band already shows the
            # grown box, so its edge becomes a thin, light solid line.
            (before_line,) = axis.plot(
                steps,
                before,
                **(
                    # Long dashes keep the line style of the short runs on a jagged line.
                    styled(
                        color=blue,
                        linestyle=(0, (6.0, 2.0)),
                        linewidth=0.8,
                        alpha=0.7,
                        label="before trimming",
                    )
                    if dense
                    else styled(
                        color=blue,
                        linestyle="--",
                        marker="o",
                        markerfacecolor="white",
                        label="before trimming",
                    )
                ),
            )
            (after_line,) = axis.plot(
                steps,
                after,
                **styled(color=blue, linestyle="-", marker="o", label="after trimming"),
            )
            band: list[LegendHandle] = []
            if count:
                band.append(
                    axis.fill_between(
                        steps,
                        after,
                        before,
                        where=before >= after,
                        interpolate=True,
                        color=blue,
                        alpha=0.22,
                        linewidth=0.0,
                        label="trimmed away",
                        zorder=1,
                    )
                )
            axis.set_ylim(bottom=0.0)
            axis.set_ylabel(f"{region} measure $V$")
            iteration_axis(axis)
            if scale is not None:
                secondary = axis.secondary_yaxis(
                    "right",
                    functions=(partial(_times, factor=scale), partial(_divided_by, divisor=scale)),
                )
                secondary.set_ylabel("normalized measure $V/V_{\\mathrm{ds}}$")
                secondary.tick_params(labelfontfamily="cmr10", labelsize=12.0 * text_scale)
                # The symbol is defined in the caption block below the axes.
                band.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label="$V_{\\mathrm{ds}}$: measure of the design space",
                    )
                )
            if reference_measure is not None:
                band.append(
                    # Behind the data, so a curve that settles on it stays visible.
                    axis.axhline(
                        reference_measure,
                        color=_NEUTRAL_COLOR,
                        linestyle=":",
                        linewidth=1.3,
                        zorder=1.5,
                        label=f"{reference_label}, $V = {_math_number(reference_measure)}$",
                    )
                )
                # The fixed lower limit stops autoscaling, so the range must include the line.
                axis.set_ylim(0.0, max(axis.get_ylim()[1], 1.08 * reference_measure))
            if measure_cap is not None:
                axis.set_ylim(0.0, measure_cap)
                for step, value in zip(steps[off_scale], before[off_scale], strict=True):
                    axis.plot(
                        [step],
                        [measure_cap],
                        # An upward arrow, a glyph no series uses, marks a value above the
                        # axis range in every view.
                        marker=r"$\uparrow$",
                        color=blue,
                        markersize=9.0,
                        clip_on=False,
                        zorder=4,
                        # Half the arrow height lower, so its head ends at the top edge.
                        transform=offset_copy(axis.transData, fig=figure, y=-4.5, units="points"),
                    )
                    axis.annotate(
                        f"$k = {int(step)}$: ${_math_number(float(value))}$ (off scale)",
                        xy=(_edge_exit(before, int(step) - 1, measure_cap), measure_cap),
                        xytext=(7.0, -2.0),
                        textcoords="offset points",
                        ha="left",
                        va="top",
                        fontsize=10.5 * text_scale,
                        color=to_hex(_darker(blue)),
                        annotation_clip=False,
                        path_effects=[
                            patheffects.withStroke(
                                linewidth=3.0, foreground=background(float(step))
                            )
                        ],
                    )
            if count and np.isfinite(after[-1]):
                last = float(after[-1])
                returned = metrics.final_measure
                # The returned measure can differ from the last iteration, for example after a
                # final leanness step; then the label gives both values. Values that read the
                # same at the written precision (three significant digits) are written once.
                differs = (
                    returned is not None
                    and bool(np.isfinite(returned))
                    and _math_number(float(returned)) != _math_number(last)
                )
                final = float(returned) if differs and returned is not None else last
                lines = (
                    [
                        f"last iteration $V = {_math_number(last)}$",
                        f"returned $V = {_math_number(final)}$",
                    ]
                    if differs
                    else [f"final $V = {_math_number(last)}$"]
                )
                if scale is not None:
                    lines[-1] += rf" ($V/V_{{\mathrm{{ds}}}} = {_math_number(final * scale)}$)"
                # The final values sit in the title row above the right end of the axes, as in
                # IntervalBounds. There they never cover the curves, which in long runs end at
                # the same height as any label beside them. A ring marks the point they name.
                # A darker shade of the series color keeps the text contrast high.
                final_color = to_hex(_darker(blue))
                axis.plot(
                    [float(count)],
                    [last],
                    linestyle="none",
                    marker="o",
                    markersize=8.0,
                    markerfacecolor="none",
                    markeredgecolor=final_color,
                    markeredgewidth=1.2,
                    zorder=4,
                    # The last iteration sits near the right spine; the ring may cross it.
                    clip_on=False,
                )
                axis.set_title(
                    "\n".join(lines), loc="right", fontsize=11.0 * text_scale, color=final_color
                )
            # The top axis relates the measure to the evaluations spent on it, when the
            # evaluations per iteration vary (a constant count only rescales the iterations).
            cost_axis(axis, only_if_varying=True)
            finish("TotalMeasure", figure, [[before_line, after_line], band], phase_alone=True)

            if component:
                # Both lines of a component use the same scale: normalized when recorded, else
                # raw.
                before_values = _metric_series(metrics, "normalized_component_measure_before_trim")
                after_values = _metric_series(metrics, "normalized_component_measure_after_trim")
                normalized_components = before_values is not None or after_values is not None
                if not normalized_components:
                    before_values = _metric_series(metrics, "component_measure_before_trim")
                    after_values = _metric_series(metrics, "component_measure_after_trim")
                item_view(
                    "ComponentMeasures",
                    before_values,
                    after_values,
                    r"normalized component measure $V_j/V_{j,\mathrm{ds}}$"
                    if normalized_components
                    else "component measure $V_j$",
                    lambda index: f"component {index + 1}",
                    normalized_components,
                )
            else:
                item_view(
                    "IntervalSizeNormalized",
                    _metric_series(metrics, "normalized_interval_size_before_trim"),
                    _metric_series(metrics, "normalized_interval_size_after_trim"),
                    r"normalized interval width $w_j/w_{j,\mathrm{ds}}$",
                    lambda index: f"$x_{{{index + 1}}}$",
                    True,
                )

            if bounds is not None and not component:
                # Bounds: where the box sits in the design space, per variable. The band is the
                # interval after trimming; the dashed lines are the grown bounds before
                # trimming. Unlike the widths, this shows a box that moves sideways.
                lower_before, upper_before, lower_after, upper_after = bounds
                variables = lower_after.shape[1] if lower_after.ndim == 2 else 0
                shown = min(variables, _MAX_BOUND_PANELS)
                if shown and lower_after.shape[0] == count:
                    figure, panels = new_figure(shown)
                    if shown > 2:
                        # Each panel beyond two adds 1.1 inch, so every panel keeps its height.
                        figure.set_size_inches(
                            6.4 * size_scale, (4.8 + 1.1 * (shown - 2)) * panel_scale
                        )
                    band_keys: list[Artist] = []
                    for index, panel in enumerate(panels):
                        color = identity[index % len(identity)]
                        edge = _darker(color) if _is_light(color) else color
                        panel.fill_between(
                            steps,
                            lower_after[:, index],
                            upper_after[:, index],
                            color=color,
                            alpha=0.3,
                            linewidth=0.0,
                        )
                        bound_width = 0.9 if dense else 1.2
                        for values in (lower_after[:, index], upper_after[:, index]):
                            panel.plot(
                                steps,
                                values,
                                color=edge,
                                linewidth=bound_width,
                                marker="none" if dense else "o",
                                markersize=3.0,
                            )
                        for values in (lower_before[:, index], upper_before[:, index]):
                            panel.plot(
                                steps, values, color=edge, linestyle="--", linewidth=bound_width
                            )
                        panel.set_ylim(-0.04, 1.04)
                        panel.set_yticks((0.0, 0.5, 1.0))
                        panel.set_title(
                            f"$x_{{{index + 1}}}$", loc="left", fontsize=12.0 * text_scale, pad=5.5
                        )
                        iteration_axis(panel, label=index == shown - 1)
                        # The final interval as numbers, in the title row above its right end.
                        last_lower, last_upper = lower_after[-1, index], upper_after[-1, index]
                        if np.isfinite(last_lower) and np.isfinite(last_upper):
                            panel.set_title(
                                f"final [{last_lower:.2f}, {last_upper:.2f}]",
                                loc="right",
                                fontsize=10.5 * text_scale,
                                pad=5.5,
                                color="#333333",
                            )
                        if index < len(identity):
                            band_keys.append(
                                Patch(facecolor=to_rgba(color, 0.3), edgecolor=edge, linewidth=1.2)
                            )
                    figure.supylabel("normalized position", fontsize=13.5 * text_scale)
                    bound_keys: list[LegendHandle] = [
                        # One swatch per variable color, side by side in one key.
                        Container(tuple(band_keys), label="interval after trimming"),
                        Line2D(
                            [],
                            [],
                            color=_NEUTRAL_COLOR,
                            linestyle="--",
                            linewidth=1.2,
                            label="bounds before trimming",
                        ),
                        Line2D(
                            [],
                            [],
                            linestyle="none",
                            label="0 = lower, 1 = upper design-space bound",
                        ),
                    ]
                    if variables > shown:
                        bound_keys.append(
                            Line2D(
                                [],
                                [],
                                linestyle="none",
                                label=f"first {shown} of {variables} variables",
                            )
                        )
                    finish("IntervalBounds", figure, [bound_keys], fixed_height=False)

            # Growth: the rate adapts to the sample purity, so the purity is drawn below it.
            figure, (axis, purity_axis) = new_figure(2, heights=(3.0, 2.0))
            rate = np.asarray(metrics.growth_rate, dtype=float)
            axis.plot(steps[: rate.size], rate, **styled(color=blue, marker="o"))
            # The last labeled tick is the round value at or above the largest rate. The axis
            # ends 6 % above that tick, so a peak on the tick keeps its whole marker.
            finite_rate = rate[np.isfinite(rate)]
            if finite_rate.size and float(finite_rate.max()) > 0.0:
                rate_ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(
                    0.0, float(finite_rate.max())
                )
                top_tick = float(rate_ticks[rate_ticks >= finite_rate.max()][0])
                axis.set_ylim(0.0, 1.06 * top_tick)
            else:
                axis.set_ylim(bottom=0.0)
            # A box face moves outward by the growth rate times the design-space side length
            # (designoptpy.core.geometry.grow_box); component growth has its own rule.
            axis.set_ylabel("growth rate $g$")
            iteration_axis(axis, label=False)
            purity_axis.plot(steps, purity, **styled(color=purple, marker="D", markersize=4.0))
            purity_axis.set_ylim(0.0, 1.05)
            purity_axis.set_yticks(_FRACTION_TICKS)
            purity_axis.set_ylabel("sample purity")
            iteration_axis(purity_axis)
            # Handle-free legend entries hold the notes. The growth update after iteration k
            # uses the purity of iteration k, and the next exploration iteration grows with it.
            # Box faces and component region boundaries (envelope faces and cut planes)
            # move outward by g times the design-space width (designoptpy.core.geometry.grow_box
            # and the region growth rules).
            notes: list[LegendHandle] = [
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    label=(
                        "$g$: outward boundary move / design-space width"
                        if component
                        else "$g$: outward face move / design-space width"
                    ),
                )
            ]
            # The run itself shows whether g stayed unchanged after a purity of 1 (some update
            # rules skip adaptation at full purity); the notes then explain the flat start. They
            # state facts of this run, not a rule.
            adaptation = "purity at $k$ sets $g_{k+1}$"
            kept_note: str | None = None
            if rate.size > 1 and purity.size >= rate.size:
                full = (
                    np.isfinite(rate[1:])
                    & np.isfinite(rate[:-1])
                    & (purity[: rate.size - 1] >= 1.0)
                )
                kept_after_full = full & np.isclose(rate[1:], rate[:-1], rtol=1e-9, atol=0.0)
                if np.any(full) and np.array_equal(kept_after_full, full):
                    # Every purity of 1 left g unchanged: a short clause says so.
                    adaptation += "; purity 1 at $k$: $g_{k+1} = g_k$"
                elif np.any(kept_after_full):
                    # Only some did: a separate note names them.
                    iterations = ", ".join(
                        str(index + 1) for index in np.flatnonzero(kept_after_full)
                    )
                    kept_note = f"purity 1 at $k = {iterations}$: $g_{{k+1}} = g_k$"
            notes.append(Line2D([], [], linestyle="none", label=adaptation))
            if kept_note is not None:
                notes.append(Line2D([], [], linestyle="none", label=kept_note))
            reference: list[LegendHandle] = []
            if target_purity is not None and exploration_end is not None:
                reference.append(
                    # The target drives growth, so it spans the exploration iterations only.
                    purity_axis.hlines(
                        target_purity,
                        0.5,
                        x_high if consolidation_start is None else consolidation_start,
                        color=_NEUTRAL_COLOR,
                        linestyle=":",
                        linewidth=1.3,
                        label=f"target purity {target_purity:g}",
                    )
                )
                # A purity measured on n samples scatters around its expected value by about
                # sqrt(p (1 - p) / n) (binomial sampling). The band of two such deviations
                # around the target shows which dips are noise rather than a change.
                samples = np.asarray(metrics.evaluations, dtype=float)
                exploring_steps = steps <= exploration_end
                if samples.size == count and bool(np.all(samples[exploring_steps] > 0.0)):
                    spread = 2.0 * np.sqrt(
                        target_purity * (1.0 - target_purity) / samples[exploring_steps]
                    )
                    sizes = np.unique(samples[exploring_steps])
                    size_text = f"$n = {int(sizes[0])}$" if sizes.size == 1 else "$n$ per iteration"
                    reference.append(
                        purity_axis.fill_between(
                            steps[exploring_steps],
                            target_purity - spread,
                            target_purity + spread,
                            step="mid",
                            # The purity color, so the band does not read as the phase shading.
                            color=purple,
                            alpha=0.15,
                            linewidth=0.0,
                            zorder=1,
                            label=rf"binomial $\pm 2\sigma$ around the target, {size_text}",
                        )
                    )
            finish(
                "GrowthRate",
                figure,
                [notes, reference],
                phase_label="consolidation (no growth)",
                fixed_height=False,
            )

            # Samples: without requirement spaces the good and bad samples of each iteration
            # stack to the evaluated samples, so the green share of a bar is its purity.
            figure, (axis,) = new_figure()
            evaluated = np.asarray(metrics.evaluations, dtype=float)
            counted = _labeled_sample_counts(metrics)
            requirement_spaces = bool(getattr(metrics, "is_using_requirement_spaces", False))
            entries: list[LegendHandle] = []
            # "Good" means good performance only (also when a design is physically
            # infeasible), so the stack uses the recorded good counts; without them the
            # recorded counts are drawn as lines with their own names.
            good_counts = _metric_series(metrics, "number_good_designs")
            if (
                not requirement_spaces
                and good_counts is not None
                and good_counts.size == evaluated.size
            ):
                good = good_counts
                entries.append(
                    columns(
                        axis,
                        np.zeros(good.size),
                        good,
                        color=green,
                        linewidth=0.0,
                        label="good samples",
                    )
                )
                entries.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label="good sample: meets every performance requirement",
                    )
                )
                entries.append(
                    columns(
                        axis,
                        good,
                        evaluated - good,
                        color=red,
                        # The white hatch keeps the bad share apart in grayscale print; a
                        # sparser one keeps thin slivers of long runs from speckling.
                        hatch="//",
                        edgecolor="white",
                        linewidth=0.0,
                        label="bad samples",
                    )
                )
            else:
                if dense:
                    entries.append(
                        axis.stairs(
                            evaluated,
                            edges,
                            color=_NEUTRAL_COLOR,
                            linewidth=1.0,
                            label="samples evaluated",
                        )
                    )
                else:
                    entries.append(
                        columns(
                            axis,
                            np.zeros(evaluated.size),
                            evaluated,
                            color="white",
                            edgecolor=_NEUTRAL_COLOR,
                            linewidth=1.0,
                            label="samples evaluated",
                        )
                    )
                # Green stays the color of good (acceptable and useful) samples.
                for (label, values), color, marker in zip(
                    counted, (green, blue, purple), ("o", "s", "^"), strict=False
                ):
                    (line,) = axis.plot(
                        steps[: values.size],
                        values,
                        **styled(color=color, marker=marker, label=label),
                    )
                    entries.append(line)
            finite_evaluated = evaluated[np.isfinite(evaluated)]
            if finite_evaluated.size and float(finite_evaluated.max()) > 0.0:
                axis.set_ylim(0.0, 1.04 * float(finite_evaluated.max()))
            else:
                axis.set_ylim(bottom=0.0)
            axis.set_ylabel("samples per iteration")
            iteration_axis(axis)
            # Opaque bars can hide most of the shading; then a strip marks the phase as well.
            phase_strip(axis, evaluated)
            cost_axis(axis)
            finish("NumberLabelSamplePoints", figure, [entries])

            # Change and trimming on one axis: the signed relative change of the box after
            # trimming (0 means no change; negative means the box shrank), the fraction of the
            # grown box that trimming kept, and the sample purity that drives both (1 means
            # nothing removed, or every sampled design good). Kept fraction and purity move
            # together, and the change follows them.
            figure, (axis,) = new_figure()
            kept = np.divide(after, before, out=np.full(count, np.nan), where=before > 0.0)
            change = np.full(count, np.nan)
            if count > 1:
                previous = after[:-1]
                change[1:] = np.divide(
                    after[1:] - previous,
                    previous,
                    out=np.full(count - 1, np.nan),
                    where=previous > 0.0,
                )
            # A dark olive keeps the kept fraction apart from blue and purple, also in print.
            kept_color = to_hex(_darker(yellow, 0.75))
            (change_line,) = axis.plot(
                steps,
                change,
                **styled(
                    color=blue,
                    marker="o",
                    label=r"$(V_k-V_{k-1})/V_{k-1}$, after trimming",
                ),
            )
            # Kept fraction on top of purity: the two often overlap, and the thinner line
            # stays visible on the other.
            (kept_line,) = axis.plot(
                steps,
                kept,
                **styled(
                    color=kept_color,
                    marker="^",
                    # Short dash patterns break up on a jagged line of many iterations; long
                    # dashes stay a second cue there.
                    linestyle=(0, (6.0, 2.0)) if dense else "-.",
                    zorder=2.2,
                    label=r"kept by trimming, $V_{\mathrm{after}}/V_{\mathrm{before}}$",
                ),
            )
            (purity_change_line,) = axis.plot(
                steps,
                purity,
                **styled(
                    color=purple,
                    marker="D",
                    markersize=4.0,
                    zorder=1.9,
                    label="sample purity",
                ),
            )
            for level in (0.0, 1.0):
                axis.axhline(level, color=_NEUTRAL_COLOR, linestyle=":", linewidth=1.2, zorder=1)
            level_key = Line2D(
                [],
                [],
                color=_NEUTRAL_COLOR,
                linestyle=":",
                linewidth=1.2,
                label="references: change 0; kept fraction and purity 1",
            )
            shown_values = np.concatenate((change, kept, purity))
            shown_values = shown_values[np.isfinite(shown_values)]
            lowest = min(0.0, float(shown_values.min())) if shown_values.size else 0.0
            highest = max(1.0, float(shown_values.max())) if shown_values.size else 1.0
            # Early growth can change the box by several hundred percent; a cap keeps the
            # range near [0, 1], where the other values lie. A value above the cap is marked
            # on the top edge with its value in the unit of the axis.
            top = min(highest, 1.6) + 0.05
            # The ticks keep one step of 0.25. A negative change sets the lower limit 0.05 below
            # its lowest value, and at least down to -0.28, so the -0.25 tick is always shown
            # and a negative change has a labeled tick to be read against.
            lower_limit = min(lowest - 0.05, -0.28) if lowest < 0.0 else -0.05
            axis.set_ylim(lower_limit, top)
            axis.yaxis.set_major_locator(MultipleLocator(0.25))
            above = np.isfinite(change) & (change > top)
            # An off-scale value is a triangle on the top edge at its own iteration, joined to
            # its in-range neighbors by short-dashed lines (the dotted lines are references):
            # the line visibly breaks there. A clipped
            # solid segment would leave the edge near the next iteration (a steep line), so it
            # read as a spike of that iteration. The label at the triangle names the value.
            change_line.set_ydata(np.where(above, np.nan, change))
            # Over many iterations a connector spans a few points and runs along the vertical
            # axis line, so only the arrow and its label mark the value.
            for edge_index in np.flatnonzero(above).tolist() if not dense else []:
                for neighbor in (edge_index - 1, edge_index + 1):
                    if (
                        0 <= neighbor < count
                        and np.isfinite(change[neighbor])
                        and not above[neighbor]
                    ):
                        axis.plot(
                            [steps[neighbor], steps[edge_index]],
                            [change[neighbor], top],
                            color=blue,
                            linestyle=(0, (2.5, 2.0)),
                            linewidth=1.2 * line_scale,
                            clip_on=False,
                            zorder=2,
                        )
            for step, value in zip(steps[above], change[above], strict=True):
                axis.plot(
                    [step],
                    [top],
                    # The upward arrow of every off-scale value (the triangle is a series mark).
                    marker=r"$\uparrow$",
                    color=blue,
                    markersize=9.0,
                    clip_on=False,
                    zorder=4,
                    # Half the arrow height lower, so its head ends at the top edge.
                    transform=offset_copy(axis.transData, fig=figure, y=-4.5, units="points"),
                )
                axis.annotate(
                    f"$k = {int(step)}$: $+{_math_number(float(value))}$ (off scale)",
                    xy=(float(step), top),
                    xytext=(7.0, -2.0),
                    textcoords="offset points",
                    ha="left",
                    va="top",
                    fontsize=10.5 * text_scale,
                    color=to_hex(_darker(blue)),
                    annotation_clip=False,
                    # The steep line from the off-scale point passes under the text.
                    path_effects=[
                        patheffects.withStroke(linewidth=2.5, foreground=background(float(step)))
                    ],
                )
            axis.set_ylabel("relative value")
            iteration_axis(axis)
            finish(
                "TotalMeasureRelativeChange",
                figure,
                [[change_line, kept_line, purity_change_line], [level_key]],
            )

            # Size-purity path: one point per iteration, in order, numbered, shaped by phase.
            if normalized_before is not None:
                path = normalized_before
                path_label = r"$V/V_{\mathrm{ds}}$ before trimming"
            else:
                path = before
                path_label = "$V$ before trimming"
            figure, (axis,) = new_figure()
            # The path segments darken from the first to the last iteration, and a few
            # arrowheads (see _add_direction_arrows) give the direction. Over many iterations
            # the path is a web: it fades, and each point takes its iteration as a color.
            if count > 1:
                segments = np.stack(
                    (
                        np.column_stack((purity[:-1], path[:-1])),
                        np.column_stack((purity[1:], path[1:])),
                    ),
                    axis=1,
                )
                shades = np.linspace(_PATH_LIGHTEST, _PATH_DARKEST, count - 1)
                axis.add_collection(
                    LineCollection(
                        list(segments),
                        colors=[(shade, shade, shade, 0.18 if dense else 1.0) for shade in shades],
                        # Thinner than the other views' lines, so crossings stay readable.
                        linewidths=0.6 if dense else 1.4,
                        zorder=1,
                    )
                )
            # A container of a light and a dark line draws as one two-tone legend key.
            path_key = Container(
                (
                    Line2D([], [], color=(_PATH_LIGHTEST,) * 3, linewidth=1.4),
                    Line2D([], [], color=(_PATH_DARKEST,) * 3, linewidth=1.4),
                ),
                label=r"path, early $\rightarrow$ late",
            )
            order_keys: list[LegendHandle] = [
                path_key,
            ]
            # Many iterations get smaller points (at least about 3.5 points wide), so the cloud
            # does not merge into one blot.
            point_area = (1.0 if not dense else max(0.35, _DENSE_ITERATIONS / count)) * (
                mark_scale**2
            )
            if dense:
                # Light (early) to dark (late), as the path; one hue stays ordered in grayscale.
                order_map = LinearSegmentedColormap.from_list(
                    # One hue, the blue of exploration, from a light tint (early) to a dark
                    # shade (late): no green or red, which mean good and bad samples.
                    "iteration",
                    [
                        tuple(0.35 * channel + 0.65 for channel in to_rgba(blue)[:3]),
                        to_rgba(blue)[:3],
                        _darker(blue, 0.4),
                    ],
                )
                colored = [
                    axis.scatter(
                        purity[chosen],
                        path[chosen],
                        c=steps[chosen],
                        cmap=order_map,
                        vmin=1.0,
                        vmax=float(count),
                        s=size * point_area,
                        marker=marker,
                        edgecolors=_NEUTRAL_COLOR,
                        linewidths=0.3,
                        zorder=3,
                    )
                    for chosen, size, marker in ((exploring, 34, "o"), (~exploring, 52, "s"))
                ]
                colorbar = figure.colorbar(colored[0], ax=axis, pad=0.02, fraction=0.05)
                colorbar.set_label("iteration $k$")
                colorbar.ax.tick_params(labelfontfamily="cmr10", labelsize=11.0 * text_scale)
                # Legend keys at full size, in a neutral color: the shape gives the phase.
                entries = [
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        marker=marker,
                        markersize=size,
                        color=_NEUTRAL_COLOR,
                        label=name,
                    )
                    for marker, size, name in (
                        ("o", 6.0, "exploration"),
                        ("s", 6.0, "consolidation"),
                    )
                ]
                order_keys = [
                    Line2D([], [], color=(0.6, 0.6, 0.6), linewidth=0.8, label="path (faded)"),
                ]
            else:
                entries = [
                    axis.scatter(
                        purity[exploring],
                        path[exploring],
                        s=34 * point_area,
                        color=blue,
                        zorder=3,
                        label="exploration",
                    ),
                    axis.scatter(
                        purity[~exploring],
                        path[~exploring],
                        # The white edge separates the squares from the dark path; a larger
                        # size keeps their visible fill equal to the exploration points.
                        s=52 * point_area,
                        marker="s",
                        color=_CONSOLIDATION_POINT_COLOR,
                        edgecolors="white",
                        linewidths=0.7,
                        zorder=3,
                        label="consolidation",
                    ),
                ]
            axis.set_xlabel("sample purity")
            axis.set_ylabel(path_label)
            # Room beside the extreme points, so their numbers fit inside the axes.
            # With many design variables, the measure can fall by orders of magnitude; on a
            # linear scale the late iterations would then lie on the axis. A positive measure
            # that spans more than a factor of 100 is drawn on a log scale.
            finite_path = path[np.isfinite(path)]
            log_scale = (
                finite_path.size > 1
                and bool(np.all(finite_path > 0.0))
                and float(finite_path.max()) > 100.0 * float(finite_path.min())
            )
            if log_scale:
                axis.set_yscale("log")
            axis.set_xmargin(0.08)
            axis.autoscale_view()
            if not log_scale:
                axis.set_ylim(bottom=0.0)
            # Purity lies in [0, 1], so the axis line ends there; the margin only holds labels.
            low, high = axis.get_xlim()
            axis.spines["bottom"].set_bounds(max(low, 0.0), min(high, 1.0))
            if count > 1 and not dense:
                # The arrowheads need the final limits to keep clear of crossing segments.
                _add_direction_arrows(
                    axis,
                    purity,
                    path,
                    exploration_end,
                    list(np.linspace(_PATH_LIGHTEST, _PATH_DARKEST, count - 1)),
                    # Arrowheads shrink with the one-column marks.
                    head_scale=mark_scale,
                )
            if count:
                # Milestones only: the largest measure, the last exploration and the first
                # consolidation iteration, and the first and the last iteration. Each is a
                # callout away from the points, with a leader to a ring around its point, so
                # no label can be read as the number of a neighboring point.
                milestones: list[tuple[int, str]] = [(0, r"first, $k = 1$")]
                if np.any(np.isfinite(path)):
                    peak = int(np.nanargmax(path))
                    milestones.append((peak, f"largest, $k = {peak + 1}$"))
                if exploration_end is not None and 0 < exploration_end < count:
                    # The phase change: the marker shape changes there, so one callout at the
                    # last exploration point names it.
                    milestones.append(
                        (exploration_end - 1, f"end of exploration, $k = {exploration_end}$")
                    )
                if count > 1:
                    milestones.append((count - 1, rf"last, $k = {count}$"))
                # One label per point, the first named one kept.
                labeled: dict[int, str] = {}
                for index, label in milestones:
                    labeled.setdefault(index, label)
                rings = [index for index in labeled if np.isfinite(purity[index] + path[index])]
                ring_area = (110.0 if not dense else 70.0) * mark_scale**2
                axis.scatter(
                    purity[rings],
                    path[rings],
                    s=ring_area,
                    facecolors="none",
                    edgecolors=_NEUTRAL_COLOR,
                    linewidths=0.8,
                    zorder=4,
                )
            finish("NormalizedMeasureSample", figure, [order_keys, entries], phase_label=None)
            if count:
                # The callouts are placed in points, so they need the final axes size: the
                # layout runs now, after the legend and the caption took their room.
                engine = figure.get_layout_engine()
                if engine is not None:
                    engine.execute(figure)
                final_size = (
                    72.0 * axis.get_position().width * figure.get_figwidth(),
                    72.0 * axis.get_position().height * figure.get_figheight(),
                )
                _label_iterations(
                    axis,
                    purity,
                    path,
                    [],
                    callouts=list(labeled.items()),
                    font_scale=text_scale,
                    axes_size=final_size,
                    # Ring area in square points; the radius is half the diameter.
                    ring_radius=0.5 * float(np.sqrt(ring_area)),
                )

            if component:
                padding = _metric_series(metrics, "padding_ratio")
                if padding is not None:
                    figure, (axis,) = new_figure()
                    axis.plot(
                        steps[: padding.size],
                        padding,
                        # Over many iterations a step per iteration shows the zero-padding
                        # iterations as flat steps rather than a sawtooth.
                        **styled(
                            color=blue,
                            marker="o",
                            # A thin outline: a single padded iteration among unpadded ones
                            # stays a light spike, not a dark bar.
                            **(
                                {"drawstyle": "steps-mid", "linewidth": 0.7}
                                if dense
                                # Unclipped and above the spine, so a zero share keeps its
                                # whole marker on the axis line.
                                else {"clip_on": False, "zorder": 3}
                            ),
                        ),
                    )
                    if dense:
                        # A light fill under the steps reads as a share per iteration; the
                        # iterations without padding are gaps in it, not drops of a line.
                        axis.fill_between(
                            steps[: padding.size],
                            padding,
                            step="mid",
                            color=blue,
                            alpha=0.25,
                            linewidth=0.0,
                        )
                    # A share lies in [0, 1]; the whole range keeps its size honest.
                    axis.set_ylim(0.0, 1.05)
                    axis.set_yticks(_FRACTION_TICKS)
                    axis.set_ylabel("padding share")
                    iteration_axis(axis)
                    # Padding rows supplement the rows that build the regions without new
                    # model evaluations (see ComponentSsoOptions); the notes say so.
                    padding_notes: list[LegendHandle] = [
                        Line2D(
                            [],
                            [],
                            linestyle="none",
                            label=(
                                "padding share = padding rows / (evaluated samples + padding rows)"
                            ),
                        ),
                        Line2D(
                            [],
                            [],
                            linestyle="none",
                            label="padding rows: extra trimming rows without new evaluations",
                        ),
                    ]
                    if dense:
                        # A gap in the fill is a drawn zero, not missing data.
                        padding_notes.append(
                            Line2D(
                                [],
                                [],
                                linestyle="none",
                                label="gaps in the fill: iterations without padding (share 0)",
                            )
                        )
                    finish("PaddingRatio", figure, [padding_notes], phase_alone=True)

            # Timing per iteration: stacked stage bars when the stages are parts of the
            # iteration time, else one line per stage.
            stages = _COMPONENT_TIME_STAGES if component else _BOX_TIME_STAGES
            iteration_time = _metric_series(metrics, "time_elapsed_iteration")
            # A NaN stage time marks an iteration that did not run the stage. A stage without a
            # finite time in any iteration never ran, so it is left out. A series that is None
            # or empty was not recorded.
            stage_series = tuple(
                (label, recorded)
                for stage, label in stages
                if stage != "iteration"
                and (recorded := _metric_series(metrics, f"time_elapsed_{stage}")) is not None
                and bool(np.any(np.isfinite(recorded[:count])))
            )
            # Stacked bars need a time of every stage in every iteration. A stage that did not
            # run in an iteration (NaN) contributes zero seconds there, but a missing or
            # infinite time is not a zero. Shares of the run time also need a positive run time.
            complete = all(
                values.size >= count and not bool(np.any(np.isinf(values[:count])))
                for _, values in stage_series
            )
            aligned = (
                [
                    (label, np.where(np.isnan(values[:count]), 0.0, values[:count]))
                    for label, values in stage_series
                ]
                if complete
                else []
            )
            attributed = np.sum([values for _, values in aligned], axis=0) if aligned else None
            stacked = (
                attributed is not None
                and iteration_time is not None
                and iteration_time.size == count
                and bool(np.all(np.isfinite(iteration_time)))
                and float(np.sum(iteration_time)) > 0.0
                and bool(np.all(attributed <= iteration_time * (1.0 + 1e-6) + 1e-12))
            )
            run_time = (
                float(np.sum(iteration_time)) if stacked and iteration_time is not None else 0.0
            )
            ranked = sorted(aligned, key=lambda item: -float(np.sum(item[1])))
            major = [item for item in ranked if np.sum(item[1]) >= 0.02 * run_time]
            minor = [item for item in ranked if np.sum(item[1]) < 0.02 * run_time]
            # The time of each iteration that no stage records. One rule for all three time
            # views: it is reported once its sum reaches 0.1 % of the run time, so the stage
            # times of every view add up to the same run time. Below 2 % the per-iteration
            # views give it as a note, not as a layer.
            unattributed_time = (
                np.clip(iteration_time - attributed, 0.0, None)
                if stacked and iteration_time is not None and attributed is not None
                else np.zeros(count)
            )
            show_unattributed = bool(
                stacked and float(np.sum(unattributed_time)) > 0.001 * run_time
            )
            unattributed_sum = float(np.sum(unattributed_time))
            unattributed_factor, unattributed_unit = _time_unit(unattributed_sum)
            unattributed_label = (
                "not attributed to a stage, "
                f"{_three_digits(unattributed_sum * unattributed_factor)} {unattributed_unit} "
                f"({_percent_text(100.0 * unattributed_sum / run_time)})"
                if show_unattributed
                else "not attributed to a stage"
            )
            # In the per-iteration views, a layer below 2 % of the run time (the rule of the
            # minor stages) is too thin to see. A note then gives its sum, instead of a key
            # without a visible bar. The run-total view always shows it as a row.
            layer_unattributed = show_unattributed and unattributed_sum >= 0.02 * run_time
            unattributed_notes: list[LegendHandle] = (
                [
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=f"{unattributed_label}: too thin to draw",
                    )
                ]
                if show_unattributed and not layer_unattributed
                else []
            )
            if stage_series or iteration_time is not None:
                figure, (axis,) = new_figure()
                stage_entries: list[LegendHandle] = []
                rest_entries: list[LegendHandle] = []
                if stacked and iteration_time is not None:
                    longest = float(np.max(iteration_time)) if count else 0.0
                    bottom = np.zeros(count)
                    for index, (label, values) in enumerate(major):
                        stage_entries.append(
                            columns(
                                axis,
                                bottom,
                                values,
                                color=identity[index % len(identity)],
                                hatch=_STAGE_HATCHES[
                                    (index // len(identity)) % len(_STAGE_HATCHES)
                                ],
                                edgecolor="white",
                                linewidth=0.4,
                                label=label,
                            )
                        )
                        bottom = bottom + values
                    if minor:
                        other = np.sum([values for _, values in minor], axis=0)
                        stage_entries.append(
                            columns(
                                axis,
                                bottom,
                                other,
                                color=_OTHER_STAGES_COLOR,
                                edgecolor=_GREY_EDGE_COLOR,
                                linewidth=0.5,
                                label=f"{len(minor)} minor stages (each $<2\\,\\%$ of the run)",
                            )
                        )
                        bottom = bottom + other
                    rest_entries.extend(unattributed_notes)
                    if layer_unattributed:
                        rest_entries.append(
                            columns(
                                axis,
                                bottom,
                                unattributed_time,
                                color=_UNATTRIBUTED_COLOR,
                                edgecolor=_GREY_EDGE_COLOR,
                                hatch="////",
                                linewidth=0.4,
                                label=unattributed_label,
                            )
                        )
                else:
                    series = list(stage_series)
                    if iteration_time is not None:
                        series.append(("iteration total", iteration_time))
                    longest = max(
                        (
                            float(np.nanmax(values))
                            for _, values in series
                            if np.any(np.isfinite(values))
                        ),
                        default=0.0,
                    )
                    for index, (label, values) in enumerate(series):
                        (line,) = axis.plot(
                            steps[: values.size],
                            values,
                            **styled(
                                color=identity[index % len(identity)],
                                linestyle=_STAGE_LINESTYLES[
                                    (index // len(identity)) % len(_STAGE_LINESTYLES)
                                ],
                                marker=_ITEM_MARKERS[index % len(_ITEM_MARKERS)],
                                label=label,
                            ),
                        )
                        stage_entries.append(line)
                factor, unit = _time_unit(longest)
                axis.yaxis.set_major_formatter(_scaled_tick_formatter(axis.yaxis, factor))
                if stacked and longest > 0.0:
                    # Headroom above the bars leaves the top edge free for the phase strip.
                    axis.set_ylim(0.0, 1.06 * longest)
                else:
                    axis.set_ylim(bottom=0.0)
                axis.set_ylabel(f"time per iteration ({unit})")
                iteration_axis(axis)
                if stacked and iteration_time is not None:
                    phase_strip(axis, iteration_time)
                finish("TimeElapsed", figure, [stage_entries, rest_entries])

            # Cumulative time: its slope is the time per iteration, so a slowdown shows as a
            # bend and the phases show as two slopes. With stage times, the cumulative time of
            # each stage stacks under the total, so a bend can be traced to its stage.
            cumulative = np.asarray(metrics.cumulative_time, dtype=float)
            cumulative = np.where(np.isfinite(cumulative), cumulative, np.nan)
            if stacked and iteration_time is not None:
                cumulative = np.cumsum(iteration_time)
            if cumulative.size == count and bool(np.any(np.isfinite(cumulative))):
                figure, (axis,) = new_figure()
                finite_total = cumulative[np.isfinite(cumulative)]
                factor, unit = _time_unit(float(finite_total.max()))
                layer_entries: list[LegendHandle] = []
                if stacked and iteration_time is not None:
                    # Label, values per iteration, fill color, and hatch (drawn in grey).
                    layers: list[tuple[str, FloatArray, str, str | None]] = [
                        (label, values, identity[index % len(identity)], None)
                        for index, (label, values) in enumerate(major)
                    ]
                    if minor:
                        layers.append(
                            (
                                f"{len(minor)} minor stages (each $<2\\,\\%$ of the run)",
                                np.sum([values for _, values in minor], axis=0),
                                _OTHER_STAGES_COLOR,
                                None,
                            )
                        )
                    layer_entries.extend(unattributed_notes)
                    if layer_unattributed:
                        layers.append(
                            (
                                unattributed_label,
                                unattributed_time,
                                _UNATTRIBUTED_COLOR,
                                "////",
                            )
                        )
                    floor = np.zeros(count)
                    for label, values, face, hatch in layers:
                        top_edge = floor + np.cumsum(values)
                        layer_entries.append(
                            axis.fill_between(
                                steps,
                                floor,
                                top_edge,
                                facecolor=face,
                                edgecolor=_GREY_EDGE_COLOR
                                if hatch or face == _OTHER_STAGES_COLOR
                                else "none",
                                hatch=hatch,
                                # The light-grey band gets a thin edge, so it stands out on the
                                # phase shading.
                                linewidth=0.5 if face == _OTHER_STAGES_COLOR else 0.0,
                                label=label,
                            )
                        )
                        floor = top_edge
                # The total is in the legend text: a label at the curve end would sit on the
                # stacked stages.
                total_text = (
                    f", {_three_digits(float(cumulative[-1]) * factor)} {unit}"
                    if np.isfinite(cumulative[-1])
                    else ""
                )
                (total_line,) = axis.plot(
                    steps,
                    cumulative,
                    **styled(
                        color=_NEUTRAL_COLOR,
                        marker="o",
                        markersize=3.5,
                        label=f"total run time{total_text}",
                    ),
                )
                axis.yaxis.set_major_formatter(_scaled_tick_formatter(axis.yaxis, factor))
                # Headroom above the curve holds the phase labels; a run time of zero keeps
                # the automatic range.
                if float(finite_total.max()) > 0.0:
                    axis.set_ylim(0.0, 1.25 * float(finite_total.max()))
                else:
                    axis.set_ylim(bottom=0.0)
                # The mean time per iteration of each phase, named and kept inside its phase,
                # with a leader to the curve in the middle of the phase: the two slopes as
                # numbers, where they are seen. The exploration label sits left of its point,
                # where the rising curve is lower; the consolidation label ends at the right
                # edge, inside the shading.
                per_iteration = np.diff(np.concatenate(([0.0], cumulative)))
                top_limit = axis.get_ylim()[1]
                for phase_name, chosen in (
                    ("exploration", steps <= (exploration_end or 0)),
                    ("consolidation", steps > (exploration_end or 0)),
                ):
                    values = per_iteration[chosen & np.isfinite(per_iteration)]
                    middle = steps[chosen]
                    if not (values.size and middle.size):
                        continue
                    position = int(middle[middle.size // 2]) - 1
                    if not np.isfinite(cumulative[position]):
                        continue
                    # Each mean takes its own unit, so 0.0972 s reads 97.2 ms.
                    phase_factor, phase_unit = _time_unit(float(values.mean()))
                    mean = _three_digits(float(values.mean()) * phase_factor)
                    # Three short lines: the consolidation label must fit inside the shaded
                    # phase, right of the phase line, also when that phase is short.
                    label = f"{phase_name}:\nmean {mean} {phase_unit}\nper iteration"
                    point = (float(steps[position]), float(cumulative[position]))
                    if phase_name == "exploration":
                        text_at = (point[0] - 0.04 * (x_high - x_low), point[1] + 0.1 * top_limit)
                    else:
                        highest_in_phase = float(np.nanmax(cumulative[chosen]))
                        text_at = (
                            x_high - 0.01 * (x_high - x_low),
                            highest_in_phase + 0.04 * top_limit,
                        )
                    axis.annotate(
                        label,
                        xy=point,
                        xytext=text_at,
                        textcoords="data",
                        ha="right",
                        va="bottom",
                        multialignment="right",
                        fontsize=10.5 * text_scale,
                        color=_NEUTRAL_COLOR,
                        arrowprops={
                            "arrowstyle": "-",
                            "color": _NEUTRAL_COLOR,
                            "linewidth": 0.6,
                            "shrinkA": 2.0,
                            "shrinkB": 2.0,
                        },
                        path_effects=[
                            patheffects.withStroke(linewidth=2.0, foreground=background(point[0]))
                        ],
                    )
                axis.set_ylabel(f"cumulative run time ({unit})")
                iteration_axis(axis)
                finish("CumulativeTimeElapsed", figure, [[total_line], layer_entries])

            # Timing over the run: the total time of each stage, so minor stages keep their
            # names. It needs stage times that add up within each iteration time.
            if stacked and iteration_time is not None and aligned:
                totals = [(label, float(np.sum(values))) for label, values in ranked]
                if show_unattributed:
                    # Two lines keep the longest stage label inside the figure.
                    totals.append(("not attributed\nto a stage", float(np.sum(unattributed_time))))
                # Fill color and hatch of each row, as in the per-iteration view: item colors
                # for the major stages, light grey for the minor ones, and a hatched white bar
                # for the time not attributed to a stage.
                looks: list[tuple[str, str | None]] = [
                    (
                        identity[index % len(identity)]
                        if index < len(major)
                        else _OTHER_STAGES_COLOR,
                        None,
                    )
                    for index in range(len(totals))
                ]
                if show_unattributed:
                    looks[-1] = (_UNATTRIBUTED_COLOR, "////")
                rows_of = [
                    (label, total, face, hatch)
                    for (label, total), (face, hatch) in zip(totals, looks, strict=True)
                ]
                # One grouping rule for every time view: a stage of at least 2 % of the run
                # time gets its own row (and its color, as in TimeElapsed), the minor stages
                # below 2 % are summed. With two or more minor rows, the figure gets a second
                # panel below: the top panel shows the major rows and the sum of the minor
                # ones on one scale, and the lower panel splits that sum into its rows on their
                # own scale. This is a zoom by panels: each panel has one scale, so no bar is
                # read against the wrong axis. The time not attributed to a stage follows the
                # same 2 % rule.
                unattributed_major = show_unattributed and unattributed_sum >= 0.02 * run_time
                large_rows = rows_of[: len(major)] + (
                    [rows_of[-1]] if show_unattributed and unattributed_major else []
                )
                small_rows = rows_of[len(major) : len(ranked)] + (
                    [rows_of[-1]] if show_unattributed and not unattributed_major else []
                )
                small_unattributed = bool(show_unattributed and not unattributed_major)
                detail = len(small_rows) >= 2 and sum(row[1] for row in small_rows) > 0.0
                time_panels: list[tuple[Axes, list[tuple[str, float, str, str | None]], str]]
                if detail:
                    others = len(small_rows)
                    figure, (axis, detail_axis) = new_figure(
                        2, heights=(len(large_rows) + 1.0, others + 0.6), share_x=False
                    )
                    # Every row keeps about the same height, however many stages there are.
                    figure.set_size_inches(
                        6.4 * size_scale,
                        max(4.8, 2.4 + 0.34 * (others + len(large_rows) + 1)) * panel_scale,
                    )
                    time_panels = [
                        (
                            axis,
                            [
                                *large_rows,
                                # The sum of the lower panel, in the grey of merged stages.
                                (
                                    _other_stages_label(others, small_unattributed),
                                    float(sum(row[1] for row in small_rows)),
                                    _OTHER_STAGES_COLOR,
                                    None,
                                ),
                            ],
                            "total time over the run",
                        ),
                        (
                            detail_axis,
                            small_rows,
                            # The same quantity as above, on its own scale; the panel title
                            # names the rows.
                            "total time over the run",
                        ),
                    ]
                else:
                    figure, (axis,) = new_figure()
                    # Every row keeps about the same height, however many stages there are.
                    figure.set_size_inches(
                        6.4 * size_scale,
                        max(4.8 * size_scale, (1.4 + 0.28 * len(rows_of)) * panel_scale),
                    )
                    time_panels = [(axis, rows_of, "total time over the run")]
                for panel, rows, quantity in time_panels:
                    positions = np.arange(len(rows), dtype=float)[::-1]
                    bars = panel.barh(
                        positions,
                        [total for _, total, _, _ in rows],
                        height=0.65,
                        color=[face for _, _, face, _ in rows],
                        linewidth=0.0,
                    )
                    for patch, (_, _, face, hatch) in zip(bars.patches, rows, strict=True):
                        if face in (_OTHER_STAGES_COLOR, _UNATTRIBUTED_COLOR):
                            # Light bars keep a grey edge on white.
                            patch.set_edgecolor(_GREY_EDGE_COLOR)
                            patch.set_linewidth(0.5)
                        if hatch is not None:
                            patch.set_hatch(hatch)
                    for position, (_, total, _, _) in zip(positions, rows, strict=True):
                        # Each value takes its own unit, so small ones read as 284 us, not
                        # 0.000284 s.
                        own_factor, own_unit = _time_unit(total)
                        panel.annotate(
                            f"{_three_digits(total * own_factor)} {own_unit} "
                            f"({_percent_text(100.0 * total / run_time)})",
                            xy=(total, position),
                            xytext=(4.0, 0.0),
                            textcoords="offset points",
                            va="center",
                            fontsize=10.5 * text_scale,
                            color="#222222",
                        )
                    panel.set_yticks(positions, [label for label, _, _, _ in rows])
                    panel.set_ylim(-0.6, len(rows) - 0.4)
                    panel.tick_params(axis="y", length=0.0)
                    panel.grid(visible=False, axis="y")
                    # Room right of the longest bar for its value label.
                    largest = max(total for _, total, _, _ in rows)
                    panel.set_xlim(0.0, 1.35 * largest)
                    panel.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
                    # Each panel takes its unit from its own largest value.
                    panel_factor, panel_unit = _time_unit(largest)
                    panel.xaxis.set_major_formatter(
                        _scaled_tick_formatter(panel.xaxis, panel_factor)
                    )
                    panel.set_xlabel(f"{quantity} ({panel_unit})")
                factor, unit = _time_unit(run_time)
                # The run total sits above the axes, where no bar or bar label can reach it.
                axis.set_title(
                    f"run time {_three_digits(run_time * factor)} {unit} over {count} iterations",
                    loc="right",
                    fontsize=11.0 * text_scale,
                    color=_NEUTRAL_COLOR,
                )
                if detail:
                    # The lower panel names its rule where the reader sees it, in the words of
                    # the TimeElapsed legend.
                    detail_title = (
                        "minor stages (each $<2\\,\\%$ of the run)"
                        + (" and time not attributed" if small_unattributed else "")
                        + ", summed in the grey bar above"
                    )
                    width = 46 if column == "single" else 70
                    # A narrower wrap when the last line would hold a single word.
                    while width > 20 and " " not in _wrapped(detail_title, width).split("\n")[-1]:
                        width -= 4
                    detail_axis.set_title(
                        _wrapped(detail_title, width),
                        loc="left",
                        fontsize=10.0 * text_scale,
                        color=_NEUTRAL_COLOR,
                    )
                finish("TotalTimeElapsed", figure, [], phase_label=None, fixed_height=False)
            return tuple(views)

        except BaseException:
            for figure in owned:
                plt.close(figure)
            raise


def _other_stages_label(others: int, unattributed: bool) -> str:
    """Return the name of the summed lower panel of ``TotalTimeElapsed``.

    Parameters
    ----------
    others : int
        Number of rows of the lower panel, at least 1.
    unattributed : bool
        Whether the last of these rows is the time not attributed to a stage.

    Returns
    -------
    str
        "8 minor stages" (or "1 minor stage") when the lower panel holds stages only. When
        it also holds the time not attributed to a stage, which is not a stage, a second line
        "and not attributed" follows. Every run thus names the sum the same way.
    """
    stages = others - 1 if unattributed else others
    name = "" if stages == 0 else "1 minor stage" if stages == 1 else f"{stages} minor stages"
    if not unattributed:
        return name
    return f"{name}\nand not attributed" if name else "not attributed to a stage"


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
        Whether to close a figure after all its requested formats save successfully.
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


BoxBounds = tuple[FloatArray, FloatArray, FloatArray, FloatArray]
"""Normalized lower and upper bounds before trimming, then after trimming, each (n, d)."""

_MAX_BOUND_PANELS = 6


def _box_bounds(result: BoxOptimizationResult) -> BoxBounds | None:
    """Return the candidate-box bounds of every iteration, normalized to the design space.

    Parameters
    ----------
    result : BoxOptimizationResult
        Completed box optimization result.

    Returns
    -------
    BoxBounds or None
        Lower and upper bounds before trimming, then after trimming, each of shape
        ``(n_iterations, n_variables)``, as ``(bound - design lower) / design width``, so 0 is
        the lower and 1 the upper design-space bound. ``None`` when an iteration record holds
        no box (the options ``save_candidate_box_before_trim`` and
        ``save_candidate_box_after_trim`` keep them) or a design-space width is zero.
    """
    records = result.iterations
    if not records or any(
        record.box_before_trim is None or record.box_after_trim is None for record in records
    ):
        return None
    lower = np.asarray(result.design_space.lower, dtype=float)
    width = np.asarray(result.design_space.lengths, dtype=float)
    if np.any(width <= 0.0) or not np.all(np.isfinite(width)):
        return None

    def normalized(values: list[FloatArray]) -> FloatArray:
        """Return stacked bounds as positions in the design space.

        Parameters
        ----------
        values : list of FloatArray
            One bound vector per iteration.

        Returns
        -------
        FloatArray
            Matrix of shape ``(n_iterations, n_variables)``.
        """
        return np.asarray((np.stack(values, axis=0) - lower) / width, dtype=float)

    before = [record.box_before_trim for record in records]
    after = [record.box_after_trim for record in records]
    return (
        normalized([np.asarray(box.lower, dtype=float) for box in before if box is not None]),
        normalized([np.asarray(box.upper, dtype=float) for box in before if box is not None]),
        normalized([np.asarray(box.lower, dtype=float) for box in after if box is not None]),
        normalized([np.asarray(box.upper, dtype=float) for box in after if box is not None]),
    )


def _checked_target(target: float | None) -> float | None:
    """Return a target purity after checking that it lies in ``(0, 1]``.

    Parameters
    ----------
    target : float or None
        Target purity, or ``None`` for no target.

    Returns
    -------
    float or None
        The target as a float, or ``None``.

    Raises
    ------
    ValueError
        If the target is not a finite number in ``(0, 1]``.
    """
    if target is None:
        return None
    value = float(target)
    if not (np.isfinite(value) and 0.0 < value <= 1.0):
        raise ValueError(f"target_accepted_fraction must lie in (0, 1], got {target!r}")
    return value


def _run_target(target: float | None, options: CommonSsoOptions | None) -> float | None:
    """Return the target purity to draw: the run's own target, or a checked caller value.

    Parameters
    ----------
    target : float or None
        Caller value of ``target_accepted_fraction``, or ``None``.
    options : CommonSsoOptions or None
        Options of the run when the plotted input is an optimization result; ``None`` for
        precomputed metrics, which do not hold the options.

    Returns
    -------
    float or None
        For a result: its ``target_accepted_fraction`` when its growth rate adapts, else
        ``None``. For metrics: the checked caller value.

    Raises
    ------
    ValueError
        If the caller value lies outside ``(0, 1]``, differs from the target of the run, or
        is given for a run whose growth rate does not adapt.

    Notes
    -----
    A drawn target that is not the run's own makes the growth rule look broken: the purity
    panel then compares the purity with a value that the adaptation never used. The run's
    options therefore decide, and a disagreeing caller value is an input error.
    """
    value = _checked_target(target)
    if options is None:
        return value
    configured = float(options.target_accepted_fraction) if options.adaptive_growth else None
    if value is None:
        return configured
    if configured is None:
        raise ValueError(
            "target_accepted_fraction is given, but the run does not adapt its growth rate "
            "(adaptive_growth=False), so it has no target"
        )
    if not np.isclose(value, configured, rtol=1e-12, atol=0.0):
        raise ValueError(
            f"target_accepted_fraction {value!r} differs from the target of the run, "
            f"{configured!r}; omit it to draw the run's target"
        )
    return configured


def _checked_reference(reference: float | None) -> float | None:
    """Return a reference measure after checking that it is finite and positive.

    Parameters
    ----------
    reference : float or None
        Reference measure, or ``None`` for no reference.

    Returns
    -------
    float or None
        The reference as a float, or ``None``.

    Raises
    ------
    ValueError
        If the reference is not a finite positive number.
    """
    if reference is None:
        return None
    value = float(reference)
    if not (np.isfinite(value) and value > 0.0):
        raise ValueError(f"reference_measure must be finite and positive, got {reference!r}")
    return value


def plot_box_metrics(
    result: BoxOptimizationResult | BoxRunMetrics,
    *,
    line_options: Mapping[str, Any] | None = None,
    save_folder: str | Path | None = None,
    close_after_saving: bool = False,
    save_options: Mapping[str, Any] | None = None,
    figure_formatter: Callable[[Figure], object] | None = None,
    target_accepted_fraction: float | None = None,
    reference_measure: float | None = None,
    reference_label: str = "reference",
    column: Literal["full", "single"] = "full",
) -> tuple[Figure, ...]:
    """Create the single-run box-optimization metric figure set.

    The function creates one figure per view, in this order: ``TotalMeasure``,
    ``IntervalSizeNormalized``, ``IntervalBounds``, ``GrowthRate``, ``NumberLabelSamplePoints``,
    ``TotalMeasureRelativeChange``, ``NormalizedMeasureSample``, ``TimeElapsed``,
    ``CumulativeTimeElapsed``, and ``TotalTimeElapsed``. Views whose series are absent from
    the supplied metrics are skipped instead of drawn empty.

    The views show:

    - ``TotalMeasure``: the measure before and after trimming, the part removed by
      trimming, the normalized measure on the right axis, and the optional reference measure;
      the final measure is written above the right end of the axes and its point ringed; a
      measure before trimming above five times the largest measure after trimming is marked
      on the top edge with its value (the axis stops at 2.5 times that largest measure);
    - ``IntervalSizeNormalized``: the interval width of each design variable before and
      after trimming, divided by its design-space width;
    - ``IntervalBounds``: where the box sits in the design space, one panel per variable
      (up to six; the figure grows 1.1 inch for each panel beyond two), when ``result`` is
      a :class:`BoxOptimizationResult` whose iterations keep their candidate boxes
      (``save_candidate_box_before_trim`` and ``save_candidate_box_after_trim``);
    - ``GrowthRate``: the growth rate, with the sample purity that drives it (and the
      optional target purity) below;
    - ``NumberLabelSamplePoints``: the samples of each iteration (good samples in green and
      bad samples in red, stacked, when no requirement space is used), with the cumulative
      evaluations on top;
    - ``TotalMeasureRelativeChange``: on one axis, the signed relative change of the measure
      after trimming between iterations, the fraction kept by trimming, and the sample
      purity; a change above the axis range is a triangle on the top edge with its value,
      joined to its neighbors by short-dashed lines;
    - ``NormalizedMeasureSample``: the size-purity path of the run, in iteration order,
      with callouts at the first and the last iteration; the measure axis is logarithmic
      when the measure spans more than a factor of 100;
    - ``TimeElapsed``: the time of each algorithm stage per iteration;
    - ``CumulativeTimeElapsed``: the cumulative run time over the iterations, with the
      cumulative time of each stage stacked under it when stage times are recorded, and the
      mean time per iteration of each phase; its slope shows slowdowns;
    - ``TotalTimeElapsed``: the total time of each stage over the run, when stage times are
      recorded. Stages of at least 2 % of the run time get their own row, as in
      ``TimeElapsed``. With two or more minor stages (below 2 %), the top panel shows the major
      stages and the sum of the minor ones, and a lower panel splits that sum on its own scale.

    Definitions (for example of a symbol or a rule) stand in a caption block below the
    axes, so the key above the axes stays short. Every view over the iterations shades the
    consolidation phase. The figures use the
    Computer Modern font and the colorblind-safe Paul Tol "bright" palette; green and red
    mean good and bad samples only. Over more than 40 iterations, lines lose their markers
    and bars become step areas, so long runs stay readable.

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
        Whether to close the figures after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`. Raster images have 200 dots
        per inch unless a ``"dpi"`` entry is given. Each figure also gets the
        editable figure file ``<name>.pickle.gz``
        (:func:`designoptpy.core.plotting.load_figure` opens it); a
        ``"pickle_file"`` entry set to False leaves it out.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.
    target_accepted_fraction : float or None, default=None
        Target purity of the growth adaptation, in ``(0, 1]``. The purity panel of
        ``GrowthRate`` draws the target as a dotted reference line, so a reader sees when the
        growth rate rises (purity above the target) or falls (purity below it). For an
        optimization result, ``None`` draws the run's own ``target_accepted_fraction`` when its
        growth rate adapts (none otherwise); a given value must equal it. Precomputed metrics
        do not hold the options: there ``None`` draws no target and a given value is drawn.
    reference_measure : float or None, default=None
        Known positive reference measure in the units of the run, for example an analytic
        optimum in a tutorial or benchmark. ``TotalMeasure`` draws it as a dotted line.
        ``None`` draws no reference.
    reference_label : str, default="reference"
        Name of the reference measure in the legend of ``TotalMeasure``, followed by its
        value, for example ``"largest square"`` gives "largest square, V = 2". A specific
        name tells the reader what the line stands for.
    column : {"full", "single"}, default="full"
        Print width the figures are designed for. ``"full"``: a full text width, 6.4 inches
        wide with 12-point text. ``"single"``: one column of a two-column paper, 3.4 inches
        wide with 9-point text; legends take more rows and long captions wrap. Save the
        figures at their own size, so the text keeps its designed size in print.

    Returns
    -------
    tuple[Figure, ...]
        Created figures in view order.


    Raises
    ------
    ValueError
        If ``target_accepted_fraction`` is not a finite number in ``(0, 1]``, differs from
        the target of the run, or is given for a run without growth adaptation, if
        ``reference_measure`` is not a finite positive number, or if ``column`` is neither
        ``"full"`` nor ``"single"``.
    """

    metrics = result if isinstance(result, BoxRunMetrics) else postprocess_box(result)
    return _emit_metric_views(
        _metric_views(
            metrics,
            bounds=None if isinstance(result, BoxRunMetrics) else _box_bounds(result),
            component=False,
            line_options=line_options,
            target_purity=_run_target(
                target_accepted_fraction,
                None if isinstance(result, BoxRunMetrics) else result.options,
            ),
            reference_measure=_checked_reference(reference_measure),
            reference_label=reference_label,
            column=column,
        ),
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
    target_accepted_fraction: float | None = None,
    reference_measure: float | None = None,
    reference_label: str = "reference",
    column: Literal["full", "single"] = "full",
) -> tuple[Figure, ...]:
    """Create the single-run component-optimization metric figure set.

    The function creates one figure per view, in this order: ``TotalMeasure``,
    ``ComponentMeasures``, ``GrowthRate``, ``NumberLabelSamplePoints``,
    ``TotalMeasureRelativeChange``, ``NormalizedMeasureSample``, ``PaddingRatio``,
    ``TimeElapsed``, ``CumulativeTimeElapsed``, and ``TotalTimeElapsed``. Views whose
    series are absent from the supplied metrics are skipped.

    The views show:

    - ``TotalMeasure``: the measure before and after trimming, the part removed by
      trimming, the normalized measure on the right axis, and the optional reference measure;
      the final measure is written above the right end of the axes and its point ringed; a
      measure before trimming above five times the largest measure after trimming is marked
      on the top edge with its value (the axis stops at 2.5 times that largest measure);
    - ``ComponentMeasures``: the measure of each component before and after
      trimming, normalized when the normalized measures are recorded;
    - ``GrowthRate``: the growth rate, with the sample purity that drives it (and the
      optional target purity) below;
    - ``NumberLabelSamplePoints``: the samples of each iteration (good samples in green and
      bad samples in red, stacked, when no requirement space is used), with the cumulative
      evaluations on top;
    - ``TotalMeasureRelativeChange``: on one axis, the signed relative change of the measure
      after trimming between iterations, the fraction kept by trimming, and the sample
      purity; a change above the axis range is a triangle on the top edge with its value,
      joined to its neighbors by short-dashed lines;
    - ``NormalizedMeasureSample``: the size-purity path of the run, in iteration order,
      with callouts at the first and the last iteration; the measure axis is logarithmic
      when the measure spans more than a factor of 100;
    - ``PaddingRatio``: the share of padding rows among the rows that build the regions
      (evaluated samples and padding rows) per iteration, on the full range 0 to 1;
    - ``TimeElapsed``: the time of each algorithm stage per iteration;
    - ``CumulativeTimeElapsed``: the cumulative run time over the iterations, with the
      cumulative time of each stage stacked under it when stage times are recorded, and the
      mean time per iteration of each phase; its slope shows slowdowns;
    - ``TotalTimeElapsed``: the total time of each stage over the run, when stage times are
      recorded. Stages of at least 2 % of the run time get their own row, as in
      ``TimeElapsed``. With two or more minor stages (below 2 %), the top panel shows the major
      stages and the sum of the minor ones, and a lower panel splits that sum on its own scale.

    Definitions (for example of a symbol or a rule) stand in a caption block below the
    axes, so the key above the axes stays short. Every view over the iterations shades the
    consolidation phase. The figures use the
    Computer Modern font and the colorblind-safe Paul Tol "bright" palette; green and red
    mean good and bad samples only. Over more than 40 iterations, lines lose their markers
    and bars become step areas, so long runs stay readable.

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
        Whether to close the figures after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`. Raster images have 200 dots
        per inch unless a ``"dpi"`` entry is given. Each figure also gets the
        editable figure file ``<name>.pickle.gz``
        (:func:`designoptpy.core.plotting.load_figure` opens it); a
        ``"pickle_file"`` entry set to False leaves it out.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.
    target_accepted_fraction : float or None, default=None
        Target purity of the growth adaptation, in ``(0, 1]``. The purity panel of
        ``GrowthRate`` draws the target as a dotted reference line, so a reader sees when the
        growth rate rises (purity above the target) or falls (purity below it). For an
        optimization result, ``None`` draws the run's own ``target_accepted_fraction`` when its
        growth rate adapts (none otherwise); a given value must equal it. Precomputed metrics
        do not hold the options: there ``None`` draws no target and a given value is drawn.
    reference_measure : float or None, default=None
        Known positive reference measure in the units of the run, for example an analytic
        optimum in a tutorial or benchmark. ``TotalMeasure`` draws it as a dotted line.
        ``None`` draws no reference.
    reference_label : str, default="reference"
        Name of the reference measure in the legend of ``TotalMeasure``, followed by its
        value, for example ``"largest square"`` gives "largest square, V = 2". A specific
        name tells the reader what the line stands for.
    column : {"full", "single"}, default="full"
        Print width the figures are designed for. ``"full"``: a full text width, 6.4 inches
        wide with 12-point text. ``"single"``: one column of a two-column paper, 3.4 inches
        wide with 9-point text; legends take more rows and long captions wrap. Save the
        figures at their own size, so the text keeps its designed size in print.

    Returns
    -------
    tuple[Figure, ...]
        Created figures in view order.


    Raises
    ------
    ValueError
        If ``target_accepted_fraction`` is not a finite number in ``(0, 1]``, differs from
        the target of the run, or is given for a run without growth adaptation, if
        ``reference_measure`` is not a finite positive number, or if ``column`` is neither
        ``"full"`` nor ``"single"``.
    """

    metrics = result if isinstance(result, ComponentRunMetrics) else postprocess_components(result)
    return _emit_metric_views(
        _metric_views(
            metrics,
            component=True,
            line_options=line_options,
            target_purity=_run_target(
                target_accepted_fraction,
                None if isinstance(result, ComponentRunMetrics) else result.options,
            ),
            reference_measure=_checked_reference(reference_measure),
            reference_label=reference_label,
            column=column,
        ),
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
    """Return validated zero-based indices, or every index when none are selected.

    Parameters
    ----------
    selected : Sequence[int] | None
        Requested zero-based indices, or ``None`` for all.
    count : int
        Number of available items.
    name : str
        Argument name used in the error message.

    Returns
    -------
    tuple[int, ...]
        Unique indices in ``[0, count)`` in the requested order.

    Raises
    ------
    ValueError
        If an index repeats or lies outside ``[0, count)``.
    """
    indices = tuple(range(count)) if selected is None else tuple(selected)
    if len(set(indices)) != len(indices) or any(index < 0 or index >= count for index in indices):
        raise ValueError(f"{name} must contain unique valid zero-based indices")
    return indices


def _stacked_fill_color(layers: Sequence[Artist]) -> tuple[float, float, float]:
    """Return the color that translucent fills, stacked in order, take on white.

    Parameters
    ----------
    layers : Sequence[Artist]
        Drawn fill collections, bottom first: filled contour sets or 3-D surfaces.

    Returns
    -------
    tuple of float
        Opaque red, green, and blue channels in ``[0, 1]``.

    Notes
    -----
    Each layer covers the color below it by its opacity: ``alpha * color + (1 - alpha) *
    below`` (the "over" rule of alpha compositing). A colormapped fill takes its mapped
    color, and a shaded surface the mean of its face colors.
    """
    color = np.ones(3)
    for layer in layers:
        # A colormapped collection computes its face colors when it is drawn.
        update = getattr(layer, "update_scalarmappable", None)
        if update is not None:
            update()
        faces = np.asarray(cast(Any, layer).get_facecolor(), dtype=float).reshape(-1, 4)
        if faces.size:
            red, green, blue, alpha = faces.mean(axis=0)
            color = alpha * np.array([red, green, blue]) + (1.0 - alpha) * color
    return (float(color[0]), float(color[1]), float(color[2]))


def _same_drawing(first: object, second: object) -> bool:
    """Return whether two classified slice records draw the same region.

    Parameters
    ----------
    first, second : object
        Records of :func:`_sample_slice_2d` or :func:`_sample_slice_3d`: tuples of arrays
        and numbers, or ``None`` for a slice without inside nodes.

    Returns
    -------
    bool
        True when both records are the same object, or both are ``None``, or both hold equal
        arrays and numbers in the same order.
    """
    if first is second:
        return True
    if not isinstance(first, tuple) or not isinstance(second, tuple) or len(first) != len(second):
        return False
    return all(np.array_equal(left, right) for left, right in zip(first, second, strict=True))


_EVOLUTION_FRAMES: dict[int, tuple[tuple[float, float], tuple[float, float, float, float]]] = {
    1: ((7.8, 4.9), (3.0, 0.65, 4.55, 3.05)),
    2: ((6.6, 6.6), (1.25, 0.75, 4.2, 4.2)),
}
"""Figure size and axes rectangle (left, bottom, width, height), in inches, of a separate
evolution figure with one or two coordinates and a legend: the same in every figure."""

_EVOLUTION_LEGEND_BAND: dict[int, float] = {1: 0.85, 2: 1.3}
"""Height in inches of the legend band above the axes rectangle of ``_EVOLUTION_FRAMES``."""

_SURFACE_NOTES: tuple[str, ...] = (
    "region at the start not shown",
    "a sample drawn over a surface can lie outside it",
)
"""Notes of a three-coordinate evolution view on what it leaves out and how it draws samples."""

_SLICE_NOTE: tuple[str, ...] = (
    "slices: cuts through the region center; samples near a slice are projected onto it",
)
"""Note on the slice panels of a three-coordinate evolution figure."""


def _draw_evolution_slices(
    slice_axes: Sequence[Axes],
    record: ComponentIterationRecord,
    component: int,
    design_space: Box,
    dimensions: IntArray,
    labels: Sequence[str],
    drawn_classes: Sequence[tuple[FloatArray, dict[str, Any]]],
    point_style: Mapping[str, Any],
    *,
    step_size: float,
    maximum_grid_points: int | None,
    membership_batch_size: int | None,
    coarse_factor: int | None,
) -> None:
    """Draw three two-dimensional slices of a three-coordinate component region.

    Parameters
    ----------
    slice_axes : Sequence[Axes]
        Three axes; panel ``j`` fixes local coordinate ``2 - j`` and shows the other two.
    record : ComponentIterationRecord
        Iteration record with the regions before and after trimming.
    component : int
        Zero-based component index.
    design_space : Box
        Design space of the run; its bounds set the panel limits.
    dimensions : IntArray
        Global design coordinates of the component, three entries.
    labels : Sequence[str]
        Axis labels of the three component coordinates.
    drawn_classes : Sequence[tuple[FloatArray, dict[str, Any]]]
        Sample rows (component coordinates) and scatter defaults of each drawn class.
    point_style : Mapping[str, Any]
        Caller scatter options; they win over the defaults, as in the surface view.
    step_size : float
        Grid step of each slice, as a fraction of each plotted interval, in ``(0, 1]``.
    maximum_grid_points, membership_batch_size, coarse_factor
        Grid controls, as in :func:`plot_region`.

    Returns
    -------
    None
        The function draws into ``slice_axes``.

    Notes
    -----
    A slice fixes one coordinate, so it shows membership directly: a sample inside the
    drawn area of a slice lies inside the region, up to the grid resolution. Each slice
    passes through the center of the box around the trimmed region (its membership box, or
    its bounds). The samples of a slice lie within 5 % of the fixed coordinate's
    design-space range of that center, so a sample near a boundary can look misplaced by
    up to that distance.
    """
    after = record.candidate_regions_after_trim
    before = record.candidate_regions_before_trim
    trimmed = None if after is None else cast(CandidateRegion, after[component])
    grown = None if before is None else cast(CandidateRegion, before[component])
    reference = trimmed if trimmed is not None else grown
    if reference is None:
        return
    box = reference.membership_box if reference.membership_box is not None else reference.bounds
    centers = 0.5 * (np.asarray(box.lower, dtype=float) + np.asarray(box.upper, dtype=float))
    trimmed_edge = to_hex(darker_color(ITEM_COLORS[0]))
    for panel, fixed in zip(slice_axes, (2, 1, 0), strict=True):
        shown = tuple(index for index in range(3) if index != fixed)
        center = float(centers[fixed])
        for region, alpha, edge, width in (
            (grown, 0.2, ITEM_COLORS[0], 0.6),
            (trimmed, 0.4, trimmed_edge, 1.2),
        ):
            if region is None:
                continue
            filled = plot_region(
                panel,
                region,
                dimensions=shown,
                fixed_variables=np.array([center]),
                step_size=step_size,
                maximum_grid_points=maximum_grid_points,
                membership_batch_size=membership_batch_size,
                coarse_factor=coarse_factor,
                colors=ITEM_COLORS[0],
                alpha=alpha,
            )
            # The outline of the filled area, in the style of the two-coordinate figures.
            for collection in getattr(filled, "collections", ()) or (
                [filled] if isinstance(filled, Artist) else []
            ):
                collection.set_edgecolor(edge)
                collection.set_linewidth(width)
        global_fixed = int(dimensions[fixed])
        half = 0.05 * float(design_space.upper[global_fixed] - design_space.lower[global_fixed])
        for values, defaults in drawn_classes:
            near = np.abs(values[:, fixed] - center) <= half
            if not np.any(near):
                continue
            # Caller options first, then the slice: options of the surface view only (depth
            # shading, a third coordinate) are dropped, and per-sample arrays (colors, sizes,
            # line widths) follow the selected rows.
            settings = {
                key: value
                for key, value in _scatter_category_style(defaults, point_style).items()
                if key
                not in ("label", "depthshade", "depthshade_minalpha", "zs", "zdir", "axlim_clip")
            }
            # Only the per-sample properties of a scatter can hold one entry per sample, and
            # only an array with one entry per sample follows the slice. Numbers per sample
            # (sizes, opacities, line widths, antialiasing) and ``c`` (numbers to map or one
            # color per sample, as Matplotlib reads a ``c`` of the sample count) always do. A
            # color property keeps a single color, such as an RGB tuple whose length happens
            # to equal the sample count. A marker specification is never masked.
            per_sample = ("c", "s", "sizes", "alpha", "linewidths", "antialiaseds")
            color_properties = ("color", "facecolor", "facecolors", "edgecolor", "edgecolors")
            for key in per_sample + color_properties:
                setting = settings.get(key)
                if (
                    setting is not None
                    and not isinstance(setting, str)
                    and np.ndim(setting) >= 1
                    and len(setting) == len(values)
                    and not (key in color_properties and is_color_like(setting))
                ):
                    settings[key] = np.asarray(setting)[near]
            panel.scatter(values[near, shown[0]], values[near, shown[1]], **settings)
        first, second = (int(dimensions[index]) for index in shown)
        panel.set_xlim(design_space.lower[first], design_space.upper[first])
        panel.set_ylim(design_space.lower[second], design_space.upper[second])
        panel.set_xlabel(labels[shown[0]])
        panel.set_ylabel(labels[shown[1]])
        panel.set_box_aspect(1.0)
        for coordinate_axis in (panel.xaxis, panel.yaxis):
            coordinate_axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        panel.grid(visible=True, alpha=0.25)
        # A center within rounding noise of zero (a symmetric region) is written as 0.
        written = 0.0 if abs(center) <= 1e-9 * max(1.0, 20.0 * half) else center
        panel.set_title(
            f"slice at ${labels[fixed].strip('$')} = {_math_number(written)}$\n"
            f"samples within $\\pm {_math_number(half)}$ of it",
            fontsize=10.0,
        )


def plot_component_evolution(
    result: ComponentOptimizationResult,
    *,
    component_indices: Sequence[int] | None = None,
    iteration_indices: Sequence[int] | None = None,
    grid_style: str = "both",
    plot_title: bool = True,
    plot_legend: bool = True,
    layout: Literal["separate", "series"] = "separate",
    columns: int = 2,
    variable_names: Sequence[str] | None = None,
    plot_evaluated_points: bool = True,
    missing_evidence_policy: Literal["error", "partial"] = "error",
    acceptable_points_color: object = GOOD_COLOR,
    unacceptable_points_color: object = BAD_COLOR,
    scatter_point_size: float = 8.0,
    scatter_options: Mapping[str, Any] | None = None,
    initial_options: Mapping[str, Any] | None = None,
    grown_options: Mapping[str, Any] | None = None,
    trimmed_options: Mapping[str, Any] | None = None,
    step_size: float | None = None,
    maximum_grid_points: int | None = 2_000_000,
    membership_batch_size: int | None = 10_000,
    coarse_factor: int | None = None,
    reuse_trimmed_grid: bool = True,
    slice_panels: bool = True,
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
        Whether to add component index, optimization phase, and iteration number to
        each axes title. In the ``"series"`` layout, the component index becomes the figure
        title and each panel names its iteration and phase.
    plot_legend : bool
        Whether to add a legend identifying region states and any evaluated-point classes.
        In the ``"separate"`` layout, one and two coordinates place the axes at a fixed
        rectangle with the legend in a band above it, so the plot keeps its place and size in
        every figure; three coordinates put the legend in a second, empty axes right of the
        surface view, so such a figure holds that axes too (the plot axes come first), and
        their drawing notes in a caption below the figure. In the ``"series"`` layout, one legend
        above the panels names every state and sample class that any panel draws. The legend
        title states the rule of the acceptable label (the label that drives trimming) for the
        requirement space of the run.
    layout : {"separate", "series"}, default="separate"
        ``"separate"`` draws one figure per component and iteration, all with the same plot
        rectangle, for flipping through or saving one file per iteration. ``"series"`` draws
        one figure per component with one panel per selected iteration, in iteration order
        (small multiples), so the growth and trimming of the region can be compared at one
        glance. Choose a few iterations for it, for example the first, a middle, and the
        last one.
    columns : int, default=2
        Maximum number of panel columns in the ``"series"`` layout. A one-coordinate
        component always uses one column, because its panels are wide rows. Two columns keep
        a series of two- or three-coordinate panels within a text width of about 7 inches.
    variable_names : Sequence[str] | None
        Display labels aligned with the corresponding variable names entries.
    plot_evaluated_points : bool
        Whether to scatter retained evaluated samples. Acceptable samples are green dots.
        Not acceptable samples are red, split by the regions after trimming: outside the
        trimmed region of this component (crosses), inside it but excluded by the trimmed
        region of another component (open triangles), or inside every trimmed region (filled
        squares with a dark edge).
    missing_evidence_policy : {"error", "partial"}
        The function validates every selected record before creating figures. The default
        rejects missing requested region or sample evidence. ``"partial"``
        warns and plots the available evidence. Initial geometry is shown
        from the previous iteration when there is one; consolidation geometry
        before trimming is identified without claiming it was grown.
    acceptable_points_color : object
        A Matplotlib color, or a sequence with one color per acceptable sample of an
        iteration, in sample order.
    unacceptable_points_color : object
        A Matplotlib color, or a sequence with one color per not acceptable sample of an
        iteration, in sample order. Each class of not acceptable samples takes its part.
    scatter_point_size : float, default=8.0
        Scatter marker area in square points.
    scatter_options : Mapping[str, Any] | None
        Matplotlib keyword options for the scatter graphics.
    initial_options : Mapping[str, Any] | None
        Graphics properties for the initial candidate region. A grid key (``step_size``,
        ``maximum_grid_points``, ``membership_batch_size``, or ``coarse_factor``) raises
        ``TypeError`` before any figure is made; pass the keyword of this function instead.
        A slice key (``dimensions`` or ``fixed_variables``) also raises ``TypeError`` before
        any figure is made, because every figure shows all coordinates of the component.
    grown_options : Mapping[str, Any] | None
        Graphics properties for the grown candidate region. A grid key or a slice key raises
        ``TypeError``, as for ``initial_options``.
    trimmed_options : Mapping[str, Any] | None
        Graphics properties for the trimmed candidate region. A grid key or a slice key
        raises ``TypeError``, as for ``initial_options``.
    step_size : float | None
        Grid step of every drawn region, as a fraction of each plotted interval, in
        ``(0, 1]``. ``None`` selects the :func:`plot_region` default: 0.001 for one or two
        coordinates (1,002,001 grid nodes in two dimensions) and 0.01 for three coordinates
        (1,030,301 nodes). A larger step classifies fewer nodes, about ``step_size ** -k``
        for ``k`` coordinates, so the plot is faster. The tradeoff is resolution: features
        narrower than the step can be missed, and a curved boundary can move by up to one
        grid step. Affine boundaries stay exact away from vertices. Labels, result signals,
        and random streams do not change.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes of one region, default 2,000,000. A larger
        count raises ``ValueError``; increase ``step_size``. ``None`` removes the cap.
    membership_batch_size : int | None
        Positive maximum number of rows of one membership query, default 10,000. ``None``
        classifies every grid node in one query. It changes only time and memory.
    coarse_factor : int | None
        Optional coarse-to-fine classification of every two- and three-dimensional region,
        default ``None`` (every node); see :func:`plot_candidate_space_2d`. It can miss
        features narrower than ``coarse_factor`` grid steps.
    reuse_trimmed_grid : bool, default=True
        Whether a region state reuses the classified grid of the region drawn just before it
        when both are the same region object. The initial region of iteration ``k`` is the
        trimmed region of iteration ``k - 1``, which the figure before draws last, so
        consecutive iterations classify about one region in three less in two and three
        dimensions.
        The reuse assumes that ``classify`` returns the same result for the same region and
        points, as every built-in region does. Pass ``False`` for a region whose
        classification can change between calls.
    slice_panels : bool, default=True
        Whether a three-coordinate figure of the ``"separate"`` layout adds three
        two-dimensional slices below the surface view. Each slice fixes one coordinate at
        the center of the box around the trimmed region and draws the region before
        trimming (light fill) and after trimming (darker fill with outline). It shows the
        samples within 5 % of that coordinate's design-space range of the slice, in their
        classes. Samples drawn over surfaces can look inside a region they lie outside; a
        slice shows membership directly. Cost: six two-dimensional grids per figure, each
        with ``step_size`` (0.004 when ``step_size`` is ``None``: 63,001 nodes).
        ``False`` draws the surface view alone, as before.
    save_folder : str | Path | None
        Directory in which figures are saved; ``None`` disables saving.
    close_after_saving : bool
        Whether to close the figures after saving succeeds.
    save_options : Mapping[str, Any] | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`. Raster images have 200 dots
        per inch unless a ``"dpi"`` entry is given. Each figure also gets the
        editable figure file ``<name>.pickle.gz``
        (:func:`designoptpy.core.plotting.load_figure` opens it); a
        ``"pickle_file"`` entry set to False leaves it out.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.

    Returns
    -------
    tuple[Figure, ...]
        In the ``"separate"`` layout, one figure per selected component and iteration,
        ordered first by component and then by iteration. In the ``"series"`` layout, one
        figure per selected component; its axes are the panels in iteration order. Saved
        series figures are named ``Component<j>/Iterations``.

    Notes
    -----
    Each figure shows the region at the start of the iteration (a dashed outline), the region
    after growth or, in consolidation, before trimming (a light fill), the region after
    trimming (a darker fill), and the samples of the iteration. Two coordinates use a square
    axes box and three a cube, so equal design-space ranges get equal scales. Three
    coordinates show no region at the start, because a surface has no outline-only form;
    their samples are drawn over the surfaces, and the legend title says so. One coordinate
    draws each state as a row of intervals above three sample rows: acceptable, not
    acceptable outside the trimmed region, and not acceptable inside it. The rows name the
    states, so its legend lists only the sample classes.

    Enable region retention before optimization with
    ``ComponentSsoOptions(save_candidate_regions_before_trim=True,
    save_candidate_regions_after_trim=True)``.
    For evaluated points, also enable ``save_evaluated_samples`` and ``save_is_acceptable``.
    Standard compact traces omit this evidence. The plot cannot reconstruct discarded states.
    Retained regions and sample arrays use additional history storage.
    For geometry alone, retain spaces and set ``plot_evaluated_points=False``.
    The default missing-evidence policy checks all selected records before figure creation.

    Examples
    --------
    Prepare the inputs for :func:`designoptpy.sso.optimize_components`, then retain plot evidence::

        from designoptpy.sso import ComponentSsoOptions, optimize_components
        from designoptpy.sso.plotting import plot_component_evolution

        options = ComponentSsoOptions(
            save_candidate_regions_before_trim=True,
            save_candidate_regions_after_trim=True,
            save_evaluated_samples=True,
            save_is_acceptable=True,
        )
        result = optimize_components(
            evaluator, initial_design, design_space, component_layout, options=options
        )
        figures = plot_component_evolution(result)

    For a geometry-only history, retain only the two candidate-region snapshots when running
    optimization, then call ``plot_component_evolution(result, plot_evaluated_points=False)``.
    For a quick overview of many iterations, pass a coarser grid, for example
    ``plot_component_evolution(result, step_size=0.004)``: each two-dimensional region then
    classifies 63,001 grid nodes instead of 1,002,001.
    """

    if grid_style not in {"major", "minor", "both"}:
        raise ValueError("grid_style must be major, minor, or both")
    if not np.isfinite(scatter_point_size) or scatter_point_size <= 0:
        raise ValueError("scatter_point_size must be finite and positive")
    if missing_evidence_policy not in {"error", "partial"}:
        raise ValueError("missing_evidence_policy must be error or partial")
    if not isinstance(reuse_trimmed_grid, bool):
        raise TypeError("reuse_trimmed_grid must be bool")
    if layout not in {"separate", "series"}:
        raise ValueError("layout must be separate or series")
    if isinstance(columns, bool) or not isinstance(columns, int) or columns <= 0:
        raise ValueError("columns must be a positive integer")
    # The grid controls are keywords of this function, so a state option mapping holds only
    # graphics properties. A grid key there is an input error for every region dimension.
    # A slice key is an input error too. The axes, limits, and labels of every figure show
    # all component coordinates in component order, so a slice would be drawn on wrong axes.
    grid_keys = {"step_size", "maximum_grid_points", "membership_batch_size", "coarse_factor"}
    slice_keys = {"dimensions", "fixed_variables"}
    for option_name, supplied_options in (
        ("initial_options", initial_options),
        ("grown_options", grown_options),
        ("trimmed_options", trimmed_options),
    ):
        misplaced = sorted(grid_keys.intersection(supplied_options or {}))
        if misplaced:
            raise TypeError(
                f"{option_name} must not contain the grid keys {misplaced}; pass them as "
                "keywords of plot_component_evolution"
            )
        misplaced = sorted(slice_keys.intersection(supplied_options or {}))
        if misplaced:
            raise TypeError(
                f"{option_name} must not contain the slice keys {misplaced}; "
                "plot_component_evolution draws every coordinate of the component"
            )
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
            acceptable = record.is_acceptable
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
                tuple(f"$x_{{{index + 1}}}$" for index in dimensions)
                if variable_names is None
                else tuple(variable_names[index] for index in dimensions)
            )
            # The region drawn last and its classified grid record.
            previous_drawn: tuple[CandidateRegion, object] | None = None
            # The sample classes use the acceptable label, which drives trimming; the legend
            # states its rule, because it differs from "good" in some requirement spaces.
            space = RequirementSpace.parse(result.options.requirement_space)
            # The rule in plain words, from the requirement space of the run (Omega0 to Omega3).
            acceptable_note = (
                "acceptable (the label that drives trimming): "
                + {
                    RequirementSpace.OMEGA_0: "meets every performance requirement",
                    RequirementSpace.OMEGA_1: "meets every performance and feasibility requirement",
                    RequirementSpace.OMEGA_2: "meets every performance requirement",
                    RequirementSpace.OMEGA_3: (
                        "meets every performance requirement, or is infeasible"
                    ),
                }[space]
            )
            subplot = {"projection": "3d"} if count == 3 else {}
            series = layout == "series"
            if series and not iterations:
                continue
            # The keys of every panel of a series, by legend text, in drawing order.
            series_region_keys: dict[str, Artist] = {}
            series_point_keys: dict[str, Artist] = {}
            series_axes: list[Axes] = []
            legend_cell = False
            if series:
                # Small multiples: one panel per iteration, row by row. Wide one-coordinate
                # panels stack in one column. Each panel keeps the square (or cubic) box of
                # the separate figures, so shapes compare across panels.
                grid_columns = 1 if count == 1 else min(columns, len(iterations))
                grid_rows = -(-len(iterations) // grid_columns)
                panel_width, panel_height = {1: (7.6, 3.1), 2: (3.05, 2.75), 3: (3.8, 3.5)}[count]
                # Cube panels leave an empty last cell when the iterations do not fill the
                # grid. The legend then takes that cell instead of a band above the panels.
                legend_cell = plot_legend and count == 3 and len(iterations) % grid_columns != 0
                with plt.rc_context(figure_style()):
                    figure = plt.figure(
                        figsize=(
                            panel_width * grid_columns + 0.3,
                            panel_height * grid_rows
                            + (1.5 if plot_legend and not legend_cell else 0.5),
                        )
                    )
                    series_axes = [
                        figure.add_subplot(grid_rows, grid_columns, position + 1, **subplot)
                        for position in range(len(iterations))
                    ]
                owned_figures.append(figure)
            for position, iteration in enumerate(iterations):
                record = result.iterations[iteration]
                if series:
                    axes = series_axes[position]
                else:
                    # The figure and its axes take the shared DesignOptPy style when created.
                    # One and two coordinates place the axes at a fixed rectangle, in inches,
                    # with the legend in a band above it: the plot has the same place and size
                    # in every figure of a series, whatever its legend and row names need.
                    # Three coordinates keep the legend in an empty axes right of the surface
                    # view, where the cube leaves room; the legend stays out of the layout there.
                    sliced = count == 3 and slice_panels
                    legend_right = plot_legend and count == 3
                    with plt.rc_context(figure_style()):
                        if count in (1, 2):
                            # Width, height, then the axes left, bottom, width, height (inches).
                            size, frame = _EVOLUTION_FRAMES[count]
                            if not plot_legend:
                                # Without a legend, the band above the axes is not needed.
                                size = (size[0], size[1] - _EVOLUTION_LEGEND_BAND[count])
                            figure = plt.figure(figsize=size, layout="none")
                            axes = figure.add_axes(
                                (
                                    frame[0] / size[0],
                                    frame[1] / size[1],
                                    frame[2] / size[0],
                                    frame[3] / size[1],
                                )
                            )
                            slice_axes = []
                        else:
                            figure = plt.figure(
                                # About the text width of a report page: the cube, the
                                # legend beside it, and a row of three slices below.
                                figsize=(
                                    8.0 if legend_right or sliced else 5.0,
                                    4.4 + (3.0 if sliced else 0.0),
                                )
                            )
                    if count == 3:
                        with plt.rc_context(figure_style()):
                            # With slices, a second row of three square panels lies below.
                            outer = figure.add_gridspec(
                                2 if sliced else 1, 1, height_ratios=(4.4, 3.0) if sliced else None
                            )
                            if legend_right:
                                grid = outer[0].subgridspec(1, 2, width_ratios=(1.0, 1.0))
                                axes = figure.add_subplot(grid[0], **subplot)
                                legend_axes = figure.add_subplot(grid[1])
                                legend_axes.axis("off")
                            else:
                                axes = figure.add_subplot(outer[0], **subplot)
                            slice_axes = (
                                [
                                    figure.add_subplot(outer[1].subgridspec(1, 3)[panel])
                                    for panel in range(3)
                                ]
                                if sliced
                                else []
                            )
                    owned_figures.append(figure)
                if count == 3:
                    # Draw in the order of the artists (regions, then samples), so the
                    # translucent surfaces do not cover the samples.
                    cast(Any, axes).computed_zorder = False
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
                # The region before this iteration is a dashed grey outline, the grown region a
                # light fill with a hairline, and the trimmed region a darker fill with a solid
                # outline, so the three states stay apart where they overlap.
                # The trimmed fill stays light enough for red sample marks on it to keep contrast.
                state_fill = {"initial": 0.0, "grown": 0.2, "before trim": 0.2, "trimmed": 0.32}
                trimmed_edge = to_hex(darker_color(ITEM_COLORS[0]))
                state_line = {
                    # A mid grey and a thin dash: the start region is context, so it gives
                    # way to the result outlines where they meet.
                    "initial": (_PHASE_EDGE_COLOR, 1.0, "--"),
                    "grown": (ITEM_COLORS[0], 0.6, "-"),
                    "before trim": (ITEM_COLORS[0], 0.6, "-"),
                    "trimmed": (trimmed_edge, 1.2, "-"),
                }
                # The classified record of each drawn two- or three-dimensional state, and the
                # drawn artist of every state (the legend keys copy these artists).
                drawn: dict[str, object] = {}
                state_artists: dict[str, Artist] = {}
                # One coordinate: each state gets its own row above two sample rows (acceptable
                # and not acceptable), so intervals and samples do not hide each other.
                state_row = {"initial": 5.0, "grown": 4.0, "before trim": 4.0, "trimmed": 3.0}
                row_style: dict[str, dict[str, Any]] = {
                    "initial": {"color": _PHASE_EDGE_COLOR, "linestyle": "--", "linewidth": 1.2},
                    "grown": {"color": to_rgba(ITEM_COLORS[0], 0.45), "linewidth": 6.0},
                    "before trim": {"color": to_rgba(ITEM_COLORS[0], 0.45), "linewidth": 6.0},
                    "trimmed": {"color": trimmed_edge, "linewidth": 6.0},
                }
                for name, regions, supplied in states:
                    # A three-dimensional surface has no outline-only form, so the region at
                    # the start, an outline in fewer dimensions, is not drawn there.
                    if regions is None or (name == "initial" and count == 3):
                        continue
                    region = cast(CandidateRegion, regions[component])
                    dimension = region.bounds.dimension
                    style: dict[str, Any] = (
                        {"alpha": state_fill[name]}
                        if dimension in (2, 3)
                        else {
                            **row_style[name],
                            "solid_capstyle": "butt",
                            "y_value": state_row[name],
                        }
                    )
                    style.update({} if supplied is None else dict(supplied))
                    style.setdefault("label", name)
                    if dimension not in (2, 3):
                        lines = plot_region(
                            axes,
                            region,
                            step_size=step_size,
                            maximum_grid_points=maximum_grid_points,
                            membership_batch_size=membership_batch_size,
                            coarse_factor=coarse_factor,
                            **style,
                        )
                        if isinstance(lines, tuple) and lines:
                            state_artists[name] = cast(Artist, lines[0])
                        continue
                    # The two steps of plot_region: classify the grid, then draw the record.
                    # The default steps are those of plot_region.
                    sampled: object
                    if (
                        reuse_trimmed_grid
                        and previous_drawn is not None
                        and previous_drawn[0] is region
                    ):
                        sampled = previous_drawn[1]
                    elif dimension == 2:
                        sampled = _sample_slice_2d(
                            region,
                            0.001 if step_size is None else step_size,
                            None,
                            None,
                            maximum_grid_points,
                            membership_batch_size,
                            coarse_factor,
                        )
                    else:
                        sampled = _sample_slice_3d(
                            region,
                            0.01 if step_size is None else step_size,
                            None,
                            None,
                            maximum_grid_points,
                            membership_batch_size,
                            coarse_factor,
                        )
                    if dimension == 2:
                        fill_style = dict(style)
                        if not any(key in style for key in ("colors", "color", "cmap")):
                            fill_style["colors"] = ITEM_COLORS[0]
                        filled = _draw_slice_2d(axes, cast(_SampledSlice2D, sampled), fill_style)
                        if isinstance(filled, Artist):
                            state_artists[name] = filled
                        sampled_slice = cast(_SampledSlice2D, sampled)
                        if sampled_slice is not None:
                            x_padded, y_padded, padded, _ = sampled_slice
                            line_color, line_width, line_style = state_line[name]
                            axes.contour(
                                x_padded,
                                y_padded,
                                padded,
                                levels=[0.0],
                                colors=[line_color],
                                linewidths=line_width,
                                linestyles=line_style,
                            )
                    else:
                        surface = _draw_slice_3d(
                            axes, cast(tuple[FloatArray, IntArray], sampled), style
                        )
                        if cast(tuple[FloatArray, IntArray], sampled)[1].shape[0]:
                            state_artists[name] = surface
                    previous_drawn = (region, sampled)
                    drawn[name] = sampled
                acceptable = record.is_acceptable
                point_keys: list[PathCollection] = []
                # The drawn sample classes, for the slice panels: rows and scatter defaults.
                drawn_classes: list[tuple[FloatArray, dict[str, Any]]] = []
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
                    # Acceptable samples are green dots and the others red crosses, so the two
                    # stay apart also without color. Acceptability belongs to the whole design:
                    # a not acceptable sample can lie inside the region of this component while
                    # the region of another component excludes it. The regions after trimming
                    # sort the not acceptable samples into these cases.
                    bad = ~acceptable
                    after_trim = record.candidate_regions_after_trim
                    # The three classes of not acceptable samples differ in marker shape, so
                    # they stay apart also without color and at a small print size.
                    # Each entry: rows, the class they belong to (for a color sequence), the
                    # color, the label, and the marker.
                    point_classes: list[tuple[BoolArray, BoolArray, object, str, str]] = [
                        (acceptable, acceptable, acceptable_points_color, "acceptable sample", "o")
                    ]
                    if after_trim is None:
                        point_classes.append(
                            (bad, bad, unacceptable_points_color, "not acceptable sample", "x")
                        )
                    else:
                        inside_here = np.asarray(
                            cast(CandidateRegion, after_trim[component])
                            .classify(samples)
                            .is_inside,
                            dtype=bool,
                        )
                        inside_every = inside_here.copy()
                        for other, other_dimensions in enumerate(result.component_indices):
                            if other != component:
                                inside_every &= np.asarray(
                                    cast(CandidateRegion, after_trim[other])
                                    .classify(record.evaluated_samples[:, other_dimensions])
                                    .is_inside,
                                    dtype=bool,
                                )
                        point_classes.extend(
                            (
                                (
                                    bad & ~inside_here,
                                    bad,
                                    unacceptable_points_color,
                                    "not acceptable, outside the trimmed region",
                                    "x",
                                ),
                                (
                                    bad & inside_here & ~inside_every,
                                    bad,
                                    unacceptable_points_color,
                                    # Inside this trimmed region but not acceptable:
                                    # another component excludes it.
                                    "not acceptable, inside the trimmed region,\n"
                                    "excluded by another component",
                                    "^",
                                ),
                                (
                                    bad & inside_every,
                                    bad,
                                    unacceptable_points_color,
                                    "not acceptable, inside every trimmed region",
                                    "s",
                                ),
                            )
                        )
                    for mask, group, color, name, marker in point_classes:
                        values = samples[mask]
                        if values.size == 0:
                            continue
                        if is_color_like(color):
                            colors = np.asarray([to_rgba(cast(Any, color))])
                        else:
                            # One color per sample of the class, in sample order.
                            sequence = [to_rgba(item) for item in cast(Sequence[Any], color)]
                            if len(sequence) != int(np.sum(group)):
                                plt.close(figure)
                                raise ValueError(
                                    "a point color sequence needs one color per sample of its class"
                                )
                            colors = np.asarray(sequence)[mask[group]]
                        point_defaults: dict[str, Any] = {
                            "s": scatter_point_size * (1.0 if marker in "ox" else 1.6),
                            "marker": marker,
                            "linewidths": {"s": 0.8, "^": 1.0}.get(marker, 1.2),
                            "zorder": 3,
                            "label": name,
                        }
                        if marker == "^":
                            # An open triangle: unlike a plus sign, it stays apart from the
                            # cross also at a small print size.
                            point_defaults.update({"facecolors": "none", "edgecolors": colors})
                        else:
                            point_defaults["c"] = colors
                        if marker == "s":
                            point_defaults["edgecolors"] = np.asarray(
                                [darker_color(to_hex(row)) for row in colors]
                            )
                        if marker != "o":
                            # A thin white edge keeps the red marks visible on the blue fills.
                            point_defaults["path_effects"] = [
                                patheffects.withStroke(linewidth=2.6, foreground="white")
                            ]
                        drawn_classes.append((values, dict(point_defaults)))
                        # Caller options win; a caller color replaces the default colors.
                        point_settings = _scatter_category_style(point_defaults, point_style)
                        if count == 3:
                            # Depth shading would fade the samples behind the region.
                            point_settings.setdefault("depthshade", False)
                        if count == 1:
                            point_keys.append(
                                axes.scatter(
                                    values[:, 0],
                                    # Acceptable samples, then the not acceptable ones
                                    # outside the trimmed region, then those inside it
                                    # (excluded by another component, or in every region).
                                    np.full(values.shape[0], {"o": 2.0, "x": 1.0}.get(marker, 0.0)),
                                    **point_settings,
                                )
                            )
                        else:
                            point_keys.append(axes.scatter(*values.T, **point_settings))
                if not series and count == 3 and slice_panels:
                    _draw_evolution_slices(
                        slice_axes,
                        record,
                        component,
                        result.design_space,
                        dimensions,
                        labels,
                        drawn_classes,
                        point_style,
                        step_size=0.004 if step_size is None else step_size,
                        maximum_grid_points=maximum_grid_points,
                        membership_batch_size=membership_batch_size,
                        coarse_factor=coarse_factor,
                    )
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
                # A square (or cubic) axes box: equal design-space ranges get equal scales, so
                # region shapes are not stretched.
                if count == 2:
                    axes.set_box_aspect(1.0)
                elif count == 3:
                    # A slightly smaller cube keeps the tick labels inside the figure.
                    cast(Any, axes).set_box_aspect((1.0, 1.0, 1.0), zoom=0.9)
                if count == 1:
                    # The rows of a one-coordinate figure are named on the vertical axis.
                    # The sample rows name their counts, which overlapping markers hide.
                    # Counts only from retained samples and labels: a record without them has
                    # no count, not a count of zero.
                    counted = (
                        plot_evaluated_points
                        and record.is_acceptable is not None
                        and record.evaluated_samples is not None
                    )
                    # Without the trimmed regions, the membership of a not acceptable sample is
                    # unknown: its row says so, and the inside row has no count.
                    membership_known = record.candidate_regions_after_trim is not None
                    # Samples per row, from the drawn classes (by their mark).
                    row_counts = {"o": 0, "x": 0, "inside": 0}
                    for values, defaults in drawn_classes:
                        mark = str(defaults["marker"])
                        row_counts[mark if mark in row_counts else "inside"] += len(values)
                    row_names = {
                        key: name
                        + (
                            f" ($n = {row_counts[key]}$)"
                            if counted and (membership_known or key != "inside")
                            else ""
                        )
                        for key, name in (
                            ("inside", "not acceptable,\ninside the trimmed region"),
                            (
                                "x",
                                "not acceptable,\noutside the trimmed region"
                                if membership_known
                                else "not acceptable,\ntrimmed region not retained",
                            ),
                            ("o", "acceptable"),
                        )
                    }
                    axes.set_yticks(
                        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                        [
                            row_names["inside"],
                            row_names["x"],
                            row_names["o"],
                            "after trimming",
                            "after growth,\nbefore trimming"
                            if record.phase is OptimizationPhase.EXPLORATION
                            else "before trimming",
                            "at the start",
                        ],
                    )
                    axes.set_ylim(-0.6, 5.6)
                    if iteration == 0:
                        # The first iteration starts from the initial design, not a region.
                        low, high = axes.get_xlim()
                        # A text takes the font of the settings active when it is created.
                        with plt.rc_context(figure_style()):
                            axes.text(
                                0.5 * (low + high),
                                5.0,
                                "no region before the first iteration",
                                ha="center",
                                va="center",
                                fontsize=10.0,
                                color=NEUTRAL_COLOR,
                            )
                elif count == 3:
                    # At most four tick intervals with round steps per axis keep the tick
                    # labels of the cube apart.
                    for coordinate_axis in (axes.xaxis, axes.yaxis, cast(Any, axes).zaxis):
                        coordinate_axis.set_major_locator(
                            MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
                        )
                axes.grid(
                    visible=True,
                    which=cast(Literal["major", "minor", "both"], grid_style),
                    alpha=0.25,
                    axis="x" if count == 1 else "both",
                )
                if series and count == 1 and position < len(iterations) - 1:
                    # Stacked one-coordinate panels share the scale; the bottom one labels it.
                    axes.tick_params(labelbottom=False)
                    axes.set_xlabel("")
                if series and count == 2:
                    # Panels of one series share both scales: only the left column names the
                    # vertical axis and only the panels without one below name the horizontal
                    # axis, so the panels can sit closer together.
                    if position % grid_columns:
                        axes.tick_params(labelleft=False)
                        axes.set_ylabel("")
                    if position + grid_columns < len(iterations):
                        axes.tick_params(labelbottom=False)
                        axes.set_xlabel("")
                if plot_title:
                    # One-based numbers, as in the metric views (component 1 is index 0). A
                    # series names the component once, in the legend title.
                    axes.set_title(
                        f"iteration $k = {iteration + 1}$, {record.phase.value}"
                        if series
                        else f"component {component + 1}, iteration $k = {iteration + 1}$, "
                        f"{record.phase.value}",
                        fontsize=12.0,
                    )
                if plot_legend:
                    # Filled regions have no legend handle of their own, so keys stand in. The
                    # keys list the region states in time order, then the sample classes.
                    # Keys only for the drawn states, copied from the drawn artists. Each entry:
                    # key artist and its text.
                    region_keys: list[tuple[Artist, str]] = []
                    grown_name = (
                        "grown" if record.phase is OptimizationPhase.EXPLORATION else "before trim"
                    )
                    # Equal classified grids show no change at the drawing grid: the grown
                    # region then lies hidden under the trimmed one, so its key gives way to a
                    # note. A change narrower than the grid can remain.
                    unchanged = (
                        grown_name in drawn
                        and "trimmed" in drawn
                        and _same_drawing(drawn[grown_name], drawn["trimmed"])
                    )
                    # In exploration the region before trimming is the grown region. A series
                    # names it one way for every panel, so its legend has one key for it.
                    grown_label = (
                        "region after growth\n(before trimming)"
                        if record.phase is OptimizationPhase.EXPLORATION and not series
                        else "region before trimming"
                    )
                    # A series legend serves every panel, so it carries no note of one panel. The
                    # note takes a second line, so the legend keeps inside the figure width.
                    trimmed_label = "region after trimming" + (
                        "\n(trimming removed nothing visible)" if unchanged and not series else ""
                    )
                    # One coordinate: the rows name the region states, so the legend lists only
                    # the sample classes.
                    if count != 1:
                        # Without growth (consolidation), the start region is the region
                        # before trimming: its outline lies under that one, so it gets no key
                        # of its own, and the before-trimming key names both.
                        start_hidden = (
                            "initial" in drawn
                            and grown_name in drawn
                            and _same_drawing(drawn["initial"], drawn[grown_name])
                            and not series
                        )
                        if start_hidden:
                            grown_label = "region at the start\nand before trimming"
                        if "initial" in state_artists and count == 2 and not start_hidden:
                            # The start region is a dashed grey outline.
                            region_keys.append(
                                (
                                    Line2D(
                                        [],
                                        [],
                                        color=_PHASE_EDGE_COLOR,
                                        linestyle="--",
                                        linewidth=1.0,
                                    ),
                                    "region at the start",
                                )
                            )
                        elif iteration == 0 and count == 2:
                            # The first iteration starts from the initial design, not a
                            # region. As in a one-coordinate figure, the plot says so where
                            # the start region would be drawn; a legend row without a key
                            # would read as a missing swatch.
                            with plt.rc_context(figure_style()):
                                axes.text(
                                    0.5,
                                    0.96,
                                    "no region before the first iteration",
                                    transform=axes.transAxes,
                                    ha="center",
                                    va="top",
                                    fontsize=10.0,
                                    color=NEUTRAL_COLOR,
                                )
                        # A fill key shows the color its region takes on white: the drawn fills
                        # stacked in drawing order (by zorder, then drawing sequence). The
                        # trimmed region lies in the grown one, so its key stacks every fill;
                        # the grown key stacks every fill except the trimmed one.
                        fill_layers = sorted(
                            (
                                state_artists[state]
                                for state in ("initial", grown_name, "trimmed")
                                if state in state_artists
                            ),
                            key=lambda layer: layer.get_zorder(),
                        )
                        if grown_name in state_artists and not unchanged:
                            region_keys.append(
                                (
                                    Patch(
                                        facecolor=_stacked_fill_color(
                                            [
                                                layer
                                                for layer in fill_layers
                                                if layer is not state_artists.get("trimmed")
                                            ]
                                        ),
                                        edgecolor=ITEM_COLORS[0] if count == 2 else "none",
                                        linewidth=0.6,
                                    ),
                                    grown_label,
                                )
                            )
                        if "trimmed" in state_artists:
                            region_keys.append(
                                (
                                    Patch(
                                        facecolor=_stacked_fill_color(fill_layers),
                                        edgecolor=trimmed_edge if count == 2 else "none",
                                        linewidth=1.2,
                                    ),
                                    trimmed_label,
                                )
                            )
                    if series:
                        # The series legend is made after the last panel from these keys.
                        for key, key_text in region_keys:
                            series_region_keys.setdefault(key_text, key)
                        for point_key in point_keys:
                            series_point_keys.setdefault(str(point_key.get_label()), point_key)
                        continue
                    # The legend is created in the shared style too, so its font does not
                    # depend on the settings of the caller.
                    with plt.rc_context(figure_style()):
                        if count == 3:
                            legend = legend_axes.legend(
                                [key for key, _ in region_keys] + list(point_keys),
                                [text for _, text in region_keys]
                                + [str(key.get_label()) for key in point_keys],
                                loc="upper left",
                                borderaxespad=0.0,
                                frameon=False,
                                title=acceptable_note.replace(": ", ":\n", 1),
                                # The title has the size of the entries, in every
                                # evolution figure.
                                title_fontsize=plt.rcParams["legend.fontsize"],
                                alignment="left",
                            )
                            legend.set_in_layout(False)
                            # A surface view states what it leaves out and how it draws
                            # samples: one note per line, in a caption block below.
                            # Before the first iteration no region exists at all.
                            surface_notes = (
                                ("no region before the first iteration", *_SURFACE_NOTES[1:])
                                if iteration == 0
                                else _SURFACE_NOTES
                            ) + (_SLICE_NOTE if sliced else ())
                            figure.legend(
                                [Line2D([], [], linestyle="none")] * len(surface_notes),
                                list(surface_notes),
                                loc="outside lower left",
                                frameon=False,
                                borderpad=0.1,
                                handlelength=0.0,
                                handletextpad=0.0,
                                labelspacing=0.25,
                                fontsize=10.0,
                                labelcolor=NEUTRAL_COLOR,
                            )
                        else:
                            # Two columns, regions left and samples right, each padded to a
                            # fixed number of rows with empty entries: the band above the axes
                            # has the same height in every figure, so the axes do not move.
                            rows = 4 if count == 2 else 2
                            region_column = list(region_keys)[:rows]
                            point_column = [(key, str(key.get_label())) for key in point_keys][
                                : 2 * rows - len(region_column)
                            ]
                            empty = (Line2D([], [], linestyle="none"), "")
                            entries = (
                                region_column
                                + [empty] * (rows - len(region_column))
                                + point_column
                                + [empty] * (rows - len(point_column))
                                if region_column
                                else point_column + [empty] * (2 * rows - len(point_column))
                            )
                            legend = figure.legend(
                                [key for key, _ in entries],
                                [entry_text for _, entry_text in entries],
                                # Anchored at the left margin of the figure, so the legend
                                # keeps its place in every figure of a series.
                                loc="upper left",
                                bbox_to_anchor=(0.1 / figure.get_figwidth(), 1.0),
                                ncols=2,
                                frameon=False,
                                title=acceptable_note,
                                title_fontsize=plt.rcParams["legend.fontsize"],
                                alignment="left",
                                borderpad=0.3,
                            )
                    for handle in legend.legend_handles:
                        if isinstance(handle, PathCollection):
                            handle.set_sizes([30.0])
                if series:
                    continue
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
            if series:
                # The title and the legend of the series, in the shared style. The region keys
                # come in time order, then the sample classes, as in a separate figure.
                state_order = (
                    "region at the start",
                    "region after growth",
                    "region before trimming",
                    "region after trimming",
                )
                region_texts = sorted(
                    series_region_keys,
                    key=lambda key_text: next(
                        (
                            position
                            for position, name in enumerate(state_order)
                            if key_text.startswith(name)
                        ),
                        len(state_order),
                    ),
                )
                handles = [series_region_keys[key_text] for key_text in region_texts] + list(
                    series_point_keys.values()
                )
                texts = region_texts + list(series_point_keys)
                with plt.rc_context(figure_style()):
                    # The legend title names the component (a figure title would overlap a
                    # legend above the axes) and, for surfaces, the drawing convention.
                    title_lines = [f"component {component + 1}"] if plot_title else []
                    title_lines.append(acceptable_note)
                    if plot_legend and handles and legend_cell:
                        # The legend fills the empty last cell of the grid, in one column.
                        cell = figure.add_subplot(grid_rows, grid_columns, grid_rows * grid_columns)
                        cell.set_axis_off()
                        # The title lines wrap to the cell width, and the legend stays out of
                        # the layout, so it cannot shrink the panels.
                        cell_legend = cell.legend(
                            handles,
                            texts,
                            loc="center left",
                            borderaxespad=0.0,
                            frameon=False,
                            # Line breaks at the colon of the acceptable rule, as in a
                            # separate three-coordinate figure.
                            title="\n".join(line.replace(": ", ":\n", 1) for line in title_lines),
                            title_fontsize=plt.rcParams["legend.fontsize"],
                            alignment="left",
                        )
                        cell_legend.set_in_layout(False)
                        for cell_handle in cell_legend.legend_handles:
                            if isinstance(cell_handle, PathCollection):
                                cell_handle.set_sizes([30.0])
                    elif plot_legend and handles:
                        _fitted_figure_legend(
                            figure,
                            handles,
                            texts,
                            maximum_columns=2,
                            title="\n".join(title_lines) or None,
                        )
                    elif title_lines:
                        # Without a legend, the same lines are the figure title.
                        figure.suptitle("\n".join(title_lines), fontsize=12.0)
                    if count == 3:
                        # The drawing notes of surfaces: a caption below, as in a separate
                        # three-coordinate figure.
                        figure.legend(
                            [Line2D([], [], linestyle="none")] * len(_SURFACE_NOTES),
                            list(_SURFACE_NOTES),
                            loc="outside lower left",
                            frameon=False,
                            borderpad=0.1,
                            handlelength=0.0,
                            handletextpad=0.0,
                            labelspacing=0.25,
                            fontsize=10.0,
                            labelcolor=NEUTRAL_COLOR,
                        )
                if figure_formatter is not None:
                    figure_formatter(figure)
                _retain_figure(
                    figures,
                    figure,
                    folder,
                    f"Component{component}/Iterations",
                    close_after_saving,
                    save_style,
                )
    except BaseException:
        for owned in owned_figures:
            plt.close(owned)
        raise
    return tuple(figures)
