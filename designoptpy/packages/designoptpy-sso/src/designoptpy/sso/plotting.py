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
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import LinearSegmentedColormap, is_color_like, to_hex, to_rgba
from matplotlib.container import Container
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import ArrayLike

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
from designoptpy.core.plotting.colors import color_palette_tol
from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    ITEM_COLORS,
    NEUTRAL_COLOR,
    darker_color,
    figure_style,
)
from designoptpy.core.validation import validate_integer
from designoptpy.sso.box_plotting import plot_box as plot_box
from designoptpy.sso.box_plotting import plot_intervals as plot_intervals

from ._component_orchestration import postprocess_components
from ._figure_export import _retain_figure
from .box import postprocess_box
from .evaluation import MappingEvaluator
from .models import (
    BoxOptimizationResult,
    BoxRunMetrics,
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
    sampling_method : Callable[..., object] | None
        Optional projection sampler, called as
        ``sampling_method(projection_box, number_samples, rng, **sampling_options)``.
        It must return a finite real ``(number_samples, n_variables)`` array inside
        ``projection_box``. ``None`` selects uniform sampling.
    sampling_options : Mapping[str, object] | None
        Keyword options forwarded only to the configured sampler.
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
        Tradeoffs: with ``marker_colors_criterion="random"``, the marker draws follow all
        sample draws, so the random stream and the markers change. With the default
        ``"worst"`` and a sampler that only draws from ``rng``, the samples stay the same.
        The retained metadata of a pair is a row slice of the combined evaluation: known
        numeric arrays are sliced, and ``source_row_indices`` gives the rows of the combined
        batch. ``source_evaluation_metadata`` is one read-only record whose ``metadata``
        field holds the combined metadata. Every pair refers to the same record, so the
        combined metadata is retained once. The rows of all pairs are in memory at once.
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
            generator,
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
                generator,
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
    ``facecolors`` when ``c`` is given. A caller color option therefore removes the default
    ``c``, so that the caller's color applies.
    """
    caller = {} if options is None else dict(options)
    style = {**defaults, **caller}
    if "c" not in caller and any(name in caller for name in ("color", "facecolor", "facecolors")):
        style.pop("c", None)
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
        the sequence, uses ``"requirement <index>"``.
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
        the default label.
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

    1. Gray circles are physically infeasible rows: their physical feasibility label is
       False.
    2. Requirement-colored crosses (red by default) are rows whose ``requirement_violated``
       index is k. A model-rejected row has index 0, so it never appears here.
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
    set. The legend reads "Valid design" when the problem has physical feasibility requirements,
    and "Good design" when no physical feasibility requirements exist. Compact storage
    retains this requirement layout even when it drops raw deficit arrays. An unknown
    layout uses "Valid design" because the category always requires both labels.
    Under default Omega2, a performance-good but infeasible row is acceptable and not
    useful; this renderer shows it with the gray points. Requirement-space rules combine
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
    valid_label = "Valid design" if physical_required else "Good design"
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
    bad_defaults = {"s": 24 * density, "marker": "x", "linewidths": 0.5 + 0.5 * density}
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

    scatter(
        infeasible,
        _scatter_category_style(
            {"c": "0.6", "s": 24 * density, "marker": "o", "label": "physically infeasible"},
            infeasible_options,
        ),
    )
    violated = projection.requirement_violated
    for requirement in range(1, int(np.max(violated, initial=0)) + 1):
        color = colors[min(requirement - 1, len(colors) - 1)]
        label = (
            labels[requirement - 1] if requirement <= len(labels) else f"requirement {requirement}"
        )
        scatter(
            violated == requirement,
            _scatter_category_style(
                {"c": [to_rgba(cast(Any, color))], "label": label, **bad_defaults}, bad_options
            ),
        )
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
        The option requires a row-independent evaluator and changes the random stream of
        the ``"random"`` marker criterion.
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
        Keyword options forwarded only to the configured sampler.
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
        not forwarded to :meth:`Figure.savefig`.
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
                    if label in ("Valid design", "Good design")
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
            if keys:
                legend = target_figure.legend(
                    keys,
                    texts,
                    loc="outside upper center",
                    ncols=min(len(keys), 4 if grid_columns > 1 else 2),
                    frameon=False,
                    title=legend_title,
                )
                # Legend markers at a readable size, whatever the density of the panels.
                for legend_handle in legend.legend_handles:
                    if isinstance(legend_handle, PathCollection):
                        legend_handle.set_sizes([30.0])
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


_BOX_TIME_STAGES: tuple[tuple[str, str], ...] = (
    ("adapt_growth_rate", "adapt growth rate"),
    ("grow", "grow"),
    ("generate", "generate samples"),
    ("evaluate", "evaluate"),
    ("label", "label"),
    ("count", "count labels"),
    ("measure", "measure"),
    ("trim", "trim"),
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
        Number to format, for example a duration in the display unit.

    Returns
    -------
    str
        Text such as ``"0.970"``, ``"4.25"``, or ``"195"``, so neighbouring labels show the same
        precision.
    """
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
        Text such as ``"0.466"`` or ``"2.37 \\times 10^{-5}"``. Magnitudes from 0.001 to below
        10 000 (and zero) keep the plain form; others use a power of ten, because Python's
        ``"2.37e-05"`` reads poorly in a figure.
    """
    if value == 0.0 or 1e-3 <= abs(value) < 1e4:
        return f"{value:.3g}"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


_AXES_POINTS = (340.0, 230.0)
"""Approximate axes size in points of a 6.4 by 4.8 inch metric figure, for placement estimates."""


def _to_points(axis: Axes, x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return approximate display positions in points for data coordinates of an axes.

    Parameters
    ----------
    axis : Axes
        Axes with final data limits.
    x, y : FloatArray
        Data coordinates.

    Returns
    -------
    tuple of FloatArray
        Horizontal and vertical positions in points from the lower-left axes corner,
        estimated for the axes size of a metric figure, so no drawn canvas is needed.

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
    width, height = _AXES_POINTS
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


def _add_direction_arrows(
    axis: Axes,
    x: FloatArray,
    y: FloatArray,
    exploration_end: int | None,
    shades: Sequence[float],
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
                "mutation_scale": 16,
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

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A number tries six positions around its point (the four diagonal ones and the two
    beside it, slightly lower); a callout tries twelve directions at 26, 42, and 58 points. Each
    label takes the position whose box lies farthest from the path (its points and
    segments) and from the boxes of the labels placed before it. A callout also scores its
    leader line, which must keep clear of other markers and of segments that do not end at
    its point, and should not lie on a major gridline. Distances are estimated in
    points for the axes of a 6.4 by 4.8 inch figure, so the choice does not depend on a
    drawn canvas. A position whose box leaves the axes is chosen only when no position fits
    inside. Each label has a white halo.
    """
    width, height = _AXES_POINTS
    finite = np.isfinite(x) & np.isfinite(y)
    points_x, points_y = _to_points(axis, x[finite], y[finite])
    # Major gridlines in points: a vertical or horizontal leader on one would look like a
    # highlighted gridline.
    x_low, x_high = sorted(axis.get_xlim())
    y_low, y_high = sorted(axis.get_ylim())
    x_ticks = np.asarray([tick for tick in axis.get_xticks() if x_low <= tick <= x_high])
    y_ticks = np.asarray([tick for tick in axis.get_yticks() if y_low <= tick <= y_high])
    grid_x = _to_points(axis, x_ticks, np.full(x_ticks.size, y_low))[0]
    grid_y = _to_points(axis, np.full(y_ticks.size, x_low), y_ticks)[1]
    # Boxes of the placed labels: center and half sizes, in points.
    placed: list[tuple[float, float, float, float]] = []
    near = (
        (6.0, 4.0, "left", "bottom"),
        (6.0, -4.0, "left", "top"),
        (-6.0, 4.0, "right", "bottom"),
        (-6.0, -4.0, "right", "top"),
        (8.0, -5.0, "left", "bottom"),
        (-8.0, -5.0, "right", "bottom"),
    )
    # Callouts: twelve directions at three leader lengths. A steep or vertical leader can
    # start at the middle or at either end of its text, so the text can stay inside the
    # axes near an edge.
    far = tuple(
        (reach * step_x, reach * step_y, horizontal, vertical)
        for reach in (26.0, 42.0, 58.0)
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
        anchor_x, anchor_y = _to_points(axis, np.asarray(x[index]), np.asarray(y[index]))
        # The label box: about 6 points per visible character, 9 or 10 points high.
        characters = sum(character not in "$\\{}" for character in text)
        half_width, half_height = 3.0 * characters + 1.0, 5.0 if leader else 4.5
        # Position of the point among the finite points, and the two segments that end at it.
        target = int(np.count_nonzero(finite[:index]))
        adjacent = [segment for segment in (target - 1, target) if 0 <= segment < points_x.size - 1]
        others = np.arange(points_x.size) != target
        best: tuple[float, float, float, str, str, float, float] | None = None
        for offset_x, offset_y, horizontal, vertical in far if leader else near:
            center_x = float(anchor_x) + offset_x
            center_x += {"left": half_width, "right": -half_width}.get(horizontal, 0.0)
            center_y = float(anchor_y) + offset_y
            center_y += {"bottom": half_height, "top": -half_height}.get(vertical, 0.0)
            # The box keeps clear of the path at its center, corners, and edge midpoints.
            samples = [
                (center_x + step_x * half_width, center_y + step_y * half_height)
                for step_x in (-1, 0, 1)
                for step_y in (-1, 0, 1)
            ]
            clearance = min(
                [
                    _clearance(sample_x, sample_y, points_x, points_y)
                    for sample_x, sample_y in samples
                ]
                + [
                    # The gap between two boxes (negative when they overlap).
                    max(
                        abs(center_x - other_x) - half_width - other_half_width,
                        abs(center_y - other_y) - half_height - other_half_height,
                    )
                    for other_x, other_y, other_half_width, other_half_height in placed
                ]
            )
            if leader and np.any(others):
                # A callout box is wide: it also keeps clear of every other marker disk
                # (about 3.5 points in radius), not only of the lines.
                box_gap = np.maximum(
                    np.abs(points_x[others] - center_x) - half_width,
                    np.abs(points_y[others] - center_y) - half_height,
                )
                clearance = min(clearance, float(box_gap.min()) - 3.5)
            if leader:
                # The leader runs from the text anchor (the box corner or edge nearest the
                # point) to the point. It must not cross a segment that does not end at the
                # point, or pass close to another marker (about 3.5 points in radius), or it
                # would seem to point there.
                leader_clearance = float("inf")
                for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
                    sample_x = float(anchor_x) + (1.0 - fraction) * offset_x
                    sample_y = float(anchor_y) + (1.0 - fraction) * offset_y
                    leader_clearance = min(
                        leader_clearance,
                        _clearance(sample_x, sample_y, points_x, points_y, skip=adjacent),
                    )
                    if np.any(others):
                        marker_gap = np.hypot(
                            points_x[others] - sample_x, points_y[others] - sample_y
                        )
                        leader_clearance = min(leader_clearance, float(marker_gap.min()) - 3.5)
                # Beyond 10 points, more room does not help a callout; a longer leader then
                # loses a little, so the shortest clear one wins.
                clearance = min(clearance, leader_clearance, 10.0) - 0.05 * (
                    float(np.hypot(offset_x, offset_y)) - 26.0
                )
                # A leader that crosses a segment or touches a marker is much worse than one
                # on a major gridline, which only looks like a highlighted gridline.
                if leader_clearance < 2.0:
                    clearance -= 20.0
                on_grid = (offset_x == 0.0 and bool(np.any(np.abs(grid_x - anchor_x) < 1.5))) or (
                    offset_y == 0.0 and bool(np.any(np.abs(grid_y - anchor_y) < 1.5))
                )
                if on_grid:
                    clearance -= 5.0
            inside = (
                half_width <= center_x <= width - half_width
                and half_height <= center_y <= height - half_height
            )
            if not inside:
                clearance -= 1000.0
            if best is None or clearance > best[0]:
                best = (clearance, offset_x, offset_y, horizontal, vertical, center_x, center_y)
        assert best is not None
        _, offset_x, offset_y, horizontal, vertical, center_x, center_y = best
        axis.annotate(
            text,
            xy=(float(x[index]), float(y[index])),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha=horizontal,
            va=vertical,
            fontsize=10.5 if leader else 10.0,
            color="#222222",
            zorder=5,
            # A white halo keeps the label readable where it meets a line.
            path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")],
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
                    "shrinkB": 3.0,
                }
                if leader
                else None
            ),
        )
        placed.append((center_x, center_y, half_width, half_height))


class _OverlayKey(Container):
    """Legend key whose artists are drawn on top of each other, such as an outline under a line."""


LegendHandle = Artist | Container
"""A legend handle: an artist, or a container such as the bars of one bar series."""


def _legend_layouts(
    groups: Sequence[Sequence[LegendHandle]],
) -> list[tuple[list[LegendHandle], list[str], int]]:
    """Return candidate legend layouts, from the most compact to a single column.

    Parameters
    ----------
    groups : sequence of sequence of LegendHandle
        Labeled legend handles in display order, grouped by meaning (for example the series,
        then the line-style key and the phase shading). Empty groups are ignored.

    Returns
    -------
    list of tuple of (list of LegendHandle, list of str, int)
        For each candidate: handles and labels in the column-major order of a Matplotlib
        legend, padded with invisible entries, and the number of columns.

    Notes
    -----
    A Matplotlib legend fills its columns from top to bottom. Padding each group to whole
    columns keeps related entries in the same column, for example "before trimming" above
    "after trimming". The candidates first use more rows with the groups kept apart; after
    that, the groups share columns, down to one column. The caller keeps the first candidate
    whose drawn width fits the figure.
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

    tallest = max(len(group) for group in used)
    layouts = [arrange(used, rows) for rows in range(1, tallest + 1)]
    merged = [handle for group in used for handle in group]
    if len(used) > 1:
        layouts.extend(arrange([merged], rows) for rows in range(tallest + 1, len(merged) + 1))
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


def _metric_style() -> dict[str, Any]:
    """Return the Matplotlib settings of the metric views.

    No inputs.

    Returns
    -------
    dict[str, Any]
        Matplotlib settings (rcParams) for :func:`matplotlib.pyplot.rc_context`.

    Notes
    -----
    The text uses Computer Modern, the default font of LaTeX documents. Matplotlib ships
    this font (``cmr10``) and renders mathematical text with its own TeX-like engine
    (mathtext), so no LaTeX installation is needed. ``cmr10`` has no minus-sign glyph, so tick
    labels are rendered as mathematical text, which draws the minus sign from the math font.
    The font is named directly, not through the generic ``serif`` family, because a figure
    resolves a generic family again each time it draws, also outside this context.

    The line colors cycle through the Paul Tol "bright" palette. Its colors stay
    distinguishable for the common forms of color-vision deficiency. The text sizes keep
    labels readable when a 6.4 by 4.8 inch figure is scaled down to one column of a paper.
    The constrained layout reserves room for the legends above the axes.
    """
    colors = [to_hex(row) for row in color_palette_tol(palette_type="bright")]
    return {
        "font.family": "cmr10",
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.prop_cycle": f"cycler(color={colors!r})",
        "font.size": 12.0,
        "axes.labelsize": 13.5,
        "legend.fontsize": 11.0,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
        "figure.figsize": (6.4, 4.8),
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.12,
        "figure.constrained_layout.h_pad": 0.1,
    }


# Neutral elements: the consolidation shading and its boundary, reference lines, the
# line-style key, the size-purity path, and merged minor stages.
_PHASE_ALPHA = 0.25
_PHASE_EDGE_COLOR = "#8c8c8c"
_NEUTRAL_COLOR = "#444444"
_CONSOLIDATION_POINT_COLOR = "#555555"
_PATH_LIGHTEST = 0.65
_PATH_DARKEST = 0.15
# The grey of the Paul Tol "bright" palette. It is much lighter than the stage colors, so
# the merged minor stages stay apart from them also in grayscale.
_OTHER_STAGES_COLOR = "#bbbbbb"
# Edge of the hatched bars and of the light-grey bars, so they stand out on white and on
# the phase shading.
_GREY_EDGE_COLOR = "#8c8c8c"
_LEGEND_WIDTH = 6.1
_ITEM_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
_STAGE_HATCHES = ("", "//", "..", "xx")
_STAGE_LINESTYLES = ("-", "--", ":", "-.")
_FRACTION_TICKS = (0.0, 0.5, 1.0)
# Above this many iterations, a marker or a bar per iteration hides the data: lines lose their
# markers and get thinner, and bars become step areas.
_DENSE_ITERATIONS = 40


def _metric_views(
    metrics: BoxRunMetrics,
    *,
    component: bool,
    line_options: Mapping[str, Any] | None,
    target_purity: float | None = None,
    reference_measure: float | None = None,
    reference_label: str = "reference",
    bounds: BoxBounds | None = None,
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
    # Room beside the first and the last iteration: half an iteration, or 1.2 % of the run,
    # so the end points of a long run do not sit on the axis lines.
    x_pad = max(0.5, 0.012 * count)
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
    palette = [to_hex(row) for row in color_palette_tol(palette_type="bright")]
    blue, red, green, yellow, cyan, purple = (
        palette[0],
        palette[1],
        palette[2],
        palette[3],
        palette[4],
        palette[5],
    )
    # Green and red keep one meaning in every view: good and bad samples. Items (variables,
    # components, stages) therefore take the other colors, in Paul Tol's order; more items
    # repeat the colors with other markers or hatches. Grey stays reserved for the phase
    # shading and other neutral elements.
    identity = [blue, cyan, yellow, purple]
    grey = palette[-1]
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
        rows: int = 1, heights: Sequence[float] | None = None
    ) -> tuple[Figure, list[Axes]]:
        """Create one figure with ``rows`` stacked axes that share the horizontal coordinate.

        Parameters
        ----------
        rows : int, default=1
            Number of stacked axes.
        heights : sequence of float or None, default=None
            Relative axes heights from top to bottom; ``None`` gives equal heights.

        Returns
        -------
        tuple of (Figure, list of Axes)
            The new figure and its axes from top to bottom.
        """
        figure = plt.figure()
        owned.append(figure)
        grid = figure.subplots(
            rows,
            1,
            sharex=True,
            squeeze=False,
            gridspec_kw=None if heights is None else {"height_ratios": list(heights)},
        )
        axes = [cast(Axes, grid[row, 0]) for row in range(rows)]
        for axis in axes:
            # Tick labels made after this context ends copy these settings.
            axis.tick_params(labelfontfamily="cmr10", labelsize=12.0)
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
        top = axis.secondary_xaxis("top")
        ticks = [
            float(tick)
            for tick in axis.get_xticks()
            if 1.0 <= tick <= count and float(tick).is_integer()
        ]
        labels = [f"{round(float(spent[int(tick) - 1]))}" for tick in ticks]
        # About 6 points per digit: numbers that would fill more than half the axes width
        # crowd it, so only every other tick (ending at the last) is labeled.
        if 6.0 * sum(len(label) for label in labels) > 0.5 * _AXES_POINTS[0]:
            labels = [
                label if (len(labels) - 1 - position) % 2 == 0 else ""
                for position, label in enumerate(labels)
            ]
        top.set_xticks(ticks, labels)
        top.set_xlabel("cumulative evaluations after iteration $k$")
        top.tick_params(labelfontfamily="cmr10", labelsize=12.0)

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
        return [
            Line2D([], [], color=_NEUTRAL_COLOR, linestyle="--", label="before trimming"),
            Line2D([], [], color=_NEUTRAL_COLOR, linestyle="-", label="after trimming"),
        ]

    def finish(
        name: str,
        figure: Figure,
        groups: Sequence[Sequence[LegendHandle]],
        *,
        phase_label: str | None = "consolidation phase",
        phase_alone: bool = False,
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

        Returns
        -------
        None
            No return value.
        """
        grouped: list[list[LegendHandle]] = [list(group) for group in groups if group]
        if phase_label is not None and consolidation_start is not None:
            if grouped and not phase_alone:
                grouped[-1].append(phase_key(phase_label))
            else:
                grouped.append([phase_key(phase_label)])
        # The first layout whose drawn width fits the figure is kept: the legend is measured
        # with the canvas renderer, or estimated when the canvas cannot measure text.
        layouts = _legend_layouts(grouped)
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
                fits = legend.get_window_extent(get_renderer()).width <= 0.97 * figure.bbox.width
            else:
                fits = _estimated_legend_width(labels, columns) <= _LEGEND_WIDTH
            if fits:
                break
            legend.remove()
        # Stacked panels share one label column.
        figure.align_ylabels()
        manager = figure.canvas.manager
        if manager is not None:
            manager.set_window_title(name)
        views.append((name, figure))

    def annotate_end(
        axis: Axes, values: FloatArray, text: str, color: str, avoid: float | None = None
    ) -> None:
        """Write the final value of a series next to its last point, away from the curve.

        Parameters
        ----------
        axis : Axes
            Axes of the series, whose horizontal coordinate is the iteration.
        values : FloatArray
            Series values in iteration order; a NaN last value draws nothing.
        text : str
            Annotation text.
        color : str
            Text color, the color of the series.
        avoid : float or None, default=None
            Vertical value of a reference line that the text must not cover.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The text sits to the left of the last point, on the side the series does not come
        from: below the point when the series falls into it or ends flat, above it
        otherwise. The curves of the last iterations therefore lie on the other side. When
        ``avoid`` lies on the text side, the text moves beyond that line. Without room at the
        axis edge, the text takes the other side.
        """
        if values.size == 0 or not np.isfinite(values[-1]):
            return
        last = float(values[-1])
        # A flat end counts as falling: the curves of earlier iterations lie above it.
        above = not (values.size > 1 and np.isfinite(values[-2]) and values[-2] >= last)
        low, high = axis.get_ylim()
        room = 0.15 * (high - low)
        anchor = last if avoid is None else (max(last, avoid) if above else min(last, avoid))
        if above and high - anchor < room:
            above, anchor = False, last if avoid is None else min(last, avoid)
        elif not above and anchor - low < room:
            above, anchor = True, last if avoid is None else max(last, avoid)
        axis.annotate(
            text,
            xy=(float(values.size), anchor),
            xytext=(-4.0, 8.0 if above else -8.0),
            textcoords="offset points",
            ha="right",
            va="bottom" if above else "top",
            fontsize=11.0,
            color=color,
            # A white halo keeps the text readable on the shading without hiding the curves
            # behind it, as a filled box would.
            path_effects=[
                patheffects.withStroke(linewidth=2.0, foreground=background(float(values.size)))
            ],
        )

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
            outline = 0.9
            if dense:
                # Thin lines of many iterations keep the same encoding at a smaller weight.
                before_width, after_width, outline = 0.8, 1.0, 0.7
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
                        color=color,
                        linestyle="--",
                        linewidth=before_width,
                        alpha=0.5 if dense else 1.0,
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
            points_per_unit = _AXES_POINTS[1] / (top_value - bottom)
            # Each entry: line-end value, label position, item, iteration of the end.
            placed_ends = sorted([value, value, item, end] for value, item, end in ends)
            for position in range(1, len(placed_ends)):
                placed_ends[position][1] = max(
                    placed_ends[position][1], placed_ends[position - 1][1] + 12.0 / points_per_unit
                )
            for value, label_value, item, end in placed_ends:
                item_color = identity[int(item) % len(identity)]
                text_color = to_hex(_darker(item_color)) if _is_light(item_color) else item_color
                shift = (label_value - value) * points_per_unit
                # The label sits right of the axes; a leader joins it to the last recorded
                # value when it moved or when that value lies before the last iteration.
                leader = shift > 2.0 or end < float(count)
                axis.annotate(
                    item_label(int(item)),
                    xy=(end, value),
                    xytext=(1.012, label_value),
                    textcoords=("axes fraction", "data"),
                    ha="left",
                    va="center",
                    fontsize=11.0,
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
    with plt.rc_context(cast(Any, _metric_style())):
        try:
            # Measure: the band between the dashed and the solid line is the part of each
            # grown box that trimming removed.
            figure, (axis,) = new_figure()
            # Over many iterations, a dashed jagged line is noise; the band already shows the
            # grown box, so its edge becomes a thin, light solid line.
            (before_line,) = axis.plot(
                steps,
                before,
                **(
                    styled(color=blue, linewidth=0.7, alpha=0.6, label="before trimming")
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
                # The conversion functions read this name when the figure draws, so it must not
                # be reused for another value later in this function.
                inverse_design_measure = scale
                secondary = axis.secondary_yaxis(
                    "right",
                    functions=(
                        lambda value: np.asarray(value, dtype=float) * inverse_design_measure,
                        lambda value: np.asarray(value, dtype=float) / inverse_design_measure,
                    ),
                )
                secondary.set_ylabel(
                    "normalized measure $V/V_{\\mathrm{ds}}$\n"
                    "($V_{\\mathrm{ds}}$: design-space measure)"
                )
                secondary.tick_params(labelfontfamily="cmr10", labelsize=12.0)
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
            if count and np.isfinite(after[-1]):
                last = float(after[-1])
                returned = metrics.final_measure
                # The returned measure can differ from the last iteration, for example after a
                # final leanness step; then the label gives both values.
                differs = (
                    returned is not None
                    and bool(np.isfinite(returned))
                    and not bool(np.isclose(returned, last, rtol=1e-9, atol=0.0))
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
                    lines.append(rf"($V/V_{{\mathrm{{ds}}}} = {_math_number(final * scale)}$)")
                annotate_end(
                    axis,
                    after,
                    "\n".join(lines),
                    # A darker shade of the series color keeps the text contrast high.
                    to_hex(_darker(blue)),
                    avoid=reference_measure,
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
                        figure.set_size_inches(6.4, 4.8 + 1.1 * (shown - 2))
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
                        panel.set_title(f"$x_{{{index + 1}}}$", loc="left", fontsize=12.0, pad=5.5)
                        iteration_axis(panel, label=index == shown - 1)
                        # The final interval as numbers, in the title row above its right end.
                        last_lower, last_upper = lower_after[-1, index], upper_after[-1, index]
                        if np.isfinite(last_lower) and np.isfinite(last_upper):
                            panel.set_title(
                                f"final [{last_lower:.2f}, {last_upper:.2f}]",
                                loc="right",
                                fontsize=10.5,
                                pad=5.5,
                                color="#333333",
                            )
                        if index < 3:
                            band_keys.append(
                                Patch(facecolor=to_rgba(color, 0.3), edgecolor=edge, linewidth=1.2)
                            )
                    figure.supylabel("normalized position", fontsize=13.5)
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
                    finish("IntervalBounds", figure, [bound_keys])

            # Growth: the rate adapts to the sample purity, so the purity is drawn below it.
            figure, (axis, purity_axis) = new_figure(2, heights=(3.0, 2.0))
            rate = np.asarray(metrics.growth_rate, dtype=float)
            axis.plot(steps[: rate.size], rate, **styled(color=blue, marker="o"))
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
            notes: list[LegendHandle] = []
            if not component:
                notes.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label="$g$ = outward face move / design-space width",
                    )
                )
            # The run itself shows whether g stayed unchanged after a purity of 1 (some update
            # rules skip adaptation at full purity); the notes then explain the flat start. They
            # state facts of this run, not a rule.
            adaptation = "purity at $k$ adapts $g$ for $k+1$"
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
                    adaptation += "; held at purity 1"
                elif np.any(kept_after_full):
                    # Only some did: a separate note names them.
                    iterations = ", ".join(
                        str(index + 1) for index in np.flatnonzero(kept_after_full)
                    )
                    kept_note = f"purity 1 at $k = {iterations}$ left $g$ unchanged"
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
                            label=rf"binomial $\pm 2\sigma$, {size_text}",
                        )
                    )
            finish(
                "GrowthRate",
                figure,
                [notes, reference],
                phase_label="consolidation (no growth)",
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
                    columns(
                        axis,
                        good,
                        evaluated - good,
                        color=red,
                        # The white hatch keeps the bad share apart in grayscale print; a
                        # sparser one keeps thin slivers of long runs from speckling.
                        hatch="/" if dense else "//",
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
            # on the top edge with its value in percent.
            top = min(highest, 1.6) + 0.05
            # The ticks step by 0.25; a negative change gets a negative tick below 0.
            lower_limit = float(np.floor(lowest / 0.25)) * 0.25 - 0.03 if lowest < 0.0 else -0.05
            axis.set_ylim(lower_limit, top)
            axis.yaxis.set_major_locator(MultipleLocator(0.25))
            above = np.isfinite(change) & (change > top)
            for step, value in zip(steps[above], change[above], strict=True):
                axis.plot(
                    [step], [top], marker="^", color=blue, markersize=6.0, clip_on=False, zorder=4
                )
                # The text starts right of where the line to the next point leaves the top
                # edge, so the line does not cross it.
                following = int(step)  # zero-based index of the next iteration
                leave = float(step)
                if following < count and np.isfinite(change[following]) and change[following] < top:
                    leave += (value - top) / (value - float(change[following]))
                axis.annotate(
                    f"off scale: {value:+.2f} ({100.0 * value:+.0f} %)",
                    xy=(leave, top),
                    xytext=(6.0, -2.0),
                    textcoords="offset points",
                    ha="left",
                    va="top",
                    fontsize=10.5,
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
                Line2D([], [], linestyle="none", label="numbers: iteration $k$"),
            ]
            # Many iterations get smaller points (at least about 3.5 points wide), so the cloud
            # does not merge into one blot.
            point_area = 1.0 if not dense else max(0.35, _DENSE_ITERATIONS / count)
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
                colorbar.ax.tick_params(labelfontfamily="cmr10", labelsize=11.0)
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
                    Line2D([], [], linestyle="none", label="numbers: iteration $k$"),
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
            late_step: int | None = None
            if count > 1 and not dense:
                # The arrowheads need the final limits to keep clear of crossing segments.
                late_step = _add_direction_arrows(
                    axis,
                    purity,
                    path,
                    exploration_end,
                    list(np.linspace(_PATH_LIGHTEST, _PATH_DARKEST, count - 1)),
                )
            if count:
                # Milestones only: the last exploration and the first consolidation iteration,
                # the largest measure, the ends of the late-exploration arrow, and the point
                # where the longest exploration step after the largest measure lands. Callouts
                # with a leader line name the first and the last iteration.
                milestones: list[int] = []
                if exploration_end is not None and 0 < exploration_end <= count:
                    milestones.append(exploration_end - 1)
                    if exploration_end < count:
                        milestones.append(exploration_end)
                if np.any(np.isfinite(path)):
                    milestones.append(int(np.nanargmax(path)))
                if late_step is not None:
                    # The two ends of the late-exploration arrow give the order of the points
                    # where the path loops back over itself.
                    milestones.extend((late_step, late_step + 1))
                if exploration_end is not None and np.any(np.isfinite(path)) and not dense:
                    # Where the path lands after its longest step past the turn, it enters the
                    # region it then explores; the number marks where that part starts.
                    turn = int(np.nanargmax(path))
                    drawn_x, drawn_y = _to_points(axis, purity, path)
                    step_lengths = np.hypot(np.diff(drawn_x), np.diff(drawn_y))
                    after_turn = [
                        segment
                        for segment in range(turn, exploration_end - 1)
                        if np.isfinite(step_lengths[segment])
                    ]
                    if after_turn:
                        landing = max(after_turn, key=lambda segment: float(step_lengths[segment]))
                        milestones.append(landing + 1)
                endpoints = {0, count - 1}
                _label_iterations(
                    axis,
                    purity,
                    path,
                    [index for index in dict.fromkeys(milestones) if index not in endpoints],
                    callouts=[(0, r"first, $k = 1$")]
                    + ([(count - 1, rf"last, $k = {count}$")] if count > 1 else []),
                )
            finish("NormalizedMeasureSample", figure, [order_keys, entries], phase_label=None)

            if component:
                padding = _metric_series(metrics, "padding_ratio")
                if padding is not None:
                    figure, (axis,) = new_figure()
                    axis.plot(steps[: padding.size], padding, **styled(color=blue, marker="o"))
                    axis.set_ylim(bottom=0.0)
                    axis.set_ylabel("ratio of padding samples")
                    iteration_axis(axis)
                    finish("PaddingRatio", figure, [])

            # Timing per iteration: stacked stage bars when the stages are parts of the
            # iteration time, else one line per stage.
            stages = _COMPONENT_TIME_STAGES if component else _BOX_TIME_STAGES
            iteration_time = _metric_series(metrics, "time_elapsed_iteration")
            stage_series = tuple(
                (label, recorded)
                for stage, label in stages
                if stage != "iteration"
                and (recorded := _metric_series(metrics, f"time_elapsed_{stage}")) is not None
            )
            # Stacked bars need every stage time of every iteration: an unrecorded time is not
            # a zero. Shares of the run time also need a positive run time.
            complete = all(
                values.size >= count and bool(np.all(np.isfinite(values[:count])))
                for _, values in stage_series
            )
            aligned = (
                [(label, values[:count]) for label, values in stage_series] if complete else []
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
                                label=f"{len(minor)} other stages, each $<2\\,\\%$ of run time",
                            )
                        )
                        bottom = bottom + other
                    remainder = np.clip(iteration_time - bottom, 0.0, None)
                    if remainder.size and float(np.max(remainder)) > 0.005 * longest:
                        rest_entries.append(
                            columns(
                                axis,
                                bottom,
                                remainder,
                                color="white",
                                edgecolor=_GREY_EDGE_COLOR,
                                hatch="////",
                                linewidth=0.4,
                                label="not attributed to a stage",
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
                axis.yaxis.set_major_formatter(
                    FuncFormatter(lambda value, _, factor=factor: f"{value * factor:g}")
                )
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
                                f"{len(minor)} other stages, each $<2\\,\\%$ of run time",
                                np.sum([values for _, values in minor], axis=0),
                                _OTHER_STAGES_COLOR,
                                None,
                            )
                        )
                    layered = np.sum([values for _, values, _, _ in layers], axis=0)
                    remainder = np.clip(iteration_time - layered, 0.0, None)
                    if float(np.max(remainder)) > 0.005 * float(np.max(iteration_time)):
                        layers.append(
                            (
                                "not attributed to a stage",
                                remainder,
                                "white",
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
                axis.yaxis.set_major_formatter(
                    FuncFormatter(lambda value, _, factor=factor: f"{value * factor:g}")
                )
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
                # Only recorded durations choose the unit; none recorded gives seconds.
                recorded = per_iteration[np.isfinite(per_iteration)]
                rate_factor, rate_unit = _time_unit(float(recorded.max()) if recorded.size else 0.0)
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
                    mean = _three_digits(float(values.mean()) * rate_factor)
                    label = f"{phase_name}\nmean {mean} {rate_unit}\nper iteration"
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
                        fontsize=10.5,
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
                figure, (axis,) = new_figure()
                totals = [(label, float(np.sum(values))) for label, values in ranked]
                unattributed = max(0.0, run_time - sum(total for _, total in totals))
                if unattributed > 0.005 * run_time:
                    # Two lines keep the longest stage label inside the figure.
                    totals.append(("not attributed\nto a stage", unattributed))
                factor, unit = _time_unit(max(total for _, total in totals))
                stage_totals = [total for _, total in totals]
                # When the largest stage is more than ten times any other, the other bars are
                # slivers. A detail axis then repeats them on their own scale, on the same rows,
                # and a gap below the largest stage holds its scale.
                detail = len(totals) >= 2 and stage_totals[0] > 10.0 * max(stage_totals[1:]) > 0.0
                positions = np.arange(len(totals), dtype=float)[::-1]
                if detail:
                    positions[0] += 1.2
                colors = [
                    identity[index % len(identity)] if index < len(major) else _OTHER_STAGES_COLOR
                    for index in range(len(totals))
                ]
                hatched = unattributed > 0.005 * run_time

                def stage_bars(target: Axes, first: int) -> None:
                    """Draw the stage totals from row ``first`` on, styled as in the iteration view.

                    Parameters
                    ----------
                    target : Axes
                        Axes to draw on.
                    first : int
                        Index of the first stage drawn; 1 leaves out the largest stage.

                    Returns
                    -------
                    None
                        No return value.
                    """
                    bars = target.barh(
                        positions[first:],
                        stage_totals[first:],
                        height=0.65,
                        color=colors[first:],
                        linewidth=0.0,
                    )
                    for patch, color in zip(bars.patches, colors[first:], strict=True):
                        if color == _OTHER_STAGES_COLOR:
                            patch.set_edgecolor(_GREY_EDGE_COLOR)
                            patch.set_linewidth(0.5)
                    if hatched:
                        # The same hatched white bar as in the per-iteration view.
                        bars.patches[-1].set_facecolor("white")
                        bars.patches[-1].set_edgecolor(_GREY_EDGE_COLOR)
                        bars.patches[-1].set_hatch("////")
                        bars.patches[-1].set_linewidth(0.4)

                stage_bars(axis, 0)
                for position, (_, total) in zip(positions, totals, strict=True):
                    share = 100.0 * total / run_time
                    # Three significant digits with at most two decimals, so a share such as
                    # 1.98 % stays below the 2 % threshold of the merged stages.
                    decimals = (
                        min(2, max(0, 2 - int(np.floor(np.log10(share))))) if share > 0 else 2
                    )
                    # Each value takes its own unit, so small ones read as 284 us, not 0.000284 s.
                    own_factor, own_unit = _time_unit(total)
                    axis.annotate(
                        f"{_three_digits(total * own_factor)} {own_unit} ({share:.{decimals}f} %)",
                        xy=(total, position),
                        xytext=(4.0, 0.0),
                        textcoords="offset points",
                        va="center",
                        fontsize=10.5,
                        color="#222222",
                    )
                axis.set_yticks(positions, [label for label, _ in totals])
                axis.tick_params(axis="y", length=0.0)
                axis.grid(visible=False, axis="y")
                axis.set_xlim(0.0, 1.35 * max(total for _, total in totals))
                axis.xaxis.set_major_formatter(
                    FuncFormatter(lambda value, _, factor=factor: f"{value * factor:g}")
                )
                if detail:
                    # The main vertical grid would cross the detail scale above its frame.
                    axis.grid(visible=False, axis="x")
                    # The detail axis spans the rows of the smaller stages (vertical data
                    # coordinates) right of their value labels (horizontal axes coordinates).
                    low, high = positions[-1] - 0.45, positions[1] + 0.45
                    inset = axis.inset_axes(
                        (0.40, low, 0.58, high - low), transform=axis.get_yaxis_transform()
                    )
                    stage_bars(inset, 1)
                    inset.set_ylim(low, high)
                    inset.set_xlim(0.0, 1.1 * max(stage_totals[1:]))
                    inset.set_yticks([])
                    inset.xaxis.tick_top()
                    inset.xaxis.set_label_position("top")
                    # The detail axis has its own unit, from its own largest value.
                    detail_factor, detail_unit = _time_unit(max(stage_totals[1:]))
                    inset.xaxis.set_major_formatter(
                        FuncFormatter(lambda value, _, factor=detail_factor: f"{value * factor:g}")
                    )
                    inset.set_xlabel(
                        f"separate scale: all but {totals[0][0]} ({detail_unit})",
                        fontsize=11.0,
                        labelpad=2.0,
                    )
                    inset.tick_params(labelfontfamily="cmr10", labelsize=10.5, length=2.5, pad=1.5)
                    inset.grid(visible=True, axis="x", alpha=0.3, linewidth=0.6)
                    inset.set_axisbelow(True)
                    for spine in inset.spines.values():
                        spine.set_visible(True)
                        spine.set_color(_GREY_EDGE_COLOR)
                        spine.set_linewidth(0.6)
                axis.set_xlabel(f"total time over the run ({unit})")
                # The run total sits above the axes, where no bar or bar label can reach it.
                axis.set_title(
                    f"run time {_three_digits(run_time * factor)} {unit} over {count} iterations",
                    loc="right",
                    fontsize=11.0,
                    color=_NEUTRAL_COLOR,
                )
                finish("TotalTimeElapsed", figure, [], phase_label=None)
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
      purity; a change above the axis range is marked on the top edge with its value;
    - ``NormalizedMeasureSample``: the size-purity path of the run, in iteration order,
      with callouts at the first and the last iteration; the measure axis is logarithmic
      when the measure spans more than a factor of 100;
    - ``TimeElapsed``: the time of each algorithm stage per iteration;
    - ``CumulativeTimeElapsed``: the cumulative run time over the iterations, with the
      cumulative time of each stage stacked under it when stage times are recorded, and the
      mean time per iteration of each phase; its slope shows slowdowns;
    - ``TotalTimeElapsed``: the total time of each stage over the run, when stage times are
      recorded. When the largest stage takes more than ten times any other, a detail axis
      repeats the other stages on their own scale.

    Every view over the iterations shades the consolidation phase. The figures use the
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
        not forwarded to :meth:`Figure.savefig`.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.
    target_accepted_fraction : float or None, default=None
        Target purity of the growth adaptation, in ``(0, 1]``: the
        ``target_accepted_fraction`` of the options that produced the run. When given, the
        purity panel of ``GrowthRate`` draws it as a dotted reference line, so a reader sees
        when the growth rate rises (purity above the target) or falls (purity below it).
        ``None`` draws no target, because the metrics record does not hold the options.
    reference_measure : float or None, default=None
        Known positive reference measure in the units of the run, for example an analytic
        optimum in a tutorial or benchmark. ``TotalMeasure`` draws it as a dotted line.
        ``None`` draws no reference.
    reference_label : str, default="reference"
        Name of the reference measure in the legend of ``TotalMeasure``, followed by its
        value, for example ``"largest square"`` gives "largest square, V = 2". A specific
        name tells the reader what the line stands for.

    Returns
    -------
    tuple[Figure, ...]
        Created figures in view order.


    Raises
    ------
    ValueError
        If ``target_accepted_fraction`` is not a finite number in ``(0, 1]``, or
        ``reference_measure`` is not a finite positive number.
    """

    metrics = result if isinstance(result, BoxRunMetrics) else postprocess_box(result)
    return _emit_metric_views(
        _metric_views(
            metrics,
            bounds=None if isinstance(result, BoxRunMetrics) else _box_bounds(result),
            component=False,
            line_options=line_options,
            target_purity=_checked_target(target_accepted_fraction),
            reference_measure=_checked_reference(reference_measure),
            reference_label=reference_label,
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
    - ``ComponentMeasures``: the measure of each component before and after
      trimming, normalized when the normalized measures are recorded;
    - ``GrowthRate``: the growth rate, with the sample purity that drives it (and the
      optional target purity) below;
    - ``NumberLabelSamplePoints``: the samples of each iteration (good samples in green and
      bad samples in red, stacked, when no requirement space is used), with the cumulative
      evaluations on top;
    - ``TotalMeasureRelativeChange``: on one axis, the signed relative change of the measure
      after trimming between iterations, the fraction kept by trimming, and the sample
      purity; a change above the axis range is marked on the top edge with its value;
    - ``NormalizedMeasureSample``: the size-purity path of the run, in iteration order,
      with callouts at the first and the last iteration; the measure axis is logarithmic
      when the measure spans more than a factor of 100;
    - ``PaddingRatio``: the ratio of padding samples per iteration;
    - ``TimeElapsed``: the time of each algorithm stage per iteration;
    - ``CumulativeTimeElapsed``: the cumulative run time over the iterations, with the
      cumulative time of each stage stacked under it when stage times are recorded, and the
      mean time per iteration of each phase; its slope shows slowdowns;
    - ``TotalTimeElapsed``: the total time of each stage over the run, when stage times are
      recorded. When the largest stage takes more than ten times any other, a detail axis
      repeats the other stages on their own scale.

    Every view over the iterations shades the consolidation phase. The figures use the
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
        not forwarded to :meth:`Figure.savefig`.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to every figure before it is saved.
    target_accepted_fraction : float or None, default=None
        Target purity of the growth adaptation, in ``(0, 1]``: the
        ``target_accepted_fraction`` of the options that produced the run. When given, the
        purity panel of ``GrowthRate`` draws it as a dotted reference line, so a reader sees
        when the growth rate rises (purity above the target) or falls (purity below it).
        ``None`` draws no target, because the metrics record does not hold the options.
    reference_measure : float or None, default=None
        Known positive reference measure in the units of the run, for example an analytic
        optimum in a tutorial or benchmark. ``TotalMeasure`` draws it as a dotted line.
        ``None`` draws no reference.
    reference_label : str, default="reference"
        Name of the reference measure in the legend of ``TotalMeasure``, followed by its
        value, for example ``"largest square"`` gives "largest square, V = 2". A specific
        name tells the reader what the line stands for.

    Returns
    -------
    tuple[Figure, ...]
        Created figures in view order.


    Raises
    ------
    ValueError
        If ``target_accepted_fraction`` is not a finite number in ``(0, 1]``, or
        ``reference_measure`` is not a finite positive number.
    """

    metrics = result if isinstance(result, ComponentRunMetrics) else postprocess_components(result)
    return _emit_metric_views(
        _metric_views(
            metrics,
            component=True,
            line_options=line_options,
            target_purity=_checked_target(target_accepted_fraction),
            reference_measure=_checked_reference(reference_measure),
            reference_label=reference_label,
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
    acceptable_points_color: object = GOOD_COLOR,
    unacceptable_points_color: object = BAD_COLOR,
    scatter_point_size: float = 12.0,
    scatter_options: Mapping[str, Any] | None = None,
    initial_options: Mapping[str, Any] | None = None,
    grown_options: Mapping[str, Any] | None = None,
    trimmed_options: Mapping[str, Any] | None = None,
    step_size: float | None = None,
    maximum_grid_points: int | None = 2_000_000,
    membership_batch_size: int | None = 10_000,
    coarse_factor: int | None = None,
    reuse_trimmed_grid: bool = True,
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
        each axes title.
    plot_legend : bool
        Whether to add a legend identifying region states and any evaluated-point classes.
        The legend takes a second, empty axes right of the plot axes, so each figure then
        holds two axes; the plot axes come first.
    variable_names : Sequence[str] | None
        Display labels aligned with the corresponding variable names entries.
    plot_evaluated_points : bool
        Whether to scatter retained evaluated samples. Acceptable samples are green dots.
        Not acceptable samples are red, split by the regions after trimming: outside the
        trimmed region of this component (crosses), inside it but excluded by the trimmed
        region of another component (plus signs), or inside every trimmed region (filled
        crosses).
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
    scatter_point_size : float, default=12.0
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
    save_folder : str | Path | None
        Directory in which figures are saved; ``None`` disables saving.
    close_after_saving : bool
        Whether to close the figures after saving succeeds.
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
    Each figure shows the region at the start of the iteration (a dashed outline), the region
    after growth or, in consolidation, before trimming (a light fill), the region after
    trimming (a darker fill), and the samples of the iteration. Two coordinates use a square
    axes box and three a cube, so equal design-space ranges get equal scales. Three
    coordinates show no region at the start, because a surface has no outline-only form;
    their samples are drawn over the surfaces, and the legend title says so. One coordinate
    draws each state as a row of intervals above a row of acceptable and a row of not
    acceptable samples.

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
            for iteration in iterations:
                record = result.iterations[iteration]
                subplot = {"projection": "3d"} if count == 3 else {}
                # The figure and its axes take the shared DesignOptPy style when created. The
                # legend gets its own empty axes right of the square plot axes: the layout
                # then reserves room for the axis labels, which it does not do reliably for a
                # square axes box beside a figure legend. The legend axes is wide enough for
                # the longest key (a one-coordinate figure has wider row names), and the
                # legend stays out of the layout, so the plot axes have the same place and
                # size in every figure of a series.
                with plt.rc_context(figure_style()):
                    figure = plt.figure(
                        figsize=(
                            (10.4 if count == 1 else 9.2) if plot_legend else 5.0,
                            3.4 if count == 1 else 4.8,
                        )
                    )
                    if plot_legend:
                        grid = figure.add_gridspec(1, 2, width_ratios=(1.0, 1.0))
                        axes = figure.add_subplot(grid[0], **subplot)
                        legend_axes = figure.add_subplot(grid[1])
                        legend_axes.axis("off")
                    else:
                        axes = figure.add_subplot(**subplot)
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
                state_fill = {"initial": 0.0, "grown": 0.2, "before trim": 0.2, "trimmed": 0.4}
                trimmed_edge = to_hex(darker_color(ITEM_COLORS[0]))
                state_line = {
                    "initial": (NEUTRAL_COLOR, 1.2, "--"),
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
                state_row = {"initial": 4.0, "grown": 3.0, "before trim": 3.0, "trimmed": 2.0}
                row_style: dict[str, dict[str, Any]] = {
                    "initial": {"color": NEUTRAL_COLOR, "linestyle": "--", "linewidth": 1.5},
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
                                    "not acceptable, excluded by another component",
                                    "+",
                                ),
                                (
                                    bad & inside_every,
                                    bad,
                                    unacceptable_points_color,
                                    "not acceptable, inside every trimmed region",
                                    "X",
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
                        point_settings: dict[str, Any] = {
                            "s": scatter_point_size * (1.0 if marker in "ox" else 1.6),
                            "c": colors,
                            "marker": marker,
                            "linewidths": 0.5 if marker == "X" else 1.2,
                            "zorder": 3,
                            "label": name,
                            **point_style,
                        }
                        if marker == "X":
                            point_settings.setdefault(
                                "edgecolors",
                                np.asarray([darker_color(to_hex(row)) for row in colors]),
                            )
                        if count == 3:
                            # Depth shading would fade the samples behind the region.
                            point_settings.setdefault("depthshade", False)
                        if count == 1:
                            point_keys.append(
                                axes.scatter(
                                    values[:, 0],
                                    np.full(values.shape[0], 1.0 if marker == "o" else 0.0),
                                    **point_settings,
                                )
                            )
                        else:
                            point_keys.append(axes.scatter(*values.T, **point_settings))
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
                    shown = (
                        np.asarray(record.is_acceptable)
                        if plot_evaluated_points and record.is_acceptable is not None
                        else None
                    )
                    axes.set_yticks(
                        [0.0, 1.0, 2.0, 3.0, 4.0],
                        [
                            "not acceptable"
                            + ("" if shown is None else f" ($n = {int(np.sum(~shown))}$)"),
                            "acceptable"
                            + ("" if shown is None else f" ($n = {int(np.sum(shown))}$)"),
                            "after trimming",
                            "after growth"
                            if record.phase is OptimizationPhase.EXPLORATION
                            else "before trimming",
                            "at the start",
                        ],
                    )
                    axes.set_ylim(-0.6, 4.6)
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
                if plot_title:
                    # One-based numbers, as in the metric views (component 1 is index 0).
                    axes.set_title(
                        f"component {component + 1}, {record.phase.value}, "
                        f"iteration $k = {iteration + 1}$",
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
                    grown_label = (
                        "region after growth"
                        if record.phase is OptimizationPhase.EXPLORATION
                        else "region before trimming"
                    )
                    trimmed_label = "region after trimming" + (
                        "\n(no change on the drawing grid)" if unchanged else ""
                    )
                    if count == 1:
                        # Interval rows: the drawn lines are their own keys.
                        for state, text in (
                            ("initial", "region at the start"),
                            (grown_name, grown_label),
                            ("trimmed", trimmed_label),
                        ):
                            if state in state_artists and not (state == grown_name and unchanged):
                                region_keys.append((state_artists[state], text))
                    else:
                        if "initial" in state_artists and count == 2:
                            # The start region is a dashed grey outline.
                            region_keys.append(
                                (
                                    Line2D(
                                        [], [], color=NEUTRAL_COLOR, linestyle="--", linewidth=1.2
                                    ),
                                    "region at the start",
                                )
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
                    # The legend is created in the shared style too, so its font does not
                    # depend on the settings of the caller.
                    with plt.rc_context(figure_style()):
                        legend = legend_axes.legend(
                            [key for key, _ in region_keys] + list(point_keys),
                            [text for _, text in region_keys]
                            + [str(key.get_label()) for key in point_keys],
                            loc="upper left",
                            borderaxespad=0.0,
                            frameon=False,
                            # A surface view states what it leaves out and how it draws samples.
                            title=(
                                "region at the start not shown;\n"
                                "samples are drawn on top: a sample can look\n"
                                "inside a surface yet lie outside it"
                                if count == 3
                                else None
                            ),
                            title_fontsize=10.0,
                            alignment="left",
                        )
                    legend.set_in_layout(False)
                    for handle in legend.legend_handles:
                        if isinstance(handle, PathCollection):
                            handle.set_sizes([30.0])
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
