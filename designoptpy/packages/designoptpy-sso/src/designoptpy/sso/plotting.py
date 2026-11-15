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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import is_color_like, to_rgba
from matplotlib.figure import Figure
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
from designoptpy.core.plotting.level_sets import marching_tetrahedra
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
        Matplotlib line properties for every inside interval; supplied
        values override the default black color and two-point line width.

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
    style = {"color": "black", "linewidth": 2.0, **cast(dict[str, Any], kwargs)}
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
        fill uses the color ``"C0"``. Without ``alpha``, the fill opacity is 0.25.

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
    if not any(name in style for name in ("colors", "color", "cmap")):
        style["colors"] = "C0"
    style.setdefault("alpha", 0.25)
    return axes.contourf(x_padded, y_padded, padded, levels=[-border, 0.0], **style)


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
        alpha overrides the translucent defaults: face color ``"C0"``, no edges, and
        opacity 0.25.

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
    style = dict(cast(dict[str, Any], kwargs))
    if "facecolor" not in style and "facecolors" not in style:
        style["facecolors"] = "C0"
    if "edgecolor" not in style and "edgecolors" not in style:
        style["edgecolors"] = "none"
    style.setdefault("alpha", 0.25)
    collection = Poly3DCollection(list(vertices[faces]), **style)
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
    requirement_colors: Sequence[object] | object = "C3",
    requirement_labels: Sequence[str] | None = None,
    rejected_color: object = "C4",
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
    requirement_colors : Sequence[object] | object
        One Matplotlib color for every violated requirement, or one color per requirement
        in one-based index order. An index beyond the sequence uses its last color.
    requirement_labels : Sequence[str] | None
        Legend labels in one-based requirement index order. ``None``, or an index beyond
        the sequence, uses ``"requirement <index>"``.
    rejected_color : object, default="C4"
        Matplotlib color of model-rejected rows.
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
        Matplotlib keyword options applied to box geometry or metrics.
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
    2. Requirement-colored crosses are rows whose ``requirement_violated`` index is k.
       A model-rejected row has index 0, so it never appears here.
    3. Crosses in ``rejected_color`` are model-rejected rows. An evaluator rejects a row
       with a positive-infinity deficit when its model result is unavailable, for example
       outside the trusted range of a surrogate. A rejection is not a finite requirement
       violation and does not itself establish physical infeasibility.
    4. Green dots are valid rows: good performance, physical feasibility, and no rejection.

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
    bad_defaults = {"s": 24, "marker": "x"}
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
            {"c": "0.6", "s": 24, "marker": "o", "label": "physically infeasible"},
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
                },
                bad_options,
            ),
        )
    scatter(
        valid,
        _scatter_category_style(
            {"c": "C2", "s": 18, "marker": ".", "label": valid_label}, valid_options
        ),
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
    if plot_solution_box:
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


def _normalized_before_trim(metrics: BoxRunMetrics) -> FloatArray | None:
    """Return the design-space-normalized pre-trim measure when recoverable.

    ``BoxRunMetrics.normalized_measure`` divides the post-trim measure by the
    design-space measure, so the same constant scale recovers the pre-trim
    series when the metrics do not record it directly.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Run metrics.

    Returns
    -------
    FloatArray | None
        The recorded normalized pre-trim series. Otherwise the raw pre-trim measures times
        the median ratio ``normalized_measure / measure_after_trim`` over finite nonzero
        entries. ``None`` when no positive finite scale can be recovered.
    """
    explicit = _metric_series(metrics, "normalized_measure_before_trim")
    if explicit is not None:
        return explicit
    after = np.asarray(metrics.measure_after_trim, dtype=float)
    if metrics.normalized_measure is None:
        return None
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
    """Return the labeled sample-count series available for one run.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Per-iteration metrics of one run.

    Returns
    -------
    tuple[tuple[str, FloatArray], ...]
        ``(label, counts)`` pairs: the recorded acceptable-and-useful (or good) counts, the
        acceptable and useful counts under requirement spaces, and the sample size.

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
        series.append(
            (
                "number of acceptable & useful samples"
                if requirement_spaces
                else "number of good samples",
                acceptable_useful,
            )
        )
    if requirement_spaces:
        acceptable = _metric_series(metrics, "number_acceptable_designs")
        if acceptable is not None:
            series.append(("number of acceptable samples", acceptable))
        useful = _metric_series(metrics, "number_useful_designs")
        if useful is not None:
            series.append(("number of useful samples", useful))
    series.append(("sample size", np.asarray(metrics.evaluations, dtype=float)))
    return tuple(series)


def _measure_change_ratio(metrics: BoxRunMetrics) -> tuple[FloatArray, FloatArray]:
    """Return iteration steps and the pre-trim measure ratio of consecutive steps.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Run metrics.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        One-based iteration steps and ratios. With a recorded ratio series, the steps are
        ``1..n`` and the first ratio is ``inf`` or NaN. Otherwise the steps are ``2..n`` and
        each ratio divides a measure by its predecessor; a zero predecessor gives NaN.
    """
    explicit = _metric_series(metrics, "ratio_measure_change_before_trim")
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
        Whether to include the available component-specific histories.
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
            Whether to draw the exploration/consolidation transition marker when available.

        Returns
        -------
        None
            No return value.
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
        # An unavailable normalization leaves the axes empty; NaN entries draw nothing.
        normalized_after = (
            np.full(steps.size, np.nan)
            if metrics.normalized_measure is None
            else metrics.normalized_measure
        )
        figure, axis = start(normalized_label)
        if normalized_before is not None:
            axis.plot(steps, normalized_before, label="before trimming operation", **options)
        axis.plot(steps, normalized_after, label="after trimming operation", **options)
        finish("TotalMeasureNormalized", figure, axis)

        if component:
            before = _metric_series(metrics, "normalized_component_measure_before_trim")
            after = _metric_series(metrics, "normalized_component_measure_after_trim")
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
            before = _metric_series(metrics, "normalized_interval_size_before_trim")
            after = _metric_series(metrics, "normalized_interval_size_after_trim")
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
            normalized_after if normalized_before is None else normalized_before,
            **{"linestyle": "-", "marker": ".", **options},
        )
        finish("NormalizedMeasureSample", figure, axis, phase_marker=False)

        figure = plt.figure()
        owned.append(figure)
        axes_3d = cast(Any, figure.add_subplot(projection="3d"))
        axes_3d.plot(
            metrics.cumulative_evaluations,
            metrics.purity,
            normalized_after if normalized_before is None else normalized_before,
            **{"linestyle": "-", "marker": ".", **options},
        )
        axes_3d.set(
            xlabel="total number of function evaluations",
            ylabel="sample purity",
            zlabel=normalized_label,
        )
        views.append(("TotalEvaluationsPurityNormalizedMeasure", figure))

        if component:
            padding = _metric_series(metrics, "padding_ratio")
            if padding is not None:
                figure, axis = start("ratio of padding samples")
                axis.plot(steps[: padding.size], padding, **options)
                finish("PaddingRatio", figure, axis)

        stages = _COMPONENT_TIME_STAGES if component else _BOX_TIME_STAGES
        stage_series = tuple(
            (label, values)
            for stage, label in stages
            if (values := _metric_series(metrics, f"time_elapsed_{stage}")) is not None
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
    variable_names : Sequence[str] | None
        Display labels aligned with the corresponding variable names entries.
    plot_evaluated_points : bool
        Whether to scatter retained evaluated samples, split into acceptable and
        unacceptable classes using grouped labels or the independent retained
        acceptable mask.
    missing_evidence_policy : {"error", "partial"}
        The function validates every selected record before creating figures. The default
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
                tuple(f"x{index}" for index in dimensions)
                if variable_names is None
                else tuple(variable_names[index] for index in dimensions)
            )
            # The region drawn last and its classified grid record.
            previous_drawn: tuple[CandidateRegion, object] | None = None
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
                    region = cast(CandidateRegion, regions[component])
                    dimension = region.bounds.dimension
                    if dimension not in (2, 3):
                        plot_region(
                            axes,
                            region,
                            step_size=step_size,
                            maximum_grid_points=maximum_grid_points,
                            membership_batch_size=membership_batch_size,
                            coarse_factor=coarse_factor,
                            **style,
                        )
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
                        _draw_slice_2d(axes, cast(_SampledSlice2D, sampled), style)
                    else:
                        _draw_slice_3d(axes, cast(tuple[FloatArray, IntArray], sampled), style)
                    previous_drawn = (region, sampled)
                acceptable = record.is_acceptable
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
