# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw solution space geometry and optimization results with Matplotlib.

The functions draw into axes that the caller supplies, or create their own figures. They never
call ``show``. Arrays hold one design sample per row, and coordinate indices are zero based. The
caller supplies axis labels and units, because numeric design coordinates do not identify
physical units.

Candidate-space slices. A candidate region (:class:`~designoptpy.sso.CandidateRegion`) can have
more coordinates than a plot can show. A slice fixes every coordinate except one, two, or three
displayed coordinates: it is a cross-section of the region. :func:`plot_region` and the
plotters :func:`plot_candidate_space_1d`, :func:`plot_candidate_space_2d`, and
:func:`plot_candidate_space_3d` draw a slice in four steps:

1. Build a regular grid over the region's ``plot_envelope`` at the displayed coordinates. The
   grid step is a fraction of each envelope interval, so every axis has the same node count.
2. Classify the grid nodes with ``region.classify``. It gives a membership label and a signed
   score for each node. The score is at most zero inside and positive outside.
3. Make the scores agree with the labels. The label decides membership. The score only
   locates the boundary between two nodes of different labels. A NaN score, or a score whose
   sign disagrees with its label, has no usable magnitude, so it gets a tiny score of the
   label's sign. An inside node with an exact zero score also gets the tiny negative score
   (the zero-score replacement), so that the zero level has an interior side at that node.
4. Find the zero level of the scores by linear interpolation along the grid edges: marching
   squares in two dimensions and marching tetrahedra in three. An outside layer around the
   grid closes a region that reaches the envelope, with closing edges on the envelope.

Accuracy. The drawn region equals the membership at every grid node. Linear interpolation is
exact for an affine score (a weighted sum of the coordinates plus a constant) that step 3 keeps
unchanged. Next to a node with a usable score, the boundary falls practically at the
tiny-score node. Between two nodes with tiny scores, it falls at the edge midpoint. In
three dimensions, each surface vertex lies on a tetrahedron edge (a cell edge or a cell
diagonal) whose end nodes have different labels. A vertex therefore lies within one grid step
of a membership change in each coordinate, for any score. The zero-score replacement can move
a crossing toward the neighbor node, by up to one grid step when the neighbor score is near
the tiny value, for example for an affine score whose values are all far below one. It never
changes a label. Features and gaps narrower than one grid step can be missed. The work grows
as about ``step_size ** -k`` for ``k`` displayed coordinates.

Coarse-to-fine classification (the ``coarse_factor`` option ``f``) first classifies every
``f``-th node on each axis. It then classifies only the fine nodes of the coarse cells whose
corner labels differ, and of the cells next to them. Every other node takes the common label
of its coarse cells. The method misses a hole, an island, or a thin part of the region that
changes no coarse corner label, and a region that holds no coarse node. The resolution limit
of one grid step thus becomes ``f`` grid steps away from the refined cells.

Component regions. A component solution space is a Cartesian product of component regions
(see :mod:`designoptpy.sso`): each component can take any value in its own region, whatever
values the other components take. :func:`plot_component_regions` therefore draws each region in
its own coordinates, without a slice through the others.

Product display surface. :func:`component_product_mesh` shows a two-coordinate component region
times a one-coordinate component interval. It extrudes the accepted samples of the xy region
between the smallest and the largest accepted z value. The product of a convex polygon and an
interval is a prism. The prism over the convex hull of the accepted xy samples (the smallest
convex polygon that holds them) therefore encloses every extruded sample. Andrew's monotone
chain finds the hull (A. M. Andrew, 1979). Every directed edge of the prism faces occurs once
and its reverse once, so the surface is closed and consistently oriented. By the divergence
theorem, the sum of ``a . (b x c) / 6`` over the outward triangles ``(a, b, c)`` is the
enclosed volume: the hull area times the z range. A point, a line, or a plane spans no volume,
so it has no closed surface; its affine dimension names that case. The surface is a sample
envelope for display. It does not certify that a design inside it is good. For a convex xy
region, the hull of the accepted samples lies inside the region, but it can cover less than
the region. For a nonconvex region, the hull can cover more than the region, for example the
removed corners of a corner-removal region. :func:`plot_region` shows the region shape from
its membership on a grid.

Projections. A projection plot shows two design coordinates of sampled full designs. The two
displayed coordinates vary over the design space, and the other coordinates are sampled inside
the solution box. A point therefore shows one completion of its displayed coordinates. Other
completions can have other labels, so the point cloud does not certify a projected boundary.
Performance (good or bad), physical feasibility, and model rejection stay separate
diagnostics. A row is model rejected when one of its deficits is positive infinity, the
rejection signal of an evaluator, for example outside the trusted range of a surrogate. A
rejection is not a requirement violation, and it does not itself establish physical
infeasibility. Physical feasibility is mandatory, so no mask disables a physical feasibility
column; remove a column in the evaluator to ignore its quantity.

Run histories. :func:`plot_box_metrics` and :func:`plot_component_metrics` draw the recorded
per-iteration metrics of one run, and :func:`plot_component_evolution` draws the retained
regions and samples of each iteration. These figures show recorded series only: a series that
the run did not record gives no view, not a fabricated zero history.
"""

from __future__ import annotations

import copy
import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import combinations, product
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib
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
from matplotlib.font_manager import FontProperties
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase, HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.offsetbox import HPacker, VPacker
from matplotlib.patches import ConnectionPatch, Patch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextToPath
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogFormatterSciNotation,
    MaxNLocator,
    MultipleLocator,
    NullLocator,
)
from matplotlib.transforms import Transform, offset_copy
from matplotlib.typing import MarkerType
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
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.plotting.figures import tick_locator, use_exact_decimal_ticks
from designoptpy.core.plotting.level_sets import marching_tetrahedra
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    COLUMN_LAYOUTS,
    GOOD_COLOR,
    GRID_WIDTH,
    INFEASIBLE_RING_COLOR,
    ISO_RATIO,
    ITEM_COLORS,
    ITEMS_PER_LINE_STYLE,
    LINE_WIDTH,
    MARKER_SIZE,
    NEUTRAL_COLOR,
    NOTE_LINE_SPACING,
    PHASE_COLOR,
    column_layout,
    darker_color,
    figure_size,
    figure_style,
    nearest_shape_size,
    text_color,
    text_size,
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
    """Return the displayed coordinate indices and the fixed-value template of a slice.

    Parameters
    ----------
    region : CandidateRegion
        Region whose bounds give the coordinate count and the admissible fixed values.
    plot_dimension : int
        Number of displayed coordinates, 1, 2, or 3.
    fixed_variables : object | None
        One value per region coordinate: NaN for a displayed coordinate, a finite in-bounds value
        for a fixed one. None displays every coordinate of a region whose dimension equals
        ``plot_dimension``.
    dimensions : tuple[int, ...] | None
        Displayed coordinates in axis order. They must be exactly the displayed coordinates.
        None uses increasing index order.

    Returns
    -------
    tuple[tuple[int, ...], FloatArray]
        The displayed coordinate indices in axis order, and the full-length template of fixed
        values with NaN at the displayed coordinates.

    Raises
    ------
    ValueError
        If the selection does not leave ``plot_dimension`` displayed coordinates, a fixed value
        is not finite or lies outside the region bounds, or ``dimensions`` does not list the
        displayed coordinates once each.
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
    """Classify flattened grid coordinates in batches of complete designs.

    Parameters
    ----------
    region : CandidateRegion
        Region whose ``classify`` gives labels ``is_inside`` and scores ``score``.
    coordinates : Sequence[FloatArray]
        Flattened displayed coordinates of equal length, in the order of ``free``.
    free : tuple[int, ...]
        Design indices of the displayed coordinates.
    fixed : FloatArray
        Full-length template of the fixed values.
    membership_batch_size : int | None
        Positive maximum rows of one ``classify`` call, validated by the caller. None classifies
        every node in one call. The batch size bounds the design matrix; it does not change the
        result.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Labels and signed scores aligned with the flattened grid. A score matrix contributes its
        first column.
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
    """Classify a regular grid coarse to fine, refining only near label changes.

    The module docstring states the method and its limits. The function works in four steps:

    1. Classify every ``coarse_factor``-th node on each axis, and the last node.
    2. Mark each coarse cell whose corner labels differ, and every coarse cell next to it.
    3. Classify the fine nodes of the marked cells.
    4. Give every other fine node the common label of its coarse cells and a NaN score.

    Parameters
    ----------
    region : CandidateRegion
        Region whose ``classify`` gives labels ``is_inside`` and scores ``score``.
    axis_values : Sequence[FloatArray]
        Node values of each displayed coordinate, in the order of ``free``, at least two nodes
        per axis.
    free : tuple[int, ...]
        Design indices of the displayed coordinates.
    fixed : FloatArray
        Full-length template of the fixed values.
    membership_batch_size : int | None
        Positive maximum rows of one ``classify`` call, or None for one call per step.
    coarse_factor : int
        Positive node spacing of the coarse grid, in fine grid steps.

    Returns
    -------
    tuple[BoolArray, FloatArray]
        Labels and scores of the full grid, flattened in ``indexing="ij"`` order of
        ``axis_values``. A filled node has a NaN score.

    Notes
    -----
    The fill is well defined. A filled node lies only in coarse cells whose corners have one
    label. Two such cells that hold the same node share a face with coarse corners, so they have
    the same label. A NaN score is correct for a filled node: :func:`_contour_scores` gives it a
    tiny score of its label's sign, and no boundary lies inside a cell with one label.
    """
    shape = tuple(values.size for values in axis_values)
    inside = np.zeros(shape, dtype=bool)
    score = np.full(shape, np.nan)
    known = np.zeros(shape, dtype=bool)

    def classify_nodes(indices: tuple[IntArray, ...]) -> None:
        """Classify the grid nodes at one index array per axis and store their results."""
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
        """Return the full-grid mask of the fine nodes in at least one selected coarse cell."""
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

    The grid has ``ceil(1 / step_size)`` equal segments and both endpoints, so every spacing is at
    most ``step_size``. A slice queries ``(ceil(1 / step_size) + 1) ** displayed`` nodes. The check
    of that count runs before any grid array exists.

    Parameters
    ----------
    step_size : float
        Fraction of the interval length per segment, in (0, 1].
    displayed : int
        Number of displayed coordinates, 1, 2, or 3.
    maximum_grid_points : int | None
        Positive cap on the queried grid nodes. None removes the cap.

    Returns
    -------
    FloatArray, shape (n_segments + 1,)
        Equally spaced fractions from 0 to 1.

    Raises
    ------
    TypeError
        If ``maximum_grid_points`` is neither None nor an integer.
    ValueError
        If ``step_size`` is not a finite value in (0, 1], ``maximum_grid_points`` is not
        positive, or the queried grid nodes exceed ``maximum_grid_points``.

    Notes
    -----
    A step above one most likely is a step in physical units, so the function raises instead of
    drawing one segment.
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
    """Return the validated rows per membership query, or None for one query.

    Raises
    ------
    TypeError
        If the value is neither None nor an integer.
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
    """Give each grid node a score that agrees in sign with its membership label.

    An inside node keeps a score of at most zero, and an outside node keeps a positive score.
    Every other node, NaN included, gets ``-tiny`` inside and ``+tiny`` outside. The module
    docstring explains why.

    Parameters
    ----------
    inside : BoolArray
        Membership label of each grid node.
    score : FloatArray
        Signed score of each node, with the shape of ``inside``. NaN and signed infinity are
        allowed.
    tiny : float
        Positive finite replacement magnitude.

    Returns
    -------
    tuple[FloatArray, BoolArray]
        A new array of label-consistent scores, and the mask of the nodes whose input score
        already agreed with its label.
    """
    consistent = (inside & (score <= 0.0)) | (~inside & (score > 0.0))
    result = np.array(score, dtype=float, copy=True)
    result[inside & ~consistent] = -tiny
    result[~inside & ~consistent] = tiny
    return result, consistent


def _contour_scores(inside: BoolArray, score: FloatArray) -> tuple[FloatArray, float]:
    """Prepare finite label-consistent scores whose zero level is the plotted boundary.

    1. Apply :func:`_label_consistent_scores` with ``tiny = numpy.spacing(border)``, the gap from
       ``border`` to the next float64 number.
    2. Replace ``+inf`` by ``border`` and ``-inf`` by ``-border``. Signed infinity is a membership
       signal; it has no distance magnitude for interpolation.
    3. Replace an exact zero by ``-tiny``: the zero-score replacement of the module docstring.

    Parameters
    ----------
    inside : BoolArray
        Membership label of each grid node.
    score : FloatArray
        Signed score of each node, with the shape of ``inside``.

    Returns
    -------
    tuple[FloatArray, float]
        The prepared scores and the border value ``max(1, max |finite score|)``. Inside nodes hold
        values in ``[-border, 0)``; outside nodes hold values in ``(0, border]``.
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

    1. Prepare the scores with :func:`_contour_scores`.
    2. Add an outside layer of value ``border`` one grid step beyond each envelope face.
    3. Extract the zero level with :func:`designoptpy.core.plotting.marching_tetrahedra` on the
       unit fraction grid, which stays strictly increasing when an interval has zero width.
    4. Clip the vertices to [0, 1]. The outside layer then closes a region that reaches the
       envelope with caps on the envelope faces.
    5. For a zero-width interval, keep only the lower of the two coinciding caps: one sheet at
       the fixed coordinate. A line or point envelope has no drawable triangle, and the envelope
       is never widened to make one.
    6. Map the vertices to physical coordinates with :meth:`Box.interpolate`, merge repeated
       vertices, and remove collapsed and duplicate triangles.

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
        Distinct physical vertices, shape ``(n_vertices, 3)``, and triangle vertex indices, shape
        ``(n_faces, 3)``. Both are empty when no node is inside or when fewer than two envelope
        intervals have positive width.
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

    The function classifies a regular grid over ``region.plot_envelope`` at the displayed
    coordinate. It draws one line per run of consecutive inside nodes. The module docstring
    explains slices and the grid.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes that receive the lines.
    region : CandidateRegion
        Region that supplies the labels and scores (``classify``) and the plotted interval
        (``plot_envelope``).
    step_size : float, default=0.001
        Grid step as a fraction of the plotted interval, in (0, 1]. The grid has
        ``ceil(1 / step_size)`` equal segments and includes both ends.
    fixed_variables : object | None, default=None
        One value per region coordinate: NaN for the displayed coordinate, finite in-bounds
        values for the fixed coordinates. None displays a one-dimensional region whole.
    dimensions : tuple[int, ...] | None, default=None
        The displayed coordinate as a one-element tuple. It must be the NaN coordinate of
        ``fixed_variables``. None takes it from ``fixed_variables``.
    y_value : float, default=0.0
        Vertical position of the lines.
    maximum_grid_points : int | None, default=2_000_000
        Positive cap on the queried grid nodes, ``ceil(1 / step_size) + 1``. A larger count
        raises ValueError before any allocation; increase ``step_size``. None removes the cap.
    membership_batch_size : int | None, default=10_000
        Positive maximum rows of one ``classify`` call. None classifies every node in one call.
        It changes only time and memory, not the drawn intervals.
    **kwargs : object
        Matplotlib line properties of every interval. They replace the defaults: the blue of the
        Paul Tol palette, 3 points wide, with flat line ends.

    Returns
    -------
    tuple[object, ...]
        One line artist per inside interval, in grid order. Empty when no grid node is inside.

    Raises
    ------
    ValueError
        If ``step_size`` lies outside (0, 1], the queried grid nodes exceed
        ``maximum_grid_points``, an integer option is below one, or ``fixed_variables`` or
        ``dimensions`` is invalid.
    TypeError
        If ``maximum_grid_points`` or ``membership_batch_size`` is neither None nor an integer.

    Notes
    -----
    The labels decide the runs. Each end of a run moves to the zero of the straight score line
    between the last inside node and its outside neighbor, at the fraction
    ``s_out / (s_out - s_in)`` of the edge from the outside node. It moves only when both scores
    are finite and agree in sign with their labels; otherwise the scores give no usable crossing,
    and the end stays at the inside node. A run that reaches an end of the envelope keeps that
    end. The crossing is exact for an affine score. A single inside node without usable neighbor
    scores gives a line of zero length.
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
        """Return the zero of the score line between an outside node and an adjacent inside node.

        Both scores are divided by their larger magnitude first. This keeps the crossing
        fraction and reduces the risk of overflow.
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

    The function classifies a regular grid over ``region.plot_envelope`` at the two displayed
    coordinates. It fills the area where the interpolated label-consistent score is at most zero.
    The module docstring explains the method and its accuracy.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes that receive the fill.
    region : CandidateRegion
        Region that supplies the labels and scores (``classify``) and the plotted box
        (``plot_envelope``).
    step_size : float, default=0.001
        Grid step as a fraction of each plotted interval, in (0, 1]. Each axis has
        ``ceil(1 / step_size)`` equal segments and includes both ends.
    fixed_variables : object | None, default=None
        One value per region coordinate: NaN for the two displayed coordinates, finite in-bounds
        values for the fixed coordinates. None displays a two-dimensional region whole.
    dimensions : tuple[int, ...] | None, default=None
        The displayed coordinates in axis order, horizontal then vertical. They must be the NaN
        coordinates of ``fixed_variables``. None uses increasing index order.
    maximum_grid_points : int | None, default=2_000_000
        Positive cap on the queried grid nodes, ``(ceil(1 / step_size) + 1) ** 2``. A larger
        count raises ValueError before any allocation; increase ``step_size``. The outside layer
        is not queried and does not count. None removes the cap. The default admits the default
        step (1,002,001 nodes) and rejects a step below 1/1413, about 0.00071.
    membership_batch_size : int | None, default=10_000
        Positive maximum rows of one ``classify`` call. None classifies every node in one call.
        It changes only time and memory, not the drawn region.
    coarse_factor : int | None, default=None
        None classifies every grid node. A positive integer ``f`` selects coarse-to-fine
        classification (see the module docstring). The classified rows drop from about ``n ** 2``
        to ``(n / f) ** 2`` plus the nodes near the boundary, for ``n`` nodes per axis.
        Tradeoff: the picture can miss a hole, an island, or a thin part of the region that no
        coarse corner label shows. It changes only the picture, not the labels, the result
        signals, or the random streams.
    **kwargs : object
        Matplotlib ``contourf`` properties. Without ``colors``, ``color``, or ``cmap``, the fill
        is the blue of the Paul Tol palette with a thin darker outline on the boundary. Without
        ``alpha``, the fill opacity is 0.25.

    Returns
    -------
    object
        The filled contour set (:class:`matplotlib.contour.QuadContourSet`), or an empty tuple
        when no grid node is inside. A zero-width envelope interval gives a fill of zero area.

    Raises
    ------
    ValueError
        If ``step_size`` lies outside (0, 1], the queried grid nodes exceed
        ``maximum_grid_points``, an integer option is below one, or ``fixed_variables`` or
        ``dimensions`` is invalid.
    TypeError
        If ``maximum_grid_points``, ``membership_batch_size``, or ``coarse_factor`` is neither
        None nor an integer.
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

    This is the sampling step of :func:`plot_candidate_space_2d`, whose parameters and errors it
    shares. It draws nothing, so its record can be drawn again.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, float] | None
        Padded horizontal and vertical node values, the padded score grid of shape
        ``(n_y + 2, n_x + 2)``, and the border value. None when no grid node is inside.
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
    """Fill the zero-level region of a record of :func:`_sample_slice_2d`.

    This is the drawing step of :func:`plot_candidate_space_2d`, with its ``kwargs`` defaults. It
    returns the filled contour set, or an empty tuple for a None record.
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

    The function classifies a regular grid over ``region.plot_envelope`` at the three displayed
    coordinates. It draws the zero-level surface of the label-consistent scores as one triangle
    collection. The module docstring explains the method and its accuracy.

    Parameters
    ----------
    axes : Axes
        Matplotlib three-dimensional axes that receive the surface.
    region : CandidateRegion
        Region that supplies the labels and scores (``classify``) and the plotted box
        (``plot_envelope``).
    step_size : float, default=0.01
        Grid step as a fraction of each plotted interval, in (0, 1]. Each axis has
        ``ceil(1 / step_size)`` equal segments and includes both ends.
    fixed_variables : object | None, default=None
        One value per region coordinate: NaN for the three displayed coordinates, finite
        in-bounds values for the fixed coordinates. None displays a three-dimensional region
        whole.
    dimensions : tuple[int, ...] | None, default=None
        The displayed coordinates in axis order: x, y, then z. They must be the NaN coordinates
        of ``fixed_variables``. None uses increasing index order.
    maximum_grid_points : int | None, default=2_000_000
        Positive cap on the queried grid nodes, ``(ceil(1 / step_size) + 1) ** 3``. A larger
        count raises ValueError before any allocation; increase ``step_size``. The outside layer
        is not queried and does not count. None removes the cap. The default admits the default
        step (1,030,301 nodes) and rejects a step below 1/124, about 0.0081.
    membership_batch_size : int | None, default=10_000
        Positive maximum rows of one ``classify`` call. None classifies every node in one call.
        It changes only time and memory, not the drawn surface.
    coarse_factor : int | None, default=None
        Coarse-to-fine classification, as in :func:`plot_candidate_space_2d`. With it, the
        one-grid-step bound of the vertices holds only inside the refined cells.
    **kwargs : object
        Matplotlib ``Poly3DCollection`` properties. Without ``facecolor(s)``, each triangle takes
        the blue of the Paul Tol palette, shaded by the direction of the triangle. Without
        ``edgecolor(s)``, a surface with these default faces and no ``alpha`` gets edges in the
        face colors, which close the hairline seams between triangles. Any other surface gets no
        edges.

    Returns
    -------
    mpl_toolkits.mplot3d.art3d.Poly3DCollection
        One triangle collection added to ``axes``. It holds no triangle when no grid node is
        inside, or when fewer than two envelope intervals have positive width. An envelope with
        one zero-width interval gives one sheet at its fixed coordinate.

    Raises
    ------
    ValueError
        If ``step_size`` lies outside (0, 1], the queried grid nodes exceed
        ``maximum_grid_points``, an integer option is below one, or ``fixed_variables`` or
        ``dimensions`` is invalid.
    TypeError
        If ``maximum_grid_points``, ``membership_batch_size``, or ``coarse_factor`` is neither
        None nor an integer.

    Notes
    -----
    The triangles between the vertices are not checked against the membership, so the accuracy
    bound of the module docstring applies to the vertices. This also holds for the cut edges where
    the boundary meets an envelope face. A cap vertex on an envelope face starts on an edge to
    the outside layer, and clipping moves it back to its inside face node. The cut edge therefore
    joins the crossings on the face edges only.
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

    This is the sampling step of :func:`plot_candidate_space_3d`, whose parameters and errors it
    shares. It draws nothing, so its record can be drawn again.

    Returns
    -------
    tuple[FloatArray, IntArray]
        Vertices, shape ``(n_vertices, 3)``, and triangle vertex indices, shape ``(n_faces, 3)``,
        from :func:`_closed_surface`.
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
    """Add the triangles of a record of :func:`_sample_slice_3d` to the axes and return them.

    This is the drawing step of :func:`plot_candidate_space_3d`, with its ``kwargs`` defaults.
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
        # The grid surface follows a crease between two flat parts in steps of one grid cell, so
        # flat shading draws a sawtooth along each crease. Averaging the brightness over the
        # triangles that share a vertex, twice, turns the sawtooth into a short gradient. The
        # brightness is averaged, not the normals, because the triangle orientation is not
        # consistent.
        if faces.shape[0]:
            flat = facing
            counts = np.bincount(faces.ravel(), minlength=vertices.shape[0]).astype(float)
            for _ in range(2):
                vertex_facing = np.bincount(
                    faces.ravel(), weights=np.repeat(facing, 3), minlength=vertices.shape[0]
                ) / np.maximum(counts, 1.0)
                facing = vertex_facing[faces].mean(axis=1)
            # A planar facet, such as a cut of a planar-trimmed region, is a large group of
            # triangles with one normal direction. It keeps its one flat brightness. A stair
            # triangle within a few grid cells of a facet takes the brightness of the nearest
            # facet triangle, so the crease between two facets is a sharp line without a
            # gradient fringe. Only triangles away from every facet, on a curved surface, keep
            # the averaged brightness.
            units = normals / np.where(lengths > 0.0, lengths, 1.0)[:, np.newaxis]
            largest = np.argmax(np.abs(units), axis=1)
            units *= np.sign(units[np.arange(units.shape[0]), largest])[:, np.newaxis]
            _, group, group_count = np.unique(
                np.round(units, 3), axis=0, return_inverse=True, return_counts=True
            )
            group = group.reshape(-1)
            area = np.bincount(group, weights=lengths)
            planar = (area[group] >= 0.01 * lengths.sum()) & (group_count[group] >= 8)
            if np.any(planar) and not np.all(planar):
                from scipy.spatial import cKDTree

                centers = triangles.mean(axis=1)
                cell = float(np.median(np.linalg.norm(triangles[:, 1] - triangles[:, 0], axis=1)))
                distance, nearest = cKDTree(centers[planar]).query(centers[~planar])
                near = distance <= 3.0 * cell
                stair = np.flatnonzero(~planar)[near]
                facing[stair] = flat[np.flatnonzero(planar)[nearest[near]]]
            facing = np.where(planar, flat, facing)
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

    The function selects :func:`plot_candidate_space_1d`, :func:`plot_candidate_space_2d`, or
    :func:`plot_candidate_space_3d` from the number of displayed coordinates. The module
    docstring explains slices, the grid, and its accuracy.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes that receive the drawing; three-dimensional axes for three displayed
        coordinates.
    region : CandidateRegion
        Region that supplies the labels and scores (``classify``) and the plotted box
        (``plot_envelope``).
    dimensions : tuple[int, ...] | None, default=None
        Unique zero-based coordinates shown on the axes, in axis order. The omitted coordinates
        are fixed, by default at the midpoints of ``region.bounds``.
    fixed_variables : object | None, default=None
        Without ``dimensions``: one value per region coordinate, NaN for each displayed
        coordinate and finite in-bounds values for the fixed coordinates. With ``dimensions``:
        this full vector, or only the values of the omitted coordinates in increasing index
        order. None fixes the omitted coordinates at their midpoints, or, without
        ``dimensions``, displays the whole region.
    step_size : float | None, default=None
        Grid step as a fraction of each plotted interval, in (0, 1]. None selects 0.001 for one or
        two displayed coordinates and 0.01 for three. A smaller step can show smaller features;
        the work grows as about ``step_size ** -k`` for ``k`` displayed coordinates.
    maximum_grid_points : int | None, default=2_000_000
        Positive cap on the queried grid nodes, ``(ceil(1 / step_size) + 1) ** k``. A larger
        count raises ValueError before any allocation; increase ``step_size``. None removes the
        cap.
    membership_batch_size : int | None, default=10_000
        Positive maximum rows of one ``classify`` call. None classifies every node in one call.
        It changes only time and memory.
    coarse_factor : int | None, default=None
        Coarse-to-fine classification of two- and three-dimensional slices, as in
        :func:`plot_candidate_space_2d`. A one-dimensional slice ignores it.
    **kwargs : object
        Artist properties, passed unchanged to the selected plotter.

    Returns
    -------
    object
        The artists of the selected plotter: a tuple of lines in one dimension, a filled contour
        set or an empty tuple in two dimensions, or one triangle collection in three dimensions.

    Raises
    ------
    ValueError
        If ``dimensions`` or ``fixed_variables`` is invalid, the slice does not have one to three
        displayed coordinates, or the selected plotter rejects an option value.
    TypeError
        If the selected plotter rejects an option type.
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

    Component optimization returns one candidate region per component
    (``ComponentOptimizationResult.candidate_regions``). The module docstring explains why each
    region can be shown whole. The function draws each region with :func:`plot_region`: one panel
    per region (tiles), or all regions on one axes (overlay). The caller creates the figure,
    labels the axes, and sets the titles.

    Parameters
    ----------
    axes : Axes, sequence of Axes, or ndarray of Axes
        One Axes overlays every region on it. A sequence or array holds one Axes per region, in
        region order; an array is read in row-major order. A three-coordinate region needs
        Axes3D; a one- or two-coordinate region needs two-dimensional axes.
    regions : sequence of CandidateRegion
        One region per component, each with one to three coordinates. An empty sequence draws
        nothing.
    step_size, maximum_grid_points, membership_batch_size, coarse_factor
        Grid options of :func:`plot_region`, with its defaults, for every region.
    **kwargs : object
        Artist properties of every region, passed to :func:`plot_region`.

    Returns
    -------
    tuple of object
        The artists of :func:`plot_region` for each region, in region order. Empty for no
        regions.

    Raises
    ------
    TypeError
        If ``kwargs`` holds ``dimensions`` or ``fixed_variables``, ``axes`` holds an object that
        is not an Axes, or a three-coordinate region meets two-dimensional axes.
    ValueError
        If a region has more than three coordinates, the number of axes differs from the number
        of regions, an overlay mixes coordinate counts or holds one-coordinate regions, or a one-
        or two-coordinate region meets Axes3D. These checks run before anything is drawn.

    Notes
    -----
    :func:`plot_region` classifies the grid of a region only when it draws that region. An error
    for a later region, such as a grid above ``maximum_grid_points``, propagates and leaves the
    earlier regions drawn.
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
    """Display surface of an xy component region times a z component interval.

    :func:`component_product_mesh` returns this record.

    Attributes
    ----------
    vertices : FloatArray
        Two rows per accepted xy sample, in input order: row ``2k`` holds sample ``k`` at the
        smallest accepted z value, and row ``2k + 1`` holds it at the largest. Shape
        ``(2 * n_accepted_xy, 3)``, or ``(0, 3)`` without a definition.
    faces : IntArray
        Outward-oriented triangles as zero-based rows of ``vertices``, int64 with shape
        ``(n_faces, 3)``. The shape is ``(0, 3)`` unless ``product_dimension == 3``.
    projection_defined : tuple[bool, bool]
        Whether the xy component and the z component each have an accepted sample. The two
        flags are independent.
    product_dimension : int | None
        Affine dimension of the sampled product: 0 a point, 1 a line, 2 a plane, 3 a solid.
        None without a definition, or when the orientation arithmetic leaves the float64 range
        (unavailable). It is never 0 for "unavailable".
    """

    vertices: FloatArray
    faces: IntArray
    projection_defined: tuple[bool, bool]
    product_dimension: int | None

    @property
    def has_definition(self) -> bool:
        """Return whether both projections are defined, so that a product exists."""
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

    The inputs are the definition samples of two candidate regions (``region.definition.samples``
    and ``region.definition.is_inside``): a two-coordinate component (the xy plane) and a
    one-coordinate component (the z axis). The function extrudes every accepted xy sample
    between the smallest and the largest accepted z value. It closes the extruded points with the
    triangles of a prism over their convex hull. The module docstring explains the construction
    and its limits.

    Parameters
    ----------
    xy_samples : array_like
        Finite real matrix of shape (n, 2), one xy sample per row. Zero rows are allowed. Every
        value must be finite, also in a rejected row.
    xy_inside : array_like
        One binary label per xy row, shape (n,): Booleans, or finite numeric zeros and ones. A
        true label accepts the row.
    z_samples : array_like
        Finite real matrix of shape (m, 1), or a vector of shape (m,). Zero rows are allowed.
    z_inside : array_like
        One binary label per z row, shape (m,).

    Returns
    -------
    ComponentProductMesh
        One of four outcomes:

        - No definition: a component has no accepted sample. ``vertices`` and ``faces`` are
          empty and ``product_dimension`` is None. The flag of the other component keeps its
          value.
        - Lower dimension: the accepted xy samples are one point or lie on one line, or all
          accepted z values are equal. ``product_dimension`` is 0, 1, or 2, ``vertices`` holds
          the extruded samples, and ``faces`` is empty.
        - Unavailable: an orientation value of the hull computation is not finite.
          ``product_dimension`` is None, ``faces`` is empty, and ``vertices`` is kept.
        - Closed surface: ``product_dimension`` is 3, and ``faces`` holds ``4 h - 4`` triangles
          for ``h`` hull vertices: the bottom cap (normal ``-z``), the top cap (normal ``+z``),
          then two side triangles per hull edge.

        Duplicate and interior samples keep their vertex rows.

    Raises
    ------
    ValueError
        If ``xy_samples`` is not a finite real (n, 2) matrix, ``z_samples`` is not a finite real
        (m, 1) matrix or (m,) vector, or ``xy_inside`` or ``z_inside`` does not hold one binary
        label per row. The message names the argument.

    Notes
    -----
    The hull: the function sorts the accepted rows by ``(x, y, row index)`` and keeps the first
    row of each run of equal points (``-0.0`` equals ``0.0``). Each chain of Andrew's monotone
    chain drops its last point while the orientation value
    ``(a_x - o_x) (b_y - o_y) - (a_y - o_y) (b_x - o_x)`` of the last two chain points and the next
    point is not positive. The hull lists its vertices counterclockwise (seen from ``+z``) from the
    lexicographically smallest point. Points on a hull edge are not hull vertices.

    Numeric domain: coordinates with absolute values up to ``1e153`` always give finite
    orientation values, because each product stays below ``4e306`` and their difference below
    ``8e306``. Larger coordinates can give ``product_dimension = None``; the function never
    guesses a dimension. The orientation test has no tolerance, so nearly collinear samples with
    a positive computed orientation value form a thin prism.

    ``designoptpy.core.plotting.plot_convex_hull_3d(axes, mesh.vertices, mesh.faces, color=...,
    alpha=...)`` draws the faces when ``mesh.faces`` has rows. It draws the supplied triangles and
    computes no hull.

    Examples
    --------
    A triangle of xy samples times the z interval [0, 2] gives a prism. The interior sample keeps
    its two vertex rows but is not a hull vertex, so the prism has ``4 * 3 - 4 = 8`` triangles.

    >>> mesh = component_product_mesh(
    ...     [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.2, 0.2]], [True, True, True, True],
    ...     [0.0, 2.0], [True, True])
    >>> mesh.product_dimension, mesh.vertices.shape, mesh.faces.shape
    (3, (8, 3), (8, 3))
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
    """Figure, axes, evaluated projections, and inputs of :func:`plot_selective_projection`.

    The generator state and the effective options record how the figure arose (its provenance).
    A reader can reproduce or audit the figure without the code that made it.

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
        Effective layout options: the subplot grid, the axis labels, and the projection options.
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
    """Sample and classify selected two-variable projections without drawing them.

    For each pair, the function samples the two coordinates over the design space and every
    other coordinate inside the solution box (see the module docstring). The records keep
    performance, physical feasibility, and model rejection apart. Their deficits are the raw
    evaluator deficits; ``performance_active`` applies only to the labels, scores, and violation
    indices.

    Parameters
    ----------
    evaluator : DesignEvaluator | BottomUpMapping
        Evaluator, or a bottom-up mapping that the function wraps with the limits below. It
        receives a design matrix with one sample per row and returns one result row per design.
    solution_box : Box
        Box that bounds every coordinate outside the displayed pair, inside ``design_space``.
    design_space : Box
        Bounds of each design coordinate.
    desired_pairs : tuple[tuple[int, int], ...] | None, default=None
        Zero-based pairs of distinct design coordinates. None selects every pair.
    number_samples : int, default=3_000
        Positive number of full designs sampled for each pair.
    maximum_total_samples : int | None, default=2_000_000
        Positive cap on the pair count times ``number_samples``. A larger request raises
        ValueError before any pair is formed or sampled. None removes the cap. Supplied
        ``design_samples`` bypass this cap.
    requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
        Rule of the intermediate acceptance and usefulness labels. For the same samples, it does
        not change the performance and feasibility masks, the scores, or the drawn categories.
    maximum_evaluation_batch_size : int, default=10_000
        Positive maximum rows of one evaluator call.
    retain_full_evidence : bool, default=True
        True keeps the full designs, raw measures, deficits, and evaluator metadata of every
        pair; memory then grows with ``number_samples`` times the pair count. False keeps only the
        projected coordinates, labels, scores, and violation diagnostics; the measures and
        deficits are None, and the metadata is None or holds only ``source_row_indices``.
    rng : numpy.random.Generator | int | None, default=None
        Random source of the samples; sampling advances it. An integer seed or None creates a
        generator with :func:`numpy.random.default_rng`.
    sampling_method : Callable[..., object] | None, default=None
        Projection sampler, called as
        ``sampling_method(projection_box, number_samples, rng, **sampling_options)``. It returns a
        finite real ``(number_samples, n_variables)`` array inside ``projection_box``. None selects
        uniform sampling.
    sampling_options : Mapping[str, object] | None, default=None
        Keyword options of ``sampling_method``. Nonempty options without ``sampling_method``
        raise ValueError when samples are drawn.
    design_samples : array_like, shape (n_rows, n_variables), optional
        Finite designs to evaluate once instead of sampling. Each panel takes the rows whose
        displayed coordinates lie inside the design space and whose other coordinates lie inside
        the solution box, so panel sizes can differ and can be zero. ``number_samples`` and the
        sampler are then unused. The metadata entry ``source_row_indices`` identifies the input
        rows, also in compact records.
    marker_colors_criterion : {"worst", "random"}, default="worst"
        Violation index of each performance-bad row: its worst active violation, or a random
        active violation. The random choice draws from a separate marker stream, derived from the
        state of ``rng`` before the first draw without advancing it, so the samples do not depend
        on this choice. Model-rejected rows get no violation index. The index does not show
        acceptance under ``requirement_space``.
    performance_active : array_like | None, default=None
        Boolean vector that selects the performance-deficit columns of the labels, scores, and
        violation indices. None selects every column. Positive-infinity rejection stays active
        for every column.
    performance_scoring : DeficitScoringPolicy | None, default=None
        Performance ranking policy; a disabled requirement scores neutral negative infinity.
        The physical feasibility label needs no score, so it takes no policy.
    performance_measure_lower_limit : float | FloatArray | None, default=None
        Lower performance limit of a bottom-up mapping: one value, or an array that broadcasts
        to the data shape. A bottom-up mapping requires both performance limits.
    performance_measure_upper_limit : float | FloatArray | None, default=None
        Upper performance limit of a bottom-up mapping, in the same form.
    physical_feasibility_lower_limit : float | FloatArray, default=-inf
        Lower physical feasibility limit of a bottom-up mapping, in the same form.
    physical_feasibility_upper_limit : float | FloatArray, default=0.0
        Upper physical feasibility limit of a bottom-up mapping, in the same form.
    batch_across_pairs : bool, default=False
        True draws the rows of all pairs first, in pair order, evaluates them in batches of
        ``maximum_evaluation_batch_size`` rows across pairs, and then classifies each pair by
        itself. The evaluator calls drop from at least one per pair to
        ``ceil(pairs * number_samples / maximum_evaluation_batch_size)``, which helps an evaluator
        with a fixed cost per call. It requires a row-independent evaluator: the deficits of a row
        must not depend on the other rows of its batch. With a sampler that draws only from
        ``rng``, the samples and markers equal those of the default. Tradeoffs: the rows of all
        pairs are in memory at once. The metadata of a pair is a row slice of the combined
        evaluation: known numeric arrays are sliced, ``source_row_indices`` gives the rows of the
        combined batch, and ``source_evaluation_metadata`` is one read-only record of the combined
        metadata that every pair shares. Supplied ``design_samples`` ignore this option.

    Returns
    -------
    tuple[ProjectionEvaluation, ...]
        One record per pair, in pair order. :class:`~designoptpy.sso.ProjectionEvaluation`
        defines the fields.

    Raises
    ------
    TypeError
        If ``retain_full_evidence`` or ``batch_across_pairs`` is not a bool, or
        ``performance_scoring`` is neither a DeficitScoringPolicy nor None.
    ValueError
        If ``solution_box`` is not inside ``design_space``, a pair or count is invalid, the total
        sample count exceeds ``maximum_total_samples``, ``marker_colors_criterion`` is unknown,
        ``design_samples`` is empty, not finite, or has the wrong column count, or a bottom-up
        mapping lacks a performance limit.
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
    marker_colors_criterion = parse_choice(
        marker_colors_criterion, ("worst", "random"), name="marker_colors_criterion"
    )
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
    handles: Sequence[Artist | tuple[Artist, ...]],
    labels: Sequence[str],
    *,
    maximum_columns: int,
    title: str | None = None,
    title_fontsize: float | None = None,
    handler_map: dict[Artist | type, HandlerBase] | None = None,
    fill_rows: bool = False,
) -> tuple[Legend, int]:
    """Add a figure legend above the axes with the most columns that fit the figure width.

    Parameters
    ----------
    figure : Figure
        Figure that receives the legend.
    handles : Sequence[Artist | tuple[Artist, ...]]
        Legend keys; a tuple draws its artists on top of each other.
    labels : Sequence[str]
        Legend texts, one per key.
    maximum_columns : int
        Largest number of legend columns to try, at least 1.
    title : str or None, default=None
        Legend title; ``None`` draws none.
    title_fontsize : float or None, default=None
        Size of the title in points; ``None`` uses the legend text size.
    handler_map : dict or None, default=None
        Legend handlers by handle type, added to the Matplotlib defaults.
    fill_rows : bool, default=False
        Whether the entries read row by row, left to right. False keeps the Matplotlib order,
        column by column.

    Returns
    -------
    Legend
        The legend, placed with ``loc="outside upper center"`` and without a frame.
    int
        Number of legend columns, from 1 to ``maximum_columns``.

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
        order = list(range(len(handles)))
        if fill_rows:
            # Matplotlib fills columns, the first ``len % columns`` of them one entry longer.
            # Entry k of the reading order goes to row k // columns of column k % columns.
            rows = -(-len(handles) // columns)
            filled = len(handles) - (rows - 1) * columns
            order = [
                row * columns + column
                for column in range(columns)
                for row in range(rows if column < filled else rows - 1)
            ]
        legend = figure.legend(
            # A tuple handle draws one combined key (HandlerTuple); the stubs list artists only.
            cast(list[Artist], [handles[index] for index in order]),
            [labels[index] for index in order],
            loc="outside upper center",
            ncols=columns,
            frameon=False,
            title=title,
            # The style can give titles a larger size; the entry size is set explicitly.
            title_fontsize=(
                plt.rcParams["legend.fontsize"] if title_fontsize is None else title_fontsize
            ),
            alignment="left",
            handler_map=handler_map,
        )
        # A multi-line title gets the line spacing of the entries, so its lines stay apart.
        legend.get_title().set_linespacing(1.4)
        for legend_handle in legend.legend_handles:
            if isinstance(legend_handle, PathCollection):
                legend_handle.set_sizes([30.0])
                legend_handle.set_linewidth(max(1.0, *np.atleast_1d(legend_handle.get_linewidth())))
        if (
            columns == 1
            or get_renderer is None
            or legend.get_window_extent(get_renderer()).width <= 0.97 * figure.bbox.width
        ):
            return legend, columns
        legend.remove()
        columns -= 1


def _center_legend_and_panels(
    figure: Figure, legend: Legend, notes: Legend | None = None, *, fit_height: bool = False
) -> None:
    """Remove the empty bands of a figure legend above square panels and center the block.

    Parameters
    ----------
    figure : Figure
        Figure with a constrained layout, square axes, and ``legend`` above them.
    legend : Legend
        Figure legend placed ``"outside upper center"``.
    notes : Legend or None, default=None
        Note block placed ``"outside lower center"`` (:func:`_add_notes`), which stays
        directly below the panels; None when the figure has no notes.
    fit_height : bool, default=False
        Lower the figure by the height that the square panels leave unused, instead of
        centering the block, for a figure whose shape is only a default. A figure that cannot
        be lower, and any figure with False, keeps its size.

    Notes
    -----
    Constrained layout centers a square axes inside its grid cell. A figure of a fixed shape
    that is wider than its square panels need leaves the extra height above and below the
    panels, so the legend and the notes stand apart from them. This function measures both
    bands, anchors the legend at the top and the notes at the bottom of the centered block,
    and restricts the layout of the panels to the rectangle between them (the ``rect``
    setting of the constrained layout). A figure without a constrained layout or without a
    canvas that measures text keeps its layout.
    """
    engine = figure.get_layout_engine()
    get_renderer = getattr(figure.canvas, "get_renderer", None)
    if not isinstance(engine, ConstrainedLayoutEngine) or get_renderer is None:
        return
    if fit_height:
        # The equal scale leaves each square axes lower than its layout cell. The figure loses
        # that unused height, the smallest of each panel row. The layout margins change with
        # the height, so a few passes correct the step: a panel that the height now limits
        # gives back the height that its width still allows, up to the height of the shape.
        shape_height = figure.get_figheight()
        for _ in range(4):
            engine.execute(figure)
            changes: dict[float, float] = {}
            for axes in figure.axes:
                if not axes.get_visible():
                    continue
                axes.apply_aspect()
                cell = axes.get_position(original=True)
                active = axes.get_position(original=False)
                if active.width < cell.width - 1e-4 and active.width > 0.0:
                    change = -(cell.width - active.width) * active.height / active.width
                else:
                    change = cell.height - active.height
                row = round(cell.y0, 3)
                changes[row] = min(changes.get(row, change), change)
            height = min(
                shape_height,
                figure.get_figheight() - sum(changes.values()) * figure.get_figheight(),
            )
            if abs(height - figure.get_figheight()) <= 0.01:
                break
            figure.set_figheight(height)
        if figure.get_figheight() < shape_height - 0.01:
            # The legend and the notes keep the layout gaps; anchoring them would narrow the
            # layout rectangle and shrink the panels again.
            figure.draw_without_rendering()
            return
    figure.draw_without_rendering()
    renderer = get_renderer()
    height = figure.bbox.height
    panels = [
        box
        for axes in figure.axes
        if axes.get_visible() and (box := axes.get_tightbbox(renderer)) is not None
    ]
    if not panels or height <= 0.0:
        return
    top = max(box.y1 for box in panels) / height
    bottom = min(box.y0 for box in panels) / height
    legend_bottom = legend.get_window_extent(renderer).y0 / height
    notes_top = 0.0 if notes is None else notes.get_window_extent(renderer).y1 / height
    # Keep a gap of about one legend row between the legend and the panels, and at the bottom.
    gap = 0.3 * plt.rcParams["legend.fontsize"] / 72.0 * figure.dpi / height
    extra = max(0.0, legend_bottom - top - gap) + max(0.0, bottom - notes_top - gap)
    if extra <= 0.02:
        return
    # An anchored legend leaves the layout, so the rectangle of the panels ends below it and,
    # with notes, starts above them.
    legend.set_bbox_to_anchor((0.5, 1.0 - 0.5 * extra), transform=figure.transFigure)
    legend.set_loc("upper center")
    if notes is not None:
        notes.set_bbox_to_anchor((0.5, 0.5 * extra), transform=figure.transFigure)
        notes.set_loc("lower center")
    engine.set(rect=(0.0, 0.5 * extra + notes_top, 1.0, legend_bottom - extra - notes_top))
    figure.draw_without_rendering()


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
    box_label: str = "solution box",
    valid_options: Mapping[str, Any] | None = None,
    bad_options: Mapping[str, Any] | None = None,
    infeasible_options: Mapping[str, Any] | None = None,
    interval_options: Mapping[str, Any] | None = None,
    box_options: Mapping[str, Any] | None = None,
    axis_label_options: Mapping[str, Any] | None = None,
    fix_navigation: bool = True,
) -> tuple[PathCollection, ...]:
    """Plot the samples of one projection in separate diagnostic categories.

    The function draws four sample categories, then the projected solution box. The categories
    keep performance, physical feasibility, and model rejection apart (see the module
    docstring). They are not the acceptance set of a requirement space: under the default
    Omega2, a good but physically infeasible row is acceptable and not useful, and this plot
    draws it with a ring.

    Parameters
    ----------
    axes : Axes
        Matplotlib axes that receive the drawing.
    projection : ProjectionEvaluation
        Evaluated two-variable projection.
    axes_labels : tuple[str, str] | None, default=None
        Horizontal and vertical axis labels. None sets no label.
    requirement_colors : Sequence[object] | object, default=BAD_COLOR
        One Matplotlib color for every violated requirement, or one color per requirement in
        one-based index order; an index beyond the sequence uses the last color. A value that
        Matplotlib accepts as one color, such as ``(1, 0, 0)``, is one color. The default is the
        red of bad designs in every DesignOptPy figure.
    requirement_labels : Sequence[str] | None, default=None
        Legend labels in one-based requirement order. None, or an index beyond the sequence,
        gives ``"violates requirement <index>"``.
    rejected_color : object, default=NEUTRAL_COLOR
        Matplotlib color of the model-rejected rows (dark grey by default).
    plot_intervals : bool, default=True
        Whether to draw dashed guides at the lower and upper limits of the projected solution
        box.
    plot_solution_box : bool, default=True
        Whether to draw the outline of the projected solution box. Set False to draw your own
        bound lines.
    box_label : str, default="solution box"
        Legend label of the box outline. Name a box that no solver computed for what it is,
        such as ``"design box"``: "solution box" claims a computed result. A ``label`` in
        ``box_options`` replaces it.
    valid_options : Mapping[str, Any] | None, default=None
        ``Axes.scatter`` options of the valid rows.
    bad_options : Mapping[str, Any] | None, default=None
        ``Axes.scatter`` options of the requirement categories and of the model-rejected rows.
    infeasible_options : Mapping[str, Any] | None, default=None
        ``Axes.scatter`` options of the physically infeasible rows.
    interval_options : Mapping[str, Any] | None, default=None
        Matplotlib line options of the interval guides.
    box_options : Mapping[str, Any] | None, default=None
        Keyword options of :func:`plot_box` for the solution box. None draws it in a dark shade
        of the blue of a computed result, 1.8 points wide below the samples, with a 0.6 point
        centerline above them.
    axis_label_options : Mapping[str, Any] | None, default=None
        Matplotlib text options of the axis labels.
    fix_navigation : bool, default=True
        Whether to disable pan and zoom on ``axes`` after drawing.

    Returns
    -------
    tuple[PathCollection, ...]
        Scatter collections in call order: physically infeasible, one per requirement index
        from 1 to the largest assigned index, model rejected (only when a row is rejected), and
        valid.

    Raises
    ------
    ValueError
        If ``requirement_colors`` is an empty sequence or a color is invalid.

    Notes
    -----
    The categories:

    1. Dark-red open rings: physically infeasible rows.
    2. Requirement marks, red by default: rows whose ``requirement_violated`` index is ``k``. A
       cross marks requirement 1, then an open triangle, square, diamond, and downward
       triangle, repeated after the fifth. A model-rejected row has index 0, so it never
       appears here.
    3. Plus signs in ``rejected_color``: model-rejected rows.
    4. Green dots: valid rows, with good performance, physical feasibility, and no rejection.

    A physically infeasible row can also carry a requirement mark or a rejection mark. A row with
    a positive-infinity physical feasibility deficit is both rejected and physically infeasible.
    The legend calls the green dots "valid design" when the problem has physical feasibility
    requirements or its requirement layout is unknown, and "good design" when it has none. Above
    400 rows, the marks shrink with the row count, so a dense projection does not become a solid
    block. The rings are drawn first, then the valid dots, then the requirement and rejection
    marks, so a bad sample is never hidden under a good one.

    In each scatter option mapping, a supplied option replaces the default of the same name. A
    supplied color option (``c``, ``color``, ``facecolor(s)``, or ``edgecolor(s)``) replaces all
    default colors of the category. A supplied ``label`` replaces the default legend label.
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
    # Above 400 rows the markers shrink with the row count (down to 15 % of their area),
    # so dense projections stay readable.
    density = max(0.15, min(1.0, 400.0 / max(len(projection.samples), 1)))
    # Bad marks stay a little smaller and thinner than the good dots, so a dense red field
    # does not dominate the good region and the solution box.
    bad_defaults = {"s": 18 * density, "marker": "x", "linewidths": 0.4 + 0.4 * density}
    artists: list[PathCollection] = []

    def scatter(mask: BoolArray, style: Mapping[str, object]) -> None:
        """Draw the rows selected by ``mask`` as one scatter collection and keep the collection."""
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
                "edgecolors": [to_rgba(INFEASIBLE_RING_COLOR)],
                # About 1.5 times the diameter of a requirement mark, so a ring leaves a gap
                # around the mark inside it.
                "s": 40 * density,
                "marker": "o",
                "linewidths": 0.5 + 0.4 * density,
                "label": "physically infeasible",
                # Below the valid dots and the bad marks (zorder 1).
                "zorder": 0.98,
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
            {
                "c": GOOD_COLOR,
                "s": 30 * density,
                "marker": ".",
                # A thin edge: the default edge of the figure style would double a dense dot.
                "linewidths": 0.5,
                "label": valid_label,
                # Below the requirement and rejection marks, so a bad sample is never hidden
                # under a good one, for example inside the solution box.
                "zorder": 0.99,
            },
            valid_options,
        ),
    )
    axes.set_xlim(projection.design_space.lower[x], projection.design_space.upper[x])
    axes.set_ylim(projection.design_space.lower[y], projection.design_space.upper[y])
    if axes_labels is not None:
        labels_style = {} if axis_label_options is None else dict(axis_label_options)
        axes.set_xlabel(axes_labels[0], **labels_style)
        axes.set_ylabel(axes_labels[1], **labels_style)
    # The box-interval guides are a lighter grey than the box, so the box stands out. They lie
    # below the samples and below the box, which they meet at its edges.
    interval_style = {
        "linestyle": "--",
        "color": "#888888",
        "linewidth": 1.2,
        "zorder": 0.85,
    }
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
        drawn_box = Box(
            projection.solution_box.lower[[x, y]],
            projection.solution_box.upper[[x, y]],
        )
        if box_options is None:
            color = to_hex(darker_color(ITEM_COLORS[0]))
            # The full stroke lies below the samples, so a sample on the outline keeps its
            # shape. A thin centerline above the samples and the dashed interval guides (lines,
            # drawn at 2) keeps the outline continuous where the samples are dense.
            plot_box(axes, drawn_box, color=color, line_width=1.8, zorder=0.9, label=box_label)
            plot_box(axes, drawn_box, color=color, line_width=0.6, zorder=2.5, label="_nolegend_")
        else:
            # The label names the box in a legend; supplied options can replace it.
            plot_box(axes, drawn_box, **{"label": box_label, **box_options})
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
    """Evaluate and plot every requested two-variable projection in one figure.

    The function runs :func:`evaluate_selective_projection` and draws each projection with
    :func:`plot_projection` in a square panel. It creates the figure, or draws into a supplied
    figure or axes, which stay the caller's. Without supplied axes, the figure gets one legend
    above the panels and the sampling notes below them; one note counts, per panel, the samples
    inside the box in the two shown coordinates and the bad (not valid) samples among them. The
    legend names each category that a
    panel draws, and always the valid (or good) designs, also when no panel draws one. A figure
    that the function creates is closed again if an error occurs.

    Parameters
    ----------
    evaluator, solution_box, design_space, desired_pairs, number_samples
        As in :func:`evaluate_selective_projection`, with the same defaults.
    maximum_total_samples : int | None, default=2_000_000
        As in :func:`evaluate_selective_projection`, but checked before any figure is made.
    maximum_evaluation_batch_size, batch_across_pairs, retain_full_evidence, requirement_space
        As in :func:`evaluate_selective_projection`, with the same defaults.
    rng : numpy.random.Generator | int | None, default=None
        As in :func:`evaluate_selective_projection`. The result keeps its state before sampling.
    sampling_method, sampling_options, marker_colors_criterion, performance_active
        As in :func:`evaluate_selective_projection`, with the same defaults.
    performance_scoring, performance_measure_lower_limit, performance_measure_upper_limit
        As in :func:`evaluate_selective_projection`, with the same defaults.
    physical_feasibility_lower_limit, physical_feasibility_upper_limit
        As in :func:`evaluate_selective_projection`, with the same defaults.
    columns : int, default=2
        Largest number of subplot columns when ``plot_grid`` is None. Fewer projections than
        ``columns`` take one column each, so no panel stays empty.
    plot_grid : tuple[int, int] | None, default=None
        Explicit positive ``(rows, columns)`` layout with room for every projection.
    figure : Figure | None, default=None
        Existing figure that receives the subplots. It excludes ``axes`` and ``figure_options``.
    axes : Axes | Sequence[Axes] | numpy.ndarray | None, default=None
        Existing axes of one figure, at least one per projection; surplus axes stay untouched.
        It excludes ``figure`` and ``figure_options``.
    axes_labels : Sequence[str] | None, default=None
        One label per design variable. Each panel takes the labels of its pair. They override an
        ``axes_labels`` entry of ``projection_options``. Without both, the panels read ``x_1``,
        ``x_2``, and so on (one-based).
    figure_options : Mapping[str, Any] | None, default=None
        Options of :func:`matplotlib.pyplot.subplots` when the function creates the figure.
    projection_options : Mapping[str, Any] | None, default=None
        Keyword options of :func:`plot_projection` for every panel. An ``axes_labels`` entry
        gives the two axis labels of every panel.
    save_folder : str | Path | None, default=None
        Folder that receives the figure as ``SelectiveDesignSpaceProjection``. None saves
        nothing.
    close_after_saving : bool, default=False
        Whether to close the figure after it is saved.
    save_options : Mapping[str, Any] | None, default=None
        Save options, as in :func:`plot_box_metrics`.
    figure_formatter : Callable[[Figure], object] | None, default=None
        Function applied to the figure before it is saved.

    Returns
    -------
    SelectiveProjectionPlotResult
        The figure, one axes per projection, the evaluations, the generator state before
        sampling, and the effective options.

    Raises
    ------
    ValueError
        If no pair is selected, ``figure``, ``axes``, and ``figure_options`` are combined, the
        supplied axes are too few or belong to different figures, ``columns`` or ``plot_grid``
        is invalid or too small, ``axes_labels`` does not hold one label per variable, the
        ``axes_labels`` entry of ``projection_options`` does not hold two labels, or
        :func:`evaluate_selective_projection` rejects the request.
    TypeError
        If :func:`evaluate_selective_projection` rejects an argument type.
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
                # The panels share the full print width, at most 3.3 inches each, plus room
                # for the legend above. More rows make the figure taller, up to sqrt(2)
                # widths; the grid then takes the nearest figure shape.
                width = COLUMN_LAYOUTS["full"].width
                panel = min(3.3, (width - 0.3) / grid_columns)
                height = min(panel * rows + 0.9, ISO_RATIO * width)
                sizing = {"figsize": nearest_shape_size(width, height)}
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
        # The valid (or good) collection of each panel, the last one that plot_projection
        # returns; the legend finds the class by it and not by its configured label.
        valid_artists: list[PathCollection] = []
        for subplot, projection in zip(axes_flat, projections, strict=False):
            first, second = projection.dimensions
            if axes_labels is not None:
                pair_labels: tuple[str, str] | None = (axes_labels[first], axes_labels[second])
            elif shared_axes_labels is not None:
                pair_labels = shared_axes_labels
            else:
                pair_labels = None
            valid_artists.append(
                plot_projection(
                    subplot,
                    projection,
                    axes_labels=pair_labels,
                    **projection_kwargs,
                )[-1]
            )
            if pair_labels is None:
                # One-based variable names, as in the other DesignOptPy figures.
                subplot.set(xlabel=f"$x_{{{first + 1}}}$", ylabel=f"$x_{{{second + 1}}}$")
            subplot.set(
                xlim=(design_space.lower[first], design_space.upper[first]),
                ylim=(design_space.lower[second], design_space.upper[second]),
            )
            # Square panels: both variables get the same scale when their ranges are equal,
            # and both axes one tick count, so equal ranges also get one tick step. Six
            # intervals suit a panel of 2.5 inches or more; a smaller one, such as one of three
            # in a row, has room for the labels of four.
            subplot.set_box_aspect(1.0)
            panel_inches = cast(Figure, subplot.get_figure(root=True)).get_figwidth() / grid_columns
            for coordinate_axis in (subplot.xaxis, subplot.yaxis):
                coordinate_axis.set_major_locator(tick_locator(6 if panel_inches >= 2.5 else 4))
            subplot.grid(visible=True, which="both", alpha=0.25)
        if remove_unused_axes:
            for unused_axes in axes_flat[len(projections) :]:
                unused_axes.remove()
        if axes is None:
            # One legend above all panels names every category that any panel draws. A
            # category without points in every panel is left out, except the valid (or good)
            # designs: their entry always shows, so the legend tells when none is drawn.
            valid_labels = {str(artist.get_label()) for artist in valid_artists}
            named: dict[str, Artist] = {}
            empty_valid: dict[str, Artist] = {}
            for subplot in axes_flat[: len(projections)]:
                for handle, label in zip(*subplot.get_legend_handles_labels(), strict=True):
                    if (
                        isinstance(handle, PathCollection)
                        and np.asarray(handle.get_offsets()).size == 0
                    ):
                        if handle in valid_artists:
                            empty_valid.setdefault(label, handle)
                        continue
                    named.setdefault(label, handle)
            if not any(label in named for label in valid_labels):
                named.update(empty_valid)
            # The good (or valid) designs come first, as in the other figures, and the box
            # and its interval guides (drawn, labelled artists, also with supplied labels)
            # last.
            box_label = str(
                cast(Mapping[str, Any], projection_kwargs.get("box_options") or {}).get(
                    "label", projection_kwargs.get("box_label", "solution box")
                )
            )
            geometry_labels = {
                box_label,
                str(
                    cast(Mapping[str, Any], projection_kwargs.get("interval_options") or {}).get(
                        "label", "box intervals"
                    )
                ),
            }
            texts = sorted(
                named,
                key=lambda label: (
                    0 if label in valid_labels else 2 if label in geometry_labels else 1
                ),
            )
            keys: list[Artist | tuple[Artist, ...]] = [named[label] for label in texts]

            # A ring alone is a physically infeasible design that is good: a bad or model-rejected
            # design carries its own mark inside the ring. The ring key names that case when it
            # is drawn. A second key, a ring around a cross, shows the bad case; the title note
            # below names the ring around any other mark.
            def drawn(of: Callable[[ProjectionEvaluation], BoolArray]) -> bool:
                """Return whether any projection has a row selected by ``of``."""
                return any(bool(np.any(of(projection))) for projection in projections)

            if "physically infeasible" in texts:
                ring_at = texts.index("physically infeasible")
                if drawn(
                    lambda projection: (
                        ~projection.is_feasible
                        & (projection.requirement_violated == 0)
                        & (
                            np.ones(len(projection.samples), dtype=bool)
                            if projection.model_rejected is None
                            else ~projection.model_rejected
                        )
                    )
                ):
                    texts[ring_at] = "physically infeasible and good"
                if drawn(
                    lambda projection: (
                        ~projection.is_feasible & (projection.requirement_violated > 0)
                    )
                ):
                    ring_color = INFEASIBLE_RING_COLOR
                    texts.insert(ring_at + 1, "physically infeasible and bad")
                    keys.insert(
                        ring_at + 1,
                        (
                            Line2D(
                                [],
                                [],
                                linestyle="none",
                                marker="o",
                                markersize=8.0,
                                markerfacecolor="none",
                                markeredgecolor=ring_color,
                                markeredgewidth=1.0,
                            ),
                            Line2D(
                                [],
                                [],
                                linestyle="none",
                                marker="x",
                                markersize=4.0,
                                color=BAD_COLOR,
                            ),
                        ),
                    )

            # The first note gives the number of sampled designs per panel. Each panel varies
            # two variables; the others are sampled inside the box.
            sizes = sorted({len(projection.samples) for projection in projections})
            sample_note = (
                f"{sizes[0]} samples per panel"
                if len(sizes) == 1
                else f"{sizes[0]} to {sizes[-1]} samples per panel"
            )
            if design_space.dimension > 2:
                sample_note += f"; other variables sampled inside the {box_label}"
            notes: list[str] = [sample_note]
            # The share of good samples inside the box is the result of a box, and a mark on
            # the outline does not show its side of a bound, so a note counts both per panel.
            inside_counts: list[str] = []
            failed_counts: list[str] = []
            physical_required = False
            for projection in projections:
                x, y = projection.dimensions
                shown_columns = [0, 1] if projection.samples_are_projected else [x, y]
                shown = projection.samples[:, shown_columns]
                bounds = projection.solution_box
                inside = np.all(
                    (shown >= bounds.lower[[x, y]]) & (shown <= bounds.upper[[x, y]]), axis=1
                )
                rejected = (
                    np.zeros(len(shown), dtype=bool)
                    if projection.model_rejected is None
                    else projection.model_rejected
                )
                valid = projection.is_good & projection.is_feasible & ~rejected
                inside_counts.append(str(int(np.count_nonzero(inside))))
                failed_counts.append(str(int(np.count_nonzero(inside & ~valid))))
                required = projection.physical_feasibility_required
                if required is None:
                    # The rule of the valid-design key: unknown evidence counts as required.
                    required = (
                        projection.physical_feasibility_deficit is None
                        or projection.physical_feasibility_deficit.shape[1] > 0
                    )
                physical_required |= required
            notes.append(
                f"samples inside the {box_label}, by panel: {', '.join(inside_counts)}; "
                f"{'not valid' if physical_required else 'bad'} among them: "
                f"{', '.join(failed_counts)}"
            )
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
            if owns_figure and "figsize" not in (figure_options or {}):
                # A figure this function sized gets room for each note line below the panels,
                # and then the nearest figure shape. The panels lose a little height when that
                # shape is lower; the next taller shape would add a large empty margin.
                width, height = (float(value) for value in target_figure.get_size_inches())
                target_figure.set_size_inches(nearest_shape_size(width, height + 0.25 * len(notes)))
            if keys:
                # The widest legend that fits the figure, with readable markers.
                legend, _ = _fitted_figure_legend(
                    target_figure,
                    keys,
                    texts,
                    # Three columns put the three sample classes of a problem with two
                    # requirements in one row and the box elements in the next.
                    maximum_columns=3 if grid_columns > 1 else 2,
                    fill_rows=True,
                )
            # The notes stand centered below the panels, in the note style.
            note_block = _add_notes(target_figure, notes)
            if keys and owns_figure:
                # A figure this function sized took its shape only as a default, so it loses
                # the empty bands; a caller size stays.
                _center_legend_and_panels(
                    target_figure,
                    legend,
                    note_block,
                    fit_height="figsize" not in (figure_options or {}),
                )
        if owns_figure:
            use_exact_decimal_ticks(target_figure)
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
    """Return a recorded metric series as a float array, or None when it is empty or absent."""
    values = getattr(metrics, name)
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    return array if array.size else None


def _exploration_end(metrics: BoxRunMetrics) -> int | None:
    """Return the one-based index of the last exploration iteration, or None without one."""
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
        ``(label, counts)`` pairs in legend order: under requirement spaces, the acceptable and
        the useful counts, then the recorded acceptable-and-useful counts, which combine both.
        The sample size is not part of the result; the count view draws it separately.

    Notes
    -----
    Only recorded series appear. No count is derived from another quantity. For example,
    purity is the acceptable fraction. The product ``evaluations * purity`` would be the
    acceptable count, not the acceptable-and-useful count that the label names.
    """
    requirement_spaces = bool(getattr(metrics, "is_using_requirement_spaces", False))
    series: list[tuple[str, FloatArray]] = []
    if requirement_spaces:
        acceptable = _metric_series(metrics, "number_acceptable_designs")
        if acceptable is not None:
            series.append(("acceptable samples", acceptable))
        useful = _metric_series(metrics, "number_useful_designs")
        if useful is not None:
            series.append(("useful samples", useful))
    acceptable_useful = _metric_series(metrics, "number_acceptable_and_useful_designs")
    if acceptable_useful is not None:
        # Acceptable and useful is not the same as good: a good design can be physically
        # infeasible. The series keeps its own name.
        series.append(("acceptable and useful samples", acceptable_useful))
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
        return 1e6, "μs"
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


def _add_notes(figure: Figure, notes: Sequence[str]) -> Legend:
    """Write notes as one centered block below the panels of a figure.

    Parameters
    ----------
    figure : Figure
        Figure with a constrained layout, which reserves the height of the block.
    notes : Sequence[str]
        Notes, at least one, in reading order. Each starts on a new line; a note wider than
        the figure wraps at spaces (:func:`_wrapped`).

    Returns
    -------
    Legend
        The figure legend that holds the notes, in the note size and color of
        :mod:`designoptpy.core.plotting.style`, its lines centered.

    Notes
    -----
    The block is a legend without symbols, not a figure text, because the constrained layout
    reserves the height of an "outside" figure legend.
    """
    size = text_size("note")
    # A character is about half the note size wide.
    width = max(10, int(72.0 * figure.get_figwidth() / (0.5 * size)))
    legend = figure.legend(
        [Line2D([], [], linestyle="none")],
        ["\n".join(_wrapped(note, width) for note in notes)],
        loc="outside lower center",
        frameon=False,
        borderpad=0.1,
        handlelength=0.0,
        handletextpad=0.0,
        fontsize=size,
        labelcolor=NEUTRAL_COLOR,
    )
    for text in legend.get_texts():
        text.set_multialignment("center")
        text.set_linespacing(NOTE_LINE_SPACING)
    return legend


def _wrapped(note: str, width: int) -> str:
    """Return a note broken into lines of at most ``width`` characters, clause by clause.

    Parameters
    ----------
    note : str
        Text that can hold mathematical text between dollar signs.
    width : int
        Largest number of characters per line, at least 10.

    Returns
    -------
    str
        The note with line breaks. A line breaks after a ``"; "`` separator when it can, so
        each clause stays whole; a clause too wide breaks after its commas, and a part still too
        wide at spaces. A comma inside parentheses or ``$...$`` is not a break, and a space
        inside ``$...$`` never is. Of the widths with the same line count, the narrowest one is
        taken, so the lines have about one length. Characters count as drawn: math commands
        such as ``\\times`` count as one character and ``$``, braces, ``_``, and ``^`` as none.
        A last line of one word takes the last word of the line above it.
    """

    def visible(text: str) -> int:
        """Return the number of drawn characters of a text with math markup."""
        return len(re.sub(r"[${}_^]", "", re.sub(r"\\[A-Za-z]+", "x", text)))

    def split(text: str, mark: str) -> list[str]:
        """Split ``text`` after each ``mark`` and space outside parentheses and math text."""
        parts = [""]
        depth, math = 0, False
        index = 0
        while index < len(text):
            character = text[index]
            math = math != (character == "$")
            depth = max(0, depth + (character == "(") - (character == ")"))
            parts[-1] += character
            if character == mark and not depth and not math and text[index + 1 : index + 2] == " ":
                parts.append("")
                index += 1
            index += 1
        return parts

    def words(text: str, limit: int) -> list[str]:
        """Return ``text`` broken at spaces outside math text."""
        tokens = "$".join(
            part.replace(" ", "\u00a0") if number % 2 else part
            for number, part in enumerate(text.split("$"))
        ).split(" ")
        lines: list[list[str]] = [[]]
        for token in tokens:
            if lines[-1] and visible(" ".join([*lines[-1], token])) > limit:
                lines.append([])
            lines[-1].append(token)
        return [" ".join(line).replace("\u00a0", " ") for line in lines]

    def pack(text: str, marks: str, limit: int) -> tuple[list[str], int]:
        """Pack the parts of ``text`` after ``marks[0]``; a part too wide breaks further.

        Returns the lines and the number of parts that broke further.
        """
        lines: list[str] = []
        broken = 0
        for part in split(text, marks[0]):
            if lines and visible(f"{lines[-1]} {part}") <= limit:
                lines[-1] = f"{lines[-1]} {part}"
            elif visible(part) <= limit:
                lines.append(part)
            else:
                inner, deeper = (
                    pack(part, marks[1:], limit) if marks[1:] else (words(part, limit), 0)
                )
                lines.extend(inner)
                broken += 1 + deeper
        return lines, broken

    limit = max(10, width)
    lines, broken = pack(note, ";,", limit)
    # The narrowest width with the same line count that breaks no further clause.
    while len(lines) > 1 and limit > 10:
        narrower, more = pack(note, ";,", limit - 1)
        if (len(narrower), more) != (len(lines), broken):
            break
        lines, limit = narrower, limit - 1
    if len(lines) > 1 and " " not in lines[-1]:
        kept, _, word = lines[-2].rpartition(" ")
        if kept:
            lines[-2:] = [kept, f"{word} {lines[-1]}"]
    return "\n".join(lines)


def _scaled_tick_formatter(axis: Axis, factor: float) -> FuncFormatter:
    """Return a tick formatter that scales values and gives every tick the same decimals.

    Parameters
    ----------
    axis : Axis
        Axis whose major ticks the formatter labels.
    factor : float
        Positive factor that converts the data values into the display unit, for example
        1000 for seconds shown in milliseconds, or 0.001 for counts shown in thousands.

    Returns
    -------
    FuncFormatter
        Formatter that writes ``value * factor`` with the decimal rule of
        :class:`~designoptpy.core.plotting.figures.ExactDecimalFormatter`: the labels of the
        axis have the fewest decimals that write every scaled tick exactly, and a whole number
        has none (``0, 0.25, 0.50`` and ``0, 5, 10``).

    Notes
    -----
    The decimals come from the visible ticks when the axis draws. The formatter holds a
    :func:`functools.partial` of the module-level :func:`_scaled_tick_text`, not a local
    function, so the figure can be pickled into an editable figure file.
    """
    return FuncFormatter(partial(_scaled_tick_text, axis=axis, factor=factor))


def _scaled_tick_text(value: float, _position: int | None, *, axis: Axis, factor: float) -> str:
    """Return the label of one tick, scaled, with the shared decimals of the axis.

    Parameters
    ----------
    value : float
        Tick value in data units.
    _position : int or None
        Tick index from Matplotlib. Not used by this formatter.
    axis : Axis
        Axis whose visible major ticks set the decimals.
    factor : float
        Positive factor from the data values to the display unit.

    Returns
    -------
    str
        ``value * factor`` with the fewest decimals, at most 12, that write every visible
        scaled tick within a thousandth of the smallest tick gap; a whole number has none.
    """
    low, high = sorted(axis.get_view_interval())
    locations = np.asarray(axis.get_majorticklocs(), dtype=float)
    span = high - low
    shown = locations[(locations >= low - 1e-9 * span) & (locations <= high + 1e-9 * span)]
    scaled = np.unique(shown * factor)
    gaps = np.diff(scaled)
    tolerance = 1e-3 * float(np.min(gaps)) if gaps.size else 0.0
    decimals = 0
    while decimals < 12 and np.any(np.abs(scaled - np.round(scaled, decimals)) > tolerance):
        decimals += 1
    text = f"{value * factor:.{decimals}f}"
    # A whole number is exact without decimals: "0", "0.25", "0.50", "1".
    if not text.partition(".")[2].strip("0"):
        text = text.partition(".")[0]
    # A rounded zero has no minus sign.
    return text.lstrip("-") if float(text) == 0.0 else text


def _identity(value: ArrayLike) -> ArrayLike:
    """Return the values unchanged: a picklable identity conversion of a secondary axis.

    Without explicit functions, Matplotlib gives a secondary axis local identity functions, which
    cannot be pickled into an editable figure file.
    """
    return value


def _times(value: FloatArray, *, factor: float) -> FloatArray:
    """Return the values times ``factor`` as floats: a picklable secondary-axis conversion."""
    return np.asarray(value, dtype=float) * factor


def _divided_by(value: FloatArray, *, divisor: float) -> FloatArray:
    """Return the values divided by ``divisor`` as floats: the inverse of :func:`_times`."""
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


def _math_number(value: float, digits: int = 3) -> str:
    """Return a number with ``digits`` significant digits as mathtext, without ``e`` notation.

    Parameters
    ----------
    value : float
        Finite number to show inside ``$...$``.
    digits : int, default=3
        Significant digits, at least 3.

    Returns
    -------
    str
        Text such as ``"0.466"``, ``"1230"``, ``"1000"`` (for 999.5), or
        ``"2.37 \\times 10^{-5}"``. Magnitudes from 0.001 to below 10 000 (and zero) keep the
        plain form; others use a power of ten, because Python's ``"2.37e-05"`` reads poorly in
        a figure.

    Notes
    -----
    The ``g`` format switches to e notation when the rounded value reaches ``10**digits``, also
    for a value from 999.5 to below 1000 at three digits. The rounded value therefore decides
    the form: a plain value that rounds to ``10**digits`` or more is written as that whole
    number.
    """
    if value == 0.0 or 1e-3 <= abs(value) < 1e4:
        rounded = float(f"{value:.{digits}g}")
        if abs(rounded) >= 10.0**digits:
            # The significant digits of a value that rounds to 10**digits or more, written
            # without e notation.
            return f"{rounded:.0f}"
        return f"{value:.{digits}g}"
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def _distinct_math_numbers(first: float, second: float) -> tuple[str, str]:
    """Return two different finite numbers as mathtext that writes them differently.

    Parameters
    ----------
    first, second : float
        Finite numbers that are not equal.

    Returns
    -------
    tuple[str, str]
        The :func:`_math_number` texts with three significant digits, or with the fewest more
        digits (at most 17, which tell any two binary64 values apart) at which the texts
        differ. A caption then never shows two unequal values as one number.
    """
    for digits in range(3, 18):
        texts = _math_number(first, digits), _math_number(second, digits)
        if texts[0] != texts[1]:
            return texts
    return _math_number(first, 17), _math_number(second, 17)


def _off_scale_note(
    steps: FloatArray, values: FloatArray, quantity: str, sign: str = "", *, below: bool = False
) -> str:
    """Return the caption note that names the values beyond the top (or bottom) edge of a view.

    Parameters
    ----------
    steps : FloatArray
        One-based iterations of the off-scale values, ascending; at least one.
    values : FloatArray
        The off-scale values, finite, in the same order.
    quantity : str
        Name of the series, such as ``"$V$ after trimming"``. A view can draw several series on
        two scales, so the note names the one that it reports.
    sign : str
        Text before each value, such as ``"+"`` for a signed change.
    below : bool, default=False
        Whether the values lie below the bottom edge.

    Returns
    -------
    str
        Up to three values: each iteration with its value, such as
        ``"off scale, marked at the top: relative change at $k = 2$: $+5.29$; $k = 3$: $+1.91$"``.
        More values: their count, the first and last iteration, and the largest value (the
        smallest below the axis).

    Notes
    -----
    A label at each arrow stacks illegibly when the values sit at adjacent iterations, and a
    long label does not fit at one column. The caption wraps at any width.
    """
    edge = "bottom" if below else "top"
    if steps.size <= 3:
        parts = [
            f"$k = {int(step)}$: ${sign}{_math_number(float(value))}$"
            for step, value in zip(steps, values, strict=True)
        ]
        return f"off scale, marked at the {edge}: {quantity} at " + "; ".join(parts)
    # The value farthest beyond the edge.
    extreme = int(np.argmin(values) if below else np.argmax(values))
    return (
        f"off scale, marked at the {edge}: {quantity} at {steps.size} iterations, "
        f"$k = {int(steps[0])}$ to ${int(steps[-1])}$; {'smallest' if below else 'largest'} "
        f"${sign}{_math_number(float(values[extreme]))}$ at $k = {int(steps[extreme])}$"
    )


def _iteration_span(steps: FloatArray) -> str:
    """Return one-based iterations as short math text.

    Parameters
    ----------
    steps : FloatArray
        One-based iterations, ascending, at least one.

    Returns
    -------
    str
        ``"$k = 1$ to $6$"`` for consecutive iterations, ``"$k = 2, 5$"`` for up to three
        others, and ``"7 iterations"`` for more.
    """
    whole = [int(step) for step in steps]
    if len(whole) > 1 and whole[-1] - whole[0] == len(whole) - 1:
        return f"$k = {whole[0]}$ to ${whole[-1]}$"
    if len(whole) <= 3:
        return "$k = " + ", ".join(str(step) for step in whole) + "$"
    return f"{len(whole)} iterations"


# Most off-scale values that get one arrow each; more get one bracket with one arrow.
_MAX_OFF_SCALE_ARROWS = 5


def _mark_off_scale(axis: Axes, steps: FloatArray, color: str, *, below: bool = False) -> None:
    """Mark values above the top edge (or below the bottom edge) of an axes at ``steps``.

    Parameters
    ----------
    axis : Axes
        Axes with final vertical limits; the iteration is its horizontal coordinate.
    steps : FloatArray
        One-based iterations of the off-scale values, ascending.
    color : str
        Color of the marks: the color of the series.
    below : bool, default=False
        Whether the values lie below the bottom edge; the arrows then point down.

    Notes
    -----
    Each value gets a thin arrow whose head touches the edge. More than
    ``_MAX_OFF_SCALE_ARROWS`` values get one bracket over their iterations with one arrow at its
    middle, so the heads of adjacent arrows do not merge into a comb. The marks are 9 points
    high, as in DesignOptRs (12 pixels of a 640-pixel figure).
    """
    if steps.size == 0:
        return
    # Horizontal data coordinate, vertical axes fraction, offsets in points inside the edge.
    blended = axis.get_xaxis_transform()
    # The root figure: offset_copy converts points to pixels at its resolution.
    figure = cast(Figure, axis.get_figure(root=True))
    edge, toward = (0.0, -1.0) if below else (1.0, 1.0)

    def at(points: float) -> Transform:
        """Return the blended transform shifted ``points`` points into the axes."""
        return offset_copy(blended, fig=figure, y=-toward * points, units="points")

    # An open head, 3.2 points long and 5 points wide, on a 1-point line.
    arrow = {
        "arrowstyle": "->,head_length=0.4,head_width=0.31",
        "mutation_scale": 8.0,
        "color": color,
        "linewidth": 1.0,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    if steps.size > _MAX_OFF_SCALE_ARROWS:
        first, last = float(steps[0]), float(steps[-1])
        # The bracket lies 8.6 points below the edge, where its single arrow starts; its end
        # ticks reach 2.9 points further down.
        axis.plot(
            [first, last],
            [edge, edge],
            color=color,
            linewidth=1.0,
            clip_on=False,
            zorder=4,
            transform=at(8.6),
        )
        axis.plot(
            [first, last],
            [edge, edge],
            linestyle="none",
            marker="|",
            markersize=2.9,
            markeredgewidth=1.0,
            color=color,
            clip_on=False,
            zorder=4,
            transform=at(10.05),
        )
        arrow_steps = [0.5 * (first + last)]
    else:
        arrow_steps = [float(step) for step in steps]
    for step in arrow_steps:
        axis.annotate(
            "",
            xy=(step, edge),
            xycoords=blended,
            xytext=(0.0, -toward * 8.6),
            textcoords="offset points",
            arrowprops=arrow,
            annotation_clip=False,
            zorder=4,
        )


def _connect_off_scale(
    axis: Axes,
    x: FloatArray,
    off: BoolArray,
    drawn: FloatArray,
    edge: float,
    color: str | tuple[float, float, float],
    width: float,
) -> None:
    """Join a line to the edge where its neighboring values lie off scale.

    Parameters
    ----------
    axis : Axes
        Axes of the line.
    x : FloatArray
        Horizontal coordinate of each point, such as the one-based iteration.
    off : BoolArray
        Whether the value of each point lies beyond the edge.
    drawn : FloatArray
        The drawn line, without its off-scale values (NaN there).
    edge : float
        Data value of the edge: the top or bottom limit of the axes.
    color : str or tuple of float
        Line color.
    width : float
        Width in points: the width of the drawn line.

    Notes
    -----
    Each in-range neighbor of an off-scale value gets a short-dashed connector to the edge at
    the horizontal position of that value, so the line visibly continues off the axes instead
    of seeming to start or end there. Dotted lines are references in these views, so the
    connectors are short dashes of 2.5 and 2 line widths (as in DesignOptRs). A clipped solid
    segment would leave the edge near the next point and read as a spike there.
    """
    count = drawn.size
    for index in np.flatnonzero(off).tolist():
        for neighbor in (index - 1, index + 1):
            if (
                0 <= neighbor < count
                and np.isfinite(drawn[neighbor])
                and np.isfinite(x[neighbor])
                and not off[neighbor]
            ):
                axis.plot(
                    [float(x[neighbor]), float(x[index])],
                    [float(drawn[neighbor]), edge],
                    color=color,
                    # Dash lengths in line widths, whatever the line width.
                    linestyle=(0, (2.5, 2.0)),
                    dash_capstyle="butt",
                    linewidth=width,
                    clip_on=False,
                    zorder=2,
                )


def _missing_note(series: Sequence[tuple[str, FloatArray]]) -> str | None:
    """Return the caption note that names the iterations of values that a view cannot draw.

    Parameters
    ----------
    series : sequence of tuple of (str, FloatArray)
        Name and values of each recorded series that the view draws, one value per iteration.
        A value that is unavailable by design (the growth rate of a consolidation iteration)
        is left out by the caller.

    Returns
    -------
    str or None
        Such as ``"not drawn (not finite): box measure before trimming at $k = 3, 7$"``; more
        than four iterations give their count and the first and last iteration. None when every
        value is finite.
    """
    parts: list[str] = []
    for name, values in series:
        missing = np.flatnonzero(~np.isfinite(np.asarray(values, dtype=float))) + 1
        if missing.size == 0:
            continue
        if missing.size <= 4:
            parts.append(f"{name} at $k = {', '.join(str(int(k)) for k in missing)}$")
        else:
            parts.append(
                f"{name} at {missing.size} iterations from "
                f"$k = {int(missing[0])}$ to ${int(missing[-1])}$"
            )
    return "not drawn (not finite): " + "; ".join(parts) if parts else None


# Stages whose color stays the same in every timing view and run, in item-color order.
_STAGE_COLOR_ORDER = ("evaluate", "trim", "label", "generate samples")


def _stage_slots(labels: Sequence[str]) -> list[int]:
    """Return the color slot of each major stage.

    Parameters
    ----------
    labels : sequence of str
        Labels of the major stages, ranked by total time.

    Returns
    -------
    list of int
        The slot of each stage in ``_STAGE_COLOR_ORDER``, else the first slot that no other
        stage of the view takes. The color follows the stage, not its rank, so a stage keeps
        its color across runs whose stages rank differently.
    """
    preferred = [
        _STAGE_COLOR_ORDER.index(label) if label in _STAGE_COLOR_ORDER else None for label in labels
    ]
    taken = {slot for slot in preferred if slot is not None}
    slots: list[int] = []
    for slot in preferred:
        if slot is None:
            slot = next(index for index in range(len(labels) + 4) if index not in taken)
            taken.add(slot)
        slots.append(slot)
    return slots


def _axis_power(top: float) -> int | None:
    """Return the power of ten that a linear axis from 0 to ``top`` names in its label.

    None when its tick labels read plainly: ``0.001 <= top < 10 000``.
    """
    if not (np.isfinite(top) and top > 0.0) or 1e-3 <= top < 1e4:
        return None
    return int(np.floor(np.log10(top)))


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
    *,
    axes_size: tuple[float, float],
    clear: float,
    head_scale: float = 1.0,
) -> None:
    """Draw up to four small open arrowheads that show the direction of a path.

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
    axes_size : tuple of float
        Final width and height of the axes in points.
    clear : float
        Distance in points that a head keeps from both ends of its segment and from every
        point of the path, so it covers no marker.
    head_scale : float, default=1.0
        Factor on the arrowhead size, for figures whose markers are scaled.

    Notes
    -----
    The steps: the first step of at least 10 % of the extent of the points along each axis
    that does not start right after a point without coordinates (such as a value below the
    axis, whose mark at the edge points the other way), the step from the last exploration to
    the first consolidation iteration, the step into the largest value (where the path turns
    back), and the longest step of the later half of the exploration after that peak, where
    the path often loops over itself; each of the last three only at 5 % of the extent or
    more. A head starts at the middle of its step as drawn and moves toward either end
    to avoid markers and other segments. A step without room gets no head.
    Each head takes the grey of its step, so the
    arrows keep the light-to-dark order of the path. DesignOptRs uses the same rule.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(finite) < 2:
        return
    # Lengths are measured as drawn (after a log scale, if any), relative to the data range.
    points_x, points_y = _to_points(axis, x, y, axes_size)
    span_x = float(np.ptp(points_x[finite])) or 1.0
    span_y = float(np.ptp(points_y[finite])) or 1.0
    lengths = np.hypot(np.diff(points_x) / span_x, np.diff(points_y) / span_y)
    chosen: list[int] = []
    # A step that leaves a point after a gap starts next to the off-scale mark of the gap.
    after_gap = np.concatenate(([False], ~finite[:-2]))
    long_segments = np.flatnonzero(np.isfinite(lengths) & (lengths >= 0.10) & ~after_gap)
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
                chosen.append(max(late, key=lambda segment: float(lengths[segment])))
    to_axes = axis.transScale + axis.transLimits
    for index in chosen:
        start_x, start_y = points_x[index], points_y[index]
        delta_x, delta_y = points_x[index + 1] - start_x, points_y[index + 1] - start_y
        segment_length = float(np.hypot(delta_x, delta_y))
        place: float | None = None
        for fraction in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.15, 0.85):
            if min(fraction, 1.0 - fraction) * segment_length < clear:
                continue
            cx, cy = start_x + fraction * delta_x, start_y + fraction * delta_y
            distances = np.hypot(points_x[finite] - cx, points_y[finite] - cy)
            # Keep both arms off nearby segments, especially at a shallow crossing.
            if (
                float(distances.min()) >= clear
                and _clearance(cx, cy, points_x, points_y, skip=[index]) >= 3.6
            ):
                place = fraction
                break
        if place is None:
            continue
        shade = float(shades[index]) if index < len(shades) else _PATH_DARKEST
        # The head lies on the drawn segment: interpolate in axes fractions, then map back.
        start, end = to_axes.transform([(x[index], y[index]), (x[index + 1], y[index + 1])])
        tip, tail = to_axes.inverted().transform(
            [start + (place + 0.01) * (end - start), start + (place - 0.01) * (end - start)]
        )
        axis.annotate(
            "",
            xy=(float(tip[0]), float(tip[1])),
            xytext=(float(tail[0]), float(tail[1])),
            # An open head 3.2 points long and 4.3 points wide, smaller than the markers.
            arrowprops={
                "arrowstyle": "->,head_length=0.4,head_width=0.27",
                "mutation_scale": 8.0 * head_scale,
                "color": (shade, shade, shade),
                "linewidth": 0.9,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            zorder=1.5,
        )


def _draws_marker(line: Line2D) -> bool:
    """Return whether a line draws visible markers.

    Parameters
    ----------
    line : Line2D
        Line with the final marker settings, caller options included.

    Returns
    -------
    bool
        False for a hidden line, an opacity of 0, an empty marker (``""``, ``" "``,
        ``"None"``, ``"none"``, or None), or a marker size of zero.
    """
    return (
        line.get_visible()
        and line.get_alpha() != 0.0
        and line.get_marker() not in ("", " ", "None", "none", None)
        and line.get_markersize() > 0
    )


def _marker_selection(line: Line2D, count: int) -> BoolArray | None:
    """Return which of the first ``count`` points of a line draw a marker.

    The selection follows Matplotlib, which indexes the line points with ``markevery``: an
    integer ``N`` is the slice ``[0::N]``, a pair of integers ``(start, N)`` is
    ``[start::N]``, and a slice, a list of indices, or a Boolean mask index the points as
    given. Negative starts, steps, and indices count as in Python and NumPy indexing.

    Parameters
    ----------
    line : Line2D
        Line with ``count`` points and its final ``markevery`` setting.
    count : int
        Number of points, at least 0.

    Returns
    -------
    BoolArray | None
        Shape ``(count,)``. None for a selection by distance (a float or a pair of floats),
        which depends on the drawn layout.
    """
    every = line.get_markevery()
    if every is None:
        return np.ones(count, dtype=bool)
    key: slice | list[int] | list[bool]
    if isinstance(every, (int, np.integer)):
        key = slice(0, None, int(every))
    elif isinstance(every, tuple):
        start, step = every
        if not (isinstance(start, (int, np.integer)) and isinstance(step, (int, np.integer))):
            return None
        key = slice(int(start), None, int(step))
    elif isinstance(every, (float, np.floating)):
        return None
    else:
        key = every
    selection = np.zeros(count, dtype=bool)
    selection[np.arange(count)[key]] = True
    return selection


def _marker_outer(line: Line2D, size: float) -> float:
    """Return the outer radius in points of the marker of a line at a given size.

    Parameters
    ----------
    line : Line2D
        Line whose marker shape and edge width apply.
    size : float
        Marker size in points, at least 0.

    Returns
    -------
    float
        Distance from the marker center to the farthest outline point, plus half the edge width.
    """
    return _marker_reach(line.get_marker(), size, 0.0) + 0.5 * line.get_markeredgewidth()


def _marker_outline(marker: MarkerType) -> FloatArray:
    """Return the outline of a Matplotlib marker of size 1 as polygon vertices.

    Parameters
    ----------
    marker : MarkerType
        Matplotlib marker specification.

    Returns
    -------
    FloatArray
        Shape ``(n, 2)``: the vertices of the outline in marker-size units, centered on the
        marker point. Curves (the circle) are flattened to line segments.
    """
    style = MarkerStyle(marker)
    polygons = style.get_path().transformed(style.get_transform()).to_polygons(closed_only=False)
    return np.vstack(polygons) if polygons else np.zeros((1, 2))


def _marker_reach(marker: MarkerType, size: float, offset: float) -> float:
    """Return the largest distance from a point to the outline of a marker beside it.

    Parameters
    ----------
    marker : MarkerType
        Matplotlib marker specification.
    size : float
        Marker size in points, at least 0.
    offset : float
        Distance in points from the point to the marker center, along the vertical axis; at
        least 0.

    Returns
    -------
    float
        Distance in points to the farthest outline point, without the edge width.
    """
    vertices = _marker_outline(marker) * size
    return float(np.max(np.hypot(vertices[:, 0], np.abs(vertices[:, 1]) + offset)))


def _marker_inradius(marker: MarkerType) -> float:
    """Return the radius of the largest circle about the center inside a marker of size 1.

    Parameters
    ----------
    marker : MarkerType
        Matplotlib marker specification.

    Returns
    -------
    float
        Smallest distance from the center to the outline, in marker-size units: 0.5 for a
        circle or a square. A marker without area (a line marker) gives 0.5, the circle value.
    """
    vertices = _marker_outline(marker)
    start, stop = vertices, np.roll(vertices, -1, axis=0)
    edge = stop - start
    length = np.hypot(edge[:, 0], edge[:, 1])
    valid = length > 0.0
    # Distance from the center to the line of each outline segment.
    cross = start[:, 0] * edge[:, 1] - start[:, 1] * edge[:, 0]
    distance = np.abs(cross[valid]) / length[valid]
    inner = float(distance.min()) if distance.size else 0.0
    return inner if inner > 0.0 else 0.5


# Text measurement without a drawn canvas, in points, with the current font settings.
_TEXT_TO_PATH = TextToPath()


def _path_details(
    purity: FloatArray, measure: FloatArray, exploring: BoolArray, *, single: bool
) -> list[slice]:
    """Find crowded phase endings that fit one labeled column per iteration.

    The two coordinates can coincide, even for different iterations. Separate
    traces against iteration keep their order and show repeated values.
    """
    count = len(measure)
    finite = np.isfinite(purity) & np.isfinite(measure)
    if not finite.any():
        return []
    # A separation under 5% of both spans leaves little room for a step number.
    dx = 0.05 * float(np.ptp(purity[finite]))
    dy = 0.05 * float(np.ptp(measure[finite]))
    # Reserve room for the widest iteration label, including the gap to its neighbor.
    capacity = (26 if single else 54) // (len(str(count)) + 1)
    details: list[slice] = []
    for phase in (exploring, ~exploring):
        indices = np.flatnonzero(phase & finite)
        if not indices.size:
            continue
        end = int(indices[-1]) + 1
        start = end - 1
        while start > max(0, end - capacity) and phase[start - 1] and finite[start - 1]:
            start -= 1
        if np.ptp(purity[start:end]) == np.ptp(measure[start:end]) == 0:
            continue
        if any(
            abs(purity[i] - purity[j]) <= dx and abs(measure[i] - measure[j]) <= dy
            for i in range(start, end - 1)
            for j in range(i + 1, end)
        ):
            details.append(slice(start, end))
    return details


def _label_iterations(
    axis: Axes,
    x: FloatArray,
    y: FloatArray,
    indices: Sequence[int],
    callouts: Sequence[tuple[int, str]] = (),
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
    indices : Sequence[int]
        Zero-based indices of the points that get their one-based iteration number, in priority
        order.
    callouts : Sequence[tuple[int, str]], default=()
        Zero-based point index and text of each callout, such as ``"last, $k = 20$"``. A callout
        sits farther from its point and has a thin leader line to it. Callouts are placed before
        the numbers.
    axes_size : tuple[float, float] | None, default=None
        Final width and height of the axes in points, when the figure size changes after the
        labels are placed. None estimates them with :func:`_axes_points`.
    ring_radius : float, default=3.0
        Radius in points of the ring around each callout point. A leader starts at the ring
        edge, and markers centered inside the ring do not count against it.

    Notes
    -----
    A number tries six positions around its point: the four diagonal ones and the two beside it,
    slightly lower. A callout tries sixteen directions at six leader lengths from 26 to 110
    points. Positions rank first by their weighted hard violations. Text on a path segment, on
    another label or leader, or on a marker weighs 3, because it hides words. A leader that
    crosses a segment not ending at its point, or another leader, weighs 2, because it can point
    to the wrong place. A leader through a marker weighs 3 per marker and a leader that only
    touches a marker weighs 1 per marker, without a cap, so a leader through a dense cluster
    weighs more than a leader past one marker. Markers centered inside the ring do not count,
    and coincident markers count once. Text that only touches a marker, or that a horizontal
    major gridline crosses, weighs 1. Among positions of equal weight, the label takes the one whose
    box lies farthest from the path and from the placed labels. A callout also prefers a short
    leader that is not on a major gridline. A position whose box leaves the axes is chosen only
    when no position fits inside. Distances are estimated in points from the axes size, so the
    choice does not need a drawn canvas. Each label has a white halo, and a leader has a white
    edge, so a crossing that no position avoids reads as one line over the other.
    """
    width, height = _axes_points(axis) if axes_size is None else axes_size
    size = text_size("text")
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
    # Callouts: sixteen directions at six leader lengths. A steep or vertical leader can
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
            (1.0, 0.35, ("left",), "center"),
            (-1.0, 0.35, ("right",), "center"),
            (1.0, -0.35, ("left",), "center"),
            (-1.0, -0.35, ("right",), "center"),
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
        # The label box: the measured text width with a halo of 0.2 text sizes on each side;
        # 0.9 or 1 text size high. A width estimate per character would block free places
        # beside a long label, so the label could land on the path.
        text_width = _TEXT_TO_PATH.get_text_width_height_descent(
            text, FontProperties(size=size), ismath="$" in text
        )[0]
        half_width = 0.5 * text_width + 0.2 * size
        half_height = (0.5 if leader else 0.45) * size
        # Position of the point among the finite points, and the two segments that end at it.
        target = int(np.count_nonzero(finite[:index]))
        adjacent = [segment for segment in (target - 1, target) if 0 <= segment < points_x.size - 1]
        others = np.arange(points_x.size) != target
        # A leader starts at the ring edge. Markers centered inside the ring do not count
        # against it. A marker centered outside the ring counts even when its disk overlaps the
        # ring: a leader that leaves the ring through it reads as a leader to that marker.
        outside_ring = others & (
            np.hypot(points_x - float(anchor_x), points_y - float(anchor_y)) > ring_radius
        )
        # Coincident markers draw as one, so they count once.
        for later in np.flatnonzero(outside_ring):
            earlier = np.flatnonzero(outside_ring[:later])
            gaps = np.hypot(
                points_x[earlier] - points_x[later], points_y[earlier] - points_y[later]
            )
            if np.any(gaps < 0.5):
                outside_ring[later] = False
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
            # A horizontal gridline inside the text box shows between the glyphs, past the
            # halo, and reads as strokes of the text: a near miss.
            violations += int(np.any(np.abs(grid_y - center_y) < half_height - 1.0))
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
                # A near miss weighs 1 per marker and a leader through a marker weighs 3 per
                # marker, so a leader through a cluster weighs more than one past a marker.
                violations += touched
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
        point = (float(x[index]), float(y[index]))
        # A white halo keeps the label readable where it meets a line. A callout also has an
        # opaque white box, so a gridline that no place avoids does not show between its glyphs.
        axis.annotate(
            text,
            xy=point,
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha=horizontal,
            va=vertical,
            fontsize=size,
            zorder=5,
            path_effects=[patheffects.withStroke(linewidth=3.0, foreground="white")],
            bbox=(
                {"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none"}
                if leader
                else None
            ),
        )
        if leader:
            # The leader is a separate patch at zorder 2: above the path (zorder 1) and below
            # the markers (zorder 3), so a leader never cuts a marker. It starts at the text
            # anchor, the point offset by the text offset, and ends at the ring around its point.
            text_anchor = offset_copy(
                axis.transData,
                fig=cast(Figure, axis.get_figure(root=True)),
                x=offset_x,
                y=offset_y,
                units="points",
            )
            leader_patch = ConnectionPatch(
                xyA=point,
                coordsA=text_anchor,
                xyB=point,
                coordsB=axis.transData,
                arrowstyle="-",
                color="#555555",
                linewidth=0.7,
                shrinkA=1.0,
                shrinkB=ring_radius,
                zorder=2,
                clip_on=False,
            )
            # Where no position is free of crossings (a point in a corner of the path), the
            # leader passes over the path. A white edge then breaks the path at the crossing,
            # so the leader reads as lying on top, not as a junction of two lines.
            leader_patch.set_path_effects(
                [patheffects.withStroke(linewidth=1.8, foreground="white")]
            )
            leader_patch.set_in_layout(False)
            axis.add_artist(leader_patch)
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


# Open arrowhead pointing right: the legend mark of the direction heads of a path.
_CHEVRON = MplPath([(-0.5, 0.7), (0.5, 0.0), (-0.5, -0.7)], [1, 2, 2])

# Most decades that the logarithmic TotalMeasure axis spans.
_MEASURE_DECADES = 8


def _measure_log_range(values: FloatArray) -> tuple[float, float, list[float], float | None]:
    """Return the logarithmic range of ``TotalMeasure``.

    Parameters
    ----------
    values : FloatArray
        Positive finite measures (and the reference measure, if any), at least one.

    Returns
    -------
    tuple of (float, float, list of float, float or None)
        Lower limit; upper limit, a power of ten; decade ticks from the upper limit down, every
        decade up to four decades, else the decades with even exponents; and the lower limit
        when values lie below it (they are marked off scale), else None.

    Notes
    -----
    The upper limit is the power of ten at or above the largest value. Tick exponents are
    multiples of the step, so the axis counts decades from a round anchor, as the point views
    do. The range spans at most ``_MEASURE_DECADES`` decades: the first
    iterations of a run in many dimensions can lie twenty decades below the later boxes, and a
    range that holds them leaves the collapse and the convergence a thin strip. A smaller range
    ends 5 % of its decades below the smallest value.
    """
    largest, smallest = float(values.max()), float(values.min())
    # A peak just below a power of ten keeps a small gap to the top edge.
    top = math.ceil(math.log10(largest) + 0.02)
    floor = 10.0 ** (top - _MEASURE_DECADES)
    if smallest < floor:
        low, off_floor = floor, floor
    else:
        low, off_floor = smallest / 10.0 ** (0.05 * (top - math.log10(smallest))), None
    stride = 1 if top - math.log10(low) <= 4.0 + 1e-9 else 2
    ticks = [
        10.0**exponent
        for exponent in range(top, top - _MEASURE_DECADES - 1, -1)
        if exponent % stride == 0 and 10.0**exponent >= low * (1.0 - 1e-9)
    ]
    return low, 10.0**top, ticks, off_floor


def _decade_ticks(low: float, high: float, decade_ticks: Sequence[float]) -> list[float]:
    """Return the decade ticks of a log axis that scales a ``TotalMeasure`` range.

    Parameters
    ----------
    low, high : float
        Positive limits of the scaled axis, ``low < high``.
    decade_ticks : sequence of float
        Ticks of the measure axis (see :func:`_measure_log_range`); their spacing gives the stride.

    Returns
    -------
    list of float
        The powers of ten inside ``[low, high]`` whose exponents are multiples of the stride of
        the measure axis (1 or 2 decades), so both axes read the same.
    """
    stride = (
        max(1, round(math.log10(decade_ticks[0] / decade_ticks[1]))) if len(decade_ticks) > 1 else 1
    )
    first, last = math.floor(math.log10(low)), math.ceil(math.log10(high))
    return [
        10.0**exponent
        for exponent in range(first, last + 1)
        if exponent % stride == 0 and low * (1.0 - 1e-9) <= 10.0**exponent <= high * (1.0 + 1e-9)
    ]


# Most items in one panel of an item view: the item colors that stay apart by color alone, so
# no color repeats in a panel and the dashed line keeps its meaning (before trimming). Most
# panels of a split item view: more items than these panels hold stay in one panel, where only
# the highest and lowest lines are named.
_ITEMS_PER_PANEL = ITEMS_PER_LINE_STYLE
_MAX_ITEM_PANELS = 4


def _item_groups(items: int) -> list[range]:
    """Return the zero-based item ranges of the panels of an item view.

    Parameters
    ----------
    items : int
        Number of items (design variables or components), at least 1.

    Returns
    -------
    list of range
        One range for up to ``_ITEMS_PER_PANEL`` items, or for more than ``_MAX_ITEM_PANELS``
        such panels hold. Otherwise the fewest panels that hold ``_ITEMS_PER_PANEL`` items each,
        with sizes as equal as possible: 15 items give three panels of 5 each.
    """
    if items <= _ITEMS_PER_PANEL or items > _ITEMS_PER_PANEL * _MAX_ITEM_PANELS:
        return [range(items)]
    count = -(-items // _ITEMS_PER_PANEL)
    base, extra = divmod(items, count)
    groups: list[range] = []
    start = 0
    for group in range(count):
        size = base + (1 if group < extra else 0)
        groups.append(range(start, start + size))
        start += size
    return groups


# Private Legend attributes that _pack_legend_rows reads or replaces: the boxes that
# Legend._init_legend_box builds, and the Legend._findoffset method (Matplotlib 3.11).
_PACKED_LEGEND_ATTRIBUTES = (
    "_legend_handle_box",
    "_legend_title_box",
    "_legend_box",
    "_findoffset",
)


# True after the first fallback warning, so a process warns once, whichever names are missing.
_plain_legend_columns_warned = False


def _warn_plain_legend_columns(missing: tuple[str, ...]) -> None:
    """Warn once per process that the legend rows fall back to plain columns."""
    global _plain_legend_columns_warned
    if _plain_legend_columns_warned:
        return
    _plain_legend_columns_warned = True
    warnings.warn(
        f"Matplotlib {matplotlib.__version__} Legend has no {', '.join(missing)}: the SSO metric "
        "legends fall back to plain Matplotlib columns instead of left-aligned rows.",
        RuntimeWarning,
        stacklevel=3,
    )


def _pack_legend_rows(
    legend: Legend, widths: Sequence[float], available: float, gap: float
) -> bool:
    """Rearrange the entries of a one-row legend into rows that fill a given width.

    Parameters
    ----------
    legend : Legend
        Legend with one column per entry, not yet drawn.
    widths : sequence of float
        Drawn width of each entry (handle, padding, and text) in points, in reading order.
    available : float
        Largest row width in points, positive.
    gap : float
        Space between two entries of a row in points.

    Returns
    -------
    bool
        True when the entries are in rows. False when the installed Matplotlib lacks a private
        attribute in ``_PACKED_LEGEND_ATTRIBUTES``: the legend is unchanged, and a
        ``RuntimeWarning`` names the attribute once per process.

    Notes
    -----
    The entries keep their order. A row takes entries until the next entry does not fit; then
    a new row starts. The rows start at one left edge and the block of rows stays centered.
    This is the legend rule of DesignOptRs. A Matplotlib legend with several columns aligns
    its columns instead, so short entries in a column with a long one leave wide gaps. The
    legend keeps its handles and texts; only the packing boxes of its entries change, through
    the private ``_legend_handle_box`` of ``Legend._init_legend_box``. Matplotlib has no
    public way to do this, so the function checks the private names first and does not
    raise when a Matplotlib release renames them.
    """
    missing = tuple(name for name in _PACKED_LEGEND_ATTRIBUTES if not hasattr(legend, name))
    if missing:
        _warn_plain_legend_columns(missing)
        return False
    items = [column.get_children()[0] for column in legend._legend_handle_box.get_children()]  # type: ignore[attr-defined]
    rows: list[list[Artist]] = []
    used = float("inf")
    for item, width in zip(items, widths, strict=True):
        if used + gap + width > available:
            rows.append([])
            used = -gap
        rows[-1].append(item)
        used += gap + width
    fontsize = legend.prop.get_size_in_points()
    legend._legend_handle_box = VPacker(  # type: ignore[attr-defined]
        pad=0.0,
        sep=legend.labelspacing * fontsize,
        align="left",
        children=[HPacker(pad=0.0, sep=gap, align="baseline", children=row) for row in rows],
    )
    legend._legend_box = VPacker(  # type: ignore[attr-defined]
        pad=legend.borderpad * fontsize,
        sep=legend.labelspacing * fontsize,
        align="center",
        children=[legend._legend_title_box, legend._legend_handle_box],  # type: ignore[attr-defined]
    )
    legend._legend_box.set_figure(legend.get_figure(root=False))  # type: ignore[attr-defined]
    legend._legend_box.axes = legend.axes  # type: ignore[attr-defined]
    # The legend places its box through this offset function (see Legend._set_loc).
    legend._legend_box.set_offset(legend._findoffset)  # type: ignore[attr-defined]
    return True


# Neutral elements: the consolidation shading and its boundary, reference lines, the
# line-style key, the size-purity path, and merged minor stages.
_PHASE_ALPHA = 0.25
_PHASE_EDGE_COLOR = "#8c8c8c"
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
# Space between two legend entries of a row: 18 of the 640 pixels of a full-width DesignOptRs
# figure.
_LEGEND_GAP = 13.0
_ITEM_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
_STAGE_HATCHES = ("", "//", "..", "xx")
_STAGE_LINESTYLES = ("-", "--", ":", "-.")
_FRACTION_TICKS = (0.0, 0.5, 1.0)
# Opacity of the band that trimming removed in IntervalBounds; the interval after trimming has
# 0.3.
_TRIMMED_ALPHA = 0.16
# Opacity of the binomial band around the target purity in GrowthRate.
_BAND_ALPHA = 0.22
# Headroom of a bar view above its tallest bar: the consolidation shading stays visible above
# the bars, which cover it.
_BAR_HEADROOM = 1.08
# "< 2 %" in mathematical text. A relation symbol at the start of a formula gets its full
# space on both sides; the negative thin spaces give it the word spacing of plain text. The
# percent sign follows a plain space, as in the bar labels.
_UNDER_TWO_PERCENT = r"$\!<\!\;2$ %"
# Grey of the bars of the evaluated samples, drawn at 0.55 opacity.
_EVALUATED_GREY = "#bbbbbb"
# Above this many iterations, a marker or a bar per iteration hides the data: lines lose their
# markers and get thinner, and bars become step areas.
_DENSE_ITERATIONS = 40
# Height in inches of the axes of a view with one axes over the iterations (or one path view)
# at one column: every such view has this height, whatever its legend and caption need.
_PLOT_HEIGHT = 1.92
# Floor in inches of that axes height at the full width (0.234 of the width, as in
# DesignOptRs): the legend and the caption take their room inside the golden landscape, and
# only a view whose text would leave a lower axes grows.
_FULL_PLOT_HEIGHT = 1.5
# Vertical layout padding of the constrained layout in inches. The constrained layout adds it
# three times between a figure legend and the axes decorations; the shared 0.1 inches left a
# gap of 0.3 inches there, which took the height of the data.
_LAYOUT_H_PAD = 0.06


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
    """Render the available numerical histories of one optimization run.

    Parameters
    ----------
    metrics : BoxRunMetrics
        Aligned per-iteration metrics. Component metrics also supply component measures, padding
        counts, and boundary-sample counts.
    component : bool
        Whether to include the available component-specific histories.
    line_options : Mapping[str, Any] | None
        Caller Matplotlib line settings, copied before use. They take precedence over the line
        settings of each view.
    target_purity : float | None, default=None
        Target purity of the growth adaptation, in (0, 1], drawn as a reference line in the
        purity panel of ``GrowthRate``. None draws no target.
    reference_measure : float | None, default=None
        Known positive reference measure, drawn as a dotted line in ``TotalMeasure``. None draws
        no reference.
    reference_label : str, default="reference"
        Name of the reference measure in the legend, followed by a comma and its value.
    bounds : BoxBounds | None, default=None
        Normalized candidate-box bounds of every iteration (see :func:`_box_bounds`), drawn in
        ``IntervalBounds``. None draws no bounds view.
    column : {"full", "single"}, default="full"
        Print width, as in :func:`plot_box_metrics`.

    Returns
    -------
    tuple[tuple[str, Figure], ...]
        Named views of the available series; :func:`plot_box_metrics` describes them and their
        conventions. Empty for a run without iterations. The caller owns saving and closing; the
        function closes its figures if construction fails.
    """
    options = {} if line_options is None else dict(line_options)
    # The shared print widths (designoptpy.core.plotting.style.COLUMN_LAYOUTS): one column of
    # a paper is about 3.4 inches wide. The figures shrink by that ratio and the text, lines,
    # and markers by less (print_scale), so a figure printed at its own size stays readable;
    # the legends and captions reflow to the narrower width.
    layout = column_layout(column)
    size_scale = layout.width / COLUMN_LAYOUTS["full"].width
    print_scale = layout.scale
    # Stacked panels and rows of bars keep more of their height: their text lines and panel
    # labels need about the same room as at full width.
    panel_scale = 0.8 if column == "single" else 1.0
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
    blue, _, yellow, purple = ITEM_COLORS[:4]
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
            defaults["linewidth"] = min(
                float(cast(float, defaults.get("linewidth", LINE_WIDTH))), 1.1
            )
        if print_scale != 1.0:
            # The one-column layout scales the view's own sizes; caller options stay as given.
            defaults["linewidth"] = (
                float(cast(float, defaults.get("linewidth", LINE_WIDTH))) * print_scale
            )
            for key in ("markersize", "markeredgewidth"):
                if key in defaults:
                    defaults[key] = float(cast(float, defaults[key])) * print_scale
            if "marker" in defaults and "markersize" not in defaults:
                defaults["markersize"] = MARKER_SIZE * print_scale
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
        # from the axes, down to the floor _FULL_PLOT_HEIGHT (see finish). At one column, that
        # frame is 2.1 inches high, and the legend and the caption, which take more lines
        # there, would leave the axes almost no height; the figure starts at 3.4 by 2.55
        # inches (two rows: 3.84) and grows with them instead.
        figure = plt.figure(
            figsize=figure_size("golden_landscape")
            if column == "full"
            else (layout.width, 2.55 if rows == 1 else 4.8 * panel_scale)
        )
        owned.append(figure)
        engine = figure.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(h_pad=_LAYOUT_H_PAD)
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
            axis.tick_params(labelfontfamily="cmr10", labelsize=text_size("tick"))
            axis.grid(visible=True, alpha=0.3, linewidth=GRID_WIDTH)
            axis.set_axisbelow(True)
        return figure, axes

    def shade_consolidation(axis: Axes, start: float, end: float) -> None:
        """Shade the consolidation phase behind the data and mark its start."""
        axis.axvspan(start, end, color=grey, alpha=_PHASE_ALPHA, linewidth=0.0, zorder=0)
        # A thin boundary keeps the phase change visible in grayscale print.
        axis.axvline(start, color=_PHASE_EDGE_COLOR, linewidth=0.8, zorder=0.5)

    def phase_key(label: str = "consolidation phase") -> Patch:
        """Return the legend entry that matches the consolidation shading and its boundary."""
        return Patch(
            facecolor=to_rgba(grey, _PHASE_ALPHA),
            edgecolor=_PHASE_EDGE_COLOR,
            linewidth=0.8,
            label=label,
        )

    def cost_axis(axis: Axes) -> None:
        """Label the bottom iteration ticks on a top axis with the cumulative evaluations.

        Each top label gives the evaluations spent up to the end of the iteration below it, so both
        labels of a tick belong to the same point. The axis is drawn only when the cumulative
        evaluations are finite and increase strictly.
        """
        spent = np.asarray(metrics.cumulative_evaluations, dtype=float)
        if not (
            spent.size == count
            and count > 1
            and bool(np.all(np.isfinite(spent)))
            and bool(np.all(np.diff(spent) > 0.0))
        ):
            return
        top = axis.secondary_xaxis("top", functions=(_identity, _identity))
        ticks = [
            float(tick)
            for tick in axis.get_xticks()
            if 1.0 <= tick <= count and float(tick).is_integer()
        ]
        labels = [f"{round(float(spent[int(tick) - 1])):,}" for tick in ticks]
        # A digit is about half a text size wide: numbers that would fill more than half the
        # axes width crowd it, so only every other tick (ending at the last) is labeled.
        digit = 0.5 * text_size("tick")
        if digit * sum(len(label) for label in labels) > 0.5 * _axes_points(axis)[0]:
            labels = [
                label if (len(labels) - 1 - position) % 2 == 0 else ""
                for position, label in enumerate(labels)
            ]
        top.set_xticks(ticks, labels)
        top.set_xlabel("cumulative evaluations after iteration $k$")
        top.tick_params(labelfontfamily="cmr10", labelsize=text_size("tick"))

    def phase_boundary(axis: Axes) -> None:
        """Draw the consolidation boundary again above bars, which cover the one under the data.

        The shading stays visible above the bars through the headroom of the bar views
        (``_BAR_HEADROOM``).
        """
        if consolidation_start is not None:
            axis.axvline(consolidation_start, color=_PHASE_EDGE_COLOR, linewidth=0.8, zorder=3)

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

        ``label`` writes the axis label; only the bottom axes of a stacked figure needs it.
        """
        nonlocal x_low, x_high
        # The end marks (the ring and the diamond of the last iteration reach 4.6 points from
        # their center) keep 2.4 points of room to the axis line: with ``u`` data units per
        # point, ``pad >= 7 u`` and ``u = (count - 1 + 2 pad) / width`` give the pad below.
        width = _axes_points(axis)[0]
        pad = max(x_pad, 7.0 * (count - 1) / max(width - 14.0, 1.0))
        x_low, x_high = 1.0 - pad, count + pad
        axis.set_xlim(x_low, x_high)
        # About one tick per 70 pixels of a 640-pixel DesignOptRs figure at steps of 1, 2, or 5
        # times a power of ten (seven intervals at the full width, four at one column), and no
        # tick at 0 or below: the first iteration is 1. More intervals are tried until at
        # least three ticks remain.
        bins = 7 if column == "full" else 4
        for extra in range(9):
            ticks = [
                float(tick)
                for tick in MaxNLocator(
                    nbins=bins + extra, steps=[1, 2, 5, 10], integer=True
                ).tick_values(x_low, x_high)
                if 1.0 <= tick <= x_high
            ]
            if len(ticks) >= 3:
                break
        axis.set_xticks(ticks)
        if label:
            axis.set_xlabel("iteration $k$")
        if consolidation_start is not None:
            shade_consolidation(axis, consolidation_start, x_high)

    def key_dashes(
        width: float, on: float = 3.7, off: float = 1.6
    ) -> tuple[float, tuple[float, float]]:
        """Return a dash pattern of three whole dashes over the legend key of a ``width`` line.

        The pattern keeps the ratio of ``on`` to ``off`` (in line widths). The default pattern
        (3.7 on, 1.6 off) leaves a short last dash at the legend handle length, which reads as
        a dot.
        """
        handle = (
            float(plt.rcParams["legend.handlelength"])
            * FontProperties(size=plt.rcParams["legend.fontsize"]).get_size_in_points()
        )
        unit = handle / (width * (3 * on + 2 * off))
        return (0, (on * unit, off * unit))

    def style_key() -> list[Artist]:
        """Return the legend entries that explain the line styles of the trimming states.

        The neutral dashed and solid entries read "before trimming" and "after trimming". They have
        no marker, because marker shapes identify the series; with markers drawn, the texts name
        the open and filled markers, which tell the states apart where the lines coincide.
        """
        # Over many iterations the drawn lines are thinner and the before-trimming line is
        # faded; the keys copy that.
        before_width, after_width = (0.7, 1.0) if dense else (1.2, LINE_WIDTH)
        return [
            Line2D(
                [],
                [],
                color=NEUTRAL_COLOR,
                linestyle=key_dashes(before_width),
                linewidth=before_width,
                alpha=0.45 if dense else 1.0,
                label="before trimming" if dense else "before trimming (open markers)",
            ),
            Line2D(
                [],
                [],
                color=NEUTRAL_COLOR,
                linestyle="-",
                linewidth=after_width,
                label="after trimming" if dense else "after trimming (filled markers)",
            ),
        ]

    def finish(
        name: str,
        figure: Figure,
        groups: Sequence[Sequence[LegendHandle]],
        *,
        phase_label: str | None = "consolidation phase",
        fixed_height: bool = True,
        single_height: float = _PLOT_HEIGHT,
    ) -> None:
        """Give the scalar axes exact tick decimals, add the figure legend, then retain the figure.

        Parameters
        ----------
        name : str
            View name: the file name when saved and the window title.
        figure : Figure
            Figure that holds the view.
        groups : Sequence[Sequence[LegendHandle]]
            Labeled legend handles, grouped by meaning, in reading order. The legend fills its
            rows from the left in this order and wraps a row only when it is full.
        phase_label : str | None, default="consolidation phase"
            Legend text of the phase shading, the last entry. None when the view has no
            shading.
        fixed_height : bool, default=True
            At one column, set the figure height so that the first axes is ``single_height`` inches
            high, whatever the legend and caption need, then grow it to the lowest figure shape
            that holds it. At the full width, keep the figure size, unless the first axes would be
            lower than ``_FULL_PLOT_HEIGHT``: then the figure grows until the axes has that height,
            and then to the lowest figure shape that holds it. Views with several stacked axes or
            with rows of bars pass False: their own height snaps to the nearest figure shape.
        single_height : float
            Target height of the first axes in inches for a fixed-height single column.
        """

        # Notes (entries without a line or a marker) are definitions, not keys: they go to a
        # caption block below the axes, so the key above stays short.
        def is_note(handle: LegendHandle) -> bool:
            """Return whether a legend entry is a note: a line without a visible line or marker."""
            return (
                isinstance(handle, Line2D)
                and str(handle.get_linestyle()).lower() in ("none", "")
                and str(handle.get_marker()).lower() in ("none", "")
            )

        # "0, 0.5, 1" and "1.75, 1.80" (see use_exact_decimal_ticks).
        use_exact_decimal_ticks(figure)
        notes = [handle for group in groups for handle in group if is_note(handle)]
        entries = [handle for group in groups for handle in group if not is_note(handle)]
        if notes:
            _add_notes(figure, [str(cast(Artist, note).get_label()) for note in notes])
        if phase_label is not None and consolidation_start is not None:
            entries.append(phase_key(phase_label))
        # The entries fill rows from the left with a fixed gap, and a row wraps only when the
        # next entry does not fit (see _pack_legend_rows). The entries are measured with the
        # canvas renderer, or estimated when the canvas cannot measure text.
        get_renderer = getattr(figure.canvas, "get_renderer", None)
        if entries:
            labels = [str(handle.get_label()) for handle in entries]
            # A plain container of lines (the path key) draws its lines side by side.
            handler_map: dict[Artist | type, HandlerBase] = {
                Container: HandlerTuple(ndivide=None, pad=0.0),
                _OverlayKey: HandlerTuple(ndivide=1),
            }
            legend = figure.legend(
                handles=entries,
                labels=labels,
                loc="outside upper center",
                ncols=len(entries),
                frameon=False,
                # Without a frame, the frame padding is only empty space above the axes.
                borderpad=0.1,
                handler_map=handler_map,
            )
            gap = _LEGEND_GAP * size_scale
            fontsize = legend.prop.get_size_in_points()
            # Each entry is its key, the padding after the key, and its text.
            key_width = (legend.handlelength + legend.handletextpad) * fontsize
            if get_renderer is not None:
                renderer = get_renderer()
                widths = [
                    key_width + text.get_window_extent(renderer).width * 72.0 / figure.dpi
                    for text in legend.get_texts()
                ]
            else:
                # About half a text size per visible character; mathematical text renders
                # wider than its source.
                widths = [
                    key_width + 0.5 * fontsize * len(re.sub(r"\\[A-Za-z]+|[${}_^\\]", "", label))
                    for label in labels
                ]
            if not _pack_legend_rows(legend, widths, 0.95 * 72.0 * figure.get_figwidth(), gap):
                # Without the private Legend boxes: plain columns, as many as fit the width.
                legend.remove()
                _fitted_figure_legend(
                    figure,
                    entries,
                    labels,
                    maximum_columns=len(entries),
                    handler_map=handler_map,
                )
        # Stacked panels share one label column.
        figure.align_ylabels()
        # At one column, a view with one axes over the iterations keeps the same plot height in
        # every view: the figure grows or shrinks with its legend and caption rows instead of
        # the axes. At the full width, the figure keeps its size, so the saved image keeps its
        # golden shape: the legend and the caption rows take their room from the axes. Only
        # when the axes would be lower than _FULL_PLOT_HEIGHT, which a long legend can cause,
        # does the figure grow to keep that height. It also grows when a vertical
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
                    figure.set_figheight(figure.get_figheight() + single_height - drawn_height)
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
                growth = max(_FULL_PLOT_HEIGHT - drawn_height, 2.0 * label_overflow)
                if growth <= 0.0:
                    break
                figure.set_figheight(figure.get_figheight() + growth)
        # At the full width, the saved image takes a figure shape (see
        # designoptpy.core.plotting.style.nearest_shape_size). A view that grew to fit its axes
        # takes the lowest shape that holds it; a view whose height follows its rows takes the
        # nearest shape, and its rows scale with it. At one column, the same rule applies to
        # the figure sized for the _PLOT_HEIGHT axes, so the axes get at least that height.
        width, height = (float(value) for value in figure.get_size_inches())
        minimum = height if fixed_height else 0.0
        figure.set_size_inches(nearest_shape_size(width, height, minimum_height=minimum))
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

        Each item has its own color and marker shape, so the items stay apart in grayscale.

        Parameters
        ----------
        name : str
            View name.
        before_values, after_values : FloatArray | None
            Per-iteration values with one column per item.
        ylabel : str
            Vertical axis label.
        item_label : Callable[[int], str]
            Legend text of the item with a given zero-based index.
        normalized : bool
            Whether the values are fractions of the design space. The axis top is the nice tick
            at or above the largest value, or 1.05 times the largest value when that tick leaves
            no room for a marker; a fraction whose tick passes 1 keeps the whole design space,
            ``[0, 1.05]``.
        """
        before_columns = _per_item_columns(before_values, count)
        after_columns = _per_item_columns(after_values, count)
        present = [columns for columns in (before_columns, after_columns) if columns is not None]
        if not present:
            return
        items = max(columns.shape[1] for columns in present)
        # Many items split into stacked panels of a few items each (see _item_groups), so a
        # reader can follow each line; the panels share the iteration and width scales.
        groups = _item_groups(items)
        split = len(groups) > 1
        figure, panels = new_figure(len(groups))
        if split and (len(groups) > 2 or column == "single"):
            # Two panels keep the golden landscape of the history views. Three panels take the
            # square shape and four the square root of two portrait, so each panel keeps the
            # height of its key. At one column, two or three panels take the square root of two
            # portrait and four the golden portrait, so each panel keeps three tick labels.
            if column == "single":
                ratio = (1.0 + math.sqrt(5.0)) / 2.0 if len(groups) > 3 else math.sqrt(2.0)
            else:
                ratio = math.sqrt(2.0) if len(groups) > 3 else 1.0
            figure.set_size_inches(layout.width, layout.width * ratio)
        panel_entries: list[list[LegendHandle]] = [[] for _ in groups]
        # Lines of each item before (open markers) and after (filled markers) trimming, with
        # their panel.
        open_markers: dict[int, tuple[int, Line2D]] = {}
        filled_markers: dict[int, tuple[int, Line2D]] = {}
        nested_any = False
        for index in range(items):
            group_index = next(g for g, group in enumerate(groups) if index in group)
            axis = panels[group_index]
            entries = panel_entries[group_index]
            # Colors and markers follow the position in the panel: within a panel of up to
            # _ITEMS_PER_PANEL items, every item has its own color and marker.
            position = index - groups[group_index].start
            color = identity[position % len(identity)]
            marker = _ITEM_MARKERS[position % len(_ITEM_MARKERS)]
            # Markers of equal area, so no item looks heavier: a square, a diamond, or a
            # triangle has the area of a circle of the table marker size.
            size = MARKER_SIZE * {"o": 1.0, "s": 0.883, "D": 0.833, "^": 1.1, "v": 1.1}.get(
                marker, 1.0
            )
            # Light colors (cyan, yellow) get heavier lines and darker marker edges, so they
            # keep their contrast on white and on the phase shading.
            light = _is_light(color)
            edge = _darker(color) if light else color
            # Small light markers need a still darker outline to keep their shape in print.
            marker_edge = _darker(color, 0.55) if light else color
            # Line widths: a light line is thinner, on top of a darker underlay 0.9 points
            # wider, so a dark edge outlines it on white and on the shading.
            before_width, after_width = (1.1, 1.25) if light else (1.2, LINE_WIDTH)
            outline = 0.5
            if dense:
                # Thin lines of many iterations keep the same encoding at a smaller weight; the
                # line before trimming is thinner and lighter, so the solid line carries the item.
                before_width, after_width, outline = 0.7, 1.0, 0.4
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
                            # The print scale of styled(), which draws the line above it. The
                            # caller's line options do not apply to the underlay.
                            linewidth=under * print_scale,
                            zorder=1.9,
                            label="_nolegend_",
                        )
            if before_columns is not None and index < before_columns.shape[1]:
                (line,) = axis.plot(
                    steps,
                    before_columns[:, index],
                    **styled(
                        # A light item keeps its hue on the dashed line too, on the darker
                        # underlay above, so its color stays apart from the other items.
                        color=edge if light and dense else color,
                        linestyle="--",
                        linewidth=before_width,
                        alpha=0.45 if dense else 1.0,
                        marker=marker,
                        # Larger than the filled marker after trimming: where the two values
                        # coincide, the open marker stays a ring around the filled one, with a
                        # white gap of about 0.5 points between the ring and a dark dot (edge
                        # widths as in DesignOptRs).
                        markersize=1.4 * size,
                        markerfacecolor="white",
                        markeredgecolor=marker_edge,
                        markeredgewidth=0.85,
                        label=item_label(index),
                    ),
                )
                open_markers[index] = (group_index, line)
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
                        # Only a light marker needs a darker edge to stand out on white.
                        markeredgewidth=0.6 if light else 0.0,
                        label=item_label(index),
                        # Later items lie on top of the larger markers of earlier ones.
                        zorder=2.5 + 0.01 * index,
                    ),
                )
                filled_markers[index] = (group_index, line)
                if dense and not any(key.startswith("marker") for key in options):
                    # Over many iterations a marker on every point hides the line, but lines
                    # told apart by color alone fail in grayscale. A few markers, about five per
                    # line and staggered between items, keep the shape of each item.
                    spacing = max(1, count // 5)
                    line.set_marker(marker)
                    # A caller "markevery" (not a "marker..." option) keeps its spacing.
                    if "markevery" not in options:
                        line.set_markevery(
                            (position * spacing // len(groups[group_index]), spacing)
                        )
                    line.set_markersize(0.8 * size * print_scale)
                    line.set_markeredgecolor(marker_edge)
                    line.set_markeredgewidth(0.8)
                # The legend key of a light item shows its outline under the line.
                entries.append(
                    _OverlayKey(
                        (
                            Line2D(
                                [], [], color=edge, linewidth=(after_width + outline) * print_scale
                            ),
                            line,
                        ),
                        label=item_label(index),
                    )
                    if light
                    else line
                )
        finite = np.concatenate([columns[np.isfinite(columns)] for columns in present])
        largest = float(finite.max()) if finite.size else 0.0
        if largest > 0.0:
            # The axis fits the data, so narrow intervals do not lie in the lowest part of a
            # fixed range (the DesignOptRs rule of nice_top). A largest value on a tick gets a
            # little room above it for its marker; the axis then ends between ticks, so no
            # empty tick interval compresses the lines. The relative tolerance keeps a sum
            # such as 0.4000000000000001 on the tick step of 0.4.
            reach = largest * (1.0 - 1e-9)
            fit_ticks = np.asarray(tick_locator(4).tick_values(0.0, reach))
            fitted = float(fit_ticks[fit_ticks >= reach][0])
            top = max(fitted, 1.05 * largest)
            if normalized and fitted > 1.0:
                top = 1.05 * max(1.0, largest)
            for axis in panels:
                axis.set_ylim(0.0, top)
                if fitted <= top:
                    # The fitted ticks up to the top, also on low stacked panels, as in
                    # DesignOptRs.
                    axis.set_yticks([float(tick) for tick in fit_ticks if 0.0 <= tick <= top])
            if not dense:
                # Coincident markers: the marker of a later item hides the marker of an earlier
                # item at about the same value, as at the first iteration, where every component
                # starts at one measure. The earlier marker is then drawn larger, around the
                # later one (nested markers), in place of its normal marker, so both items stay
                # visible. Where an enlarged marker does not fit, the earlier marker is drawn on
                # top of the later one at its normal size. Both centers stay at the recorded
                # value. Both forms use the marker settings of the line, so caller marker
                # options apply.
                points_per_unit: float = 72.0 * _PLOT_HEIGHT / top
                # The pitch is an estimate before the layout: the axes width without the room
                # of the line-end names (or of the side keys of split panels).
                names_room = max(
                    _TEXT_TO_PATH.get_text_width_height_descent(
                        item_label(index), FontProperties(size=text_size("text")), ismath=False
                    )[0]
                    for index in range(items)
                )
                pitch = (_axes_points(panels[0])[0] - names_room) / max(count, 1)
                # Each state: columns, its lines, the other state, and the z-orders of the
                # enlarged marker (under the later line) and of the marker on top (above the
                # later lines, below the filled markers for the open state).
                states = [
                    (columns, markers, other_columns, zorder, top_zorder, limit)
                    for columns, markers, other_columns, zorder, top_zorder, limit in (
                        (before_columns, open_markers, after_columns, 1.95, 2.05, 0.2),
                        (after_columns, filled_markers, before_columns, 2.45, 2.6, 0.3),
                    )
                    if columns is not None
                ]
                # The markers that each line draws (its marker selection, `markevery`), and
                # the outer radius in points of every drawn marker, per iteration and item.
                # An enlarged marker updates its radius, so later checks see it.
                shown: dict[int, BoolArray | None] = {}
                extents: list[tuple[FloatArray, FloatArray]] = []
                for columns, markers, *_ in states:
                    table = np.zeros(columns.shape)
                    for index, (_, line) in markers.items():
                        selection = _marker_selection(line, count) if _draws_marker(line) else None
                        shown[id(line)] = selection
                        drawn_rows = np.isfinite(columns[:, index]) & (
                            np.ones(count, dtype=bool) if selection is None else selection
                        )
                        if _draws_marker(line):
                            table[drawn_rows, index] = _marker_outer(line, line.get_markersize())
                    extents.append((columns, table))
                for (columns, markers, other_columns, zorder, top_zorder, limit), (
                    _,
                    table,
                ) in zip(states, extents, strict=True):
                    for earlier, (group_index, line) in markers.items():
                        selection = shown[id(line)]
                        # A line without visible markers, or with a marker selection that is
                        # not a set of points (a distance as a float), keeps its markers.
                        if selection is None:
                            continue
                        values = columns[:, earlier]
                        later = [
                            (columns[:, other], other_line)
                            for other, (other_group, other_line) in markers.items()
                            if other > earlier
                            and other_group == group_index
                            and _draws_marker(other_line)
                        ]
                        if not later:
                            continue
                        # A later marker hides this one where its center lies within `limit`
                        # of its sizes: 0.2 for open markers, whose larger ring shows its arcs
                        # early, and 0.3 for filled markers, whose visible cap does not read as
                        # their shape. Only drawn markers count.
                        hidden = np.zeros(count, dtype=bool)
                        for later_values, later_line in later:
                            later_shown = shown[id(later_line)]
                            later_gap = np.abs(later_values - values) * points_per_unit
                            hidden |= (
                                np.isfinite(later_gap)
                                & (later_gap < limit * later_line.get_markersize())
                                & (
                                    np.ones(count, dtype=bool)
                                    if later_shown is None
                                    else later_shown
                                )
                            )
                        hidden &= selection
                        # The enlarged marker contains each later marker up to that gap, with a
                        # clear gap of 1 point inside its edge.
                        reach = max(
                            _marker_reach(
                                later_line.get_marker(),
                                later_line.get_markersize(),
                                limit * later_line.get_markersize(),
                            )
                            + 0.5 * later_line.get_markeredgewidth()
                            for _, later_line in later
                        )
                        enlarged = (
                            reach + 0.5 * line.get_markeredgewidth() + print_scale
                        ) / _marker_inradius(line.get_marker())
                        enlarged_outer = _marker_outer(line, enlarged)
                        stack = np.zeros(count, dtype=bool)
                        if other_columns is not None and earlier < other_columns.shape[1]:
                            # A point where the open and the filled marker of this item lie
                            # within 0.3 sizes is already a stack: the open marker rings the
                            # filled one and names the item. A further ring or a marker on top
                            # there would only add weight, so the markers stay as they are.
                            own_gap = np.abs(other_columns[:, earlier] - values) * points_per_unit
                            stack = own_gap < 0.3 * line.get_markersize()
                        hidden &= ~stack
                        # An enlarged marker keeps 1 point of space to every drawn marker of the
                        # previous and next iteration in its panel, at that marker's full extent
                        # (enlarged or not), so runs of close values form no chain of rings.
                        group_items = [
                            member for member in groups[group_index] if member < columns.shape[1]
                        ]
                        nested = np.zeros(count, dtype=bool)
                        for point in np.flatnonzero(hidden).tolist():
                            fits = True
                            for neighbor in (point - 1, point + 1):
                                if not 0 <= neighbor < count:
                                    continue
                                for state_columns, state_table in extents:
                                    for member in group_items:
                                        if member >= state_columns.shape[1]:
                                            continue
                                        extent = state_table[neighbor, member]
                                        rise = (
                                            state_columns[neighbor, member] - values[point]
                                        ) * points_per_unit
                                        if extent > 0.0 and enlarged_outer + extent + (
                                            print_scale
                                        ) > math.hypot(pitch, rise):
                                            fits = False
                            if fits:
                                nested[point] = True
                                table[point, earlier] = enlarged_outer
                        on_top = hidden & ~nested
                        if not np.any(hidden):
                            continue
                        nested_any |= bool(np.any(nested))
                        # The line keeps the caller's marker selection, without the points
                        # that the added markers replace.
                        line.set_markevery(
                            [int(row) for row in np.flatnonzero(selection & ~hidden)]
                        )
                        for drawn, size, order in (
                            (nested, enlarged, zorder),
                            (on_top, line.get_markersize(), top_zorder),
                        ):
                            if not np.any(drawn):
                                continue
                            panels[group_index].plot(
                                steps[drawn],
                                values[drawn],
                                linestyle="none",
                                marker=line.get_marker(),
                                markersize=size,
                                markerfacecolor=line.get_markerfacecolor(),
                                markeredgecolor=line.get_markeredgecolor(),
                                markeredgewidth=line.get_markeredgewidth(),
                                fillstyle=line.get_fillstyle(),
                                alpha=line.get_alpha(),
                                zorder=order,
                                label="_nolegend_",
                            )
        else:
            for axis in panels:
                axis.set_ylim(bottom=0.0)
        # Stacked panels share one label at the middle of the stack: beside the middle panel
        # of an odd stack, else on the gap between the two middle panels (placed after the
        # layout, below).
        label_axis = panels[(len(panels) - 1) // 2]
        label_axis.set_ylabel(ylabel)
        for row, axis in enumerate(panels):
            iteration_axis(axis, label=row == len(panels) - 1)
        if split:
            # The key of each panel stands beside it, in place of line-end names.
            for axis, keys in zip(panels, panel_entries, strict=True):
                axis.legend(
                    handles=keys,
                    loc="center left",
                    bbox_to_anchor=(1.01, 0.5),
                    frameon=False,
                    borderaxespad=0.0,
                    handler_map={_OverlayKey: HandlerTuple(ndivide=1)},
                )
        axis = panels[0]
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
        if ends and not split:
            bottom, top_value = axis.get_ylim()
            # The legend and the caption, added later, take height from the axes down to
            # _PLOT_HEIGHT (see finish). Spacing the labels for that height keeps them apart
            # in the finished figure.
            points_per_unit = 72.0 * _PLOT_HEIGHT / (top_value - bottom)
            gap = 1.2 * text_size("text") / points_per_unit
            # Each entry: line-end value, label position, item, iteration of the end.
            placed_ends = sorted([value, value, item, end] for value, item, end in ends)
            # When the names do not fit one gap apart, only the lines that end highest and
            # lowest are named; the legend names every item.
            if len(placed_ends) > 2 and (len(placed_ends) - 1) * gap > top_value - bottom:
                placed_ends = [placed_ends[0], placed_ends[-1]]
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
                label_color = text_color(item_color)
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
                    fontsize=text_size("text"),
                    color=label_color,
                    annotation_clip=False,
                    # A moved label keeps a short leader to the end of its line, so its height
                    # does not suggest another value.
                    arrowprops=(
                        {
                            "arrowstyle": "-",
                            "color": label_color,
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
        quantity = "interval width" if name == "IntervalSizeNormalized" else "component measure"
        missing = _missing_note(
            [
                # NaN at an iteration where any item is not finite.
                (f"{quantity} {state}", np.where(np.all(np.isfinite(columns), axis=1), 0.0, np.nan))
                for state, columns in (
                    ("before trimming", before_columns),
                    ("after trimming", after_columns),
                )
                if columns is not None
            ]
        )
        if nested_any:
            items_name = "variables" if name == "IntervalSizeNormalized" else "components"
            key.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    label=f"enlarged marker: two {items_name} at about the same value",
                )
            )
        if missing is not None:
            key.append(Line2D([], [], linestyle="none", label=missing))
        finish(name, figure, [[] if split else panel_entries[0], key], fixed_height=not split)
        if len(panels) % 2 == 0:
            # The label is centered on the gap below its panel, in axes coordinates of that
            # panel, at the final layout. Its horizontal place stays automatic.
            engine = figure.get_layout_engine()
            if engine is not None:
                engine.execute(figure)
            upper = label_axis.get_position()
            lower = panels[len(panels) // 2].get_position()
            label_axis.yaxis.label.set_y(-0.5 * (upper.y0 - lower.y1) / upper.height)

    # Each figure and axes takes its font, sizes, layout, and color cycle from the settings
    # active when it is created, so the settings stay with the figure after this context.
    with plt.rc_context(cast(Any, figure_style(column=column))):
        try:
            # Measure: the band between the dashed and the solid line is the decrease in V by
            # each trim. A box run weights V by a sampled useful fraction, so the band is not
            # the removed volume.
            figure, (axis,) = new_figure()
            finite_after = after[np.isfinite(after)]
            finite_before = before[np.isfinite(before)]
            finite_both = np.concatenate((finite_before, finite_after))
            # A measure after trimming that spans more than two decades (a factor of 100), with
            # every measure positive, is drawn on a log scale: on a linear axis, the run lies on
            # the floor after its largest box, and its convergence is hidden.
            log_measure = bool(
                finite_after.size > 1
                and bool(np.all(finite_both > 0.0))
                and float(finite_after.max()) > 100.0 * float(finite_after.min())
            )
            # On a linear axis, an early grown measure far above every later one (a growth step
            # that trimming then undoes) would squeeze the rest of the run to the floor of the
            # axes. Above five times the largest measure after trimming, the axis stops at 2.5
            # times that measure, and the values above it are marked on the top edge. The line
            # and the band keep their geometry, clipped at the top edge, so the values next to
            # it are drawn as they are.
            measure_cap: float | None = None
            if (
                not log_measure
                and finite_after.size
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
            # A logarithmic axis spans at most _MEASURE_DECADES decades (see
            # _measure_log_range). Values below its floor leave their lines; marks on the
            # bottom edge and a caption note give them.
            log_range = (
                _measure_log_range(
                    np.concatenate(
                        (finite_both, [] if reference_measure is None else [reference_measure])
                    )
                )
                if log_measure
                else None
            )
            measure_floor = None if log_range is None else log_range[3]
            below_floor = (
                np.isfinite(after) & (after < measure_floor)
                if measure_floor is not None
                else np.zeros(count, dtype=bool)
            )
            drawn_before, drawn_after = (
                (before, after)
                if measure_floor is None
                else (
                    np.where(before < measure_floor, np.nan, before),
                    np.where(after < measure_floor, np.nan, after),
                )
            )
            # Over many iterations, a dashed jagged line is noise; the band already shows the
            # grown box, so its edge becomes a thin, light solid line.
            (before_line,) = axis.plot(
                steps,
                drawn_before,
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
                drawn_after,
                **styled(color=blue, linestyle="-", marker="o", label="after trimming"),
            )
            # The key of the dashed line ends on whole dashes, in the dash ratio of the line.
            before_key = Line2D([], [])
            before_key.update_from(before_line)
            before_key.set_label("before trimming")
            before_key.set_linestyle(
                key_dashes(before_line.get_linewidth(), 6.0, 2.0)
                if dense
                else key_dashes(before_line.get_linewidth())
            )
            band: list[LegendHandle] = []
            if count:
                band.append(
                    axis.fill_between(
                        steps,
                        drawn_after,
                        drawn_before,
                        where=drawn_before >= drawn_after,
                        interpolate=True,
                        color=blue,
                        alpha=0.22,
                        linewidth=0.0,
                        label="decrease in $V$ by trimming",
                        zorder=1,
                    )
                )
            if log_range is not None:
                axis.set_yscale("log")
                low, high, decade_ticks, _ = log_range
                axis.set_ylim(low, high)
                axis.yaxis.set_major_locator(FixedLocator(decade_ticks))
                axis.yaxis.set_minor_locator(NullLocator())
            else:
                axis.set_ylim(bottom=0.0)
            axis.set_ylabel(f"{region} measure $V$")
            iteration_axis(axis)
            if reference_measure is not None:
                band.append(
                    # Behind the data, so a curve that settles on it stays visible.
                    axis.axhline(
                        reference_measure,
                        color=NEUTRAL_COLOR,
                        linestyle=":",
                        linewidth=1.3,
                        zorder=1.5,
                        label=f"{reference_label}, $V = {_math_number(reference_measure)}$",
                    )
                )
                if not log_measure:
                    # The fixed lower limit stops autoscaling, so the range must include the line.
                    axis.set_ylim(0.0, max(axis.get_ylim()[1], 1.08 * reference_measure))
            # The returned measure is marked too (below), so a linear range includes it.
            returned_measure = metrics.final_measure
            if (
                not log_measure
                and returned_measure is not None
                and bool(np.isfinite(returned_measure))
            ):
                axis.set_ylim(0.0, max(axis.get_ylim()[1], 1.08 * float(returned_measure)))
            if measure_cap is not None:
                axis.set_ylim(0.0, measure_cap)
                _mark_off_scale(axis, steps[off_scale], blue)
            if measure_floor is not None:
                _mark_off_scale(axis, steps[below_floor], blue, below=True)
                _connect_off_scale(
                    axis,
                    steps,
                    below_floor,
                    drawn_after,
                    measure_floor,
                    blue,
                    after_line.get_linewidth(),
                )
            if scale is not None:
                normalized_label = "normalized measure $V/V_{\\mathrm{ds}}$"
                secondary = axis.secondary_yaxis(
                    "right",
                    functions=(partial(_times, factor=scale), partial(_divided_by, divisor=scale)),
                )
                power = None if log_measure else _axis_power(axis.get_ylim()[1] * scale)
                if power is not None:
                    # A power of ten in every tick label crowds the margin; the label names it
                    # once.
                    secondary.yaxis.set_major_formatter(
                        _scaled_tick_formatter(secondary.yaxis, 10.0 ** (-power))
                    )
                    normalized_label += f" ($\\times 10^{{{power}}}$)"
                if log_range is not None:
                    # Decade ticks at the stride of the measure axis, without minor ticks. Ticks
                    # set with set_yticks survive the scale that the secondary axis sets again
                    # when it is drawn.
                    low, high, decade_ticks, _ = log_range
                    secondary.set_yticks(_decade_ticks(low * scale, high * scale, decade_ticks))
                    secondary.yaxis.set_major_formatter(LogFormatterSciNotation())
                    secondary.yaxis.set_minor_locator(NullLocator())
                # Read from top to bottom, as in DesignOptRs.
                secondary.set_ylabel(normalized_label, rotation=270, va="bottom")
                secondary.tick_params(labelfontfamily="cmr10", labelsize=text_size("tick"))
            # The returned measure can differ from the last iteration: a box run measures the
            # returned box after final leanness without a useful-fraction weight, while each
            # iteration weights its box by a sampled useful fraction (a component run: the
            # product of the returned regions). Then the view marks both, and writes them with
            # the digits that tell them apart. Only equal values are written once.
            final_measure = metrics.final_measure
            returned = (
                float(final_measure)
                if final_measure is not None and bool(np.isfinite(final_measure))
                else None
            )
            last = float(after[-1]) if count else math.nan
            differs = bool(np.isfinite(last) and returned is not None and returned != last)
            # The caption block below the axes first says what V means, then defines the
            # symbols and counts the values off the axis.
            if not component and bool(getattr(metrics, "is_using_requirement_spaces", False)):
                band.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label="iteration $V$: weighted by the sampled useful fraction, "
                        "so trimming can raise it",
                    )
                )
            if differs:
                band.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=(
                            "returned $V$: product of the returned region measures"
                            if component
                            else "returned $V$: unweighted measure of the returned box"
                        ),
                    )
                )
            if returned is None and count:
                band.append(Line2D([], [], linestyle="none", label="returned $V$: not recorded"))
            if scale is not None:
                band.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label="$V_{\\mathrm{ds}}$: measure of the design space",
                    )
                )
            if off_scale.any():
                band.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=_off_scale_note(
                            steps[off_scale], before[off_scale], "$V$ before trimming"
                        ),
                    )
                )
            if below_floor.any():
                band.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=_off_scale_note(
                            steps[below_floor], after[below_floor], "$V$ after trimming", below=True
                        ),
                    )
                )
            missing = _missing_note(
                [
                    (f"{region} measure before trimming", before),
                    (f"{region} measure after trimming", after),
                ]
            )
            if missing is not None:
                band.append(Line2D([], [], linestyle="none", label=missing))
            marks: list[LegendHandle] = []
            if np.isfinite(last):
                final = returned if differs and returned is not None else last
                if differs:
                    last_text, returned_text = _distinct_math_numbers(last, final)
                    lines = [
                        f"last iteration $V = {last_text}$",
                        f"returned $V = {returned_text}$",
                    ]
                elif returned is not None:
                    lines = [f"returned $V = {_math_number(last)}$ (= last iteration)"]
                else:
                    # No returned measure is available: the view states only the last value.
                    lines = [f"last iteration $V = {_math_number(last)}$"]
                if scale is not None:
                    lines[-1] += rf" ($V/V_{{\mathrm{{ds}}}} = {_math_number(final * scale)}$)"
                # The values sit in the title row above the right end of the axes, as in
                # IntervalBounds. There they never cover the curves, which in long runs end at
                # the same height as any label beside them. A ring marks the last iteration and
                # a diamond the returned measure; the legend names both marks.
                # A darker shade of the series color keeps the text contrast high.
                final_color = to_hex(_darker(blue))
                ring_style: dict[str, Any] = {
                    "linestyle": "none",
                    "marker": "o",
                    "markersize": 8.0,
                    "markerfacecolor": "none",
                    "markeredgecolor": final_color,
                    "markeredgewidth": 1.2,
                }
                # The last iteration sits near the right spine; the marks may cross it.
                axis.plot([float(count)], [last], zorder=4, clip_on=False, **ring_style)
                marks.append(
                    Line2D(
                        [],
                        [],
                        label=(
                            "last iteration = returned"
                            if returned is not None and not differs
                            else "last iteration"
                        ),
                        **ring_style,
                    )
                )
                if differs:
                    diamond_style: dict[str, Any] = {
                        "linestyle": "none",
                        "marker": "D",
                        "markersize": 6.0,
                        "markerfacecolor": final_color,
                        "markeredgecolor": "white",
                        "markeredgewidth": 0.8,
                    }
                    low, high = axis.get_ylim()
                    if low <= final <= high:
                        (diamond,) = axis.plot(
                            [float(count)], [final], zorder=4.1, clip_on=False, **diamond_style
                        )
                        # The unclipped mark lies inside the limits; like the ring, it only
                        # may cross the spine, so it takes no part in the layout.
                        diamond.set_in_layout(False)
                    else:
                        # A range capped for outliers or a log range can leave it out: an
                        # arrow at the edge then marks it.
                        _mark_off_scale(
                            axis, np.asarray([float(count)]), final_color, below=final < low
                        )
                    marks.append(Line2D([], [], label="returned box", **diamond_style))
                axis.set_title(
                    "\n".join(lines), loc="right", fontsize=text_size("text"), color=final_color
                )
            # The top axis relates the measure to the evaluations spent on it.
            cost_axis(axis)
            finish("TotalMeasure", figure, [[before_key, after_line], marks, band])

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
                    trimmed_keys: list[Artist] = []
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
                        # The part that trimming removed, between the bounds before and after
                        # trimming, in a lighter tint of the panel color.
                        for outer, inner, where in (
                            (upper_before[:, index], upper_after[:, index], np.greater_equal),
                            (lower_before[:, index], lower_after[:, index], np.less_equal),
                        ):
                            panel.fill_between(
                                steps,
                                inner,
                                outer,
                                where=where(outer, inner),
                                interpolate=True,
                                color=color,
                                alpha=_TRIMMED_ALPHA,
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
                            panel.plot(steps, values, color=edge, linestyle="--", linewidth=0.8)
                        panel.set_ylim(-0.04, 1.04)
                        panel.set_yticks((0.0, 0.5, 1.0))
                        panel.set_title(
                            f"$x_{{{index + 1}}}$",
                            loc="left",
                            fontsize=text_size("panel_title"),
                            pad=5.5,
                        )
                        iteration_axis(panel, label=index == shown - 1)
                        # The interval of the last iteration as numbers, in the title row above
                        # its right end. It is not the returned box, which final leanness can
                        # change, so it is named by its iteration.
                        last_lower, last_upper = lower_after[-1, index], upper_after[-1, index]
                        if np.isfinite(last_lower) and np.isfinite(last_upper):
                            panel.set_title(
                                f"last iteration [{last_lower:.2f}, {last_upper:.2f}]",
                                loc="right",
                                fontsize=text_size("text"),
                                pad=5.5,
                            )
                        if index < len(identity):
                            band_keys.append(Patch(facecolor=to_rgba(color, 0.3), linewidth=0.0))
                            trimmed_keys.append(
                                Patch(facecolor=to_rgba(color, _TRIMMED_ALPHA), linewidth=0.0)
                            )
                    figure.supylabel("normalized position", fontsize=text_size("axis_label"))
                    bound_keys: list[LegendHandle] = [
                        # One swatch per variable color, side by side in one key.
                        Container(tuple(band_keys), label="interval after trimming"),
                        Container(tuple(trimmed_keys), label="trimmed away"),
                        Line2D(
                            [],
                            [],
                            color=NEUTRAL_COLOR,
                            linestyle="--",
                            linewidth=0.8,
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
                    shown_bounds = np.concatenate([values[:, :shown] for values in bounds], axis=1)
                    missing = _missing_note(
                        [
                            (
                                "interval bounds",
                                np.where(np.all(np.isfinite(shown_bounds), axis=1), 0.0, np.nan),
                            )
                        ]
                    )
                    if missing is not None:
                        bound_keys.append(Line2D([], [], linestyle="none", label=missing))
                    finish("IntervalBounds", figure, [bound_keys], fixed_height=False)

            # Growth: the rate adapts to the sample purity, so the purity is drawn below it.
            # Equal panels: the purity against its target is the message of the lower panel.
            figure, (axis, purity_axis) = new_figure(2, heights=(1.0, 1.0))
            rate = np.asarray(metrics.growth_rate, dtype=float)
            axis.plot(steps[: rate.size], rate, **styled(color=blue, marker="o"))
            # The last labeled tick is the round value at or above the largest rate. The axis
            # ends 6 % above that tick, so a peak on the tick keeps its whole marker.
            finite_rate = rate[np.isfinite(rate)]
            if finite_rate.size and float(finite_rate.max()) > 0.0:
                rate_ticks = tick_locator(4).tick_values(0.0, float(finite_rate.max()))
                top_tick = float(rate_ticks[rate_ticks >= finite_rate.max()][0])
                axis.set_ylim(0.0, 1.06 * top_tick)
                # Every tick up to the top tick, so the axis keeps at least three.
                axis.set_yticks(
                    [float(tick) for tick in rate_ticks if tick <= top_tick * (1 + 1e-9)]
                )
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
            # A consolidation iteration has no growth rate by design; only exploration rates
            # count as missing.
            missing = _missing_note(
                [
                    (
                        "growth rate",
                        np.where(exploring[: rate.size], rate, 0.0) if rate.size == count else rate,
                    ),
                    ("sample purity", purity),
                ]
            )
            if missing is not None:
                notes.append(Line2D([], [], linestyle="none", label=missing))
            reference: list[LegendHandle] = []
            if target_purity is not None and exploration_end is not None:
                reference.append(
                    # The target drives growth, so it spans the exploration iterations only.
                    # Above the purity line, so the comparison stays visible.
                    purity_axis.hlines(
                        target_purity,
                        0.5,
                        x_high if consolidation_start is None else consolidation_start,
                        color=NEUTRAL_COLOR,
                        linestyle=":",
                        linewidth=1.5,
                        zorder=3.5,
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
                    # The purity color, so the band does not read as the phase shading; thin
                    # edges keep it visible where the purity line crosses it.
                    purity_axis.fill_between(
                        steps[exploring_steps],
                        target_purity - spread,
                        target_purity + spread,
                        step="mid",
                        color=purple,
                        alpha=_BAND_ALPHA,
                        linewidth=0.0,
                        zorder=1,
                    )
                    for edge_values in (target_purity - spread, target_purity + spread):
                        purity_axis.step(
                            steps[exploring_steps],
                            edge_values,
                            where="mid",
                            color=purple,
                            alpha=0.6,
                            linewidth=0.45,
                            zorder=1.1,
                        )
                    reference.append(
                        Patch(
                            facecolor=to_rgba(purple, _BAND_ALPHA),
                            edgecolor=to_rgba(purple, 0.6),
                            linewidth=0.45,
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
                # Light grey bars: the evaluated count frames the counts, so the lines stay the
                # strongest marks. A thin darker edge keeps the bars visible on the phase
                # shading.
                entries.append(
                    columns(
                        axis,
                        np.zeros(evaluated.size),
                        evaluated,
                        color=to_hex(to_rgba(_EVALUATED_GREY)),
                        edgecolor=_GREY_EDGE_COLOR,
                        linewidth=0.4,
                        label="samples evaluated",
                    )
                )
                for patch in getattr(entries[-1], "patches", [entries[-1]]):
                    cast(Artist, patch).set_alpha(0.55)
                # Green stays the color of good (acceptable and useful) samples. Useful samples
                # get large open triangles and acceptable and useful samples small filled circles,
                # drawn last: where both counts are equal, the circle sits inside the triangle.
                count_looks: dict[str, tuple[str, str, dict[str, float | str]]] = {
                    "acceptable and useful samples": (
                        green,
                        "o",
                        {"markersize": 3.6, "zorder": 2.6},
                    ),
                    "acceptable samples": (blue, "s", {}),
                    "useful samples": (
                        purple,
                        "^",
                        {"markersize": 6.5, "markerfacecolor": "white", "markeredgewidth": 1.2},
                    ),
                }
                count_lines: list[Line2D] = []
                for label, values in counted:
                    color, marker, extra = count_looks.get(label, (NEUTRAL_COLOR, "o", {}))
                    (line,) = axis.plot(
                        steps[: values.size],
                        values,
                        **styled(color=color, marker=marker, label=label, **extra),
                    )
                    count_lines.append(line)
                entries.extend(count_lines)
            finite_evaluated = evaluated[np.isfinite(evaluated)]
            if finite_evaluated.size and float(finite_evaluated.max()) > 0.0:
                axis.set_ylim(0.0, _BAR_HEADROOM * float(finite_evaluated.max()))
            else:
                axis.set_ylim(bottom=0.0)
            axis.set_ylabel("samples per iteration")
            iteration_axis(axis)
            phase_boundary(axis)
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
                    # Long dashes at every run length, so the pattern names one series: short
                    # dash patterns break up on a jagged line of many iterations, and dash-dot
                    # names the purity of a long run.
                    linestyle=(0, (6.0, 2.0)),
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
                    # Without markers, a dash-dot pattern keeps the purity apart from the solid
                    # change line, also where the two hues look alike to a color-blind reader.
                    linestyle=(0, (4.0, 1.5, 1.0, 1.5)) if dense else "-",
                    zorder=1.9,
                    label="sample purity",
                ),
            )
            for level in (0.0, 1.0):
                axis.axhline(level, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.2, zorder=1)
            level_key = Line2D(
                [],
                [],
                color=NEUTRAL_COLOR,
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
            # An off-scale value is marked on the top edge at its own iteration (see
            # _mark_off_scale), joined to its in-range neighbors by short-dashed lines (the
            # dotted lines are references): the line visibly breaks there. A clipped
            # solid segment would leave the edge near the next iteration (a steep line), so it
            # read as a spike of that iteration. A caption note names the value.
            change_line.set_ydata(np.where(above, np.nan, change))
            off_scale_notes = (
                [
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=_off_scale_note(
                            steps[above], change[above], "relative change", sign="+"
                        ),
                    )
                ]
                if above.any()
                else []
            )
            _connect_off_scale(
                axis,
                steps,
                above,
                np.where(above, np.nan, change),
                top,
                blue,
                change_line.get_linewidth(),
            )
            axis.set_ylabel("relative value")
            iteration_axis(axis)
            _mark_off_scale(axis, steps[above], blue)
            missing = _missing_note(
                [
                    (f"{region} measure before trimming", before),
                    (f"{region} measure after trimming", after),
                    ("sample purity", purity),
                ]
            )
            if missing is not None:
                off_scale_notes.append(Line2D([], [], linestyle="none", label=missing))
            finish(
                "TotalMeasureRelativeChange",
                figure,
                [[change_line, kept_line, purity_change_line], [level_key, *off_scale_notes]],
            )

            # Size-purity path: one point per iteration, in order, numbered, shaped by phase.
            if normalized_before is not None:
                path = normalized_before
                path_label = r"$V/V_{\mathrm{ds}}$ before trimming"
            else:
                path = before
                path_label = "$V$ before trimming"
            # With many design variables, the measure can fall by orders of magnitude; on a
            # linear scale the late iterations would then lie on the axis. A positive measure
            # that spans more than a factor of 100 is drawn on a log scale, with the range rule
            # of TotalMeasure (see _measure_log_range): measures below its floor are marked on
            # the bottom edge at their purity and named in the caption.
            finite_path = path[np.isfinite(path)]
            log_scale = (
                finite_path.size > 1
                and bool(np.all(finite_path > 0.0))
                and float(finite_path.max()) > 100.0 * float(finite_path.min())
            )
            path_range = _measure_log_range(finite_path) if log_scale else None
            path_floor = path_range[3] if path_range is not None else None
            below_path = (
                np.isfinite(path) & (path < path_floor)
                if path_floor is not None
                else np.zeros(count, dtype=bool)
            )
            # The path as drawn: without the measures below the axis.
            drawn_path = np.where(below_path, np.nan, path)
            details = _path_details(purity, drawn_path, exploring, single=column == "single")
            figure, axes = new_figure(
                1 + 2 * len(details), [3.0] + [1.0] * (2 * len(details)), share_x=False
            )
            axis = axes[0]
            if details:
                figure.set_figheight((3.9 + 2.85 * len(details)) * print_scale)
            for row, window in enumerate(details):
                purity_strip, measure_strip = axes[1 + 2 * row : 3 + 2 * row]
                explore = exploring[window.start]
                purity_strip.set_title(
                    "Exploration detail" if explore else "Consolidation detail",
                    loc="left",
                    fontsize=text_size("text"),
                )
                for strip, values, label in (
                    (purity_strip, purity, "purity"),
                    (
                        measure_strip,
                        drawn_path,
                        r"$V/V_{\mathrm{ds}}$" if normalized_before is not None else "$V$",
                    ),
                ):
                    strip.plot(
                        steps[window],
                        values[window],
                        color=blue if explore else _CONSOLIDATION_POINT_COLOR,
                        marker="o" if explore else "s",
                        markersize=5 * print_scale,
                        linewidth=1.1 * print_scale,
                    )
                    strip.set_ylabel(label)
                    strip.margins(x=0.045, y=0.15)
                    strip.set_xticks(steps[window])
                    strip.yaxis.set_major_locator(MaxNLocator(nbins=4 if column == "full" else 3))
                purity_strip.tick_params(labelbottom=False)
                measure_strip.set_xlabel("iteration $k$")
            # The path segments darken from the first to the last iteration, and a few
            # arrowheads (see _add_direction_arrows) give the direction. Over many iterations
            # the path is a web: it becomes a thin grey line at half opacity, visible under the
            # points, and each point takes its iteration as a color.
            if count > 1:
                segments = np.stack(
                    (
                        np.column_stack((purity[:-1], drawn_path[:-1])),
                        np.column_stack((purity[1:], drawn_path[1:])),
                    ),
                    axis=1,
                )
                shades = np.linspace(_PATH_LIGHTEST, _PATH_DARKEST, count - 1)
                axis.add_collection(
                    LineCollection(
                        list(segments),
                        colors=[
                            (0.5, 0.5, 0.5, 0.5) if dense else (shade, shade, shade, 1.0)
                            for shade in shades
                        ],
                        # Thinner than the other views' lines, so crossings stay readable.
                        linewidths=0.6 if dense else 1.4,
                        zorder=1,
                    )
                )
            # The open arrowhead of the path direction, drawn on each path key.
            head_key = Line2D(
                [],
                [],
                linestyle="none",
                marker=_CHEVRON,
                markersize=5.0,
                markerfacecolor="none",
                markeredgecolor=(0.5, 0.5, 0.5),
                markeredgewidth=0.9,
            )
            # A container of a light and a dark line draws as one two-tone legend key.
            path_key = _OverlayKey(
                (
                    Container(
                        (
                            Line2D([], [], color=(_PATH_LIGHTEST,) * 3, linewidth=1.4),
                            Line2D([], [], color=(_PATH_DARKEST,) * 3, linewidth=1.4),
                        )
                    ),
                    head_key,
                ),
                label=r"path, early $\rightarrow$ late",
            )
            order_keys: list[LegendHandle] = [
                path_key,
            ]
            point_area = print_scale**2
            if dense:
                # Light (early) to dark (late), as the path; one hue stays ordered in grayscale.
                order_map = LinearSegmentedColormap.from_list(
                    # One hue, the blue of exploration, from a light tint (early) to a dark
                    # shade (late): no green or red, which mean good and bad samples.
                    "iteration",
                    [
                        # The first iterations stay apart from the white background.
                        tuple(0.6 * channel + 0.4 for channel in to_rgba(blue)[:3]),
                        to_rgba(blue)[:3],
                        _darker(blue, 0.4),
                    ],
                )
                # Many iterations get smaller points, so the cloud does not merge into one blot:
                # circles 4.3 points wide and squares of the same area (the DesignOptRs sizes).
                for chosen, size, marker in ((exploring, 18.7, "o"), (~exploring, 14.7, "s")):
                    axis.scatter(
                        purity[chosen],
                        drawn_path[chosen],
                        c=steps[chosen],
                        cmap=order_map,
                        vmin=1.0,
                        vmax=float(count),
                        s=size * point_area,
                        marker=marker,
                        edgecolors=NEUTRAL_COLOR,
                        linewidths=0.3,
                        zorder=3,
                    )
                # Legend keys at full size, in a neutral color: the shape gives the phase.
                entries = [
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        marker=marker,
                        markersize=size,
                        color=NEUTRAL_COLOR,
                        label=name,
                    )
                    for marker, size, name in (
                        ("o", 6.0, "exploration"),
                        ("s", 6.0, "consolidation"),
                    )
                ]
                # A caption note, not a colorbar, explains the colors (as in DesignOptRs): the
                # callouts give the iterations that matter, and the axes keep the full width.
                entries.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label="marker color: iteration $k$, from light (first) to dark (last)",
                    )
                )
                order_keys = [
                    _OverlayKey(
                        (
                            Line2D([], [], color=(0.5, 0.5, 0.5), alpha=0.5, linewidth=1.0),
                            head_key,
                        ),
                        label="path in iteration order",
                    ),
                ]
            else:
                # Two passes: first a white square under every consolidation point, then
                # every fill. The white edge separates the squares from the dark path, and
                # overlapping squares merge into one solid shape with one white outline,
                # without stripes or path pieces in the narrow gaps between them. The
                # visible fill equals the exploration points.
                axis.scatter(
                    purity[~exploring],
                    drawn_path[~exploring],
                    s=34 * point_area,
                    marker="s",
                    color="white",
                    edgecolors="white",
                    linewidths=1.6 * print_scale,
                    zorder=3,
                    label="_nolegend_",
                )
                entries = [
                    axis.scatter(
                        purity[exploring],
                        drawn_path[exploring],
                        # Circles 5.1 points wide, as in DesignOptRs: the consolidation points
                        # near the end of the run stay apart.
                        s=26 * point_area,
                        color=blue,
                        zorder=3,
                        label="exploration",
                    ),
                    axis.scatter(
                        purity[~exploring],
                        drawn_path[~exploring],
                        s=(np.sqrt(34 * point_area) - 0.7 * print_scale) ** 2,
                        marker="s",
                        color=_CONSOLIDATION_POINT_COLOR,
                        linewidths=0.0,
                        zorder=3,
                        label="consolidation",
                    ),
                ]
            axis.set_xlabel("sample purity")
            axis.set_ylabel(path_label)
            # Room beside the extreme points, so their callouts fit inside the axes.
            axis.set_xmargin(0.08)
            axis.autoscale_view()
            if path_range is not None:
                axis.set_yscale("log")
                low, high, decade_ticks, _ = path_range
                axis.set_ylim(low, high)
                axis.yaxis.set_major_locator(FixedLocator(decade_ticks))
                axis.yaxis.set_minor_locator(NullLocator())
            else:
                axis.set_ylim(bottom=0.0)
            if path_floor is not None and below_path.any():
                # One mark per purity of the measures below the axis, and short-dashed
                # connectors from the path to them.
                _mark_off_scale(
                    axis,
                    np.unique(purity[below_path & np.isfinite(purity)]),
                    NEUTRAL_COLOR,
                    below=True,
                )
                _connect_off_scale(
                    axis,
                    purity,
                    below_path,
                    drawn_path,
                    path_floor,
                    (0.5, 0.5, 0.5),
                    0.6 if dense else 1.4,
                )
                # The horizontal axis is the purity, so a label beside the marks names their
                # iterations; the downward marks then do not read as a direction of the path.
                # It stands right of the marks, or left of them when they lie in the right
                # part of the axes.
                marked = purity[below_path & np.isfinite(purity)]
                if marked.size:
                    low, high = axis.get_xlim()
                    right = (float(marked.max()) - low) / (high - low) < 0.6
                    axis.annotate(
                        f"{_iteration_span(steps[below_path])} below the axis",
                        xy=(float(marked.max() if right else marked.min()), 0.0),
                        xycoords=axis.get_xaxis_transform(),
                        xytext=(6.0 if right else -6.0, 1.0),
                        textcoords="offset points",
                        ha="left" if right else "right",
                        va="bottom",
                        fontsize=text_size("text"),
                        color=NEUTRAL_COLOR,
                        annotation_clip=False,
                        zorder=4,
                    )
            # Purity lies in [0, 1], so the axis line ends there; the margin only holds labels.
            low, high = axis.get_xlim()
            axis.spines["bottom"].set_bounds(max(low, 0.0), min(high, 1.0))
            if count:
                # Milestones only: the largest measure, the last exploration and the first
                # consolidation iteration, and the first and the last iteration. Each is a
                # callout away from the points, with a leader to a ring around its point, so
                # no label can be read as the number of a neighboring point.
                # The last iteration, the result of the run, is placed first, so the other
                # callouts and their leaders keep clear of it.
                milestones: list[tuple[int, str]] = (
                    [(count - 1, rf"last, $k = {count}$")] if count > 1 else []
                )
                milestones.append((0, r"first, $k = 1$"))
                if np.any(np.isfinite(path)):
                    peak = int(np.nanargmax(path))
                    milestones.append((peak, f"largest measure, $k = {peak + 1}$"))
                if exploration_end is not None and 0 < exploration_end < count:
                    # The phase change: the marker shape changes there, so one callout at the
                    # last exploration point names it.
                    milestones.append(
                        (exploration_end - 1, f"end of exploration, $k = {exploration_end}$")
                    )
                # One label per point, the first named one kept.
                labeled: dict[int, str] = {}
                for index, label in milestones:
                    labeled.setdefault(index, label)
                # Iterations at exactly the point of a callout draw as one marker: the callout
                # names them all, so a reader sees that the run stayed there ("last, k = 35 to
                # 40"; "(n iterations here)" when they are not consecutive).
                for index, label in labeled.items():
                    same = np.flatnonzero(
                        (purity == purity[index]) & (drawn_path == drawn_path[index])
                    )
                    if same.size > 1 and same[-1] - same[0] == same.size - 1:
                        labeled[index] = label.replace(
                            f"$k = {index + 1}$", f"$k = {same[0] + 1}$ to ${same[-1] + 1}$"
                        )
                    elif same.size > 1:
                        labeled[index] = f"{label} ({same.size} iterations here)"
                # A point below the axis has no ring and no callout: the caption names it.
                rings = [
                    index for index in labeled if np.isfinite(purity[index] + drawn_path[index])
                ]
                if not dense:
                    # The marker of each callout point lies on top, with a white edge, so the
                    # ring shows which of two overlapping markers it names. The visible fill
                    # keeps the size of the other markers.
                    edge_width = 0.8 * print_scale
                    for chosen, side, marker, color in (
                        (exploring, np.sqrt(26 * point_area), "o", blue),
                        (
                            ~exploring,
                            np.sqrt(34 * point_area) - 0.7 * print_scale,
                            "s",
                            _CONSOLIDATION_POINT_COLOR,
                        ),
                    ):
                        on_top = [index for index in rings if chosen[index]]
                        axis.scatter(
                            purity[on_top],
                            drawn_path[on_top],
                            s=(side + edge_width) ** 2,
                            marker=marker,
                            color=color,
                            edgecolors="white",
                            linewidths=edge_width,
                            zorder=3.5,
                        )
                ring_area = (110.0 if not dense else 70.0) * print_scale**2
                axis.scatter(
                    purity[rings],
                    drawn_path[rings],
                    s=ring_area,
                    facecolors="none",
                    edgecolors=NEUTRAL_COLOR,
                    linewidths=0.8,
                    zorder=4,
                )
            if details:
                entries.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=(
                            "$V$ measures the candidate space before trimming."
                            if component
                            else "$V$ measures the candidate box before trimming."
                        ),
                    )
                )
            if normalized_before is not None:
                # The denominator is the same in the overview and the detail panels.
                entries.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label="$V_{\\mathrm{ds}}$ measures the design space.",
                    )
                )
            if below_path.any():
                entries.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=_off_scale_note(
                            steps[below_path], path[below_path], path_label, below=True
                        ),
                    )
                )
            # Consolidation iterations often repeat a point, whose markers draw as one: the
            # caption counts them, so a reader sees how long the run stayed.
            settled = ~exploring & ~below_path & np.isfinite(purity) & np.isfinite(drawn_path)
            distinct = len(
                set(zip(purity[settled].tolist(), drawn_path[settled].tolist(), strict=True))
            )
            if distinct < int(np.count_nonzero(settled)):
                entries.append(
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        label=f"Consolidation visits {distinct} distinct "
                        f"{'point' if distinct == 1 else 'points'} in "
                        f"{int(np.count_nonzero(settled))} iterations.",
                    )
                )
            missing = _missing_note([(path_label, path), ("sample purity", purity)])
            if missing is not None:
                entries.append(Line2D([], [], linestyle="none", label=missing))
            # Keep room for the milestone leaders above the stacked detail panels.
            finish(
                "NormalizedMeasureSample",
                figure,
                [order_keys, entries],
                phase_label=None,
                single_height=2.85 if details else _PLOT_HEIGHT,
            )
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
                if path_range is None and rings:
                    # A ring around a point near zero would reach below the axis and lose its
                    # lower part: the axis then starts one ring radius (and a point) below
                    # zero, and the left spine starts at zero.
                    low, high = axis.get_ylim()
                    per_point = (high - low) / final_size[1]
                    reach = (
                        float(np.min(drawn_path[rings]))
                        - (0.5 * float(np.sqrt(ring_area)) + 1.5) * per_point
                    )
                    if reach < low:
                        axis.set_ylim(reach, high)
                        axis.spines["left"].set_bounds(0.0, high)
                if count > 1:
                    # Over many iterations the heads take the grey of the path at full
                    # opacity. A head keeps half its length, a marker radius, and 1.5 points
                    # from every point.
                    _add_direction_arrows(
                        axis,
                        purity,
                        drawn_path,
                        exploration_end,
                        [0.5] * (count - 1)
                        if dense
                        else list(np.linspace(_PATH_LIGHTEST, _PATH_DARKEST, count - 1)),
                        axes_size=final_size,
                        clear=1.6 * print_scale
                        + 0.5 * float(np.sqrt((14.7 if dense else 52.0) * point_area))
                        + 1.5,
                        # Arrowheads shrink with the one-column marks.
                        head_scale=print_scale,
                    )
                _label_iterations(
                    axis,
                    purity,
                    drawn_path,
                    [],
                    callouts=list(labeled.items()),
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
                    finish("PaddingRatio", figure, [padding_notes])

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
            # Each major stage takes the color of its identity, not of its rank (see
            # _stage_slots), in every timing view.
            slots = _stage_slots([label for label, _ in major])
            # The time of each iteration that no stage records. One rule for all three time
            # views: it is reported once its sum exceeds a millionth of the run time (above the
            # rounding of the time sums), so the stage times of every view add up to the run
            # time that the view states. Below 2 % the per-iteration views give it as a note,
            # not as a layer.
            unattributed_time = (
                np.clip(iteration_time - attributed, 0.0, None)
                if stacked and iteration_time is not None and attributed is not None
                else np.zeros(count)
            )
            show_unattributed = bool(stacked and float(np.sum(unattributed_time)) > 1e-6 * run_time)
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
                                color=identity[slots[index] % len(identity)],
                                hatch=_STAGE_HATCHES[
                                    (slots[index] // len(identity)) % len(_STAGE_HATCHES)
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
                                label=(
                                    f"{len(minor)} minor stages "
                                    f"(each {_UNDER_TWO_PERCENT} of the run)"
                                ),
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
                                    (index // ITEMS_PER_LINE_STYLE) % len(_STAGE_LINESTYLES)
                                ],
                                marker=_ITEM_MARKERS[index % len(_ITEM_MARKERS)],
                                label=label,
                            ),
                        )
                        stage_entries.append(line)
                factor, unit = _time_unit(longest)
                axis.yaxis.set_major_formatter(_scaled_tick_formatter(axis.yaxis, factor))
                if stacked and longest > 0.0:
                    axis.set_ylim(0.0, _BAR_HEADROOM * longest)
                else:
                    axis.set_ylim(bottom=0.0)
                axis.set_ylabel(f"time per iteration ({unit})")
                iteration_axis(axis)
                if stacked:
                    phase_boundary(axis)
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
                        (label, values, identity[slots[index] % len(identity)], None)
                        for index, (label, values) in enumerate(major)
                    ]
                    if minor:
                        layers.append(
                            (
                                f"{len(minor)} minor stages (each {_UNDER_TWO_PERCENT} of the run)",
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
                        color=NEUTRAL_COLOR,
                        marker="o",
                        markersize=3.5,
                        label=f"total run time{total_text}",
                    ),
                )
                axis.yaxis.set_major_formatter(_scaled_tick_formatter(axis.yaxis, factor))
                # Headroom above the curve holds the three-line phase labels with some space to
                # the top edge; a run time of zero keeps the automatic range.
                if float(finite_total.max()) > 0.0:
                    axis.set_ylim(0.0, 1.45 * float(finite_total.max()))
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
                        fontsize=text_size("text"),
                        color=NEUTRAL_COLOR,
                        arrowprops={
                            "arrowstyle": "-",
                            "color": NEUTRAL_COLOR,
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
                    totals.append((_UNATTRIBUTED_ROW, float(np.sum(unattributed_time))))
                # Fill color and hatch of each row, as in the per-iteration view: item colors
                # for the major stages, light grey for the minor ones, and a hatched white bar
                # for the time not attributed to a stage.
                looks: list[tuple[str, str | None]] = [
                    (
                        identity[slots[index] % len(identity)]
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
                            fontsize=text_size("text"),
                        )
                    panel.set_yticks(positions, [label for label, _, _, _ in rows])
                    panel.set_ylim(-0.6, len(rows) - 0.4)
                    panel.tick_params(axis="y", length=0.0)
                    panel.grid(visible=False, axis="y")
                    # Room right of the longest bar for its value label.
                    largest = max(total for _, total, _, _ in rows)
                    panel.set_xlim(0.0, 1.35 * largest)
                    # The AutoLocator rule of the other views: the tick count follows the
                    # axis length.
                    panel.xaxis.set_major_locator(tick_locator())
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
                    fontsize=text_size("text"),
                    color=NEUTRAL_COLOR,
                )
                if detail:
                    # The lower panel names its rule where the reader sees it, in the words of
                    # the TimeElapsed legend.
                    detail_title = (
                        f"minor stages (each {_UNDER_TWO_PERCENT} of the run)"
                        + (" and time not attributed" if small_unattributed else "")
                        + ", summed in the grey bar above"
                    )
                    # About the axes width: 4.5 points per character at the note size.
                    width = 46 if column == "single" else 80
                    # A narrower wrap when the last line would hold a single word.
                    while width > 20 and " " not in _wrapped(detail_title, width).split("\n")[-1]:
                        width -= 4
                    detail_axis.set_title(
                        _wrapped(detail_title, width),
                        loc="left",
                        fontsize=text_size("note"),
                        color=NEUTRAL_COLOR,
                    )
                finish("TotalTimeElapsed", figure, [], phase_label=None, fixed_height=False)
            return tuple(views)

        except BaseException:
            for figure in owned:
                plt.close(figure)
            raise


_UNATTRIBUTED_ROW: str = "time not attributed\nto a stage"
"""Row label of the time not attributed to a stage in ``TotalTimeElapsed``."""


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
        it also holds the time not attributed to a stage, which is not a stage, the label is
        "8 minor stages and" with a second line "time not attributed". Every run thus names
        the sum the same way.
    """
    stages = others - 1 if unattributed else others
    name = "" if stages == 0 else "1 minor stage" if stages == 1 else f"{stages} minor stages"
    if not unattributed:
        return name
    return f"{name} and\ntime not attributed" if name else _UNATTRIBUTED_ROW


def _emit_metric_views(
    views: Sequence[tuple[str, Figure]],
    *,
    save_folder: str | Path | None,
    close_after_saving: bool,
    save_options: Mapping[str, Any] | None,
    figure_formatter: Callable[[Figure], object] | None,
    owns_figures: bool = False,
) -> tuple[Figure, ...]:
    """Format, save, and return metric figures in input order.

    Parameters
    ----------
    views : Sequence[tuple[str, Figure]]
        Export names and figures, in order.
    save_folder : str | Path | None
        Export root. None saves nothing.
    close_after_saving : bool
        Whether to close a figure after all its requested formats are saved.
    save_options : Mapping[str, Any] | None
        Save options, as in :func:`plot_box_metrics`.
    figure_formatter : Callable[[Figure], object] | None
        Function applied to each figure before it is saved.
    owns_figures : bool, default=False
        True closes every figure of ``views`` if formatting or saving raises. False leaves the
        cleanup of supplied figures to the caller.

    Returns
    -------
    tuple[Figure, ...]
        The figures in input order.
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
        """Return stacked per-iteration bounds as positions in the design space."""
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
    """Create the metric figures of one box optimization run, one figure per view.

    The views come in the order below. A view whose series the metrics do not hold is skipped,
    not drawn empty.

    - ``TotalMeasure``: the measure before and after trimming, the decrease in the measure by
      each trim, the normalized measure on the right axis, and the optional reference measure.
      With requirement spaces, each iteration weights its box by a sampled useful fraction, so
      the decrease is not the removed volume. A ring marks the last iteration. A returned
      measure that differs from it gets a diamond; a caption note says what it measures. Both
      values are written above the right end of the axes. The measure axis
      is logarithmic when every measure is positive and the measure after trimming spans more
      than a factor of 100. A logarithmic axis spans at most 8 decades below a decade tick at or
      above the peak; smaller measures are marked on the bottom edge and named in a caption
      note. On a linear axis, a measure before trimming above five times the
      largest measure after trimming is marked on the top edge and named with its value in a
      caption note; the axis stops at 2.5 times that largest measure.
    - ``IntervalSizeNormalized``: the interval width of each design variable before and after
      trimming, divided by its design-space width. From 7 to 24 variables, the lines split into
      stacked panels of at most six variables, so no item color repeats in a panel.
    - ``IntervalBounds``: where the box sits in the design space, one panel per variable (up to
      six; the figure grows 1.1 inch for each panel beyond two). It needs a
      :class:`~designoptpy.sso.BoxOptimizationResult` whose iterations keep their candidate boxes
      (``save_candidate_box_before_trim`` and ``save_candidate_box_after_trim``).
    - ``GrowthRate``: the growth rate, with the sample purity that drives it (and the optional
      target purity) below.
    - ``NumberLabelSamplePoints``: the samples of each iteration, with the cumulative evaluations
      on top. Without a requirement space, good samples (green) and bad samples (red) are stacked.
    - ``TotalMeasureRelativeChange``: on one axis, the signed relative change of the measure after
      trimming between iterations, the fraction kept by trimming, and the sample purity. A
      change above the axis range is marked on the top edge (one arrow per value, or one bracket
      over more than five values), joined to its in-range neighbors by short-dashed lines, and
      named with its value in a caption note.
    - ``NormalizedMeasureSample``: the size-purity path of the run, in iteration order, with
      callouts at the first and the last iteration, the largest measure, and the end of
      exploration. A callout of a point that several iterations share names them all
      ("last, k = 35 to 40"). For crowded phase endings, detail panels show purity
      and measure before trimming against the same iteration numbers. Each panel
      uses its own vertical scale. The main measure axis is logarithmic when the measure spans more
      than a factor of 100, with the range rule of ``TotalMeasure``: a point below the axis
      is marked on the
      bottom edge at its purity, with a label of its iterations beside the mark, and named in
      a caption note, without a callout.
    - ``TimeElapsed``: the time of each algorithm stage per iteration.
    - ``CumulativeTimeElapsed``: the cumulative run time over the iterations, with the cumulative
      time of each stage stacked under it when stage times are recorded, and the mean time per
      iteration of each phase. Its slope shows slowdowns.
    - ``TotalTimeElapsed``: the total time of each stage over the run, when stage times are
      recorded. Stages of at least 2 % of the run time get their own row, as in ``TimeElapsed``.
      With two or more minor stages (below 2 %), the top panel shows the major stages and the sum
      of the minor ones, and a lower panel splits that sum on its own scale.

    Conventions: views over both phases by iteration shade the consolidation phase. Dashed lines
    with open markers mean "before trimming". Green and red mean good and bad samples only;
    other colors identify the quantity, design variable, component, or stage. A caption block
    below the axes holds definitions, such as of a symbol or a rule, so the key above stays
    short. The figures use the Computer Modern font and the colorblind-safe Paul Tol "bright"
    palette. Over more than 40 iterations, lines lose their markers and bars become step areas.

    Parameters
    ----------
    result : BoxOptimizationResult | BoxRunMetrics
        Box optimization result, which the function postprocesses with
        :func:`~designoptpy.sso.postprocess_box`, or precomputed run metrics.
    line_options : Mapping[str, Any] | None, default=None
        Matplotlib options of the plotted lines. They take precedence over the view defaults.
    save_folder : str | Path | None, default=None
        Folder that receives the figures under their view names. None saves nothing.
    close_after_saving : bool, default=False
        Whether to close each figure after it is saved.
    save_options : Mapping[str, Any] | None, default=None
        Keyword options of :meth:`Figure.savefig`, plus two entries that are not forwarded.
        ``"formats"`` (one suffix, or an iterable of suffixes, default ``("png",)``) saves one file
        per format. ``"pickle_file"`` (default True) also saves the editable figure file
        ``<name>.pickle.gz``, which :func:`designoptpy.core.plotting.load_figure` opens. Raster
        images have 200 dots per inch unless a ``"dpi"`` entry is given. A save never replaces an
        existing file: the new files then get the suffix ``_1``, ``_2``, and so on.
    figure_formatter : Callable[[Figure], object] | None, default=None
        Function applied to every figure before it is saved.
    target_accepted_fraction : float | None, default=None
        Target purity of the growth adaptation, in (0, 1], drawn as a dotted line in the purity
        panel of ``GrowthRate``. A reader then sees when the growth rate rises (purity above the
        target) or falls (purity below it). For a result, None draws the run's own target when
        its growth rate adapts, and none otherwise; a given value must equal the run's target.
        Precomputed metrics do not hold the options, so None draws no target there and a given
        value is drawn.
    reference_measure : float | None, default=None
        Known positive reference measure in the units of the run, for example an analytic
        optimum, drawn as a dotted line in ``TotalMeasure``. None draws no reference.
    reference_label : str, default="reference"
        Name of the reference in the ``TotalMeasure`` legend, followed by its value: for example,
        ``"largest square"`` gives "largest square, V = 2".
    column : {"full", "single"}, default="full"
        Print width of the figures. ``"full"``: a full text width, 6.4 inches with 10-point text.
        ``"single"``: one column of a two-column paper, 3.4 inches with 8-point text; legends take
        more rows, long captions wrap, and the figure grows to the next allowed shape. Save the
        figures at their own size, so the text keeps its designed size in print.

    Returns
    -------
    tuple[Figure, ...]
        The created figures in view order. The caller owns them; the function closes them only
        after saving with ``close_after_saving``, or if an error occurs.

    Raises
    ------
    ValueError
        If ``target_accepted_fraction`` is not a finite number in (0, 1], differs from the target
        of the run, or is given for a run without growth adaptation, if ``reference_measure`` is
        not a finite positive number, or if ``column`` is neither ``"full"`` nor ``"single"``.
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
    """Create the metric figures of one component optimization run, one figure per view.

    The views come in this order: ``TotalMeasure``, ``ComponentMeasures``, ``GrowthRate``,
    ``NumberLabelSamplePoints``, ``TotalMeasureRelativeChange``, ``NormalizedMeasureSample``,
    ``PaddingRatio``, ``TimeElapsed``, ``CumulativeTimeElapsed``, and ``TotalTimeElapsed``. A view
    whose series the metrics do not hold is skipped. :func:`plot_box_metrics` describes the shared
    views and the conventions. Two views belong to component runs only:

    - ``ComponentMeasures``: the measure of each component before and after trimming, normalized
      when the normalized measures are recorded.
    - ``PaddingRatio``: the share of padding rows among the rows that build the regions
      (evaluated samples and padding rows) per iteration, on the full range 0 to 1.

    Parameters
    ----------
    result : ComponentOptimizationResult | ComponentRunMetrics
        Component optimization result, which the function postprocesses, or precomputed run
        metrics.
    line_options, save_folder, close_after_saving, save_options, figure_formatter
        As in :func:`plot_box_metrics`, with the same defaults.
    target_accepted_fraction, reference_measure, reference_label, column
        As in :func:`plot_box_metrics`, with the same defaults.

    Returns
    -------
    tuple[Figure, ...]
        The created figures in view order, as in :func:`plot_box_metrics`.

    Raises
    ------
    ValueError
        As in :func:`plot_box_metrics`.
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
    1: ((6.4, 4.9), (3.0, 0.65, 3.15, 3.05)),
    2: ((6.4, 6.6), (1.15, 0.75, 4.2, 4.2)),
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
        Caller scatter options; they take precedence over the defaults, as in the surface view.
    step_size : float
        Grid step of each slice, as a fraction of each plotted interval, in (0, 1].
    maximum_grid_points, membership_batch_size, coarse_factor
        Grid options, as in :func:`plot_region`.

    Notes
    -----
    A slice fixes one coordinate, so it shows membership directly: a sample inside the drawn
    area of a slice lies inside the region, up to the grid resolution. Each slice passes through
    the center of the box around the trimmed region (its membership box, or its bounds). The
    samples of a slice lie within 5 % of the fixed coordinate's design-space range of that
    center, so a sample near a boundary can look misplaced by up to that distance.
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
        # At most three tick intervals keep the labels of neighboring slice panels apart.
        for coordinate_axis in (panel.xaxis, panel.yaxis):
            coordinate_axis.set_major_locator(tick_locator(3))
        panel.grid(visible=True, alpha=0.25)
        # A center within rounding noise of zero (a symmetric region) is written as 0.
        written = 0.0 if abs(center) <= 1e-9 * max(1.0, 20.0 * half) else center
        panel.set_title(
            f"slice at ${labels[fixed].strip('$')} = {_math_number(written)}$\n"
            f"samples within $\\pm {_math_number(half)}$ of it",
            fontsize=text_size("panel_title"),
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
    """Plot the retained regions and classified samples of component optimization by iteration.

    Each figure shows one component at one iteration: the region at the start of the iteration
    (a dashed outline), the region after growth or, in consolidation, before trimming (a light
    fill), the region after trimming (a darker fill), and the samples of the iteration. Two
    coordinates use a square axes box and three a cube, so equal design-space ranges get equal
    scales. Three coordinates show no region at the start, because a surface has no outline-only
    form, and the samples are drawn over the surfaces. One coordinate draws each state as a row of
    intervals above three sample rows: acceptable, not acceptable outside the trimmed region, and
    not acceptable inside it.

    The plot needs retained evidence; it cannot reconstruct discarded states. Before the run, set
    ``save_candidate_regions_before_trim`` and ``save_candidate_regions_after_trim`` of
    :class:`~designoptpy.sso.ComponentSsoOptions`, and, for the samples, also
    ``save_evaluated_samples`` and ``save_is_acceptable``. The retained arrays use more history
    storage.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Result with retained regions and, for the samples, retained samples and labels.
    component_indices : Sequence[int] | None, default=None
        Unique zero-based components, each with one to three coordinates. None selects every
        component.
    iteration_indices : Sequence[int] | None, default=None
        Unique zero-based iterations. None selects every retained iteration.
    grid_style : {"major", "minor", "both"}, default="both"
        Gridlines to draw.
    plot_title : bool, default=True
        Whether to title each axes with the component, the phase, and the iteration. In the
        ``"series"`` layout, the component becomes the figure title and each panel names its
        iteration and phase.
    plot_legend : bool, default=True
        Whether to add a legend of the region states and sample classes. Its title states the
        rule of the acceptable label, which drives trimming, for the requirement space of the
        run. In the ``"separate"`` layout, one and two coordinates keep the axes at a fixed
        rectangle with the legend in a band above it, so the plot keeps its place and size in
        every figure. Three coordinates put the legend in a second, empty axes right of the
        surface view (the plot axes come first) and their drawing notes in a caption below the
        figure. In the ``"series"`` layout, one legend above the panels names every state and
        class that any panel draws.
    layout : {"separate", "series"}, default="separate"
        ``"separate"`` draws one figure per component and iteration, all with the same plot
        rectangle, for flipping through or for one file per iteration. ``"series"`` draws one
        figure per component with one panel per selected iteration (small multiples), so the
        growth and trimming can be compared at one glance; select a few iterations for it, for
        example the first, a middle, and the last one.
    columns : int, default=2
        Largest number of panel columns in the ``"series"`` layout. A one-coordinate component
        always uses one column of wide rows. The columns share the full print width (6.4
        inches), so more columns give smaller panels.
    variable_names : Sequence[str] | None, default=None
        Display label of each design variable, indexed by global design coordinate. None uses
        ``x_1``, ``x_2``, and so on (one-based).
    plot_evaluated_points : bool, default=True
        Whether to draw the retained samples. Acceptable samples are green dots. Not acceptable
        samples are red, split by the regions after trimming: outside the trimmed region of this
        component (crosses), inside it but excluded by the trimmed region of another component
        (open triangles), or inside every trimmed region (filled squares with a dark edge).
        False draws the geometry only and needs no retained samples.
    missing_evidence_policy : {"error", "partial"}, default="error"
        The function checks every selected record before it creates a figure. ``"error"``
        rejects missing region or sample evidence. ``"partial"`` warns and plots the available
        evidence: the region at the start comes from the previous iteration when there is one,
        and consolidation geometry before trimming is not called grown.
    acceptable_points_color : object, default=GOOD_COLOR
        A Matplotlib color, or one color per acceptable sample of an iteration, in sample order.
    unacceptable_points_color : object, default=BAD_COLOR
        A Matplotlib color, or one color per not acceptable sample of an iteration, in sample
        order. Each class of not acceptable samples takes its part.
    scatter_point_size : float, default=8.0
        Finite positive marker area in square points.
    scatter_options : Mapping[str, Any] | None, default=None
        Matplotlib scatter options of the samples.
    initial_options, grown_options, trimmed_options : Mapping[str, Any] | None, default=None
        Artist properties of the region at the start, after growth (or before trimming), and
        after trimming. A grid key (``step_size``, ``maximum_grid_points``,
        ``membership_batch_size``, or ``coarse_factor``) raises TypeError before any figure is
        made; pass it as a keyword of this function. A slice key (``dimensions`` or
        ``fixed_variables``) also raises TypeError, because every figure shows all coordinates
        of the component.
    step_size : float | None, default=None
        Grid step of every drawn region, as a fraction of each plotted interval, in (0, 1]. None
        selects the :func:`plot_region` default (1,002,001 grid nodes for two coordinates and
        1,030,301 for three). Tradeoff: a larger step is faster, but features narrower than the
        step can be missed, and a curved boundary can move by up to one step. Labels, result
        signals, and random streams do not change.
    maximum_grid_points, membership_batch_size, coarse_factor
        Grid options of :func:`plot_region`, with its defaults, for every region.
    reuse_trimmed_grid : bool, default=True
        Whether a region state reuses the classified grid of the state drawn just before it when
        both are the same region object. The region at the start of iteration ``k`` is the
        trimmed region of iteration ``k - 1``, so consecutive iterations classify about one region
        in three less in two and three dimensions. The reuse assumes that ``classify`` gives the
        same result for the same region and points, as every built-in region does. Pass False
        for a region whose classification can change between calls.
    slice_panels : bool, default=True
        Whether a three-coordinate figure of the ``"separate"`` layout adds three
        two-dimensional slices below the surface view. Samples drawn over a surface can look
        inside a region they lie outside; a slice shows membership directly. Each slice fixes one
        coordinate at the center of the box around the trimmed region. It draws the region
        before trimming (light fill) and after trimming (darker fill with outline), and the
        samples within 5 % of that coordinate's design-space range. Cost: six two-dimensional
        grids per figure, with ``step_size``, or 0.004 (63,001 nodes) when it is None.
    save_folder, close_after_saving, save_options, figure_formatter
        As in :func:`plot_box_metrics`, with the same defaults.

    Returns
    -------
    tuple[Figure, ...]
        ``"separate"``: one figure per selected component and iteration, ordered by component,
        then by iteration. ``"series"``: one figure per selected component, whose axes are the
        panels in iteration order, saved as ``Component<j>/Iterations``.

    Raises
    ------
    ValueError
        If an option value is invalid, an index repeats or lies out of range, a selected
        component does not have one to three coordinates, ``variable_names`` does not cover the
        selected coordinates, retained regions or samples do not align with the result, a color
        sequence does not hold one color per sample of its class, or evidence is missing with
        ``missing_evidence_policy="error"``.
    TypeError
        If ``reuse_trimmed_grid`` is not a bool, or a state option mapping holds a grid or slice
        key.

    Warns
    -----
    UserWarning
        If evidence is missing with ``missing_evidence_policy="partial"``.

    Examples
    --------
    Retain the plot evidence when you run :func:`designoptpy.sso.optimize_components`::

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

    For geometry only, retain only the two region snapshots and call
    ``plot_component_evolution(result, plot_evaluated_points=False)``. For a quick overview of
    many iterations, pass a coarser grid, for example ``step_size=0.004``: each two-dimensional
    region then classifies 63,001 grid nodes instead of 1,002,001.
    """

    grid_style = parse_choice(grid_style, ("major", "minor", "both"), name="grid_style")
    if not np.isfinite(scatter_point_size) or scatter_point_size <= 0:
        raise ValueError("scatter_point_size must be finite and positive")
    missing_evidence_policy = parse_choice(
        missing_evidence_policy, ("error", "partial"), name="missing_evidence_policy"
    )
    if not isinstance(reuse_trimmed_grid, bool):
        raise TypeError("reuse_trimmed_grid must be bool")
    layout = parse_choice(layout, ("separate", "series"), name="layout")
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
                # The panels share the full print width; each keeps the side ratio of its
                # kind (a wide strip, a square, or a cube with its labels).
                width = COLUMN_LAYOUTS["full"].width
                ratio = {1: 3.1 / 7.6, 2: 2.75 / 3.05, 3: 3.5 / 3.8}[count]
                panel_width = (width - 0.3) / grid_columns
                # Cube panels leave an empty last cell when the iterations do not fill the
                # grid. The legend then takes that cell instead of a band above the panels.
                # More rows make the figure taller, up to sqrt(2) widths; the grid then takes
                # the nearest figure shape, and the panels scale to fill it.
                legend_cell = plot_legend and count == 3 and len(iterations) % grid_columns != 0
                height = min(
                    ratio * panel_width * grid_rows
                    + (1.5 if plot_legend and not legend_cell else 0.5),
                    ISO_RATIO * width,
                )
                with plt.rc_context(figure_style()):
                    figure = plt.figure(figsize=nearest_shape_size(width, height))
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
                                # The full print width: the cube, the legend beside it,
                                # and a row of three slices below. The slice row is low
                                # enough that its square panels leave room for the tick
                                # labels between them.
                                figsize=(
                                    6.4 if legend_right or sliced else 5.0,
                                    3.8 + (2.7 if sliced else 0.0),
                                )
                            )
                    if count == 3:
                        with plt.rc_context(figure_style()):
                            # With slices, a second row of three square panels lies below.
                            outer = figure.add_gridspec(
                                2 if sliced else 1, 1, height_ratios=(3.8, 2.7) if sliced else None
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
                            # Dots without an edge: an edge in the face color would widen each
                            # dot, and dense dots would merge into one blob.
                            "linewidths": {"o": 0.0, "x": 0.95, "s": 0.8, "^": 1.0}[marker],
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
                    # One tick rule on both axes: the automatic rule counts the tick labels
                    # that fit, and the shorter labels of the vertical axis would give it a
                    # finer step. A step from 1, 2, 2.5, or 5 times a power of ten matches the
                    # DesignOptRs ticks.
                    axes.xaxis.set_major_locator(tick_locator(3))
                    axes.yaxis.set_major_locator(tick_locator(3))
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
                                fontsize=text_size("text"),
                                color=NEUTRAL_COLOR,
                            )
                elif count == 3:
                    # At most four tick intervals with round steps per axis keep the tick
                    # labels of the cube apart.
                    for coordinate_axis in (axes.xaxis, axes.yaxis, cast(Any, axes).zaxis):
                        coordinate_axis.set_major_locator(tick_locator(4))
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
                    # series names the component once, in the legend title. Three or more
                    # columns leave a panel too narrow for the title on one line.
                    axes.set_title(
                        f"iteration $k = {iteration + 1}$,"
                        f"{chr(10) if grid_columns > 2 else ' '}{record.phase.value}"
                        if series
                        else f"component {component + 1}, iteration $k = {iteration + 1}$, "
                        f"{record.phase.value}",
                        fontsize=text_size("panel_title"),
                        # Left-aligned, as the panel titles of the candidate-region figures.
                        loc="left" if series else "center",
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
                            # The start region is a dashed grey outline: a key of the same shape
                            # as the filled region keys.
                            region_keys.append(
                                (
                                    Patch(
                                        facecolor="none",
                                        edgecolor=_PHASE_EDGE_COLOR,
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
                                    # Three lines fit the narrow panels of three columns.
                                    "no region\nbefore the first\niteration"
                                    if series and grid_columns > 2
                                    else "no region before\nthe first iteration",
                                    transform=axes.transAxes,
                                    ha="center",
                                    va="top",
                                    multialignment="center",
                                    fontsize=text_size("text"),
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
                            _add_notes(figure, surface_notes)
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
                use_exact_decimal_ticks(figure)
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
                    # Every panel spans the design space, so a region that reaches the frame is
                    # cut at a design-space bound.
                    title_lines = (
                        [
                            f"component {component + 1}"
                            + (" (panels span the design space)" if count == 2 else "")
                        ]
                        if plot_title
                        else []
                    )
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
                        # Two legend rows, the region states above the sample classes, save
                        # height for the panels. Matplotlib fills a legend column by column, so
                        # the keys alternate between the two rows; blank keys pad the shorter
                        # row. A legend wider than the figure keeps two columns instead: the
                        # region states left, the sample classes right.
                        region_count = len(region_texts)
                        point_count = len(series_point_keys)
                        row_width = max(region_count, point_count)
                        row_legend: Legend | None = None
                        if region_count and point_count and row_width <= 3:
                            blank = Line2D([], [], linestyle="none")
                            keyed: list[tuple[Artist, str]] = list(zip(handles, texts, strict=True))
                            legend_rows = [keyed[:region_count], keyed[region_count:]]
                            for legend_row in legend_rows:
                                legend_row.extend([(blank, "")] * (row_width - len(legend_row)))
                            alternating = [
                                entry for pair in zip(*legend_rows, strict=True) for entry in pair
                            ]
                            row_legend, row_columns = _fitted_figure_legend(
                                figure,
                                [entry[0] for entry in alternating],
                                [entry[1] for entry in alternating],
                                maximum_columns=row_width,
                                title="\n".join(title_lines) or None,
                            )
                            if row_columns != row_width:
                                row_legend.remove()
                                row_legend = None
                        if row_legend is None:
                            _fitted_figure_legend(
                                figure,
                                handles,
                                texts,
                                maximum_columns=2,
                                title="\n".join(title_lines) or None,
                            )
                    elif title_lines:
                        # Without a legend, the same lines are the figure title.
                        figure.suptitle("\n".join(title_lines), fontsize=text_size("figure_title"))
                    if count == 3:
                        # The drawing notes of surfaces: a caption below, as in a separate
                        # three-coordinate figure.
                        with plt.rc_context(figure_style()):
                            _add_notes(figure, _SURFACE_NOTES)
                use_exact_decimal_ticks(figure)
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
