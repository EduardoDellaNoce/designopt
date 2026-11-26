# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the geometry that the SSO illustration studies of ``research_studies`` compute.

The studies draw figures of library mechanics: the visit order of a solution-compensation
evaluator, convex-hull growth and trimming order, the split of a box by a plane, and the
trimming slack. The tests check the numbers behind the figures against hand calculations and
the library rules. Each call passes ``results_folder=None`` and ``show_figures=False``, or
draws on its own figure, so no test writes a file or shows a window.

pytest.mark.parametrize runs a test once for each specified input case.
"""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.core.geometry import Box
from designoptpy.sso import ConvexHullRegion
from examples.research_studies.candidate_space_geometry import (
    ORDER_LISTED,
    ORDER_SHUFFLED,
    hull_expansion_vectors,
    load_candidate_space_designs,
    trim_hull_in_order,
)
from examples.research_studies.compensation_evaluation_order import run as run_evaluation_order
from examples.research_studies.trimming_method_schematics import (
    draw_planar_cut_diagram,
    split_box_by_plane,
)
from examples.research_studies.trimming_slack import (
    ACCEPTED_DESIGNS,
    REJECTED_DESIGN,
    plane_segment_in_box,
)
from examples.research_studies.trimming_slack import run as run_trimming_slack


def test_next_design_links_to_the_nearest_eligible_evaluated_design() -> None:
    """The warm-start link joins the next design to the nearest design that the store admits.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The study evaluates the first 11 visited designs. By default, only valid evaluated designs
    are eligible warm starts; with ``include_invalid_in_closest=True`` every evaluated design is
    eligible. The link must end at the eligible design with the smallest Euclidean distance to
    the next design, which is the design at visit position 11 (zero-based).

    Regression: the figure links to a design that the warm-start rule cannot use, or to a
    design that is not the nearest one.
    """
    for include_invalid in (False, True):
        result = run_evaluation_order(
            include_invalid_in_closest=include_invalid, results_folder=None, show_figures=False
        )
        assert sorted(result.order.tolist()) == list(range(20))
        expected_evaluated = np.zeros(20, dtype=bool)
        expected_evaluated[result.order[:11]] = True
        np.testing.assert_array_equal(result.is_evaluated, expected_evaluated)
        assert result.next_index == result.order[11]
        eligible = result.is_evaluated if include_invalid else result.is_valid
        assert result.nearest_index is not None
        assert eligible[result.nearest_index]
        distances = np.linalg.norm(result.samples - result.samples[result.next_index], axis=1)
        assert result.nearest_distance is not None
        np.testing.assert_allclose(result.nearest_distance, distances[eligible].min(), rtol=1e-15)
        np.testing.assert_allclose(
            result.nearest_distance, distances[result.nearest_index], rtol=1e-15
        )


def test_no_warm_start_when_no_evaluated_design_is_valid() -> None:
    """Without a valid evaluated design, the next design has no warm start.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Three evaluated designs, all bad or physically infeasible, leave the default store empty.
    The study then reports no warm start instead of an invalid one.

    Regression: an invalid design is reported as a warm start, or the run fails when no start
    exists.
    """
    result = run_evaluation_order(
        evaluated_validity=(False, False, False), results_folder=None, show_figures=False
    )
    assert result.nearest_index is None
    assert result.nearest_distance is None


def test_hull_expansion_vectors_end_at_the_expanded_hull_vertices() -> None:
    """The drawn expansion vectors move each vertex to a vertex of the expanded hull.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The unit square in the domain ``[-1, 2]^2`` has the unit-domain vertices ``1/3`` and
    ``2/3`` and the vertex centroid ``(0.5, 0.5)``. Each vertex moves along the diagonal away
    from the centroid by 0.1 unit-domain widths, 0.3 design units, so each displacement is
    ``0.3 / sqrt(2) * (+-1, +-1)``. No domain face limits the step.

    Regression: the drawn vectors disagree with the expansion that the library applies.
    """
    region = ConvexHullRegion.fit(
        Box(np.full(2, -1.0), np.full(2, 2.0)),
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        np.ones(4, dtype=bool),
    )
    centroid, displacement = hull_expansion_vectors(region, 0.1)
    np.testing.assert_allclose(centroid, [0.5, 0.5], atol=1e-12)
    assert region.vertices is not None
    step = 0.3 / np.sqrt(2.0)
    np.testing.assert_allclose(displacement, step * np.sign(region.vertices - centroid), atol=1e-12)
    expanded = region.expanded(0.1).vertices
    assert expanded is not None
    moved = region.vertices + displacement
    np.testing.assert_allclose(
        moved[np.lexsort(moved.T[::-1])], expanded[np.lexsort(expanded.T[::-1])], atol=1e-12
    )
    np.testing.assert_allclose(np.abs(moved - 0.5), 0.5 + step, atol=1e-12)


def test_both_trimming_orders_exclude_every_rejected_design() -> None:
    """Trimming in the listed and the shuffled order removes all 13 rejected designs.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each order trims a fresh hull of the unit square with the same 13 rejected rows of the
    fixed designs. The orders can keep different good designs, but neither region may keep a
    rejected design.

    Regression: the comparison figure shows a region that does not trim the rejected designs,
    so it compares nothing.
    """
    designs = load_candidate_space_designs()
    is_good = np.ones(designs.shape[0], dtype=bool)
    is_good[list(ORDER_LISTED)] = False
    for order in (ORDER_LISTED, ORDER_SHUFFLED):
        region = trim_hull_in_order(designs, is_good, order, Box(np.zeros(2), np.ones(2)))
        assert not np.any(region.classify(designs[~is_good]).is_inside)


@pytest.mark.parametrize(
    ("dimension", "removed_volume"),
    [(2, 0.6**2 / 2.0), (3, 0.9**3 / 6.0)],
    ids=["square", "cube"],
)
def test_plane_split_partitions_the_box(dimension: int, removed_volume: float) -> None:
    """The plane through ``0.3`` with the normal of ones cuts the exact corner simplex off.

    Parameters
    ----------
    dimension : int
        Dimension of the unit box, 2 or 3.
    removed_volume : float
        Volume of the removed corner simplex.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The plane ``x_1 + ... + x_d = 0.3 d`` meets the axes at ``0.3 d``: at 0.6 in the square,
    which removes the triangle of area ``0.6^2 / 2 = 0.18``, and at 0.9 in the cube, which
    removes the tetrahedron of volume ``0.9^3 / 6 = 0.1215``. The kept part holds the rest of
    the unit volume, and every kept vertex lies on the side the normal points to.

    Regression: the schematic shows the kept side on the wrong side of the normal, or a part
    that is not the exact half-space.
    """
    from scipy.spatial import ConvexHull

    anchor = np.full(dimension, 0.3)
    normal = np.ones(dimension)
    kept, removed = split_box_by_plane(Box(np.zeros(dimension), np.ones(dimension)), anchor, normal)
    np.testing.assert_allclose(ConvexHull(removed).volume, removed_volume, rtol=1e-12)
    np.testing.assert_allclose(ConvexHull(kept).volume, 1.0 - removed_volume, rtol=1e-12)
    assert np.all((kept - anchor) @ normal >= -1e-12)


def test_plane_helpers_ignore_the_normal_length() -> None:
    """A tiny or huge multiple of a normal gives the same box parts and line segment.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The normals ``1e-200 (1, 1)`` and ``1e200 (1, 1)`` describe the plane of ``(1, 1)``
    through ``(0.3, 0.3)``, which cuts the triangle of area 0.18 from the unit square. The
    normal ``(1e-320, 0)``, a subnormal float, describes the vertical line ``x_1 = 0.3``, whose
    segment in the unit square runs from ``(0.3, 0)`` to ``(0.3, 1)``.

    Regression: the product of two tiny signed values underflows to zero, so the split misses
    the edge crossings, or the parameter bounds of a tiny normal overflow, so the segment end
    points become NaN.
    """
    square = Box(np.zeros(2), np.ones(2))
    anchor = np.array([0.3, 0.3])
    reference_kept, reference_removed = split_box_by_plane(square, anchor, [1.0, 1.0])
    for scale in (1e-200, 1e200):
        kept, removed = split_box_by_plane(square, anchor, [scale, scale])
        np.testing.assert_allclose(kept, reference_kept, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(removed, reference_removed, rtol=1e-12, atol=1e-15)
    segment = plane_segment_in_box(square, anchor, [1e-320, 0.0])
    np.testing.assert_array_equal(segment, [[0.3, 0.0], [0.3, 1.0]])


def test_plane_helpers_keep_a_small_normal_entry_in_an_anisotropic_box() -> None:
    """A normal entry that is small next to the other one still sets the parts and the segment.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The box ``[0, 1e-200] x [0, 1e200]`` has sides of very different lengths. The normal
    ``(1e200, -1e-200)`` through the origin gives the plane ``u_1 = u_2`` in the unit-box
    coordinates ``u_j = x_j / upper_j``: the box diagonal. At the box corners, both terms of
    ``normal . x`` have a size near 1, so the small entry matters as much as the large one. The
    plane cuts the box into two triangles that share the diagonal, and the segment of the line
    runs from the corner ``(0, 0)`` to the corner ``(1e-200, 1e200)``.

    Regression: a scaling of the normal by its largest entry rounds the small entry to zero, so
    the split keeps the whole box and the segment becomes the left box edge.
    """
    box = Box(np.zeros(2), np.array([1e-200, 1e200]))
    anchor = np.zeros(2)
    normal = np.array([1e200, -1e-200])
    kept, removed = split_box_by_plane(box, anchor, normal)
    np.testing.assert_array_equal(kept, [[0.0, 0.0], [1e-200, 0.0], [1e-200, 1e200]])
    np.testing.assert_array_equal(removed, [[0.0, 0.0], [0.0, 1e200], [1e-200, 1e200]])
    segment = plane_segment_in_box(box, anchor, normal)
    np.testing.assert_array_equal(segment, [[0.0, 0.0], [1e-200, 1e200]])


@pytest.mark.parametrize("dimension", [2, 3], ids=["2d-axes", "3d-axes"])
def test_planar_cut_diagram_draws_every_layer_on_the_caller_axes(dimension: int) -> None:
    """The cut diagram adds each layer to the caller's axes and keeps their earlier content.

    Parameters
    ----------
    dimension : int
        Number of coordinates, 2 (two-dimensional axes) or 3 (three-dimensional axes).

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The cut at ``0.5`` with the inward normal ``(-1, ...)`` keeps the lower half of the unit
    box, so both parts are full-dimensional. A sentinel line drawn first must survive, every
    returned artist must belong to the caller's axes, and only the three-dimensional diagram
    draws the domain box.

    Regression: later layers replace earlier ones, or the function draws on other axes.
    """
    from matplotlib.figure import Figure

    from designoptpy.sso import PlanarCut

    figure = Figure()
    axes = figure.add_subplot(projection="3d" if dimension == 3 else None)
    (sentinel,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    cut = PlanarCut(
        anchor=np.full(dimension, 0.5),
        inward_normal=np.full(dimension, -1.0),
        normalization=np.ones(dimension),
    )
    designs = np.array([np.full(dimension, 0.2), np.full(dimension, 0.8)])
    artists = draw_planar_cut_diagram(
        axes,
        Box(np.zeros(dimension), np.ones(dimension)),
        cut,
        designs,
        np.array([True, False]),
        1,
        normal_scale=0.2,
    )
    assert sentinel in axes.get_lines()
    assert artists.removed_region is not None
    for name in ("kept_region", "removed_region", "accepted", "rejected", "target", "cut_anchor"):
        assert getattr(artists, name).axes is axes
    assert artists.normal.axes is axes
    if dimension == 2:
        assert artists.domain_box is None
    else:
        assert artists.domain_box
        assert all(artist.axes is axes for artist in artists.domain_box)


def test_slack_moves_each_boundary_from_the_rejected_design_to_the_nearest_accepted_design() -> (
    None
):
    """Slack 1 keeps each boundary at the rejected design; slack 0 moves it to an accepted one.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The default slacks are 1, 0.5, and 0. The anchor moves by ``(1 - s)`` times the gap, so the
    slack-1 anchor is the rejected design, the slack-0 boundary touches the nearest accepted
    design, and the slack-0.5 anchor lies halfway. The plane value ``x . direction - threshold``
    of the touching design is zero up to rounding (``-2.2e-16``), so the test allows ``1e-12``.
    The inclusive plane and the open corner keep a design on the boundary, so only slacks
    below 1 remove the rejected design. Without padding, the run draws no random design.

    Regression: the figure shows boundaries that do not follow the slack rule, or a slack that
    cuts into accepted designs.
    """
    geometry = run_trimming_slack(n_padding=0, results_folder=None, show_figures=False)
    rejected = np.array(REJECTED_DESIGN)
    accepted = np.array(ACCEPTED_DESIGNS)
    planar_one, planar_half, planar_zero = geometry.planar_cuts
    np.testing.assert_allclose(planar_one.anchor, rejected, atol=1e-12)
    margins = accepted @ planar_zero.direction - planar_zero.threshold
    np.testing.assert_allclose(margins.min(), 0.0, atol=1e-12)
    assert np.all(margins >= -1e-12)
    np.testing.assert_allclose(
        planar_half.anchor, (planar_one.anchor + planar_zero.anchor) / 2.0, atol=1e-12
    )
    np.testing.assert_array_equal(geometry.planar_removes_rejected, [False, True, True])
    corner_one, _, corner_zero = geometry.corner_cuts
    np.testing.assert_allclose(corner_one.anchor, rejected, atol=1e-12)
    above = accepted > corner_zero.anchor + 1e-12
    below = accepted < corner_zero.anchor - 1e-12
    strictly_inside = np.all(np.where(corner_zero.corner_direction, above, below), axis=1)
    assert not np.any(strictly_inside)
    closed = np.all(
        np.where(
            corner_zero.corner_direction,
            accepted >= corner_zero.anchor - 1e-12,
            accepted <= corner_zero.anchor + 1e-12,
        ),
        axis=1,
    )
    on_face = np.any(np.abs(accepted - corner_zero.anchor) <= 1e-12, axis=1)
    assert np.any(closed & on_face)
    np.testing.assert_array_equal(geometry.corner_removes_rejected, [False, True, True])
