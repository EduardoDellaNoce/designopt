# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the trimming-proposal lessons: their fixture, their anchors, and their figures.

A trimming proposal is a candidate cut that removes one rejected sample, the target, from a
region. The lessons build planar and corner proposals for one fixed target and draw one panel
for each proposal. No test writes a file or opens a window.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from designoptpy.sso import CornerCut, PlanarCut
from examples.simple_examples.trimming_proposals import (
    FIXED_ROWS_2D,
    FIXED_ROWS_3D,
    PROPOSAL_KINDS,
    draw_proposals,
    proposal_lesson,
    run,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_GEOMETRY_IDS = ("trimming-boundary", "trimming-inside-direction", "trimming-removed-region")


def _gid_counts(figure: Figure) -> dict[str, int]:
    """Return how many artists of the panels of a figure carry each cut-geometry identifier.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure of ``draw_proposals``.

    Returns
    -------
    dict of str to int
        Count for each identifier of ``_GEOMETRY_IDS``. The figure legend is not counted.
    """
    counts = dict.fromkeys(_GEOMETRY_IDS, 0)
    for axes in figure.axes:
        for artist in axes.findobj():
            gid = artist.get_gid()
            if gid in counts:
                counts[gid] += 1
    return counts


def test_lessons_return_every_proposal_of_the_fixed_target() -> None:
    """The run returns the three lessons with every proposal of the fixed fixture.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Planar trimming proposes one cut for each of the four preferred keep rows and one for
    their centroid. Corner removal proposes one cut for each corner orientation: ``2**2`` in
    two coordinates and ``2**3`` in three. The fixture holds the five fixed rows and 100
    padding rows. Without saving, showing, or keeping, the run draws no figure.

    Regression: a missing proposal, a wrong padding count, or a wrong fixed row.
    """
    lessons = run(results_folder=None, show_figures=False)
    assert tuple(lesson.kind for lesson in lessons) == PROPOSAL_KINDS
    for lesson, count, fixed in zip(
        lessons, (5, 4, 8), (FIXED_ROWS_2D, FIXED_ROWS_2D, FIXED_ROWS_3D), strict=True
    ):
        dimension = fixed.shape[1]
        assert len(lesson.cuts) == count
        assert lesson.samples.shape == (105, dimension)
        np.testing.assert_array_equal(lesson.samples[:5], fixed)
        np.testing.assert_array_equal(np.flatnonzero(lesson.is_keep), [1, 2, 3, 4])
        assert lesson.target == 0
        assert lesson.removal.shape == (105, count)


def test_slack_one_corner_anchors_stay_on_the_retained_target() -> None:
    """With slack 1, every two-coordinate corner anchor equals the target, which stays inside.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The anchor moves by ``1 - trimming_slack`` times the allowed gap, so slack 1 moves it by
    zero. A corner removes a point only when every coordinate lies strictly beyond the
    anchor, so a point on the anchor stays retained.

    Regression: an anchor that moves at slack one, or a target removed by a non-strict
    comparison.
    """
    lesson = proposal_lesson("corner-2d")
    assert lesson.trimming_slack == 1.0
    for cut in lesson.cuts:
        assert isinstance(cut, CornerCut)
        np.testing.assert_array_equal(cut.anchor, lesson.samples[0])
    assert not np.any(lesson.removal[0, :])


def test_planar_anchor_moves_halfway_to_the_nearest_keep_row() -> None:
    """With slack 0.5, each planar anchor halves the projected gap to the nearest keep row.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Let ``t`` be the target and ``d = inward_normal / normalization`` the physical cut
    direction. The eligible keep rows are those with ``(x_k - t) @ d >= 0``. The anchor moves
    from ``t`` by ``0.5 * gap * normalization * n`` with the unit normal ``n`` and the
    normalized gap ``gap``. This move lowers every projection ``(x_k - .) @ d`` by
    ``0.5 * gap * |n|**2 = 0.5 * gap``. The smallest projection of an eligible keep row is the
    gap, so the anchor halves it.

    Regression: a slack that is applied to the wrong side or in physical instead of
    normalized units.
    """
    lesson = proposal_lesson("planar")
    target = lesson.samples[lesson.target]
    keep_rows = lesson.samples[lesson.is_keep]
    for cut in lesson.cuts:
        assert isinstance(cut, PlanarCut)
        direction = cut.direction
        eligible = keep_rows[(keep_rows - target) @ direction >= 0.0]
        assert eligible.shape[0] > 0
        from_anchor = float(np.min((eligible - cut.anchor) @ direction))
        from_target = float(np.min((eligible - target) @ direction))
        assert from_anchor == pytest.approx(0.5 * from_target, abs=1e-12)


def test_cut_geometry_is_drawn_only_on_request() -> None:
    """The figures draw the cut line, the arrow, and the removed corner only when asked.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every planar boundary line of the fixture passes through the unit domain, so each of the
    five planar panels has one boundary line and one arrow. Each of the four two-coordinate
    corner panels has one removed corner. The planar grid has six panels, and the unused
    sixth panel is hidden.

    Regression: missing or unrequested cut geometry, or a panel count that differs from the
    proposal count.
    """
    import matplotlib.pyplot as plt

    planar = proposal_lesson("planar")
    corner = proposal_lesson("corner-2d")
    figures = [
        draw_proposals(planar),
        draw_proposals(corner),
        draw_proposals(planar, show_cut_geometry=False),
        draw_proposals(corner, show_cut_geometry=False),
    ]
    try:
        assert _gid_counts(figures[0]) == {
            "trimming-boundary": 5,
            "trimming-inside-direction": 5,
            "trimming-removed-region": 0,
        }
        assert _gid_counts(figures[1]) == {
            "trimming-boundary": 0,
            "trimming-inside-direction": 0,
            "trimming-removed-region": 4,
        }
        for figure in figures[2:]:
            assert sum(_gid_counts(figure).values()) == 0
        for figure, count in zip(figures, (5, 4, 5, 4), strict=True):
            assert sum(axes.get_visible() for axes in figure.axes) == count
    finally:
        for figure in figures:
            plt.close(figure)
