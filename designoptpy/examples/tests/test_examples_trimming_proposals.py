# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the trimming-proposal lessons: their fixture, their anchors, and their figures."""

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
    """Return how many panel artists of a figure carry each cut-geometry identifier."""
    counts = dict.fromkeys(_GEOMETRY_IDS, 0)
    for axes in figure.axes:
        for artist in axes.findobj():
            gid = artist.get_gid()
            if gid in counts:
                counts[gid] += 1
    return counts


def test_lessons_return_every_proposal_of_the_fixed_target() -> None:
    """The run returns the three lessons with every proposal of the fixed fixture."""
    lessons = run(results_folder=None, show_figures=False)
    assert tuple(lesson.kind for lesson in lessons) == PROPOSAL_KINDS
    # Planar: four keep rows plus their centroid. Corner: one cut per orientation, 2**2 and 2**3.
    for lesson, count, fixed in zip(
        lessons, (5, 4, 8), (FIXED_ROWS_2D, FIXED_ROWS_2D, FIXED_ROWS_3D), strict=True
    ):
        dimension = fixed.shape[1]
        assert len(lesson.cuts) == count
        # Five fixed rows and 100 padding rows.
        assert lesson.samples.shape == (105, dimension)
        np.testing.assert_array_equal(lesson.samples[:5], fixed)
        np.testing.assert_array_equal(np.flatnonzero(lesson.is_keep), [1, 2, 3, 4])
        assert lesson.target == 0
        assert lesson.removal.shape == (105, count)


def test_slack_one_corner_anchors_stay_on_the_retained_target() -> None:
    """With slack 1, every two-coordinate corner anchor equals the target, which stays inside."""
    lesson = proposal_lesson("corner-2d")
    assert lesson.trimming_slack == 1.0
    for cut in lesson.cuts:
        assert isinstance(cut, CornerCut)
        # The anchor moves by 1 - trimming_slack times the allowed gap, so slack 1 moves it by zero.
        np.testing.assert_array_equal(cut.anchor, lesson.samples[0])
    # A corner removes a point only when every coordinate lies strictly beyond the anchor.
    assert not np.any(lesson.removal[0, :])


def test_planar_anchor_moves_halfway_to_the_nearest_keep_row() -> None:
    """With slack 0.5, each planar anchor halves the projected gap to the nearest keep row."""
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
        # The anchor moves by 0.5 * gap * normalization * n, which lowers every projection onto d =
        # inward_normal / normalization by 0.5 * gap * |n|**2 = 0.5 * gap.
        assert from_anchor == pytest.approx(0.5 * from_target, abs=1e-12)


def test_cut_geometry_is_drawn_only_on_request() -> None:
    """The figures draw the cut line, the arrow, and the removed corner only when asked."""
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
            # Every planar boundary line of the fixture passes through the unit domain.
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
        # The planar grid has six panels; the unused sixth panel is hidden.
        for figure, count in zip(figures, (5, 4, 5, 4), strict=True):
            assert sum(axes.get_visible() for axes in figure.axes) == count
    finally:
        for figure in figures:
            plt.close(figure)
