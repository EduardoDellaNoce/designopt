# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the view angles and the region layers of the movable-node truss figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Rectangle

from designoptpy.core.geometry import Box
from designoptpy.sso import PlanarRegion
from designoptpy.truss import MovableNodeTrussStudyName, movable_node_truss_study
from examples.application_examples._truss_movable_node_figures import (
    movable_node_view_angles,
    plot_movable_node_truss,
)


@pytest.mark.parametrize(
    "name,expected",
    [
        # The azimuth is atan2(v_y, v_x) and the elevation atan2(v_z, hypot(v_x, v_y)) of the
        # direction v from the center of the initial bounding box to the camera.
        ("9-coordinate-spatial", (-72.48343925108915, 29.99749123969202)),
        ("36-coordinate-spatial", (-65.44068360954145, 30.517464839904147)),
        # This entry and the planar entries have no camera position.
        ("18-coordinate-spatial", None),
        ("4-coordinate-planar", None),
    ],
)
def test_spatial_view_angles_follow_the_catalogue_camera_position(
    name: MovableNodeTrussStudyName, expected: tuple[float, float] | None
) -> None:
    """The view points from the center of the initial truss to the catalogue camera."""
    angles = movable_node_view_angles(movable_node_truss_study(name))
    if expected is None:
        assert angles is None
    else:
        assert angles == pytest.approx(expected, rel=1e-12)


def test_movable_node_truss_draws_regions_at_their_nodes() -> None:
    """The box and the planar regions of each movable node appear in that node's coordinates."""
    study = movable_node_truss_study("4-coordinate-planar")
    # The design columns are [x1, y1, x3, y3], so node 1 has the box [0.8, 1.2] x [-0.2, 0.2].
    box = Box([0.8, -0.2, 0.9, 0.8], [1.2, 0.2, 1.1, 1.2])
    regions = []
    for node in range(2):
        lower, upper = box.lower[2 * node : 2 * node + 2], box.upper[2 * node : 2 * node + 2]
        corners = np.array([[x, y] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])])
        regions.append(PlanarRegion(Box(lower - 0.1, upper + 0.1)).generated(corners))
    _, axes = plt.subplots()

    artists = plot_movable_node_truss(
        axes, study, initial_design=study.initial_design, box=box, planar_regions=regions
    )

    assert len(artists.boxes) == 2
    assert len(artists.planar) == 2
    assert artists.legend is not None
    texts = [text.get_text() for text in artists.legend.get_texts()]
    # The legend fills its rows in reading order, so only the presence of the entries is fixed.
    assert {"box solution space", "planar-trimming component solution spaces"} <= set(texts)
    first = artists.boxes[0][0]
    assert isinstance(first, Rectangle)
    assert first.get_xy() == pytest.approx((0.8, -0.2), rel=1e-12)
    assert artists.structure.legend is None


def test_movable_node_truss_rejects_mismatched_layers_before_drawing() -> None:
    """One planar region for two movable nodes raises ``ValueError`` and draws nothing."""
    study = movable_node_truss_study("4-coordinate-planar")
    region = PlanarRegion(Box([0.0, -0.5], [2.0, 1.5])).generated([[1.0, 0.0], [1.1, 0.1]])
    _, axes = plt.subplots()

    with pytest.raises(ValueError, match="planar_regions"):
        plot_movable_node_truss(
            axes, study, initial_design=study.initial_design, planar_regions=[region]
        )

    assert not axes.lines and not axes.collections and not axes.patches
