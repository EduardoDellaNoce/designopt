# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test per-component box and region plots on one axes per component or on one shared axes.

A component layout splits a design box into the boxes of its components. Each component box or
region is drawn in its own coordinates. Invalid axes or layouts must raise before drawing.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.testing import assert_allclose

from designoptpy.core.geometry import Box
from designoptpy.sso.plotting import plot_component_boxes, plot_component_regions
from designoptpy.sso.regions import CandidateRegion, ComponentLayout, PlanarRegion

_BOX = np.array([[0.0, 1.0, 10.0, 20.0], [1.0, 3.0, 12.0, 25.0]])
_LAYOUT = ComponentLayout(((0, 1), (2, 3)), dimension=4)


def _rectangle_bounds(axes: Axes) -> list[tuple[float, float, float, float]]:
    """Return the corner, width, and height of each rectangle patch on ``axes``.

    Parameters
    ----------
    axes : Axes
        Two-dimensional axes with box rectangles.

    Returns
    -------
    list of tuple of float
        ``(x, y, width, height)`` of each rectangle, in drawing order.
    """
    return [
        (*patch.get_xy(), patch.get_width(), patch.get_height())
        for patch in axes.patches
        if isinstance(patch, Rectangle)
    ]


def _whole_box_region() -> CandidateRegion:
    """Return a planar region that holds its whole bounding box ``[0, 1] x [0, 10]``.

    No inputs.

    Returns
    -------
    CandidateRegion
        Region without cuts, generated from the two corner points.
    """
    return PlanarRegion(Box([0.0, 0.0], [1.0, 10.0])).generated([[0.0, 0.0], [1.0, 10.0]])


def test_component_boxes_draw_one_box_per_component_on_tiles_or_one_axes() -> None:
    """Verify that each component box uses its own two design variables.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Component 0 holds variables 0 and 1 with bounds [0, 1] and [1, 3], so its rectangle starts
    at (0, 1) with width 1 and height 2. Component 1 holds variables 2 and 3 with bounds
    [10, 12] and [20, 25], so its rectangle starts at (10, 20) with width 2 and height 5.

    Regression: Prevent a wrong split of the design box into component blocks.
    """
    _, tiles = plt.subplots(1, 2)
    artists = plot_component_boxes(tiles, _BOX, _LAYOUT)
    assert len(artists) == 2
    assert_allclose(_rectangle_bounds(tiles[0]), [(0.0, 1.0, 1.0, 2.0)])
    assert_allclose(_rectangle_bounds(tiles[1]), [(10.0, 20.0, 2.0, 5.0)])

    _, overlay = plt.subplots()
    plot_component_boxes(overlay, Box(_BOX[0], _BOX[1]), _LAYOUT)
    assert_allclose(_rectangle_bounds(overlay), [(0.0, 1.0, 1.0, 2.0), (10.0, 20.0, 2.0, 5.0)])


def test_component_boxes_use_three_dimensional_axes_for_three_coordinates() -> None:
    """Verify that a three-coordinate component needs and gets three-dimensional axes.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A component of three variables is a cuboid. ``plot_box`` draws it as one collection of
    six faces on ``Axes3D``. Two-dimensional axes cannot hold it, so the call raises before it
    draws.

    Regression: Prevent the wrong routing of component dimensions to axes kinds.
    """
    layout = ComponentLayout(((0, 2, 3),), dimension=4, require_complete=False)
    figure = plt.figure()
    spatial = figure.add_subplot(1, 2, 1, projection="3d")
    ((collection,),) = plot_component_boxes(spatial, _BOX, layout)
    assert isinstance(collection, Poly3DCollection)

    planar = figure.add_subplot(1, 2, 2)
    with pytest.raises(TypeError, match="three-coordinate components need 3-D axes"):
        plot_component_boxes(planar, _BOX, layout)
    assert not planar.patches and not planar.collections


def test_component_regions_draw_each_region_on_its_axes() -> None:
    """Verify that each region is drawn on its own axes, or all on one shared axes.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The region holds its whole bounding box, so ``plot_region`` fills one contour set per
    region. Tiles put one set on each axes; an overlay puts both on the one axes. No regions
    draw nothing.

    Regression: Prevent regions drawn on the wrong axes.
    """
    regions = [_whole_box_region(), _whole_box_region()]
    _, tiles = plt.subplots(1, 2)
    artists = plot_component_regions(tiles, regions, step_size=0.25)
    assert len(artists) == 2
    for axes, artist in zip(tiles, artists, strict=True):
        assert artist in axes.get_children()

    _, overlay = plt.subplots()
    shared = plot_component_regions(overlay, regions, step_size=0.25)
    assert all(artist in overlay.get_children() for artist in shared)
    assert plot_component_regions(overlay, []) == ()


@pytest.mark.parametrize(
    ("case", "error", "message"),
    [
        ("axes count", ValueError, "one Axes per component"),
        ("mixed overlay", ValueError, "overlay needs components"),
        ("box dimension", ValueError, "same dimension"),
        ("box dimensions keyword", TypeError, "do not pass dimensions"),
        ("region dimensions keyword", TypeError, "do not pass dimensions or fixed_variables"),
    ],
)
def test_component_plots_reject_mismatched_axes_and_layouts(
    case: str, error: type[Exception], message: str
) -> None:
    """Verify that mismatched axes, layouts, and keywords raise before anything is drawn.

    Parameters
    ----------
    case : str
        Name of the invalid input.
    error : type of Exception
        Expected exception type.
    message : str
        Expected part of the exception message.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Three axes do not match two components. An overlay of a one-coordinate and a
    two-coordinate component has no shared view. A layout of five variables does not split a
    box of four. The layout and the regions select the coordinates, so a ``dimensions``
    keyword is an error.

    Regression: Prevent silent partial figures.
    """
    figure, axes = plt.subplots(1, 3)
    with pytest.raises(error, match=message):
        if case == "axes count":
            plot_component_boxes(axes, _BOX, _LAYOUT)
        elif case == "mixed overlay":
            mixed = ComponentLayout(((0,), (1, 2)), dimension=4, require_complete=False)
            plot_component_boxes(axes[0], _BOX, mixed)
        elif case == "box dimension":
            wider = ComponentLayout(((0, 1), (2, 3)), dimension=5, require_complete=False)
            plot_component_boxes(axes[:2], _BOX, wider)
        elif case == "box dimensions keyword":
            plot_component_boxes(axes[:2], _BOX, _LAYOUT, dimensions=(0, 1))
        else:
            plot_component_regions(axes[:2], [_whole_box_region()] * 2, dimensions=(0, 1))
    assert not any(target.patches or target.collections for target in figure.axes)
