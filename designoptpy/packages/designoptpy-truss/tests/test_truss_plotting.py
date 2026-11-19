# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test two- and three-dimensional truss deformation and element-response plots.

Inspect public coordinates, colors, line widths, markers, and labels for controlled geometry.
Invalid inputs must leave the caller's axes unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Text3D
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.testing import assert_allclose

from designoptpy.truss.plotting import (
    COLORBAR_MINIMUM_LENGTH,
    plot_truss_deformation,
    plot_truss_element_response,
    plot_truss_response_ranking,
    plot_truss_supports_and_loads,
)


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Return a figure with an Agg canvas and clear it after the test.

    No inputs.

    Yields
    ------
    Figure
        Figure with a noninteractive Agg canvas; the fixture clears it after the test.
    """
    figure = Figure()
    FigureCanvasAgg(figure)
    yield figure
    figure.clear()


def _assert_projected_geometry(
    figure: Figure,
    axes: Axes3D,
    collection: Line3DCollection,
    expected_segments: np.ndarray,
) -> None:
    """Check known three-dimensional endpoints through two independent public projections.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.
    axes : Axes3D
        Three-dimensional axes containing the collection under inspection.
    collection : Line3DCollection
        Three-dimensional element-line collection whose projected endpoints are checked.
    expected_segments : np.ndarray
        Finite endpoint coordinates with shape (n_elements, 2, 3).

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A camera maps three-dimensional endpoints to the two-dimensional rendered view. This mapping is
    projection. Two views expose incorrect coordinates that one view could hide through overlapping
    endpoints.
    """
    endpoints = expected_segments.reshape(-1, 3)
    for elevation, azimuth in ((21.0, -37.0), (53.0, 47.0)):
        axes.view_init(elev=elevation, azim=azimuth)
        figure.canvas.draw()
        x, y, _ = proj3d.proj_transform(
            endpoints[:, 0], endpoints[:, 1], endpoints[:, 2], axes.get_proj()
        )
        projected = np.column_stack((x, y)).reshape(-1, 2, 2)
        # Drawn segments are 2-D projections; undirected endpoints may come in either order.
        observed = [sorted(map(tuple, segment)) for segment in collection.get_segments()]
        expected = [sorted(map(tuple, segment)) for segment in projected]
        assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def test_deformation_scales_width_geometry_options_and_bar_numbers(figure: Figure) -> None:
    """Verify undeformed and deformed style options override shared styles for each element.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent shared styles from overriding layer styles or moving scaled nodes and bar
    labels incorrectly.
    """
    axes = figure.subplots()
    positions = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    connectivity = np.array([[0, 1], [1, 2]])
    displacements = np.array([[0.0, 0.0], [0.1, 0.2], [0.2, 0.3]])

    undeformed, deformed = plot_truss_deformation(
        axes,
        positions,
        connectivity,
        node_displacements=displacements,
        cross_section_areas=[1.0, 3.0],
        deformation_scale=2.0,
        minimum_linewidth=1.0,
        maximum_linewidth=3.0,
        truss_options={"marker": "s", "markersize": 4.0},
        undeformed_options={"color": "red"},
        deformed_options={"color": "green"},
        show_bar_numbers=True,
        bar_number_options={"color": "magenta"},
    )

    assert deformed is not None
    assert deformed is not None
    # The undeformed reference keeps the area scaling at REFERENCE_WIDTH_FACTOR (0.5).
    assert_allclose(undeformed.get_linewidths(), [0.5, 1.5])
    assert_allclose(deformed.get_linewidths(), [1.0, 3.0])
    assert_allclose(undeformed.get_segments()[1], [[1.0, 0.0], [1.0, 1.0]])
    assert_allclose(deformed.get_segments()[1], [[1.2, 0.4], [1.4, 1.6]])
    assert_allclose(undeformed.get_colors()[0], [1.0, 0.0, 0.0, 1.0])
    assert_allclose(deformed.get_colors()[0], [0.0, 128.0 / 255.0, 0.0, 1.0])
    # Over a deformed truss, the bar numbers sit at the deformed midpoints.
    for midpoint in ([0.6, 0.2], [1.3, 1.0]):
        annotations = [
            text
            for text in axes.texts
            if np.allclose(text.get_position(), midpoint, rtol=1e-12, atol=1e-12)
        ]
        assert annotations
        for text in annotations:
            assert text.get_text().strip()
            assert text.get_color() == "magenta"


def test_deformation_supports_three_dimensional_segments_and_labels(figure: Figure) -> None:
    """Verify three-dimensional axes receive matching element lines and midpoint labels.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent three-dimensional bars or midpoint labels from losing their spatial
    coordinates.
    """
    axes = figure.add_subplot(projection="3d")
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0]])
    connectivity = np.array([[0, 1], [1, 2]])

    undeformed, deformed = plot_truss_deformation(
        axes,
        positions,
        connectivity,
        truss_options={"marker": "none"},
        show_bar_numbers=True,
    )

    assert isinstance(undeformed, Line3DCollection)
    assert deformed is None
    _assert_projected_geometry(
        figure,
        cast(Axes3D, axes),
        cast(Line3DCollection, undeformed),
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], [[1.0, 0.0, 1.0], [1.0, 1.0, 2.0]]]),
    )
    for midpoint in ([0.5, 0.0, 0.5], [1.0, 0.5, 1.5]):
        annotations = [
            text
            for text in axes.texts
            if np.allclose(cast(Text3D, text).get_position_3d(), midpoint, rtol=1e-12, atol=1e-12)
        ]
        assert annotations
        assert all(text.get_text().strip() for text in annotations)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("selection", [None, [2, 3]])
def test_endpoint_markers_follow_element_colors(
    figure: Figure, dimension: int, selection: list[int] | None
) -> None:
    """Verify both selected endpoints inherit their element color.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.
    dimension : int
        Case value: ``2``, ``3``.
    selection : list[int] | None
        Case value: ``None``, ``[2, 3]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent selected endpoint markers from losing their parent element colors.
    """
    axes = figure.add_subplot(projection="3d" if dimension == 3 else None)
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0]])[:, :dimension]
    plot_truss_deformation(
        axes,
        nodes,
        [[0, 1], [1, 2]],
        truss_options={"colors": ["red", "blue"], "markevery": selection},
    )
    markers = [artist for artist in axes.collections if isinstance(artist, PathCollection)]
    assert markers
    expected = [[1.0, 0.0, 0.0, 1.0]] * 2 + [[0.0, 0.0, 1.0, 1.0]] * 2
    if selection is not None:
        expected = [[0.0, 0.0, 1.0, 1.0]] * 2
    figure.canvas.draw()
    actual_rgb = sorted(tuple(color[:3]) for artist in markers for color in artist.get_facecolors())
    expected_rgb = sorted(tuple(color[:3]) for color in expected)
    assert_allclose(actual_rgb, expected_rgb, atol=1e-12)


def test_truss_plotters_return_owned_artists(figure: Figure) -> None:
    """Verify deformation and response collections remain on the caller's axes.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent returned truss collections from detaching from the caller's axes or
    geometry.
    """
    axes = figure.subplots()
    positions = np.array([[0.0, 0.0], [1.0, 0.0]])
    connectivity = np.array([[0, 1]])
    undeformed, deformed = plot_truss_deformation(
        axes,
        positions,
        connectivity,
        node_displacements=np.array([[0.0, 0.0], [0.1, 0.0]]),
    )
    assert undeformed.axes is axes
    assert deformed is not None
    assert deformed.axes is axes
    assert_allclose(undeformed.get_segments(), [[[0, 0], [1, 0]]], atol=1e-12)
    assert_allclose(deformed.get_segments(), [[[0, 0], [1.1, 0]]], atol=1e-12)
    response = plot_truss_element_response(axes, positions, connectivity, np.array([3.0]))
    assert response.axes is axes
    assert_allclose(response.get_segments(), [[[0, 0], [1, 0]]], atol=1e-12)
    assert_allclose(response.get_array(), [3], atol=1e-12)


def test_element_response_maps_three_dimensional_colors_and_widths(figure: Figure) -> None:
    """Verify response extrema map to color-scale extrema and the plot includes a colorbar.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent three-dimensional response plots from losing geometry, area widths, color
    limits, or their colorbar.
    """
    axes = figure.add_subplot(projection="3d")
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0]])
    connectivity = np.array([[0, 1], [1, 2]])
    response = np.array([-1.0, 1.0])
    colors = ListedColormap([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

    collection = plot_truss_element_response(
        axes,
        positions,
        connectivity,
        response,
        cross_section_areas=[1.0, 3.0],
        minimum_linewidth=1.0,
        maximum_linewidth=3.0,
        plot_options={"marker": "x", "cmap": colors},
    )

    assert isinstance(collection, Line3DCollection)
    _assert_projected_geometry(
        figure,
        cast(Axes3D, axes),
        cast(Line3DCollection, collection),
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], [[1.0, 0.0, 1.0], [1.0, 1.0, 2.0]]]),
    )
    assert_allclose(collection.get_linewidths(), [1.0, 3.0])
    assert_allclose(collection.get_array(), [-1.0, 1.0], rtol=1e-12, atol=1e-12)
    assert_allclose(collection.get_colors()[:, :3], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    assert_allclose(collection.get_clim(), [-1.0, 1.0])
    assert collection.colorbar is not None
    assert collection.colorbar.ax in figure.axes


def test_constant_scales_are_finite_and_direct_options_remain_supported(figure: Figure) -> None:
    """Verify constant areas and responses use finite limits and accept direct style options.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent constant responses from producing degenerate color limits or ignoring direct
    linewidth options.
    """
    axes = figure.subplots()
    collection = plot_truss_element_response(
        axes,
        [[0.0, 0.0], [1.0, 0.0]],
        [[0, 1]],
        [7.0],
        cross_section_areas=1.0,
        minimum_linewidth=0.5,
        maximum_linewidth=2.0,
        show_colorbar=False,
        include_zero=False,
        linewidth=4.0,
        marker="none",
    )

    assert_allclose(collection.get_linewidths(), [4.0])
    lower, upper = collection.get_clim()
    assert lower < 7.0
    assert upper > 7.0
    assert np.isfinite([lower, upper]).all()
    assert collection.colorbar is None


def test_origin_based_width_scaling_is_proportional_to_cross_section_area(figure: Figure) -> None:
    """Verify omitted minimum width maps area from a zero-area, zero-width origin.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent default area scaling from assigning nonproportional widths.
    """
    axes = figure.subplots()
    collection = plot_truss_element_response(
        axes,
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        [[0, 1], [1, 2]],
        [0.0, 1.0],
        cross_section_areas=[1.0, 3.0],
        maximum_linewidth=3.0,
        show_colorbar=False,
        marker="none",
    )

    assert_allclose(collection.get_linewidths(), [1.0, 3.0])


def test_response_color_scales_include_zero_and_mark_the_sign(figure: Figure) -> None:
    """Verify color limits include zero and the sign has cues besides color.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent zero from moving off the neutral center of the diverging color scale,
    which would give equal tension and compression magnitudes unequal colors. Prevent a
    one-sign scale from starting at its smallest value, which makes a loaded element look
    unloaded, and prevent all-negative responses from giving the pale color to the largest
    magnitude. Prevent the sign from depending on color alone: grayscale printing loses it, so
    negative elements are dashed, also when every response is negative, and value labels carry
    the sign; small compression keeps the cue, and rounding noise of a zero-force member
    gets none.
    """
    axes = figure.subplots()
    nodes = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    signed = plot_truss_element_response(
        axes, nodes, [[0, 1], [1, 2]], [-1.0, 3.0], show_colorbar=False, show_values=True
    )
    one_sign = plot_truss_element_response(
        axes, nodes, [[0, 1], [1, 2]], [1.0, 3.0], show_colorbar=False
    )
    compression = plot_truss_element_response(
        axes, nodes, [[0, 1], [1, 2]], [-1.0, -3.0], show_colorbar=False
    )

    assert_allclose(signed.get_clim(), [-3.0, 3.0])
    assert_allclose(one_sign.get_clim(), [0.0, 3.0])
    assert_allclose(compression.get_clim(), [-3.0, 0.0])
    # In both one-sign plots the larger magnitude gets the darker color.
    for collection, small_then_large in ((one_sign, [1.0, 3.0]), (compression, [-1.0, -3.0])):
        small, large = collection.to_rgba(np.array(small_then_large))
        assert np.sum(large[:3]) < np.sum(small[:3])
    negative_dashes, positive_dashes = (dashes for _, dashes in signed.get_linestyles())
    assert negative_dashes is not None
    assert positive_dashes is None
    assert [text.get_text() for text in axes.texts] == ["$-1.00$", "$+3.00$"]
    assert all(text.get_rotation() == 0.0 for text in axes.texts)
    # Compression is dashed also without tension, and a signed quantity of one sign can keep
    # the diverging scale, whose zero is the neutral center.
    assert all(dashes is not None for _, dashes in compression.get_linestyles())
    signed_compression = plot_truss_element_response(
        axes, nodes, [[0, 1], [1, 2]], [-1.0, -3.0], show_colorbar=False, signed_scale=True
    )
    assert_allclose(signed_compression.get_clim(), [-3.0, 3.0])
    # Small compression keeps its cue; rounding noise of a zero-force member gets none.
    threshold = plot_truss_element_response(
        axes,
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        [[0, 1], [1, 2], [2, 3]],
        [10.0, -0.2, -1e-12],
        show_colorbar=False,
    )
    assert [dashes is None for _, dashes in threshold.get_linestyles()] == [True, False, True]


def test_invalid_plot_inputs_raise_clear_errors(figure: Figure) -> None:
    """Verify plot inputs reject invalid dimensions, axes, connectivity, areas, displacements, and
    responses.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Reject mismatched dimensions and invalid element data before drawing misleading
    trusses.
    """
    axes_2d = figure.add_subplot(121)
    axes_3d = figure.add_subplot(122, projection="3d")
    with pytest.raises(ValueError, match="dimensional"):
        plot_truss_deformation(axes_2d, [[0, 0, 0], [1, 0, 0]], [[0, 1]])
    with pytest.raises(ValueError, match="dimensional"):
        plot_truss_deformation(axes_3d, [[0, 0], [1, 0]], [[0, 1]])
    with pytest.raises(ValueError, match="node_positions"):
        plot_truss_deformation(axes_2d, [[0], [1]], [[0, 1]])
    with pytest.raises(ValueError, match="connectivity"):
        plot_truss_deformation(axes_2d, [[0, 0], [1, 0]], [[0, 0.5]])
    with pytest.raises(ValueError, match="cross_section_areas"):
        plot_truss_deformation(
            axes_2d,
            [[0, 0], [1, 0]],
            [[0, 1]],
            cross_section_areas=[1.0, 2.0],
        )
    with pytest.raises(ValueError, match="cross_section_areas"):
        plot_truss_deformation(
            axes_2d,
            [[0, 0], [1, 0]],
            [[0, 1]],
            cross_section_areas=-1.0,
        )
    with pytest.raises(ValueError, match="node_displacements"):
        plot_truss_deformation(
            axes_2d,
            [[0, 0], [1, 0]],
            [[0, 1]],
            node_displacements=[[0, 0]],
        )
    with pytest.raises(ValueError, match="element_response"):
        plot_truss_element_response(
            axes_2d,
            [[0, 0], [1, 0]],
            [[0, 1]],
            [1.0, 2.0],
            show_colorbar=False,
        )


@pytest.mark.parametrize("response_plot", [False, True])
@pytest.mark.parametrize(
    "options,message", [({"markevery": 0}, "markevery"), ({"colors": "not-a-color"}, "not-a-color")]
)
def test_invalid_plot_option_preserves_caller_artist_and_limits(
    figure: Figure, response_plot: bool, options: dict[str, int | str], message: str
) -> None:
    """Verify an invalid marker or collection option leaves the caller's axes unchanged.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.
    response_plot : bool
        Case value: ``False``, ``True``.
    options : dict[str, int | str]
        Case value: ``{'markevery': 0}``, ``{'colors': 'not-a-color'}``.
    message : str
        Case value: ``'markevery'``, ``'not-a-color'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent invalid collection options from changing caller artists, limits, or
    collections.
    """
    axes = figure.subplots()
    (caller,) = axes.plot([0.0, 1.0], [3.0, 4.0])
    axes.set_xlim(-4.0, 5.0)
    axes.set_ylim(-7.0, 9.0)
    with pytest.raises(ValueError, match=message):
        if response_plot:
            plot_truss_element_response(
                axes, [[0.0, 0.0], [1.0, 0.0]], [[0, 1]], [1.0], plot_options=options
            )
        else:
            plot_truss_deformation(
                axes,
                [[0.0, 0.0], [1.0, 0.0]],
                [[0, 1]],
                node_displacements=[[0.0, 0.0], [0.1, 0.0]],
                deformed_options=options,
            )
    assert caller in axes.lines
    assert_allclose(axes.get_xlim(), [-4.0, 5.0], atol=1e-12)
    assert_allclose(axes.get_ylim(), [-7.0, 9.0], atol=1e-12)
    assert not axes.collections


def test_invalid_label_or_colorbar_option_leaves_caller_axes_unchanged(figure: Figure) -> None:
    """Verify an option that fails after drawing removes everything the call added.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent value-label or colorbar keywords, which Matplotlib checks only when it
    creates those artists, from leaving partial truss graphics or a stray colorbar behind.
    """
    axes = figure.subplots()
    axes.set_xlim(-4.0, 5.0)
    axes.set_ylim(-7.0, 9.0)
    for bad_options in (
        {"value_options": {"not_a_text_property": 1}},
        {"colorbar_options": {"not_a_colorbar_keyword": 1}},
    ):
        with pytest.raises((AttributeError, TypeError)):
            plot_truss_element_response(
                axes, [[0.0, 0.0], [1.0, 0.0]], [[0, 1]], [1.0], show_values=True, **bad_options
            )
        assert not axes.collections
        assert not axes.texts
        assert figure.axes == [axes]
        assert_allclose(axes.get_xlim(), [-4.0, 5.0], atol=1e-12)
        assert_allclose(axes.get_ylim(), [-7.0, 9.0], atol=1e-12)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("coordinate_overflow", [False, True])
def test_unrepresentable_display_geometry_preserves_caller_axes(
    figure: Figure,
    dimension: int,
    coordinate_overflow: bool,
) -> None:
    """Verify scaled-displacement and coordinate overflow raise before changing caller axes.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.
    dimension : int
        Case value: ``2``, ``3``.
    coordinate_overflow : bool
        Case value: ``False``, ``True``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent display-coordinate overflow from partially changing caller axes.
    """
    axes = figure.add_subplot(projection="3d" if dimension == 3 else None)
    if dimension == 3:
        (sentinel,) = axes.plot([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    else:
        (sentinel,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    axes.set_xlim(-2.0, 2.0)
    axes.set_ylim(-3.0, 3.0)
    original_collections = tuple(axes.collections)
    positions = np.zeros((2, dimension))
    positions[1, 0] = 1e308 if coordinate_overflow else 1.0
    displacement = np.zeros_like(positions)
    displacement[1, 0] = 1e308
    with pytest.raises(ValueError, match=r"deformation_scale|node_displacements"):
        plot_truss_deformation(
            axes,
            positions,
            [[0, 1]],
            node_displacements=displacement,
            deformation_scale=1.0 if coordinate_overflow else 2.0,
        )
    assert sentinel in axes.lines
    assert_allclose(sentinel.get_xdata(), [0.0, 1.0], rtol=1e-12, atol=1e-12)
    assert tuple(axes.collections) == original_collections
    assert_allclose(axes.get_xlim(), [-2.0, 2.0], rtol=1e-12, atol=1e-12)
    assert_allclose(axes.get_ylim(), [-3.0, 3.0], rtol=1e-12, atol=1e-12)


def test_supports_and_loads_mark_prescribed_nodes_and_end_arrows_at_nodes(figure: Figure) -> None:
    """Verify support kinds, arrow geometry, and the unchanged axes after an invalid input.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a roller (some coordinates prescribed) from being drawn like a pinned
    support, a NaN (free) coordinate from counting as a support, and a load arrow from
    pointing away from its node or losing its proportional length. Prevent a load arrow from
    lying along a bar of its node, where the bar hides it. An invalid input must leave the
    caller's axes unchanged.
    """
    axes = figure.subplots()
    nodes = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 1.0]])
    supports = np.array([[0.0, 0.0], [np.nan, 0.0], [np.nan, np.nan]])
    forces = np.array([[0.0, 0.0], [0.0, 0.0], [3.0, -6.0]])

    with pytest.raises(ValueError, match="node_forces"):
        plot_truss_supports_and_loads(axes, nodes, supports, forces[:2])
    assert not axes.collections and not axes.patches

    markers, arrows = plot_truss_supports_and_loads(axes, nodes, supports, forces, load_length=1.0)

    assert [collection.get_label() for collection in markers] == [
        "pinned support",
        "roller support",
    ]
    assert_allclose(markers[0].get_offsets(), [[0.0, 0.0]])
    assert_allclose(markers[1].get_offsets(), [[4.0, 0.0]])
    assert len(arrows) == 1
    # The arrow pushes on the node: its tail lies one ``load_length`` back along the force.
    tail = cast(FancyArrowPatch, arrows[0]).get_path().vertices[0]
    assert_allclose(tail, np.array([2.0, 1.0]) - np.array([3.0, -6.0]) / np.hypot(3.0, 6.0))

    # With connectivity, an arrow that would run along a bar of its node pulls on the node
    # instead, so the bar cannot hide it.
    column = figure.add_subplot(2, 2, 4)
    _, (bottom, top) = plot_truss_supports_and_loads(
        column, [[0.0, 0.0], [0.0, 1.0]], None, [[0.0, -5.0], [0.0, -5.0]], connectivity=[[0, 1]]
    )
    # Path extents skip the closing vertex, which holds no coordinate.
    assert cast(FancyArrowPatch, bottom).get_path().get_extents().y1 <= 0.0
    assert cast(FancyArrowPatch, top).get_path().get_extents().y0 >= 1.0


def test_default_colorbar_keeps_a_readable_length_beside_flat_drawings(figure: Figure) -> None:
    """Verify default 2-D colorbars: horizontal above a flat truss, at least the minimum length.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent the colorbar of a flat equal-aspect truss from shrinking to the height
    of its flat axes box, which crowds the tick labels and makes the scale shorter than its
    label. A flat truss gets a horizontal colorbar above the axes; any other truss gets a
    vertical colorbar of at least ``COLORBAR_MINIMUM_LENGTH`` inches.
    """
    figure.set_size_inches(6.4, 2.4)
    flat_axes, other_axes = figure.subplots(1, 2)
    flat = plot_truss_element_response(
        flat_axes, [[0.0, 0.0], [10.0, 0.0], [10.0, 0.5]], [[0, 1], [1, 2]], [-1.0, 2.0]
    )
    other = plot_truss_element_response(
        other_axes, [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0]], [[0, 1], [1, 2]], [-1.0, 2.0]
    )
    for axes in (flat_axes, other_axes):
        axes.set_aspect("equal")
    figure.canvas.draw()

    assert flat.colorbar is not None and other.colorbar is not None
    flat_box, flat_bar = flat_axes.get_window_extent(), flat.colorbar.ax.get_window_extent()
    assert flat.colorbar.orientation == "horizontal"
    assert flat_bar.y0 >= flat_box.y1
    other_box, other_bar = other_axes.get_window_extent(), other.colorbar.ax.get_window_extent()
    assert other.colorbar.orientation == "vertical"
    assert other_box.height / figure.dpi < COLORBAR_MINIMUM_LENGTH
    assert other_bar.height / figure.dpi == pytest.approx(COLORBAR_MINIMUM_LENGTH)


def test_response_ranking_sorts_bars_and_repeats_the_response_colors(figure: Figure) -> None:
    """Verify the ranking order, its colors, and the element numbers of the extremes.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent the ranking from losing the link to the response plot: bar ``k``
    must show the ``k``-th smallest response in the color that its element has in the
    response plot, and the extreme bars must name their one-based element numbers.
    """
    response = np.array([2.0, -3.0, 0.5, 1.0])
    ranking_axes, truss_axes = figure.subplots(1, 2)
    bars = plot_truss_response_ranking(ranking_axes, response, label_extremes=1)
    nodes = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    collection = plot_truss_element_response(
        truss_axes, nodes, [[0, 1], [1, 2], [2, 3], [3, 4]], response, show_colorbar=False
    )

    assert_allclose([bar.get_height() for bar in bars], np.sort(response))
    assert_allclose([bar.get_facecolor() for bar in bars], collection.to_rgba(np.sort(response)))
    assert [text.get_text() for text in ranking_axes.texts] == ["2", "1"]
    with pytest.raises(ValueError, match="limit"):
        plot_truss_response_ranking(ranking_axes, response, limit=-1.0)


def test_dense_ranking_lists_extreme_numbers_in_one_label_per_end(figure: Figure) -> None:
    """Verify that a dense ranking names its extreme elements in one label per end.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent overlapping element numbers in a ranking with more than
    ``DENSE_ELEMENT_COUNT`` bars, where each bar is narrower than one digit. Each end must
    get one label that lists its numbers in rank order, and a bar that ties with the last
    labeled bar of an end must be named too, so rounding noise does not choose between
    equal responses.
    """
    response = np.linspace(-1.0, 1.0, 100)
    response[96] = response[97] * (1.0 - 1e-14)  # ties with the third largest response
    axes = figure.subplots()
    plot_truss_response_ranking(axes, response, label_extremes=3)

    assert [text.get_text() for text in axes.texts] == ["1, 2, 3", "97, 98, 99, 100"]

    # Many ties: the label lists the first numbers and counts the rest.
    figure.clear()
    axes = figure.subplots()
    plot_truss_response_ranking(axes, np.zeros(100))
    assert [text.get_text() for text in axes.texts] == ["1, 2, 3, 4, 5, 6, and 94 more"]


def test_ranking_names_each_extreme_once(figure: Figure) -> None:
    """Verify that the two ends of a short ranking do not name an element twice.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent duplicate element numbers when the compression end and the tension
    end of a ranking overlap, for example two bars with the default three extremes per end.
    """
    axes = figure.subplots()
    plot_truss_response_ranking(axes, [-1.0, 1.0])

    assert sorted(text.get_text() for text in axes.texts) == ["1", "2"]


def test_supports_and_loads_scale_extreme_loads_and_reject_infinite_supports(
    figure: Figure,
) -> None:
    """Verify arrows for tiny and huge load values and the rejection of infinite supports.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure used to draw and inspect artists without a graphical user
        interface (GUI) window.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a finite load from losing its arrow when its norm underflows to zero
    (1e-200, also next to a load of 1) or overflows to infinity (1e200), and prevent an
    infinite prescribed displacement
    from being drawn as a free coordinate (NaN is the free value).
    """
    axes = figure.subplots()
    nodes = [[0.0, 0.0], [1.0, 0.0]]
    # Alone, a tiny or a huge load draws a full-length arrow; next to a load of 1, a load of
    # 1e-200 keeps its arrow (with a proportionally vanishing length).
    for forces in ([[0.0, 0.0], [0.0, 1e-200]], [[0.0, 0.0], [0.0, 1e200]]):
        _, loads = plot_truss_supports_and_loads(axes, nodes, node_forces=forces, load_length=1.0)
        vertices = np.asarray(cast(FancyArrowPatch, loads[0]).get_path().vertices)
        assert np.ptp(vertices, axis=0).max() > 0.0
    _, loads = plot_truss_supports_and_loads(
        axes, nodes, node_forces=[[0.0, 1e-200], [0.0, 1.0]], load_length=1.0
    )
    assert len(loads) == 2
    with np.errstate(divide="raise", invalid="raise"):  # also along a bar (connectivity)
        _, loads = plot_truss_supports_and_loads(
            axes,
            nodes,
            node_forces=[[-1e-200, 0.0], [1.0, 0.0]],
            connectivity=[[0, 1]],
            load_length=1.0,
        )
    assert len(loads) == 2
    with pytest.raises(ValueError, match="finite or NaN"):
        plot_truss_supports_and_loads(axes, nodes, [[0.0, np.inf], [np.nan, np.nan]])
