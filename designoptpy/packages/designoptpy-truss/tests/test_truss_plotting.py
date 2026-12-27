# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test 2-D and 3-D truss deformation, element-response, ranking, and load plots."""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import ListedColormap, to_rgba_array
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Text3D
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.testing import assert_allclose

from designoptpy.truss.plotting import (
    COLORBAR_MINIMUM_LENGTH,
    HOLLOW_CORE_FACTOR,
    HOLLOW_WIDTH_FACTOR,
    load_legend_key,
    plot_truss_deformation,
    plot_truss_element_response,
    plot_truss_response_ranking,
    plot_truss_supports_and_loads,
)


@pytest.fixture
def figure() -> Iterator[Figure]:
    """Yield a figure with an Agg canvas and clear it after the test."""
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
    """Check 3-D segment endpoints through two camera projections.

    Parameters
    ----------
    expected_segments : np.ndarray
        Endpoint coordinates with shape (n_elements, 2, 3).
    """
    endpoints = expected_segments.reshape(-1, 3)
    # Two views expose wrong coordinates that overlapping endpoints can hide in one view.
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
    """Layer styles override shared ones; nodes and bar labels follow the scaled deformation."""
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
    # The undeformed reference keeps the area scaling at REFERENCE_WIDTH_FACTOR (0.75).
    assert_allclose(undeformed.get_linewidths(), [0.75, 2.25])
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
    """Three-dimensional bars and midpoint labels keep their spatial coordinates."""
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


def test_three_dimensional_layers_extend_the_limits_of_earlier_layers(figure: Figure) -> None:
    """A later 3-D layer, such as the supports, keeps the deformed nodes inside the limits."""
    axes = cast(Axes3D, figure.add_subplot(projection="3d"))
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    connectivity = np.array([[0, 1], [1, 2]])
    displacements = np.array([[0.0, 0.0, 0.0], [0.0, -0.5, -2.0], [3.0, 0.0, 0.0]])

    plot_truss_deformation(axes, positions, connectivity, node_displacements=displacements)
    plot_truss_supports_and_loads(axes, positions, np.zeros((3, 3)), np.zeros((3, 3)))

    deformed = positions + displacements
    for limits, coordinates in zip(
        (axes.get_xlim(), axes.get_ylim(), axes.get_zlim()), deformed.T, strict=True
    ):
        assert limits[0] <= coordinates.min()
        assert limits[1] >= coordinates.max()


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("selection", [None, [2, 3]])
def test_endpoint_markers_follow_element_colors(
    figure: Figure, dimension: int, selection: list[int] | None
) -> None:
    """Selected endpoint markers keep the color of their element."""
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
    """Returned deformation and response collections stay on the caller's axes."""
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
    """3-D response plots keep geometry, area widths, hollow compression, and a colorbar."""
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
    # The compressed element is an outline segment and a white core segment.
    compressed = [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]
    _assert_projected_geometry(
        figure,
        cast(Axes3D, axes),
        cast(Line3DCollection, collection),
        np.array([compressed, compressed, [[1.0, 0.0, 1.0], [1.0, 1.0, 2.0]]]),
    )
    assert_allclose(collection.get_linewidths(), [HOLLOW_WIDTH_FACTOR, HOLLOW_CORE_FACTOR, 3.0])
    values = cast(np.ma.MaskedArray, collection.get_array())
    assert np.ma.getmaskarray(values).tolist() == [False, True, False]
    assert_allclose(values.compressed(), [-1.0, 1.0], rtol=1e-12, atol=1e-12)
    assert_allclose(
        collection.get_colors()[:, :3], [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]
    )
    assert_allclose(collection.get_clim(), [-1.0, 1.0])
    assert collection.colorbar is not None
    assert collection.colorbar.ax in figure.axes


def test_constant_scales_are_finite_and_direct_options_remain_supported(figure: Figure) -> None:
    """A constant response gets finite color limits, and direct style options apply."""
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
    """Without a minimum width, line widths are proportional to cross-section area."""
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
    """Response color limits include zero, and hollow lines, dashes, and labels mark the sign."""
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

    # Zero is the neutral center, so equal tension and compression magnitudes match in color.
    assert_allclose(signed.get_clim(), [-3.0, 3.0])
    assert_allclose(one_sign.get_clim(), [0.0, 3.0])
    assert_allclose(compression.get_clim(), [-3.0, 0.0])
    # In both one-sign plots the larger magnitude gets the darker color.
    for collection, small_then_large in ((one_sign, [1.0, 3.0]), (compression, [-1.0, -3.0])):
        small, large = collection.to_rgba(np.array(small_then_large))
        assert np.sum(large[:3]) < np.sum(small[:3])

    # Hollow lines and signed labels keep the sign readable when grayscale printing loses color:
    # a compressed element is a wide outline followed by a narrower white core.
    def cores(collection: LineCollection) -> list[bool]:
        return np.ma.getmaskarray(collection.get_array()).tolist()

    assert cores(signed) == [False, True, False]
    assert_allclose(
        signed.get_linewidths(), [2.0 * HOLLOW_WIDTH_FACTOR, 2.0 * HOLLOW_CORE_FACTOR, 2.0]
    )
    assert_allclose(signed.to_rgba(signed.get_array())[1], [1.0, 1.0, 1.0, 1.0])
    assert [text.get_text() for text in axes.texts] == ["$-1.00$", "$+3.00$"]
    assert all(text.get_rotation() == 0.0 for text in axes.texts)
    dashed = plot_truss_element_response(
        axes, nodes, [[0, 1], [1, 2]], [-1.0, 3.0], show_colorbar=False, compression_style="dashed"
    )
    assert [dashes is None for _, dashes in dashed.get_linestyles()] == [False, True]
    # Compression is hollow also without tension, and a signed quantity of one sign can keep
    # the diverging scale, whose zero is the neutral center.
    assert cores(compression) == [False, True, False, True]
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
    assert cores(threshold) == [False, False, True, False]


def test_hollow_lines_keep_per_element_colors_alphas_and_cyclic_widths(figure: Figure) -> None:
    """Hollow lines map per-element colors and alphas to their elements and cycle short widths."""
    axes = figure.subplots()
    nodes = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    members = [[0, 1], [1, 2], [2, 3]]
    response = [-1.0, 1.0, 1.0]
    options = {"marker": "none", "show_colorbar": False}

    def plot(**extra: object) -> LineCollection | Line3DCollection:
        return plot_truss_element_response(axes, nodes, members, response, **options, **extra)

    alphas = [0.2, 0.4, 0.6]
    colored = plot(colors=["blue", "green", "red"], alpha=alphas)
    faded = plot(alpha=alphas)
    translucent = plot(colors=[(0.0, 0.0, 1.0, 0.2)])
    mapped = plot(cmap=ListedColormap([(0.0, 0.0, 1.0, 0.2), (1.0, 0.0, 0.0, 0.2)]))
    # In 3D, the default endpoint markers take the alpha of their element.
    spatial = plot_truss_element_response(
        figure.add_subplot(projection="3d"),
        [[*node, 0.0] for node in nodes],
        members,
        response,
        alpha=alphas,
        show_colorbar=False,
    )
    uncolored = [plot(colors="none"), plot(colors=[])]
    cycled = plot(linewidths=[1.0, 2.0])
    figure.canvas.draw()

    # The segments are the outline and core of element 0, then elements 1 and 2.
    segment_alphas = [0.2, 0.2, 0.4, 0.6]
    expected = to_rgba_array(["blue", "white", "green", "red"], alpha=segment_alphas)
    assert_allclose(colored.get_edgecolor(), expected)
    assert_allclose(faded.get_edgecolor()[:, 3], segment_alphas)
    assert_allclose(translucent.get_edgecolor()[1], [1.0, 1.0, 1.0, 0.2])
    assert_allclose(mapped.get_edgecolor()[1], [1.0, 1.0, 1.0, 0.2])
    assert_allclose(spatial.get_edgecolor()[:, 3], segment_alphas)
    assert all(collection.get_edgecolor().size == 0 for collection in uncolored)
    assert_allclose(cycled.get_linewidths(), [HOLLOW_WIDTH_FACTOR, HOLLOW_CORE_FACTOR, 2.0, 1.0])


def test_invalid_plot_inputs_raise_clear_errors(figure: Figure) -> None:
    """Invalid dimensions, connectivity, areas, displacements, or responses raise ValueError."""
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
    """An invalid marker or collection option leaves the caller's axes unchanged."""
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
    """A label or colorbar option that fails after drawing removes all added artists."""
    axes = figure.subplots()
    axes.set_xlim(-4.0, 5.0)
    axes.set_ylim(-7.0, 9.0)
    # Matplotlib checks these keywords only when it creates the label or colorbar artists.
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
    """Display-coordinate overflow raises before it changes the caller's axes."""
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
    """Supports show their kind, and load arrows end at their nodes clear of bars."""
    axes = figure.subplots()
    nodes = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 1.0]])
    # Node 1 is a roller (only y prescribed); NaN marks a free coordinate.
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
    # The roller has two wheels in addition to the triangle.
    assert [len(marker.get_paths()[0].to_polygons()) for marker in markers] == [1, 3]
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


def test_joint_numbers_follow_the_displayed_geometry(figure: Figure) -> None:
    """A displaced joint keeps its node number across the deformation and response panels."""
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    members = [[0, 1], [1, 2]]
    movement = np.array([[0.0, 0.0], [0.0, -0.5], [0.0, 0.0]])
    first, second = figure.subplots(1, 2)
    plot_truss_deformation(
        first, nodes, members, node_displacements=movement, show_node_numbers=True
    )
    plot_truss_element_response(
        second, nodes, members, [-1.0, 1.0], show_node_numbers=True, show_colorbar=False
    )
    for axes, expected in ((first, nodes + movement), (second, nodes)):
        assert [label.get_text() for label in axes.texts] == ["0", "1", "2"]
        assert_allclose([label.get_position() for label in axes.texts], expected)


def test_support_markers_take_one_size_per_node(figure: Figure) -> None:
    """Per-node support sizes go to the markers of each support kind."""
    axes = figure.subplots()
    nodes = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    supports = [[0.0, 0.0], [np.nan, 0.0], [0.0, 0.0]]
    markers, _ = plot_truss_supports_and_loads(
        axes, nodes, supports, support_options={"s": [10.0, 20.0, 30.0]}
    )
    assert_allclose(markers[0].get_sizes(), [10.0, 30.0])
    assert_allclose(markers[1].get_sizes(), [20.0])
    with pytest.raises(ValueError, match="one area per node"):
        plot_truss_supports_and_loads(axes, nodes, supports, support_options={"s": [1.0, 2.0]})


def test_default_colorbar_keeps_a_readable_length_beside_flat_drawings(figure: Figure) -> None:
    """A flat truss gets a horizontal colorbar; others get the minimum colorbar length."""
    # An equal-aspect flat truss gets an axes box too short for a readable vertical colorbar.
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
    """Ranking bars sort the response, repeat its colors, and number the extremes."""
    response = np.array([2.0, -3.0, 0.5, 1.0])
    ranking_axes, truss_axes = figure.subplots(1, 2)
    bars = plot_truss_response_ranking(ranking_axes, response, label_extremes=1, count_labels=None)
    nodes = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    collection = plot_truss_element_response(
        truss_axes, nodes, [[0, 1], [1, 2], [2, 3], [3, 4]], response, show_colorbar=False
    )

    # Bar k shows the k-th smallest response in the color of its element in the response plot.
    assert_allclose([bar.get_height() for bar in bars], np.sort(response))
    assert_allclose([bar.get_facecolor() for bar in bars], collection.to_rgba(np.sort(response)))
    assert [text.get_text() for text in ranking_axes.texts] == ["2", "1"]
    with pytest.raises(ValueError, match="limit"):
        plot_truss_response_ranking(ranking_axes, response, limit=-1.0)


def test_dense_ranking_lists_extreme_numbers_in_one_label_per_end(figure: Figure) -> None:
    """A dense ranking lists its extreme element numbers, with ties, in one label per end."""
    # More than DENSE_ELEMENT_COUNT bars make each bar narrower than one digit.
    response = np.linspace(-1.0, 1.0, 100)
    response[96] = response[97] * (1.0 - 1e-14)  # ties with the third largest response
    axes = figure.subplots()
    plot_truss_response_ranking(axes, response, label_extremes=3, count_labels=None)

    assert [text.get_text() for text in axes.texts] == ["bars 1, 2, 3", "bars 97, 98, 99, 100"]

    # Many ties: the label lists the first numbers and counts the rest.
    figure.clear()
    axes = figure.subplots()
    plot_truss_response_ranking(axes, np.zeros(100), count_labels=None)
    assert [text.get_text() for text in axes.texts] == ["bars 1, 2, 3, 4, 5, 6, and 94 more"]


def test_ranking_counts_signs_and_hatches_only_bars_beyond_the_limit(figure: Figure) -> None:
    """A ranking counts each sign group and hatches only the bars clearly beyond the limit."""
    axes = figure.subplots()
    response = [-2.0, -1.0 - 1e-15, 0.0, 0.5, 3.0]
    bars = plot_truss_response_ranking(axes, response, limit=1.0, label_extremes=0)

    texts = {text.get_text() for text in axes.texts}
    assert {"compression: 2 bars", "zero: 1 bar", "tension: 2 bars"} <= texts
    assert [bool(bar.get_hatch()) for bar in bars] == [True, False, False, False, True]


def test_ranking_names_each_extreme_once(figure: Figure) -> None:
    """Overlapping ends of a short ranking name each element only once."""
    axes = figure.subplots()
    # Two bars with the default three extremes per end make both ends overlap.
    plot_truss_response_ranking(axes, [-1.0, 1.0], count_labels=None)

    assert sorted(text.get_text() for text in axes.texts) == ["1", "2"]


def test_legend_keys_draw_the_load_as_an_arrow_and_the_support_on_its_text_line(
    figure: Figure,
) -> None:
    """A legend draws a load as an arrow and centers the support triangle on its text line."""
    axes = figure.add_subplot()
    nodes = np.array([[0.0, 0.0], [1.0, 0.0]])
    supports, loads = plot_truss_supports_and_loads(
        axes, nodes, np.array([[0.0, 0.0], [np.nan, np.nan]]), np.array([[0.0, 0.0], [0.0, -1.0]])
    )
    legend = axes.legend([supports[0], loads[0], load_legend_key()], ["support", "load", "key"])
    figure.draw_without_rendering()
    support, *arrows = legend.legend_handles
    assert all(isinstance(arrow, FancyArrowPatch) for arrow in arrows)
    # The triangle path is centered on its offset point. The key point lies on the text line;
    # the drawn point lies half a triangle height below its node, so the apex touches the node.
    key = cast(PathCollection, support)
    key_y = key.get_offset_transform().transform(key.get_offsets())[0, 1]
    text = legend.get_texts()[0].get_window_extent()
    assert abs(key_y - (text.y0 + text.y1) / 2) < 0.25 * text.height
    drawn = supports[0].get_offset_transform().transform(supports[0].get_offsets())[0, 1]
    height = np.sqrt(supports[0].get_sizes()[0]) / 1.2 * figure.dpi / 72.0
    assert axes.transData.transform(nodes[0])[1] - drawn == pytest.approx(height / 2.0)


def test_supports_and_loads_scale_extreme_loads_and_reject_infinite_supports(
    figure: Figure,
) -> None:
    """Tiny and huge loads keep their arrows, and infinite supports raise ValueError."""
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
    # An infinite prescribed displacement is not a free coordinate; only NaN is free.
    with pytest.raises(ValueError, match="finite or NaN"):
        plot_truss_supports_and_loads(axes, nodes, [[0.0, np.inf], [np.nan, np.nan]])


@pytest.mark.parametrize(
    ("ticks", "expected"),
    [
        (
            [1.52, 1.55, 1.6, 1.65, 1.7, 1.75, 1.78],
            ["1.52", "1.55", "1.60", "1.65", "1.70", "1.75", "1.78"],
        ),
        ([1.5, 1.6, 1.75, 1.8], ["1.50", "1.60", "1.75", "1.80"]),
        ([-1.0, -0.5, 0.0, 0.5, 0.884], ["$-1$", "$-0.5$", "0", "0.5", "0.884"]),
        # Small round ticks share one factor, shown once; the ends are its padded mantissas.
        (
            [1.5e-5, 1.55e-5, 1.6e-5, 1.65e-5, 1.7e-5, 1.75e-5, 1.8e-5],
            ["1.50", "1.55", "1.60", "1.65", "1.70", "1.75", "1.80"],
        ),
    ],
)
def test_colorbar_ticks_share_one_decimal_count_and_pad_the_ends(
    ticks: list[float], expected: list[str]
) -> None:
    """Colorbar round ticks share exact decimals; the end labels have at least those decimals."""
    from designoptpy.truss.plotting import _EndTickFormatter

    formatter = _EndTickFormatter()
    assert formatter.format_ticks(ticks) == expected
    assert formatter.get_offset() == (r"$\times 10^{-5}$" if ticks[-1] < 1e-3 else "")
