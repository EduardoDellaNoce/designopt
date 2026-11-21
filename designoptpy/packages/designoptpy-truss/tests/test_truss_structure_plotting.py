# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the truss structure figure: sampled trusses, support wall, loads, and legend.

Two movable-node definitions give known geometries: a planar four-bar truss with one movable
node and a spatial twelve-bar truss with three movable nodes. Invalid inputs must leave the
caller's axes unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.testing import assert_allclose

from designoptpy.core.plotting.style import ITEM_COLORS, PHASE_COLOR
from designoptpy.truss import TrussApplicationDefinition, movable_node_positions
from designoptpy.truss.plotting import (
    plot_truss_samples,
    plot_truss_structure,
    plot_truss_wall,
)

_TWELVE_BAR_INITIAL_DESIGN = [1.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.0]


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


def _four_bar() -> TrussApplicationDefinition:
    """Return a planar four-bar truss whose node 1 is movable and carries the load.

    No inputs.

    Returns
    -------
    TrussApplicationDefinition
        Nodes ``[[0, 0], [NaN, NaN], [1, 1], [0, 1]]``, pinned nodes 0 and 3, the load
        ``(0, -60000)`` at the movable node 1, and the bars 0-1, 1-2, 2-3, 1-3.
    """
    return TrussApplicationDefinition(
        [[0.0, 0.0], [np.nan, np.nan], [1.0, 1.0], [0.0, 1.0]],
        [[True, True], [False, False], [False, False], [True, True]],
        [[0.0, 0.0], [0.0, -60000.0], [0.0, 0.0], [0.0, 0.0]],
        [[0, 1], [1, 2], [2, 3], [1, 3]],
    )


def _twelve_bar() -> TrussApplicationDefinition:
    """Return a spatial twelve-bar truss with movable nodes 3, 4, and 5.

    No inputs.

    Returns
    -------
    TrussApplicationDefinition
        Pinned nodes 0 to 2 at x = 0, three movable nodes, and the load ``(0, 0, -60000)`` at
        the tip node 6 at ``(2, 0.5, 0.5)``.
    """
    return TrussApplicationDefinition(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 1.0],
            [0.0, 1.0, 0.0],
            [np.nan] * 3,
            [np.nan] * 3,
            [np.nan] * 3,
            [2.0, 0.5, 0.5],
        ],
        [[True] * 3] * 3 + [[False] * 3] * 4,
        [[0.0, 0.0, 0.0]] * 6 + [[0.0, 0.0, -60000.0]],
        [
            [0, 3],
            [1, 4],
            [2, 5],
            [0, 4],
            [2, 3],
            [2, 4],
            [3, 4],
            [4, 5],
            [3, 5],
            [3, 6],
            [4, 6],
            [5, 6],
        ],
    )


def test_wall_spans_supported_nodes_with_a_margin(figure: Figure) -> None:
    """Verify that the wall covers the supported nodes plus the default margin.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure with an Agg canvas.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Two supported nodes at y = 0 and y = 1 have the range 1, so the 2-D margin of 10 % gives
    [-0.1, 1.1]. The twelve-bar supports span y and z in [0, 1], so the 3-D margin of 50 %
    gives [-0.5, 1.5] on both axes. A single supported node has no range; the largest
    coordinate span of all nodes (2, in x) replaces it, so y = 0.5 gives [0.3, 0.7]. These are
    cases 1 to 3 of the reference vector file ``G284-wall-extent.json``.

    Regression: Prevent walls that miss the supports or collapse to a point.
    """
    axes = figure.add_subplot(1, 3, 1)
    line = plot_truss_wall(
        axes, [[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]], supported=[True, True, False]
    )
    line = cast(Line2D, line)
    assert_allclose(line.get_xdata(), [0.0, 0.0])
    assert_allclose(line.get_ydata(), [-0.1, 1.1])
    assert line.get_label() == "support wall"

    spatial = figure.add_subplot(1, 3, 2, projection="3d")
    geometry = movable_node_positions([_TWELVE_BAR_INITIAL_DESIGN], _twelve_bar())[0]
    surface = plot_truss_wall(spatial, geometry, supported=np.arange(7) < 3)
    assert isinstance(surface, Poly3DCollection)
    # The wall alone sets the data limits of fresh axes: x = 0, y and z in [-0.5, 1.5].
    spatial_axes = cast(Axes3D, spatial)
    assert_allclose(spatial_axes.xy_dataLim.intervalx, [0.0, 0.0])
    assert_allclose(spatial_axes.xy_dataLim.intervaly, [-0.5, 1.5])
    assert_allclose(spatial_axes.zz_dataLim.intervalx, [-0.5, 1.5])

    single = plot_truss_wall(
        figure.add_subplot(1, 3, 3),
        [[0.0, 0.5], [2.0, 0.5], [2.0, 1.5]],
        supported=[True, False, False],
    )
    assert_allclose(cast(Line2D, single).get_ydata(), [0.3, 0.7])


def test_structure_draws_layers_wall_loads_and_named_legend(figure: Figure) -> None:
    """Verify the layers, the magnified displacement, the load position, and the legend.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure with an Agg canvas.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The optimized design moves node 1 to (1.5, 0.8), and node 2 moves by -0.004 in y, so the
    deformed node 2 lies at (1, 1 - 25 * 0.004) with the default scale 25. The load acts on
    node 1 at the optimized geometry, the reference geometry. No bar of node 1 lies within
    15 degrees of the upward shaft, so the arrow pushes: its tail lies one arrow length above
    the node. The default length is 0.08 times the largest span 1.5 of that geometry.

    Regression: Prevent missing layers, a wrong magnification, or loads at the wrong
    geometry.
    """
    axes = figure.subplots()
    displacements = np.zeros((4, 2))
    displacements[2] = (0.0, -0.004)
    artists = plot_truss_structure(
        axes,
        _four_bar(),
        initial_design=[1.0, 0.5],
        optimized_design=[1.5, 0.8],
        optimized_displacements=displacements,
        show_legend=True,
    )

    assert artists.legend is not None
    assert [text.get_text() for text in artists.legend.get_texts()] == [
        "initial truss",
        "optimized truss",
        "optimized truss, deformed, displacement $\\times$ 25",
        "support wall",
        "applied load",
    ]
    assert artists.initial is not None and artists.initial[1] is None
    assert to_hex(artists.initial[0].get_color()[0]) == to_hex(PHASE_COLOR)
    assert artists.optimized is not None and artists.optimized[1] is not None
    # Bar 1 joins nodes 1 and 2; its end is the deformed node 2.
    assert_allclose(artists.optimized[1].get_segments()[1][1], [1.0, 1.0 - 25.0 * 0.004])
    assert len(artists.loads) == 1
    path = cast(FancyArrowPatch, artists.loads[0]).get_path()
    assert_allclose(path.vertices[0], [1.5, 0.8 + 0.08 * 1.5])
    # The head stops at the node marker edge, just above node 1.
    assert 0.8 <= path.get_extents().y0 < 0.8 + 0.04
    assert not axes.axison
    assert axes.get_aspect() == 1.0


def test_structure_switches_remove_wall_loads_legend_and_hidden_axes(figure: Figure) -> None:
    """Verify that each switch of the structure figure removes or adds its group.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure with an Agg canvas.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Without wall, loads, and legend, those groups are empty, and ``show_axes`` keeps the axis
    lines. ``show_supports`` marks the two pinned nodes 0 and 3 with one marker collection.

    Regression: Prevent switches that do not act.
    """
    axes, supported = figure.subplots(1, 2)
    artists = plot_truss_structure(
        axes,
        _four_bar(),
        initial_design=[1.0, 0.5],
        show_wall=False,
        show_loads=False,
        show_axes=True,
    )
    assert artists.wall is None
    assert artists.loads == ()
    assert artists.supports == ()
    assert artists.legend is None
    assert axes.axison

    marked = plot_truss_structure(
        supported, _four_bar(), initial_design=[1.0, 0.5], show_supports=True
    )
    assert [collection.get_label() for collection in marked.supports] == ["pinned support"]
    assert_allclose(marked.supports[0].get_offsets(), [[0.0, 0.0], [0.0, 1.0]])


def test_samples_reconstruct_designs_and_cycle_non_blue_item_colors(figure: Figure) -> None:
    """Verify the sample geometries, their deformed copies, and the default color cycle.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure with an Agg canvas.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each design fills node 1, so each undeformed sample has the bars of its filled geometry,
    and each deformed sample adds 25 times its displacements to that geometry. The default
    colors cycle cyan, yellow, purple: blue belongs to the optimized truss. Zero designs draw
    nothing.

    Regression: Prevent sample geometry from the wrong fill order or colors that collide
    with the optimized truss.
    """
    axes = figure.subplots()
    definition = _four_bar()
    designs = np.array([[1.2, 0.6], [0.9, 0.4], [1.3, 0.3], [1.1, 0.7]])
    displacements = np.arange(32.0).reshape(4, 4, 2) * 1e-4
    layers = plot_truss_samples(axes, definition, designs, node_displacements=displacements)

    geometries = movable_node_positions(designs, definition)
    connectivity = definition.connectivity
    assert len(layers) == 4
    for index, (undeformed, deformed) in enumerate(layers):
        assert deformed is not None
        assert_allclose(undeformed.get_segments(), geometries[index][connectivity])
        displaced = geometries[index] + 25.0 * displacements[index]
        assert_allclose(deformed.get_segments(), displaced[connectivity])
        expected = to_hex(ITEM_COLORS[1 + index % 3])
        assert to_hex(undeformed.get_color()[0]) == expected
        assert to_hex(deformed.get_color()[0]) == expected

    empty = figure.add_subplot(2, 2, 4)
    assert plot_truss_samples(empty, definition, np.empty((0, 2))) == []
    assert not empty.collections


def test_structure_draws_three_dimensional_wall_and_load(figure: Figure) -> None:
    """Verify the spatial structure figure with its wall rectangle and load arrow.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure with an Agg canvas.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The base geometry has movable nodes, so the initial design selects the drawn truss. Its
    tip node 6 carries the only load.

    Regression: Prevent failures of the three-dimensional drawing path.
    """
    axes = figure.add_subplot(projection="3d")
    artists = plot_truss_structure(
        axes, _twelve_bar(), initial_design=_TWELVE_BAR_INITIAL_DESIGN, show_legend=True
    )
    assert isinstance(artists.wall, Poly3DCollection)
    assert len(artists.loads) == 1
    assert isinstance(artists.loads[0], Line3DCollection)
    figure.canvas.draw()


@pytest.mark.parametrize(
    ("case", "error", "message"),
    [
        ("three-value design", ValueError, "initial_design must supply"),
        ("displacements without truss", ValueError, "need a drawn optimized truss"),
        ("no truss", ValueError, "nothing to draw"),
        ("unknown option", TypeError, "unknown truss deformation option: color"),
        ("spatial truss on planar axes", ValueError, "three-dimensional axes"),
    ],
)
def test_structure_rejects_invalid_inputs_before_drawing(
    figure: Figure, case: str, error: type[Exception], message: str
) -> None:
    """Verify that invalid inputs raise and leave the caller's axes unchanged.

    Parameters
    ----------
    figure : Figure
        Test-owned Matplotlib figure with an Agg canvas.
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
    The four-bar truss has two movable coordinates, so three values are no design. Its base
    has NaN coordinates, so without a design nothing can be drawn.

    Regression: Prevent partial drawings after an error.
    """
    axes: Axes = figure.subplots()
    axes.plot([0.0, 2.0], [0.0, 3.0])
    children = axes.get_children()
    limits = (axes.get_xlim(), axes.get_ylim())
    definition = _four_bar()
    options: dict[str, object] = {"initial_design": [1.0, 0.5]}
    if case == "three-value design":
        options = {"initial_design": [1.0, 0.5, 0.2]}
    elif case == "displacements without truss":
        options["optimized_displacements"] = np.zeros((4, 2))
    elif case == "no truss":
        options = {}
    elif case == "unknown option":
        options["initial_options"] = {"color": "k"}
    else:
        definition = _twelve_bar()
        options = {"initial_design": _TWELVE_BAR_INITIAL_DESIGN}
    with pytest.raises(error, match=message):
        plot_truss_structure(axes, definition, **options)
    assert axes.get_children() == children
    assert (axes.get_xlim(), axes.get_ylim()) == limits
