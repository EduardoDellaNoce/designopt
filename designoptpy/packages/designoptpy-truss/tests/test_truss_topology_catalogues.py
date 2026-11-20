# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the truss topology library and the two study catalogues.

Every entry must be a rigid truss at its start, with the node, bar, and movable-coordinate
counts that its name and table state. The facts below protect the values that differ between
the catalogues: geometry, loads, scale, units, and per-study settings.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.truss import (
    BAR_PROPERTY_TRUSS_STUDY_NAMES,
    MOVABLE_NODE_TRUSS_STUDY_NAMES,
    TRUSS_TOPOLOGY_NAMES,
    TrussApplicationDefinition,
    bar_property_truss_study,
    evaluate_movable_node_truss,
    evaluate_truss_bar_properties_fixed_material,
    movable_node_truss_study,
    truss_topology,
    two_bar_definition,
)

# Nodes, bars, and movable coordinates of each catalogue entry.
_LIBRARY_COUNTS = {
    "2-bar-planar": (3, 2, 0),
    "4-bar-planar": (4, 4, 2),
    "2-coordinate-planar": (5, 6, 2),
    "6-bar-planar": (5, 6, 4),
    "18-bar-planar": (11, 18, 16),
    "38-bar-planar": (21, 38, 36),
    "12-bar-spatial": (7, 12, 9),
    "21-bar-spatial": (10, 21, 18),
    "39-bar-spatial": (16, 39, 36),
    "crane-jib": (151, 444, 441),
}
_MOVABLE_STUDY_COUNTS = {
    "2-coordinate-planar": (5, 6, 2),
    "4-coordinate-planar": (5, 6, 4),
    "16-coordinate-planar": (11, 18, 16),
    "36-coordinate-planar": (21, 38, 36),
    "9-coordinate-spatial": (7, 12, 9),
    "18-coordinate-spatial": (10, 21, 18),
    "36-coordinate-spatial": (16, 39, 36),
}
_CASES = [
    *(("truss_topology", name) for name in TRUSS_TOPOLOGY_NAMES),
    *(("bar_property_truss_study", name) for name in BAR_PROPERTY_TRUSS_STUDY_NAMES),
    *(("movable_node_truss_study", name) for name in MOVABLE_NODE_TRUSS_STUDY_NAMES),
]


def _structural_rejection_at_start(
    definition: TrussApplicationDefinition, initial_design: np.ndarray
) -> float:
    """Evaluate one catalogue entry at its start and return its structural-rejection value.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Entry geometry, with NaN at movable coordinates or with finite positions.
    initial_design : ndarray of shape (n_movable_coordinates,)
        Start of the movable coordinates; empty for a fixed-node entry.

    Returns
    -------
    float
        Last physical feasibility value: ``-inf`` for an accepted geometry and equilibrium.
    """
    if initial_design.size or np.any(np.isnan(definition.node_positions)):
        result = evaluate_movable_node_truss(
            initial_design[None, :], definition, cross_section_areas=1e-4, young_moduli=210e9
        )
    else:
        bars = len(definition.connectivity)
        result = evaluate_truss_bar_properties_fixed_material(
            [[0.03, 0.003, 210e9] * bars], definition, density=7850.0, yield_strength=250e6
        )
    return float(result.physical_feasibility[0, -1])


@pytest.mark.parametrize(("catalogue", "name"), _CASES, ids=[f"{c}:{n}" for c, n in _CASES])
def test_every_catalogue_topology_is_rigid_at_its_initial_design(catalogue: str, name: str) -> None:
    """Verify rigidity, counts, and design-space membership of each of the 25 entries.

    Parameters
    ----------
    catalogue : str
        Case value: ``"truss_topology"``, ``"bar_property_truss_study"``, or
        ``"movable_node_truss_study"``.
    name : str
        Case value: one name of that catalogue.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The rigidity test of the solver does not depend on the bar areas and moduli, so any
    positive values show whether the start is a mechanism. A fixed-node entry has no movable
    coordinate, so its counts come from the library entry of the same name.

    Regression: a mistyped node or bar that leaves a mechanism or changes the topology.
    """
    if catalogue == "truss_topology":
        topology = truss_topology(name)  # type: ignore[arg-type]
        definition, start = topology.definition, topology.initial_design
        spaces = [] if topology.design_space is None else [topology.design_space]
        counts = _LIBRARY_COUNTS[name]
    elif catalogue == "bar_property_truss_study":
        definition = bar_property_truss_study(name).definition  # type: ignore[arg-type]
        start, spaces = np.empty(0), []
        counts = (*_LIBRARY_COUNTS[name][:2], 0)
    else:
        study = movable_node_truss_study(name)  # type: ignore[arg-type]
        definition, start = study.definition, study.initial_design
        spaces = [study.displacement_design_space, study.mass_design_space]
        counts = _MOVABLE_STUDY_COUNTS[name]
    assert _structural_rejection_at_start(definition, start) == -np.inf
    movable = int(np.count_nonzero(np.isnan(definition.node_positions)))
    assert (len(definition.node_positions), len(definition.connectivity), movable) == counts
    assert start.shape == (counts[2],)
    for space in spaces:
        assert space.contains(start[None, :])[0]


def test_crane_jib_repeats_49_braced_sections_to_a_loaded_tip() -> None:
    """Verify the generated crane jib: size, tip, load, second-section bars, and bounds.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Three supports and 49 sections of three movable nodes give 150 nodes before the tip. Each
    section has nine bars and the tip three more: ``9 * 49 + 3 = 444``. The second section
    joins nodes 3, 4, 5 to nodes 6, 7, 8. The first movable node starts at (1, 0, 0), so its
    lower bound is ``(1 - 0.9, 0 - 0.5, 0 - 0.5)`` in double precision.

    Regression: an off-by-one in the generator of the sections or of the tip bars.
    """
    topology = truss_topology("crane-jib")
    definition = topology.definition
    assert definition.node_positions.shape == (151, 3)
    assert definition.connectivity.shape == (444, 2)
    assert topology.initial_design.shape == (441,)
    assert_array_equal(definition.node_positions[150], [50.0, 0.5, 0.5])
    assert_array_equal(definition.node_forces[150], [0.0, 0.0, -12000.0])
    assert np.count_nonzero(definition.node_forces) == 1
    assert_array_equal(
        definition.connectivity[9:18],
        [[3, 6], [4, 7], [5, 8], [3, 7], [5, 6], [5, 7], [6, 7], [7, 8], [6, 8]],
    )
    assert_array_equal(definition.connectivity[-3:, 1], [150, 150, 150])
    assert topology.design_space is not None
    assert_array_equal(topology.design_space.lower[:3], [0.09999999999999998, -0.5, -0.5])


def test_catalogue_entries_keep_their_distinct_geometry_loads_and_units() -> None:
    """Verify the values that differ between the library and the two study catalogues.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The bar-property ``4-bar-planar`` study fixes node 1 at (1, 0), while the library starts
    it at (1, 0.5). Only ``38-bar-planar`` uses reduced trimming passes in the bar-property
    catalogue. The movable-node studies read the library coordinates as millimetres and load
    1000 N, except ``36-coordinate-spatial``, which divides the ``39-bar-spatial`` geometry by 5
    and loads 50 N. ``4-coordinate-planar`` uses the six-bar geometry. The library
    ``2-bar-planar`` equals :func:`two_bar_definition`.

    Regression: the two different 4-bar geometries merged, or a lost scale factor, load, unit,
    or per-study setting.
    """
    assert truss_topology("2-bar-planar").definition == two_bar_definition()
    assert_array_equal(
        bar_property_truss_study("4-bar-planar").definition.node_positions[1], [1, 0]
    )
    assert_array_equal(truss_topology("4-bar-planar").initial_design, [1.0, 0.5])
    reduced = bar_property_truss_study("38-bar-planar")
    assert (reduced.maximum_iterations_per_phase, reduced.growth_rate) == (500, 0.007)
    trimming = [
        bar_property_truss_study(name).trimming_passes for name in BAR_PROPERTY_TRUSS_STUDY_NAMES
    ]
    assert trimming == [
        "reduced" if name == "38-bar-planar" else "single"
        for name in BAR_PROPERTY_TRUSS_STUDY_NAMES
    ]
    for name in MOVABLE_NODE_TRUSS_STUDY_NAMES:
        load = np.max(np.abs(movable_node_truss_study(name).definition.node_forces))
        assert load == (50.0 if name == "36-coordinate-spatial" else 1000.0)
    scaled = movable_node_truss_study("36-coordinate-spatial").definition.node_positions
    library = truss_topology("39-bar-spatial").definition.node_positions
    assert_array_equal(scaled, library / 5.0)
    assert_array_equal(
        movable_node_truss_study("4-coordinate-planar").definition.connectivity,
        truss_topology("6-bar-planar").definition.connectivity,
    )
    units = movable_node_truss_study("9-coordinate-spatial").units
    assert (units.length, units.force, units.mass, units.stress) == ("mm", "N", "kg", "MPa")
    assert (units.density, units.area, units.inertia) == ("kg/mm^3", "mm^2", "mm^4")
    study = movable_node_truss_study("18-coordinate-spatial")
    assert (
        study.displacement_maximum_iterations_per_phase,
        study.mass_maximum_iterations_per_phase,
        study.displacement_and_mass_maximum_iterations_per_phase,
    ) == (300, 250, 300)


@pytest.mark.parametrize(
    ("catalogue", "valid_name"),
    [
        (truss_topology, "18-bar-planar"),
        (bar_property_truss_study, "18-bar-planar"),
        (movable_node_truss_study, "16-coordinate-planar"),
    ],
    ids=["truss_topology", "bar_property_truss_study", "movable_node_truss_study"],
)
def test_unknown_catalogue_names_raise_with_the_valid_names(
    catalogue: Callable[[str], object], valid_name: str
) -> None:
    """Verify that a name of another spelling raises ValueError that lists the valid names.

    Parameters
    ----------
    catalogue : callable
        Case value: one of the three catalogue functions.
    valid_name : str
        Case value: a valid name of that catalogue for the same topology.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``"18-Bar-2D"`` is an older spelling of the 18-bar planar truss. The catalogues have one
    spelling per entry and no aliases, so the name raises and the message shows the spelling
    to use.

    Regression: aliases creeping back into the catalogues.
    """
    with pytest.raises(ValueError, match=valid_name):
        catalogue("18-Bar-2D")
