# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the truss topology library and the two study catalogues: rigidity, counts,
and the geometry, loads, units, and settings that differ between catalogues."""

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
    """Return the last physical feasibility value of an entry at its start."""
    # The rigidity test ignores areas and moduli, so any positive values detect a mechanism.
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
    """Each catalogue entry is rigid at its start and has its stated counts."""
    if catalogue == "truss_topology":
        topology = truss_topology(name)  # type: ignore[arg-type]
        definition, start = topology.definition, topology.initial_design
        spaces = [] if topology.design_space is None else [topology.design_space]
        counts = _LIBRARY_COUNTS[name]
    elif catalogue == "bar_property_truss_study":
        definition = bar_property_truss_study(name).definition  # type: ignore[arg-type]
        # A fixed-node entry has no movable coordinate; the library entry gives its counts.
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
    """The generated crane jib has its size, tip, load, section bars, and bounds."""
    topology = truss_topology("crane-jib")
    definition = topology.definition
    # 3 supports and 49 sections of 3 movable nodes give 150 nodes before the tip.
    # Each section has 9 bars and the tip 3 more: 9 * 49 + 3 = 444.
    assert definition.node_positions.shape == (151, 3)
    assert definition.connectivity.shape == (444, 2)
    assert topology.initial_design.shape == (441,)
    assert_array_equal(definition.node_positions[150], [50.0, 0.5, 0.5])
    assert_array_equal(definition.node_forces[150], [0.0, 0.0, -12000.0])
    assert np.count_nonzero(definition.node_forces) == 1
    # The second section joins nodes 3, 4, 5 to nodes 6, 7, 8.
    assert_array_equal(
        definition.connectivity[9:18],
        [[3, 6], [4, 7], [5, 8], [3, 7], [5, 6], [5, 7], [6, 7], [7, 8], [6, 8]],
    )
    assert_array_equal(definition.connectivity[-3:, 1], [150, 150, 150])
    assert topology.design_space is not None
    # The first movable node starts at (1, 0, 0), so its lower bound is 1 - 0.9 in x.
    assert_array_equal(topology.design_space.lower[:3], [0.09999999999999998, -0.5, -0.5])


def test_catalogue_entries_keep_their_distinct_geometry_loads_and_units() -> None:
    """Catalogue entries keep the geometry, loads, units, and settings that set them apart."""
    assert truss_topology("2-bar-planar").definition == two_bar_definition()
    # The bar-property study fixes node 1 at (1, 0); the library starts it at (1, 0.5).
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
    # Movable-node studies use millimetres and 1000 N, except 36-coordinate-spatial,
    # which divides the 39-bar-spatial geometry by 5 and loads 50 N.
    for name in MOVABLE_NODE_TRUSS_STUDY_NAMES:
        load = np.max(np.abs(movable_node_truss_study(name).definition.node_forces))
        assert load == (50.0 if name == "36-coordinate-spatial" else 1000.0)
    scaled = movable_node_truss_study("36-coordinate-spatial").definition.node_positions
    library = truss_topology("39-bar-spatial").definition.node_positions
    assert_array_equal(scaled, library / 5.0)
    # 4-coordinate-planar uses the six-bar geometry.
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
    """An unknown or alias name raises ValueError that lists the valid names."""
    # "18-Bar-2D" is an older spelling; the catalogues keep one spelling and no aliases.
    with pytest.raises(ValueError, match=valid_name):
        catalogue("18-Bar-2D")
