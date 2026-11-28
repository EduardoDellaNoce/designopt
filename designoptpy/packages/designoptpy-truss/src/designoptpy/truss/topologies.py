# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide named truss topologies and the study settings of the truss teaching studies.

A truss topology is the layout of a truss: the node positions, the bars that connect the
nodes (the connectivity), the supports, and the loads. A support fixes a displacement
coordinate of a node at zero. A movable coordinate is a node coordinate that a design
chooses. The base node positions hold NaN there, as
:class:`~designoptpy.truss.models.TrussApplicationDefinition` expects. "Planar" topologies
have two coordinates per node and "spatial" topologies three. The number before ``-bar`` in a
name counts the bars. The number before ``-coordinate`` counts the movable coordinates, which
are the design variables of a movable-node study.

The module has three catalogues:

- :func:`truss_topology` returns one of ten library topologies (:data:`TRUSS_TOPOLOGY_NAMES`):
  the base geometry, the start of the movable coordinates (``initial_design``), their design
  space, and two figure suggestions. Lengths are in metres and forces in newtons. The load is
  60 kN downward at one node; the crane jib carries 12 kN at its tip.
- :func:`bar_property_truss_study` returns one of eight fixed-node topologies
  (:data:`BAR_PROPERTY_TRUSS_STUDY_NAMES`) with the settings of the bar-property teaching
  study. Its design variables are the cross-section and the material of each bar.
- :func:`movable_node_truss_study` returns one of seven movable-node topologies
  (:data:`MOVABLE_NODE_TRUSS_STUDY_NAMES`) in millimetres, with the bar properties, the units,
  two design spaces, and the settings of the movable-node teaching studies.

A research table adds SSO settings to the library topologies:
:func:`truss_topology_tuning` returns the iteration limit per phase, the growth rate, and the
trimming passes of research runs (:class:`TrussTopologyTuning`) for one library topology in
one of two studies (:data:`TRUSS_TUNING_STUDIES`). These research values differ from the
settings of the teaching catalogues, and they do not guarantee convergence.

The movable coordinates follow the node-major order of
:func:`~designoptpy.truss.models.evaluate_movable_node_truss`: all coordinates of the first
movable node in node-row order, then those of the next movable node. ``initial_design``, the
design spaces, and the evaluator columns use this order. To evaluate a library entry at its
start, write::

    topology = truss_topology("4-bar-planar")
    evaluate_movable_node_truss(
        topology.initial_design[None, :],
        topology.definition,
        cross_section_areas=1e-4,
        young_moduli=210e9,
    )

The catalogue values are teaching benchmarks, not optimized designs. Every entry is rigid at
its start, and every start lies inside its design spaces.

The study settings and the research tuning values are plain values, because the truss
package does not import the SSO package. ``trimming_passes`` is therefore text with the
spelling of the SSO ``TrimmingPasses`` values (``"single"``, ``"reduced"``, ``"full"``), which
the SSO options accept directly.

``camera_position`` is a viewpoint in data coordinates for spatial figures. No plotting code
is in this module. A Matplotlib caller can convert the viewpoint to view angles. Let
``d = camera_position - target``, where ``target`` is the center of the bounding box of the
plotted nodes. Then ``azim = degrees(atan2(d_y, d_x))`` and
``elev = degrees(atan2(d_z, hypot(d_x, d_y)))``. The angles give the viewpoint exactly only
with equal axis scaling (``ax.set_aspect("equal")``), because Matplotlib applies the view
angles to the scaled plot box, not to data coordinates. With other scaling, the view is an
approximation. ``figure_size_multiplier`` scales a requested figure size for larger trusses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final, Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_vector
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.validation import validate_integer
from designoptpy.truss.models import TrussApplicationDefinition

type TrussTopologyName = Literal[
    "2-bar-planar",
    "4-bar-planar",
    "2-coordinate-planar",
    "6-bar-planar",
    "18-bar-planar",
    "38-bar-planar",
    "12-bar-spatial",
    "21-bar-spatial",
    "39-bar-spatial",
    "crane-jib",
]
"""Name of a library topology of :func:`truss_topology`."""

TRUSS_TOPOLOGY_NAMES: Final[tuple[TrussTopologyName, ...]] = (
    "2-bar-planar",
    "4-bar-planar",
    "2-coordinate-planar",
    "6-bar-planar",
    "18-bar-planar",
    "38-bar-planar",
    "12-bar-spatial",
    "21-bar-spatial",
    "39-bar-spatial",
    "crane-jib",
)
"""Names accepted by :func:`truss_topology`, in catalogue order."""

type BarPropertyTrussStudyName = Literal[
    "2-bar-planar",
    "4-bar-planar",
    "6-bar-planar",
    "18-bar-planar",
    "38-bar-planar",
    "12-bar-spatial",
    "21-bar-spatial",
    "39-bar-spatial",
]
"""Name of a fixed-node topology of :func:`bar_property_truss_study`."""

BAR_PROPERTY_TRUSS_STUDY_NAMES: Final[tuple[BarPropertyTrussStudyName, ...]] = (
    "2-bar-planar",
    "4-bar-planar",
    "6-bar-planar",
    "18-bar-planar",
    "38-bar-planar",
    "12-bar-spatial",
    "21-bar-spatial",
    "39-bar-spatial",
)
"""Names accepted by :func:`bar_property_truss_study`, in catalogue order."""

type MovableNodeTrussStudyName = Literal[
    "2-coordinate-planar",
    "4-coordinate-planar",
    "16-coordinate-planar",
    "36-coordinate-planar",
    "9-coordinate-spatial",
    "18-coordinate-spatial",
    "36-coordinate-spatial",
]
"""Name of a movable-node topology of :func:`movable_node_truss_study`."""

MOVABLE_NODE_TRUSS_STUDY_NAMES: Final[tuple[MovableNodeTrussStudyName, ...]] = (
    "2-coordinate-planar",
    "4-coordinate-planar",
    "16-coordinate-planar",
    "36-coordinate-planar",
    "9-coordinate-spatial",
    "18-coordinate-spatial",
    "36-coordinate-spatial",
)
"""Names accepted by :func:`movable_node_truss_study`, in catalogue order."""

type TrussTuningStudy = Literal["bar-properties", "movable-nodes"]
"""Name of a research study of :func:`truss_topology_tuning`.

Experimental: DesignOptRs has no counterpart. This contract can change in DesignOptPy alone.
"""

TRUSS_TUNING_STUDIES: Final[tuple[TrussTuningStudy, ...]] = ("bar-properties", "movable-nodes")
"""Studies accepted by :func:`truss_topology_tuning`.

Experimental: DesignOptRs has no counterpart. This contract can change in DesignOptPy alone.
"""

_TRIMMING_PASSES: Final[tuple[str, ...]] = ("single", "reduced", "full")
"""Spellings of the SSO ``TrimmingPasses`` values."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrussTopology(ImmutableArrayRecord):
    """Store one library topology: geometry, movable-coordinate start, and figure hints.

    :func:`truss_topology` returns this record. A hand-built record is checked against the
    same invariants.

    Attributes
    ----------
    name : str
        Library name, one of :data:`TRUSS_TOPOLOGY_NAMES`.
    definition : TrussApplicationDefinition
        Base geometry, Boolean supports, loads, and zero-based connectivity. The movable
        coordinates hold NaN.
    initial_design : ndarray of shape (n_movable_coordinates,)
        Finite start of the movable coordinates, node-major (see the module docstring). Shape
        ``(0,)`` when no coordinate moves.
    design_space : Box or None
        Lower and upper bounds of the movable coordinates, in the order of
        ``initial_design``. ``None`` exactly when no coordinate moves.
    figure_size_multiplier : float
        Positive finite factor for a requested figure size.
    camera_position : ndarray of shape (3,) or None
        Finite viewpoint in data coordinates for spatial figures, or ``None`` when the entry
        suggests none. The module docstring gives the conversion to Matplotlib view angles.

    Raises
    ------
    TypeError
        If ``definition`` is not a ``TrussApplicationDefinition``, ``design_space`` is neither
        a ``Box`` nor ``None``, or ``figure_size_multiplier`` is not a real number.
    ValueError
        If ``initial_design`` is not a finite vector with one value per NaN coordinate of the
        definition, ``design_space`` is ``None`` for movable coordinates (or given without
        them) or has another dimension, ``figure_size_multiplier`` is not positive and finite,
        or ``camera_position`` is not three finite values.
    """

    name: TrussTopologyName
    definition: TrussApplicationDefinition
    initial_design: FloatArray
    design_space: Box | None
    figure_size_multiplier: float
    camera_position: FloatArray | None

    def __post_init__(self) -> None:
        """Validate the invariants of a topology record and store read-only arrays.

        No explicit inputs. The method reads the fields of this record.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError, ValueError
            As listed in the class documentation.
        """
        count = _movable_coordinate_count(self.definition)
        object.__setattr__(self, "initial_design", _start_design(self.initial_design, count))
        if self.design_space is None:
            if count:
                raise ValueError("design_space must bound every movable coordinate")
        elif count == 0:
            raise ValueError("design_space must be None when no coordinate moves")
        else:
            _check_design_space(self.design_space, count, "design_space")
        object.__setattr__(
            self,
            "figure_size_multiplier",
            _positive_finite(self.figure_size_multiplier, "figure_size_multiplier"),
        )
        object.__setattr__(self, "camera_position", _camera_position(self.camera_position))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BarPropertyTrussStudy(ImmutableArrayRecord):
    """Store one fixed-node topology with the settings of the bar-property teaching study.

    :func:`bar_property_truss_study` returns this record. The geometry and the boundary
    conditions are fixed. The cross-section and the material of each bar are the design
    variables of the calling study, for example the ``radius, thickness, modulus`` rows of
    :func:`~designoptpy.truss.models.evaluate_truss_bar_properties_fixed_material`.

    Attributes
    ----------
    name : str
        Study name, one of :data:`BAR_PROPERTY_TRUSS_STUDY_NAMES`.
    definition : TrussApplicationDefinition
        Finite node positions in metres, Boolean supports, loads in newtons, and zero-based
        connectivity.
    maximum_iterations_per_phase : int
        Positive iteration limit of each SSO phase (exploration and consolidation). Pass it
        to both phase limits of the SSO options.
    growth_rate : float
        Positive finite initial growth rate of the candidate solution spaces (SSO option
        ``growth_rate``).
    trimming_passes : {"single", "reduced", "full"}
        SSO trimming-pass choice, with the spelling of the SSO ``TrimmingPasses`` values.

    Raises
    ------
    TypeError
        If ``definition`` is not a ``TrussApplicationDefinition``, the iteration limit is not
        an integer, or ``growth_rate`` is not a real number.
    ValueError
        If a node position is NaN, the iteration limit is below one, ``growth_rate`` is not
        positive and finite, or ``trimming_passes`` is not a trimming-pass name.

    Notes
    -----
    The settings are selected constants of the teaching study, not optimized values. Larger
    trusses get more iterations and smaller growth rates, because their design spaces have
    more variables.
    """

    name: BarPropertyTrussStudyName
    definition: TrussApplicationDefinition
    maximum_iterations_per_phase: int
    growth_rate: float
    trimming_passes: Literal["single", "reduced", "full"]

    def __post_init__(self) -> None:
        """Validate the fixed geometry and the study settings.

        No explicit inputs. The method reads the fields of this record.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError, ValueError
            As listed in the class documentation.
        """
        if _movable_coordinate_count(self.definition):
            raise ValueError("a bar-property study definition must have finite node positions")
        object.__setattr__(
            self,
            "maximum_iterations_per_phase",
            validate_integer(
                self.maximum_iterations_per_phase, "maximum_iterations_per_phase", minimum=1
            ),
        )
        object.__setattr__(self, "growth_rate", _positive_finite(self.growth_rate, "growth_rate"))
        object.__setattr__(self, "trimming_passes", _check_trimming_passes(self.trimming_passes))
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrussUnits:
    """Name the units of the values of a truss study.

    The values are display texts for tables and figure labels. The truss models do not
    convert units; every value of a study must already use these units.

    Attributes
    ----------
    length, force, mass, stress, density, area, inertia : str
        Unit of node coordinates and bar lengths, of loads, of mass, of stress and Young's
        modulus, of density, of cross-section area, and of the second moment of area.
    """

    length: str
    force: str
    mass: str
    stress: str
    density: str
    area: str
    inertia: str


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MovableNodeTrussStudy(ImmutableArrayRecord):
    """Store one movable-node topology with its materials, units, and study settings.

    :func:`movable_node_truss_study` returns this record. The movable coordinates are the
    design variables. Three studies use the record: a displacement study, a mass study, and
    a combined displacement-and-mass study. The combined study uses the displacement design
    space and the displacement growth rate. Evaluate the study model with::

        evaluate_movable_node_truss(
            designs,
            study.definition,
            cross_section_areas=study.cross_section_area,
            young_moduli=study.young_modulus,
            density=study.density,
        )

    Attributes
    ----------
    name : str
        Study name, one of :data:`MOVABLE_NODE_TRUSS_STUDY_NAMES`.
    definition : TrussApplicationDefinition
        Base geometry in ``units.length``, Boolean supports, loads in ``units.force``, and
        zero-based connectivity. The movable coordinates hold NaN.
    cross_section_area, young_modulus, density : float
        Positive finite bar properties shared by every bar, in ``units.area``,
        ``units.stress``, and ``units.density``.
    units : TrussUnits
        Units of the study values.
    initial_design : ndarray of shape (n_movable_coordinates,)
        Finite start of the movable coordinates, node-major.
    displacement_design_space, mass_design_space : Box
        Design spaces of the displacement study and of the mass study, with one dimension per
        movable coordinate in the order of ``initial_design``.
    number_samples : int
        Positive number of samples of each SSO iteration.
    displacement_maximum_iterations_per_phase, mass_maximum_iterations_per_phase, \
displacement_and_mass_maximum_iterations_per_phase : int
        Positive iteration limit of each SSO phase for the displacement, the mass, and the
        combined study.
    displacement_growth_rate, mass_growth_rate : float
        Positive finite initial growth rate of the candidate solution spaces for the
        displacement study (also used by the combined study) and the mass study.
    trimming_passes : {"single", "reduced", "full"}
        SSO trimming-pass choice, with the spelling of the SSO ``TrimmingPasses`` values.
    random_truss_count : int
        Nonnegative number of sampled trusses that the study draws for illustration.
    camera_position : ndarray of shape (3,) or None
        Finite viewpoint for spatial figures, or ``None`` (see the module docstring).
    figure_size_multiplier : float
        Positive finite factor for a requested figure size.

    Raises
    ------
    TypeError
        If ``definition``, ``units``, or a design space has the wrong type, a count is not an
        integer, or a material value, growth rate, or size factor is not a real number.
    ValueError
        If ``initial_design`` or a design space does not have one finite value or dimension
        per movable coordinate, a material value, growth rate, or size factor is not positive
        and finite, a count is out of its range, ``trimming_passes`` is not a trimming-pass
        name, or ``camera_position`` is not three finite values.

    Notes
    -----
    The coordinates of the catalogue entries are the library values read as millimetres, so
    the bars are about 1 mm long. The values are a teaching reference, not a realistic product.
    """

    name: MovableNodeTrussStudyName
    definition: TrussApplicationDefinition
    cross_section_area: float
    young_modulus: float
    density: float
    units: TrussUnits
    initial_design: FloatArray
    displacement_design_space: Box
    mass_design_space: Box
    number_samples: int
    displacement_maximum_iterations_per_phase: int
    mass_maximum_iterations_per_phase: int
    displacement_and_mass_maximum_iterations_per_phase: int
    displacement_growth_rate: float
    mass_growth_rate: float
    trimming_passes: Literal["single", "reduced", "full"]
    random_truss_count: int
    camera_position: FloatArray | None
    figure_size_multiplier: float

    def __post_init__(self) -> None:
        """Validate the geometry invariants, material values, and study settings.

        No explicit inputs. The method reads the fields of this record.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError, ValueError
            As listed in the class documentation.
        """
        count = _movable_coordinate_count(self.definition)
        object.__setattr__(self, "initial_design", _start_design(self.initial_design, count))
        _check_design_space(self.displacement_design_space, count, "displacement_design_space")
        _check_design_space(self.mass_design_space, count, "mass_design_space")
        for name in (
            "cross_section_area",
            "young_modulus",
            "density",
            "displacement_growth_rate",
            "mass_growth_rate",
            "figure_size_multiplier",
        ):
            object.__setattr__(self, name, _positive_finite(getattr(self, name), name))
        if not isinstance(self.units, TrussUnits):
            raise TypeError("units must be a TrussUnits record")
        for name, minimum in (
            ("number_samples", 1),
            ("displacement_maximum_iterations_per_phase", 1),
            ("mass_maximum_iterations_per_phase", 1),
            ("displacement_and_mass_maximum_iterations_per_phase", 1),
            ("random_truss_count", 0),
        ):
            object.__setattr__(
                self, name, validate_integer(getattr(self, name), name, minimum=minimum)
            )
        object.__setattr__(self, "trimming_passes", _check_trimming_passes(self.trimming_passes))
        object.__setattr__(self, "camera_position", _camera_position(self.camera_position))
        ImmutableArrayRecord.__post_init__(self)


def truss_topology(name: TrussTopologyName) -> TrussTopology:
    """Return a new record of one library truss topology.

    Parameters
    ----------
    name : str
        One of :data:`TRUSS_TOPOLOGY_NAMES`. Each entry lists nodes, bars, movable
        coordinates, and the figure size multiplier:

        - ``2-bar-planar``: 3 nodes, 2 bars, 0 movable coordinates, size 1;
        - ``4-bar-planar``: 4, 4, 2, size 1;
        - ``2-coordinate-planar``: 5, 6, 2, size 1;
        - ``6-bar-planar``: 5, 6, 4, size 1;
        - ``18-bar-planar``: 11, 18, 16, size 1;
        - ``38-bar-planar``: 21, 38, 36, size 1;
        - ``12-bar-spatial``: 7, 12, 9, size 2, with a camera position;
        - ``21-bar-spatial``: 10, 21, 18, size 3;
        - ``39-bar-spatial``: 16, 39, 36, size 4, with a camera position;
        - ``crane-jib``: 151, 444, 441, size 1.

    Returns
    -------
    TrussTopology
        New record with metres and newtons. The supports are Boolean masks, the positions and
        forces are float64, and the connectivity is int64. ``2-bar-planar`` equals
        :func:`~designoptpy.truss.models.two_bar_definition` with its default load.

    Raises
    ------
    ValueError
        If ``name`` is not a library name. The message lists the valid names.

    Notes
    -----
    The planar chains (``18-bar-planar``, ``38-bar-planar``) repeat a square panel with a top
    and a bottom node between two supports and a loaded tip. The spatial chains
    (``12-bar-spatial``, ``21-bar-spatial``, ``39-bar-spatial``, ``crane-jib``) repeat a
    triangular section of three nodes. Each section adds three chords along the chain, three
    diagonals, and a ring of three bars. The crane jib has 49 sections and is about 50 m long.
    The design space of a chain entry is the start plus and minus an offset per coordinate,
    computed in double precision (so ``1 - 0.9`` gives ``0.09999999999999998``). The other
    entries have literal bounds.

    Examples
    --------
    >>> topology = truss_topology("4-bar-planar")
    >>> topology.initial_design.tolist(), topology.design_space.lower.tolist()
    ([1.0, 0.5], [0.9, 0.5])
    """
    name = _check_topology_name(name)
    layout = _library_layout(name)
    movable = list(layout.movable_nodes)
    return TrussTopology(
        name=name,
        definition=_definition(layout, layout.start_positions, layout.load),
        initial_design=layout.start_positions[movable].reshape(-1),
        design_space=Box(layout.lower, layout.upper) if movable else None,
        figure_size_multiplier=layout.figure_size_multiplier,
        camera_position=layout.camera_position,
    )


_BAR_PROPERTY_STUDY_SETTINGS: Final[
    dict[BarPropertyTrussStudyName, tuple[int, float, Literal["single", "reduced", "full"]]]
] = {
    # name: (maximum_iterations_per_phase, growth_rate, trimming_passes)
    "2-bar-planar": (150, 0.01, "single"),
    "4-bar-planar": (150, 0.07, "single"),
    "6-bar-planar": (200, 0.07, "single"),
    "18-bar-planar": (200, 0.01, "single"),
    "38-bar-planar": (500, 0.007, "reduced"),
    "12-bar-spatial": (200, 0.005, "single"),
    "21-bar-spatial": (250, 0.005, "single"),
    "39-bar-spatial": (500, 0.004, "single"),
}
"""Study settings of the bar-property teaching study, per topology."""


def bar_property_truss_study(name: BarPropertyTrussStudyName) -> BarPropertyTrussStudy:
    """Return a new record of one fixed-node topology of the bar-property teaching study.

    Parameters
    ----------
    name : str
        One of :data:`BAR_PROPERTY_TRUSS_STUDY_NAMES`.

    Returns
    -------
    BarPropertyTrussStudy
        The library topology of the same name with its movable coordinates at their start,
        in metres and newtons (60 kN load). One exception: ``4-bar-planar`` places node 1 at
        (1, 0), not at the library start (1, 0.5). The study settings
        (``maximum_iterations_per_phase``, ``growth_rate``, ``trimming_passes``) are:

        - ``2-bar-planar``: 150, 0.01, ``"single"``;
        - ``4-bar-planar``: 150, 0.07, ``"single"``;
        - ``6-bar-planar``: 200, 0.07, ``"single"``;
        - ``18-bar-planar``: 200, 0.01, ``"single"``;
        - ``38-bar-planar``: 500, 0.007, ``"reduced"``;
        - ``12-bar-spatial``: 200, 0.005, ``"single"``;
        - ``21-bar-spatial``: 250, 0.005, ``"single"``;
        - ``39-bar-spatial``: 500, 0.004, ``"single"``.

    Raises
    ------
    ValueError
        If ``name`` is not a study name. The message lists the valid names.

    Notes
    -----
    Pass ``maximum_iterations_per_phase`` to both phase limits of the SSO options, and
    ``growth_rate`` and ``trimming_passes`` to the options of the same names. The settings are
    selected constants of the teaching study, not optimized values.
    """
    name = parse_choice(name, BAR_PROPERTY_TRUSS_STUDY_NAMES, name="bar-property truss study")
    layout = _library_layout(name)
    positions = layout.start_positions.copy()
    if name == "4-bar-planar":
        # The study fixes node 1 at (1, 0), not at the library start (1, 0.5).
        positions[1] = (1.0, 0.0)
    iterations, growth_rate, trimming_passes = _BAR_PROPERTY_STUDY_SETTINGS[name]
    return BarPropertyTrussStudy(
        name=name,
        definition=_definition(layout, positions, layout.load, movable=False),
        maximum_iterations_per_phase=iterations,
        growth_rate=growth_rate,
        trimming_passes=trimming_passes,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _MovableNodeStudySettings:
    """Hold the settings of one movable-node study that differ between the entries.

    Attributes
    ----------
    geometry : str
        Library topology that gives the positions, supports, connectivity, start, and the
        displacement design space.
    load : float
        Magnitude of the downward load at the loaded node of the library topology, in newtons.
    iterations : tuple[int, int, int]
        Iteration limits per SSO phase of the displacement, mass, and combined studies.
    growth_rates : tuple[float, float]
        Initial growth rates of the displacement and mass studies.
    random_truss_count : int
        Number of sampled trusses to draw.
    mass_lower, mass_upper : tuple[float, ...]
        Bounds of the mass design space for each movable node, one value per coordinate.
    length_divisor : float
        Divisor of every library coordinate; 1 keeps the library geometry.
    displacement_offset : tuple[float, ...] or None
        Offsets of the displacement design space around the scaled start, per node
        coordinate. ``None`` uses the library design space.
    """

    geometry: TrussTopologyName
    load: float
    iterations: tuple[int, int, int]
    growth_rates: tuple[float, float]
    random_truss_count: int
    mass_lower: tuple[float, ...]
    mass_upper: tuple[float, ...]
    length_divisor: float = 1.0
    displacement_offset: tuple[float, ...] | None = None


_MOVABLE_NODE_STUDY_SETTINGS: Final[dict[MovableNodeTrussStudyName, _MovableNodeStudySettings]] = {
    "2-coordinate-planar": _MovableNodeStudySettings(
        geometry="2-coordinate-planar",
        load=1000.0,
        iterations=(30, 20, 30),
        growth_rates=(0.07, 0.07),
        random_truss_count=1,
        mass_lower=(0.0, -0.5),
        mass_upper=(2.0, 1.5),
    ),
    "4-coordinate-planar": _MovableNodeStudySettings(
        geometry="6-bar-planar",
        load=1000.0,
        iterations=(35, 35, 35),
        growth_rates=(0.06, 0.06),
        random_truss_count=3,
        mass_lower=(0.0, -0.5),
        mass_upper=(2.0, 1.5),
    ),
    "16-coordinate-planar": _MovableNodeStudySettings(
        geometry="18-bar-planar",
        load=1000.0,
        iterations=(250, 250, 250),
        growth_rates=(0.01, 0.01),
        random_truss_count=3,
        mass_lower=(0.0, -0.5),
        mass_upper=(10.0, 1.5),
    ),
    "36-coordinate-planar": _MovableNodeStudySettings(
        geometry="38-bar-planar",
        load=1000.0,
        iterations=(300, 300, 300),
        growth_rates=(0.007, 0.007),
        random_truss_count=1,
        mass_lower=(0.0, -0.5),
        mass_upper=(10.0, 1.5),
    ),
    "9-coordinate-spatial": _MovableNodeStudySettings(
        geometry="12-bar-spatial",
        load=1000.0,
        iterations=(100, 100, 100),
        growth_rates=(0.04, 0.04),
        random_truss_count=0,
        mass_lower=(0.0, -0.5, -0.5),
        mass_upper=(2.0, 1.5, 1.5),
    ),
    "18-coordinate-spatial": _MovableNodeStudySettings(
        geometry="21-bar-spatial",
        load=1000.0,
        iterations=(300, 250, 300),
        growth_rates=(0.005, 0.005),
        random_truss_count=0,
        mass_lower=(0.0, -0.5, -0.5),
        mass_upper=(5.0, 1.5, 1.5),
    ),
    "36-coordinate-spatial": _MovableNodeStudySettings(
        geometry="39-bar-spatial",
        load=50.0,
        iterations=(300, 300, 300),
        growth_rates=(0.004, 0.007),
        random_truss_count=0,
        mass_lower=(0.0, -0.5, -0.5),
        mass_upper=(5.0, 1.5, 1.5),
        length_divisor=5.0,
        displacement_offset=(0.9, 0.5, 0.5),
    ),
}
"""Settings of the movable-node teaching studies that differ between the entries."""

_MILLIMETRE_UNITS: Final[TrussUnits] = TrussUnits(
    length="mm",
    force="N",
    mass="kg",
    stress="MPa",
    density="kg/mm^3",
    area="mm^2",
    inertia="mm^4",
)
"""Units of every movable-node study."""


def movable_node_truss_study(name: MovableNodeTrussStudyName) -> MovableNodeTrussStudy:
    """Return a new record of one movable-node topology of the movable-node teaching studies.

    Parameters
    ----------
    name : str
        One of :data:`MOVABLE_NODE_TRUSS_STUDY_NAMES`.

    Returns
    -------
    MovableNodeTrussStudy
        The positions, supports, connectivity, start, and displacement design space of a
        library topology, read as millimetres, with a study load and settings. Each entry
        lists the library geometry, the downward load, the iteration limits of the
        displacement, mass, and combined studies, the growth rates of the displacement and
        mass studies, and the number of random trusses:

        - ``2-coordinate-planar``: ``2-coordinate-planar``, 1000 N, (30, 20, 30),
          (0.07, 0.07), 1;
        - ``4-coordinate-planar``: ``6-bar-planar``, 1000 N, (35, 35, 35), (0.06, 0.06), 3;
        - ``16-coordinate-planar``: ``18-bar-planar``, 1000 N, (250, 250, 250),
          (0.01, 0.01), 3;
        - ``36-coordinate-planar``: ``38-bar-planar``, 1000 N, (300, 300, 300),
          (0.007, 0.007), 1;
        - ``9-coordinate-spatial``: ``12-bar-spatial``, 1000 N, (100, 100, 100),
          (0.04, 0.04), 0;
        - ``18-coordinate-spatial``: ``21-bar-spatial``, 1000 N, (300, 250, 300),
          (0.005, 0.005), 0;
        - ``36-coordinate-spatial``: ``39-bar-spatial`` divided by 5, 50 N, (300, 300, 300),
          (0.004, 0.007), 0.

        Every entry has bars of area 10 mm^2, Young's modulus 210e3 MPa, and density
        7850e-9 kg/mm^3, 100 samples per iteration, ``"reduced"`` trimming passes, and the
        camera and size of its library geometry. The mass design space has the same bounds
        for each movable node: the first coordinate in [0, 2] for ``2-coordinate-planar``,
        ``4-coordinate-planar``, and ``9-coordinate-spatial``, in [0, 10] for the two larger
        planar entries, and in [0, 5] for the two larger spatial entries; every other
        coordinate in [-0.5, 1.5].

    Raises
    ------
    ValueError
        If ``name`` is not a study name. The message lists the valid names.

    Notes
    -----
    ``36-coordinate-spatial`` divides every coordinate of ``39-bar-spatial`` by 5, so the
    fixed nodes are (0, 0, 0), (0, 0.1, 0.2), and (0, 0.2, 0), and the tip is (1, 0.1, 0.1).
    Its displacement design space is the scaled start plus and minus (0.9, 0.5, 0.5) per node.
    Every other displacement design space equals the library design space.
    """
    name = parse_choice(name, MOVABLE_NODE_TRUSS_STUDY_NAMES, name="movable-node truss study")
    settings = _MOVABLE_NODE_STUDY_SETTINGS[name]
    layout = _library_layout(settings.geometry)
    movable = list(layout.movable_nodes)
    start_positions = layout.start_positions / settings.length_divisor
    start = start_positions[movable]
    if settings.displacement_offset is None:
        displacement_space = Box(layout.lower, layout.upper)
    else:
        displacement_space = Box(*_offset_bounds(start, settings.displacement_offset))
    displacement_iterations, mass_iterations, combined_iterations = settings.iterations
    displacement_growth_rate, mass_growth_rate = settings.growth_rates
    return MovableNodeTrussStudy(
        name=name,
        definition=_definition(layout, start_positions, settings.load),
        cross_section_area=10.0,
        young_modulus=210e3,
        density=7850e-9,
        units=_MILLIMETRE_UNITS,
        initial_design=start.reshape(-1),
        displacement_design_space=displacement_space,
        mass_design_space=Box(
            np.tile(settings.mass_lower, len(movable)), np.tile(settings.mass_upper, len(movable))
        ),
        number_samples=100,
        displacement_maximum_iterations_per_phase=displacement_iterations,
        mass_maximum_iterations_per_phase=mass_iterations,
        displacement_and_mass_maximum_iterations_per_phase=combined_iterations,
        displacement_growth_rate=displacement_growth_rate,
        mass_growth_rate=mass_growth_rate,
        trimming_passes="reduced",
        random_truss_count=settings.random_truss_count,
        camera_position=layout.camera_position,
        figure_size_multiplier=layout.figure_size_multiplier,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class TrussTopologyTuning:
    """Store the research tuning values of one library topology in one study.

    Experimental: DesignOptRs has no counterpart. This contract can change in DesignOptPy alone.

    :func:`truss_topology_tuning` returns this record. The three values are SSO settings of
    research runs on the library topology ``name``. A hand-built record is checked against
    the same field rules; it need not be a table entry.

    Attributes
    ----------
    name : str
        Library topology name, one of :data:`TRUSS_TOPOLOGY_NAMES`.
    study : {"bar-properties", "movable-nodes"}
        Research study of the values, one of :data:`TRUSS_TUNING_STUDIES`.
    maximum_iterations_per_phase : int
        Positive iteration limit of each SSO phase (exploration and consolidation). Pass it
        to both phase limits of the SSO options.
    growth_rate : float
        Positive finite initial growth rate of the candidate solution spaces (SSO option
        ``growth_rate``).
    trimming_passes : {"single", "reduced", "full"}
        SSO trimming-pass choice, with the spelling of the SSO ``TrimmingPasses`` values.

    Raises
    ------
    TypeError
        If the iteration limit is not an integer or ``growth_rate`` is not a real number.
    ValueError
        If ``study`` is not a study name, ``name`` is not a library topology name, the
        iteration limit is below one, ``growth_rate`` is not positive and finite, or
        ``trimming_passes`` is not a trimming-pass name.

    Notes
    -----
    The values are selected constants of research runs, not optimized values. They do not
    guarantee convergence. :func:`truss_topology_tuning` explains the two studies and how to
    apply a record.
    """

    name: TrussTopologyName
    study: TrussTuningStudy
    maximum_iterations_per_phase: int
    growth_rate: float
    trimming_passes: Literal["single", "reduced", "full"]

    def __post_init__(self) -> None:
        """Validate the topology name, the study name, and the three tuning values.

        No explicit inputs. The method reads the fields of this record.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError, ValueError
            As listed in the class documentation.
        """
        object.__setattr__(self, "study", _check_tuning_study(self.study))
        object.__setattr__(self, "name", _check_topology_name(self.name))
        object.__setattr__(
            self,
            "maximum_iterations_per_phase",
            validate_integer(
                self.maximum_iterations_per_phase, "maximum_iterations_per_phase", minimum=1
            ),
        )
        object.__setattr__(self, "growth_rate", _positive_finite(self.growth_rate, "growth_rate"))
        object.__setattr__(self, "trimming_passes", _check_trimming_passes(self.trimming_passes))


_TOPOLOGY_TUNING: Final[
    dict[
        tuple[TrussTuningStudy, TrussTopologyName],
        tuple[int, float, Literal["single", "reduced", "full"]],
    ]
] = {
    # (study, name): (maximum_iterations_per_phase, growth_rate, trimming_passes)
    ("bar-properties", "2-bar-planar"): (150, 0.01, "reduced"),
    ("bar-properties", "4-bar-planar"): (150, 0.07, "reduced"),
    ("bar-properties", "6-bar-planar"): (200, 0.07, "single"),
    ("bar-properties", "18-bar-planar"): (300, 0.01, "single"),
    ("bar-properties", "38-bar-planar"): (300, 0.007, "single"),
    ("bar-properties", "12-bar-spatial"): (300, 0.04, "reduced"),
    ("bar-properties", "21-bar-spatial"): (300, 0.005, "single"),
    ("bar-properties", "39-bar-spatial"): (300, 0.004, "single"),
    ("bar-properties", "crane-jib"): (20, 0.0004, "single"),
    ("movable-nodes", "4-bar-planar"): (30, 0.07, "full"),
    ("movable-nodes", "2-coordinate-planar"): (30, 0.07, "full"),
    ("movable-nodes", "6-bar-planar"): (35, 0.06, "reduced"),
    ("movable-nodes", "18-bar-planar"): (250, 0.01, "reduced"),
    ("movable-nodes", "38-bar-planar"): (300, 0.007, "reduced"),
    ("movable-nodes", "12-bar-spatial"): (100, 0.04, "reduced"),
    ("movable-nodes", "21-bar-spatial"): (300, 0.005, "reduced"),
    ("movable-nodes", "39-bar-spatial"): (300, 0.004, "reduced"),
}
"""Research tuning values per study and library topology, each study in catalogue order."""


def truss_topology_tuning(
    name: TrussTopologyName, *, study: TrussTuningStudy
) -> TrussTopologyTuning:
    """Return a new record of the research tuning values of one library topology.

    Experimental: DesignOptRs has no counterpart. This contract can change in DesignOptPy alone.

    The research table holds three SSO settings for 17 pairs of a study and a library topology
    of :func:`truss_topology`: the iteration limit of each SSO phase, the initial growth rate
    of the candidate solution spaces, and the trimming-pass choice. The two studies vary
    different design variables:

    - ``"bar-properties"``: the radius, the wall thickness, and Young's modulus of each bar,
      with the movable coordinates fixed at their start. This is the design layout of
      :func:`~designoptpy.truss.models.evaluate_truss_bar_properties_movable_nodes`.
    - ``"movable-nodes"``: the movable node coordinates. This is the design layout of
      :func:`~designoptpy.truss.models.evaluate_movable_node_truss`.

    Parameters
    ----------
    name : str
        One of :data:`TRUSS_TOPOLOGY_NAMES`. The tuned entries list the iteration limit per
        phase, the growth rate, and the trimming passes of each study (``-``: no values):

        ======================= ======================== ========================
        Topology                ``bar-properties``       ``movable-nodes``
        ======================= ======================== ========================
        ``2-bar-planar``        150, 0.01, ``reduced``   ``-`` (nothing moves)
        ``4-bar-planar``        150, 0.07, ``reduced``   30, 0.07, ``full``
        ``2-coordinate-planar`` ``-``                    30, 0.07, ``full``
        ``6-bar-planar``        200, 0.07, ``single``    35, 0.06, ``reduced``
        ``18-bar-planar``       300, 0.01, ``single``    250, 0.01, ``reduced``
        ``38-bar-planar``       300, 0.007, ``single``   300, 0.007, ``reduced``
        ``12-bar-spatial``      300, 0.04, ``reduced``   100, 0.04, ``reduced``
        ``21-bar-spatial``      300, 0.005, ``single``   300, 0.005, ``reduced``
        ``39-bar-spatial``      300, 0.004, ``single``   300, 0.004, ``reduced``
        ``crane-jib``           20, 0.0004, ``single``   ``-``
        ======================= ======================== ========================

    study : {"bar-properties", "movable-nodes"}
        Research study, one of :data:`TRUSS_TUNING_STUDIES`.

    Returns
    -------
    TrussTopologyTuning
        New record with ``name``, ``study``, and the three values of the table.

    Raises
    ------
    ValueError
        If ``study`` is not a study name, if ``name`` is not a library topology name (the
        message lists the valid names), or if the table has no values for the pair (the
        message lists the tuned topologies of the study in catalogue order).

    Notes
    -----
    The iteration limit applies to each SSO phase: exploration and consolidation each get
    ``maximum_iterations_per_phase`` iterations. The movable-node values equal the per-phase
    limits of the movable-node teaching studies for the same geometries.

    A larger design space (more bars or more movable coordinates) gets more iterations and a
    smaller growth rate. A relative growth step ``g`` enlarges the measure of a
    ``d``-dimensional region by about ``(1 + g)**d``. A fixed step in many dimensions
    therefore adds mostly bad designs, and the share of good designs in a sample (the sample
    purity) collapses. Fewer trimming passes (``"single"``) do less work than ``"reduced"``
    or ``"full"`` and can return other regions. The values are selected constants from
    research runs, not optimized values, and they do not guarantee convergence.

    The research values differ from the settings of the teaching catalogues
    :func:`bar_property_truss_study` and :func:`movable_node_truss_study`. For example,
    ``bar_property_truss_study("18-bar-planar")`` has 200 iterations per phase, and this table
    has 300 for the same topology. The teaching settings belong to the teaching studies; this
    table records the research runs.

    ``trimming_passes`` is text because the truss package does not import the SSO package.
    The SSO options also accept the text directly; ``TrimmingPasses(value)`` gives the member
    that a type checker expects. To apply a record to component SSO, write::

        from designoptpy.sso import ComponentSsoOptions, TrimmingPasses

        tuning = truss_topology_tuning("18-bar-planar", study="bar-properties")
        options = ComponentSsoOptions(
            maximum_exploration_iterations=tuning.maximum_iterations_per_phase,
            maximum_consolidation_iterations=tuning.maximum_iterations_per_phase,
            growth_rate=tuning.growth_rate,
            trimming_passes=TrimmingPasses(tuning.trimming_passes),
        )

    Examples
    --------
    >>> truss_topology_tuning("crane-jib", study="bar-properties").growth_rate
    0.0004
    """
    study = _check_tuning_study(study)
    name = _check_topology_name(name)
    values = _TOPOLOGY_TUNING.get((study, name))
    if values is None:
        tuned = [entry for entry_study, entry in _TOPOLOGY_TUNING if entry_study == study]
        raise ValueError(
            f"no {study} tuning for truss topology {name!r}; tuned topologies: {', '.join(tuned)}"
        )
    iterations, growth_rate, trimming_passes = values
    return TrussTopologyTuning(
        name=name,
        study=study,
        maximum_iterations_per_phase=iterations,
        growth_rate=growth_rate,
        trimming_passes=trimming_passes,
    )


# Library data. The three catalogues share it: each connectivity list exists once.

_TWO_BAR_CONNECTIVITY: Final[tuple[tuple[int, int], ...]] = ((0, 2), (1, 2))
"""Bars of ``2-bar-planar``."""

_FOUR_BAR_CONNECTIVITY: Final[tuple[tuple[int, int], ...]] = ((0, 1), (1, 2), (2, 3), (1, 3))
"""Bars of ``4-bar-planar``."""

_SIX_BAR_CONNECTIVITY: Final[tuple[tuple[int, int], ...]] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 4),
    (1, 3),
)
"""Bars of ``2-coordinate-planar`` and ``6-bar-planar``: two triangles that share bar (1, 3)."""

_EIGHTEEN_BAR_CONNECTIVITY: Final[tuple[tuple[int, int], ...]] = (
    (10, 0), (10, 1), (9, 1), (0, 1),
    (0, 3), (0, 2), (1, 3), (2, 3),
    (2, 5), (2, 4), (3, 5), (4, 5),
    (4, 7), (4, 6), (5, 7), (6, 7),
    (6, 8), (7, 8),
)  # fmt: skip
"""Bars of ``18-bar-planar`` in catalogue order: the support panel, three panels, the tip."""

_THIRTY_EIGHT_BAR_CONNECTIVITY: Final[tuple[tuple[int, int], ...]] = (
    (20, 0), (20, 1), (19, 1), (16, 18), (17, 18),
    (0, 1), (0, 3), (0, 2), (1, 3),
    (2, 3), (2, 5), (2, 4), (3, 5),
    (4, 5), (4, 7), (4, 6), (5, 7),
    (6, 7), (6, 9), (6, 8), (7, 9),
    (8, 9), (8, 11), (8, 10), (9, 11),
    (10, 11), (10, 13), (10, 12), (11, 13),
    (12, 13), (12, 15), (12, 14), (13, 15),
    (14, 15), (14, 17), (14, 16), (15, 17),
    (16, 17),
)  # fmt: skip
"""Bars of ``38-bar-planar`` in catalogue order: support and tip bars first, then the panels."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _LibraryLayout:
    """Hold the source data of one library topology, shared by the three catalogues.

    Attributes
    ----------
    start_positions : ndarray of shape (n_nodes, n_dimensions)
        Finite node coordinates in metres, with every movable node at its start.
    movable_nodes : tuple[int, ...]
        Increasing indices of the nodes whose coordinates a design chooses.
    fixed_nodes : tuple[int, ...]
        Indices of the supported nodes. Every coordinate of such a node is fixed at zero.
    loaded_node : int
        Index of the node that carries the load.
    load : float
        Magnitude of the library load in newtons. It acts downward, along the last coordinate.
    connectivity : tuple[tuple[int, int], ...]
        Zero-based start and end node of each bar.
    lower, upper : ndarray of shape (n_movable_coordinates,)
        Bounds of the movable coordinates, node-major. Empty when no coordinate moves.
    figure_size_multiplier : float, default=1
        Factor for a requested figure size.
    camera_position : ndarray of shape (3,) or None, default=None
        Viewpoint for spatial figures, or ``None``.
    """

    start_positions: FloatArray
    movable_nodes: tuple[int, ...]
    fixed_nodes: tuple[int, ...]
    loaded_node: int
    load: float
    connectivity: tuple[tuple[int, int], ...]
    lower: FloatArray
    upper: FloatArray
    figure_size_multiplier: float = 1.0
    camera_position: FloatArray | None = None


def _library_layout(name: TrussTopologyName) -> _LibraryLayout:
    """Build the source data of one library topology.

    Parameters
    ----------
    name : str
        A library name, already validated.

    Returns
    -------
    _LibraryLayout
        Layout with new arrays; the caller may change them.

    Notes
    -----
    The small planar entries list their nodes directly. The chain entries come from
    :func:`_planar_chain_layout` and :func:`_spatial_chain_layout`. Every library entry
    carries the 60 kN load, except the crane jib with 12 kN.
    """
    no_bounds = np.empty(0)
    match name:
        case "2-bar-planar":
            return _LibraryLayout(
                start_positions=np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]]),
                movable_nodes=(),
                fixed_nodes=(0, 1),
                loaded_node=2,
                load=60_000.0,
                connectivity=_TWO_BAR_CONNECTIVITY,
                lower=no_bounds,
                upper=no_bounds,
            )
        case "4-bar-planar":
            return _LibraryLayout(
                start_positions=np.array([[0.0, 0.0], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]]),
                movable_nodes=(1,),
                fixed_nodes=(0, 3),
                loaded_node=2,
                load=60_000.0,
                connectivity=_FOUR_BAR_CONNECTIVITY,
                lower=np.array([0.9, 0.5]),
                upper=np.array([2.0, 1.5]),
            )
        case "2-coordinate-planar":
            return _LibraryLayout(
                start_positions=np.array(
                    [[0.0, 0.0], [1.0, 0.0], [2.0, 0.5], [1.0, 1.0], [0.0, 1.0]]
                ),
                movable_nodes=(3,),
                fixed_nodes=(0, 4),
                loaded_node=2,
                load=60_000.0,
                connectivity=_SIX_BAR_CONNECTIVITY,
                lower=np.array([0.9, 0.5]),
                upper=np.array([2.0, 1.5]),
            )
        case "6-bar-planar":
            return _LibraryLayout(
                start_positions=np.array(
                    [[0.0, 0.0], [1.0, 0.0], [2.0, 0.5], [1.0, 1.0], [0.0, 1.0]]
                ),
                movable_nodes=(1, 3),
                fixed_nodes=(0, 4),
                loaded_node=2,
                load=60_000.0,
                connectivity=_SIX_BAR_CONNECTIVITY,
                lower=np.array([0.1, -0.5, 0.9, 0.5]),
                upper=np.array([1.5, 0.5, 2.0, 1.5]),
            )
        case "18-bar-planar":
            return _planar_chain_layout(4, _EIGHTEEN_BAR_CONNECTIVITY)
        case "38-bar-planar":
            return _planar_chain_layout(9, _THIRTY_EIGHT_BAR_CONNECTIVITY)
        case "12-bar-spatial":
            # This entry has literal bounds instead of offsets around its start.
            return replace(
                _spatial_chain_layout(1, load=60_000.0, figure_size_multiplier=2.0),
                lower=np.array([0.1, -0.5, -1.0, 0.1, 0.0, 0.5, 0.1, 0.0, -1.0]),
                upper=np.array([2.0, 0.5, 0.5, 2.0, 1.0, 1.5, 2.0, 2.0, 1.0]),
                camera_position=np.array([4.7185, -11.2817, 7.6322]),
            )
        case "21-bar-spatial":
            return _spatial_chain_layout(2, load=60_000.0, figure_size_multiplier=3.0)
        case "39-bar-spatial":
            return replace(
                _spatial_chain_layout(4, load=60_000.0, figure_size_multiplier=4.0),
                camera_position=np.array([7.3696, -14.9327, 9.8425]),
            )
        case "crane-jib":
            return _spatial_chain_layout(49, load=12_000.0, figure_size_multiplier=1.0)


def _planar_chain_layout(
    sections: int, connectivity: tuple[tuple[int, int], ...]
) -> _LibraryLayout:
    """Build a planar chain: square panels from two supports to a loaded tip.

    Parameters
    ----------
    sections : int
        Number of movable node pairs. Pair ``k`` (from 1) has its top node at (k, 1) and its
        bottom node at (k, 0), with the indices ``2 (k - 1)`` and ``2 (k - 1) + 1``.
    connectivity : tuple of (int, int)
        Bars of the chain, in catalogue order.

    Returns
    -------
    _LibraryLayout
        Movable nodes ``0`` to ``2 sections - 1``; the tip ``2 sections`` at
        (sections + 1, 0.5) carries 60 kN; the supports ``2 sections + 1`` and
        ``2 sections + 2`` are at (0, 0) and (0, 1). The design space is the start plus and
        minus 0.9 in every coordinate.
    """
    pairs = [((float(k), 1.0), (float(k), 0.0)) for k in range(1, sections + 1)]
    nodes = [node for pair in pairs for node in pair]
    start_positions = np.array([*nodes, (sections + 1.0, 0.5), (0.0, 0.0), (0.0, 1.0)])
    movable_nodes = tuple(range(2 * sections))
    lower, upper = _offset_bounds(start_positions[list(movable_nodes)], (0.9, 0.9))
    return _LibraryLayout(
        start_positions=start_positions,
        movable_nodes=movable_nodes,
        fixed_nodes=(2 * sections + 1, 2 * sections + 2),
        loaded_node=2 * sections,
        load=60_000.0,
        connectivity=connectivity,
        lower=lower,
        upper=upper,
    )


def _spatial_chain_layout(
    sections: int, *, load: float, figure_size_multiplier: float
) -> _LibraryLayout:
    """Build a spatial chain: triangular sections from three supports to a loaded tip.

    Parameters
    ----------
    sections : int
        Number of movable sections. Section ``k`` (from 1) has the nodes ``3 k``, ``3 k + 1``,
        and ``3 k + 2`` at (k, 0, 0), (k, 0.5, 1), and (k, 1, 0).
    load : float
        Magnitude of the downward tip load in newtons.
    figure_size_multiplier : float
        Factor for a requested figure size.

    Returns
    -------
    _LibraryLayout
        The supports 0, 1, and 2 at (0, 0, 0), (0, 0.5, 1), and (0, 1, 0) (section 0); the
        free tip ``3 sections + 3`` at (sections + 1, 0.5, 0.5); the bars of
        :func:`_spatial_chain_connectivity`; the design space start plus and minus
        (0.9, 0.5, 0.5) per node; and no camera position.
    """
    section_shape = ((0.0, 0.0), (0.5, 1.0), (1.0, 0.0))
    nodes = [(float(k), y, z) for k in range(sections + 1) for y, z in section_shape]
    start_positions = np.array([*nodes, (sections + 1.0, 0.5, 0.5)])
    movable_nodes = tuple(range(3, 3 * sections + 3))
    lower, upper = _offset_bounds(start_positions[list(movable_nodes)], (0.9, 0.5, 0.5))
    return _LibraryLayout(
        start_positions=start_positions,
        movable_nodes=movable_nodes,
        fixed_nodes=(0, 1, 2),
        loaded_node=3 * sections + 3,
        load=load,
        connectivity=_spatial_chain_connectivity(sections),
        lower=lower,
        upper=upper,
        figure_size_multiplier=figure_size_multiplier,
    )


def _spatial_chain_connectivity(sections: int) -> tuple[tuple[int, int], ...]:
    """Return the bars of a spatial chain of triangular sections.

    Parameters
    ----------
    sections : int
        Number of movable sections; the supports form section 0.

    Returns
    -------
    tuple of (int, int)
        ``9 sections + 3`` bars. For each section ``k`` from 1, with ``p = 3 (k - 1)`` and
        ``c = 3 k``, the bars are the chords ``(p, c)``, ``(p + 1, c + 1)``, ``(p + 2, c + 2)``;
        the diagonals ``(p, c + 1)``, ``(p + 2, c)``, ``(p + 2, c + 1)``; and the section ring
        ``(c, c + 1)``, ``(c + 1, c + 2)``, ``(c, c + 2)``. Three bars then join the last
        section to the tip.

    Notes
    -----
    The chords run along the chain, the diagonals brace each bay between two sections, and
    the ring keeps each triangular section in shape. ``12-bar-spatial``, ``21-bar-spatial``,
    ``39-bar-spatial``, and the crane jib are this chain with 1, 2, 4, and 49 sections.
    """
    bars: list[tuple[int, int]] = []
    for section in range(1, sections + 1):
        previous, current = 3 * (section - 1), 3 * section
        bars += [
            (previous, current),
            (previous + 1, current + 1),
            (previous + 2, current + 2),
            (previous, current + 1),
            (previous + 2, current),
            (previous + 2, current + 1),
            (current, current + 1),
            (current + 1, current + 2),
            (current, current + 2),
        ]
    last, tip = 3 * sections, 3 * sections + 3
    bars += [(last, tip), (last + 1, tip), (last + 2, tip)]
    return tuple(bars)


def _offset_bounds(start: FloatArray, offset: tuple[float, ...]) -> tuple[FloatArray, FloatArray]:
    """Return node-major bounds at a fixed offset around the start of each movable node.

    Parameters
    ----------
    start : ndarray of shape (n_movable_nodes, n_dimensions)
        Start coordinates of the movable nodes.
    offset : tuple[float, ...]
        Nonnegative offset of each coordinate, one value per dimension.

    Returns
    -------
    lower, upper : ndarray of shape (n_movable_nodes * n_dimensions,)
        ``start - offset`` and ``start + offset``, flattened node by node. The values keep
        their double rounding, so ``1 - 0.9`` gives ``0.09999999999999998``.
    """
    return (start - offset).reshape(-1), (start + offset).reshape(-1)


def _definition(
    layout: _LibraryLayout, start_positions: FloatArray, load: float, *, movable: bool = True
) -> TrussApplicationDefinition:
    """Build the application definition of a layout with given positions and load.

    Parameters
    ----------
    layout : _LibraryLayout
        Source of the movable, supported, and loaded nodes and of the connectivity.
    start_positions : ndarray of shape (n_nodes, n_dimensions)
        Finite node coordinates, with every movable node at its start.
    load : float
        Magnitude of the downward load at the loaded node.
    movable : bool, default=True
        Whether the movable nodes become NaN placeholders. ``False`` keeps their start
        coordinates, which gives a fixed-node definition.

    Returns
    -------
    TrussApplicationDefinition
        Positions (NaN at the movable coordinates when ``movable``), a Boolean support mask
        that fixes every coordinate of the supported nodes, the force ``-load`` along the
        last coordinate of the loaded node, and int64 connectivity.
    """
    positions = np.array(start_positions, dtype=np.float64)
    if movable:
        positions[list(layout.movable_nodes)] = np.nan
    supports = np.zeros(positions.shape, dtype=np.bool_)
    supports[list(layout.fixed_nodes)] = True
    forces = np.zeros(positions.shape)
    forces[layout.loaded_node, -1] = -load
    return TrussApplicationDefinition(
        node_positions=positions,
        prescribed_displacements=supports,
        node_forces=forces,
        connectivity=np.array(layout.connectivity, dtype=np.int64),
    )


# Validators of the catalogue records.


def _movable_coordinate_count(definition: object) -> int:
    """Return the number of NaN coordinates of a definition.

    Parameters
    ----------
    definition : object
        Candidate ``TrussApplicationDefinition``. Its NaN node coordinates are the movable
        coordinates.

    Returns
    -------
    int
        Nonnegative count of movable coordinates.

    Raises
    ------
    TypeError
        If ``definition`` is not a ``TrussApplicationDefinition``.
    """
    if not isinstance(definition, TrussApplicationDefinition):
        raise TypeError("definition must be a TrussApplicationDefinition")
    return int(np.count_nonzero(np.isnan(definition.node_positions)))


def _start_design(value: object, count: int) -> FloatArray:
    """Validate the start of the movable coordinates.

    Parameters
    ----------
    value : object
        Candidate start vector.
    count : int
        Number of movable coordinates of the definition.

    Returns
    -------
    ndarray of shape (count,)
        Finite ``float64`` start values.

    Raises
    ------
    ValueError
        If the value is not a one-dimensional finite real vector with ``count`` entries.
    """
    return as_vector(value, name="initial_design", size=count)


def _check_design_space(design_space: object, count: int, name: str) -> None:
    """Check that a design space bounds every movable coordinate.

    Parameters
    ----------
    design_space : object
        Candidate ``Box``.
    count : int
        Number of movable coordinates.
    name : str
        Field name used in the error messages.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    TypeError
        If ``design_space`` is not a ``Box``.
    ValueError
        If its dimension differs from ``count``.
    """
    if not isinstance(design_space, Box):
        raise TypeError(f"{name} must be a Box")
    if design_space.dimension != count:
        raise ValueError(f"{name} must have one dimension per movable coordinate")


def _positive_finite(value: object, name: str) -> float:
    """Return a positive finite real number as a built-in float.

    Parameters
    ----------
    value : object
        Candidate value: a Python or NumPy integer or float. A Boolean is not a number here.
    name : str
        Field name used in the error messages.

    Returns
    -------
    float
        ``value`` as a float in ``(0, +inf)``.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not positive and finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be positive and finite")
    return number


def _camera_position(value: object) -> FloatArray | None:
    """Validate an optional camera position.

    Parameters
    ----------
    value : object
        Candidate viewpoint, or ``None`` for no suggestion.

    Returns
    -------
    ndarray of shape (3,) or None
        Finite ``float64`` viewpoint, or ``None``.

    Raises
    ------
    ValueError
        If the value is not ``None`` and not three finite real values.
    """
    return None if value is None else as_vector(value, name="camera_position", size=3)


def _check_trimming_passes(value: object) -> str:
    """Check a trimming-pass name.

    Parameters
    ----------
    value : object
        Candidate name.

    Returns
    -------
    str
        The canonical value. Names follow the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Raises
    ------
    ValueError
        If ``value`` is not ``"single"``, ``"reduced"``, or ``"full"``.
    """
    return parse_choice(value, _TRIMMING_PASSES, name="trimming_passes")


def _check_topology_name(value: object) -> TrussTopologyName:
    """Check a library topology name.

    Parameters
    ----------
    value : object
        Candidate name.

    Returns
    -------
    TrussTopologyName
        The canonical name. Names follow the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Raises
    ------
    ValueError
        If ``value`` is not one of :data:`TRUSS_TOPOLOGY_NAMES`. The message lists the valid
        names.
    """
    return parse_choice(value, TRUSS_TOPOLOGY_NAMES, name="truss topology")


def _check_tuning_study(value: object) -> TrussTuningStudy:
    """Check a research study name of the tuning table.

    Parameters
    ----------
    value : object
        Candidate name.

    Returns
    -------
    TrussTuningStudy
        The canonical name. Names follow the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Raises
    ------
    ValueError
        If ``value`` is not ``"bar-properties"`` or ``"movable-nodes"``.
    """
    return parse_choice(value, TRUSS_TUNING_STUDIES, name="study")
